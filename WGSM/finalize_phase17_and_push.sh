#!/usr/bin/env bash
set -euo pipefail

# Run this script only after every Phase 17 queued evaluation has finished.
# It validates the controlled top-5/top-all runs, score-fusion/top-N ablations,
# and the Visual-CLIP ablation; then commits only compact/reviewable artifacts
# and pushes the current feature branch. Large raw Qwen files, full prediction
# JSONs, and visualization trees remain on the experiment server.

REPO_ROOT="/mnt/nvme1/Jungmin"
PHASE17_ROOT="${REPO_ROOT}/WGSM/SAM evaluation/phase17_controlled_sam_oed"
TOP5_ROOT="${PHASE17_ROOT}/eval_lvis_map/top5_subsetgt"
TOPALL_ROOT="${PHASE17_ROOT}/eval_lvis_map/topall_subsetgt"
ABLATION_ROOT="${PHASE17_ROOT}/eval_lvis_map/topall_ablation"
VISUAL_ROOT="${PHASE17_ROOT}/eval_lvis_map/topall_visual_subsetgt"
EXPECTED_BRANCH="${EXPECTED_BRANCH:-feat/phase15-vlm-bridge}"
COMMIT_MESSAGE="${COMMIT_MESSAGE:-Record Phase 17 controlled SAM-OED evaluation results}"

VARIANTS=(
  "DenseGrid-128"
  "UniformOnly-128"
  "Hybrid-M32-raw-u0.75"
  "Hybrid-M32-rank_percentile-u0.75"
)

fail() {
  echo "[FAIL] $*" >&2
  exit 1
}

require_file() {
  local path="$1"
  [[ -s "${path}" ]] || fail "Required file is missing or empty: ${path}"
}

check_eval_dir() {
  local output_dir="$1"
  local metrics_name="$2"

  require_file "${output_dir}/${metrics_name}"
  require_file "${output_dir}/${metrics_name%_metrics.json}_per_category_ap.csv"
  require_file "${output_dir}/experiments.jsonl"
  require_file "${output_dir}/eval_stdout.log"

  if rg -q "LVISEval failed|Traceback|\\[WARN\\]" "${output_dir}/eval_stdout.log"; then
    fail "Evaluation warning or traceback found: ${output_dir}/eval_stdout.log"
  fi
}

cd "${REPO_ROOT}"

current_branch="$(git branch --show-current)"
[[ -n "${current_branch}" ]] || fail "Detached HEAD is not allowed."
[[ "${current_branch}" == "${EXPECTED_BRANCH}" ]] || {
  fail "Current branch is '${current_branch}', expected '${EXPECTED_BRANCH}'."
}

require_file "${PHASE17_ROOT}/gt/lvis_v1_val_phase14_subset.json"

echo "[1/5] Checking Qwen top-all completeness and LVIS subset GT..."
python3 - "${PHASE17_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
variants = [
    "DenseGrid-128",
    "UniformOnly-128",
    "Hybrid-M32-raw-u0.75",
    "Hybrid-M32-rank_percentile-u0.75",
]

gt_path = root / "gt/lvis_v1_val_phase14_subset.json"
with gt_path.open("r", encoding="utf-8") as f:
    gt = json.load(f)
if not gt.get("images") or not gt.get("annotations"):
    raise SystemExit("[FAIL] Phase 14 LVIS subset GT is empty.")
print(
    f"  subset GT: images={len(gt['images'])}, "
    f"annotations={len(gt['annotations'])}"
)

for variant in variants:
    input_path = root / f"inputs/topall/{variant}_topall_vlm_input.json"
    output_path = root / f"qwen_redbox/topall/{variant}_topall_qwen_redbox.json"
    if not input_path.is_file() or not output_path.is_file():
        raise SystemExit(f"[FAIL] Missing top-all input/output for {variant}")

    with input_path.open("r", encoding="utf-8") as f:
        expected = len(json.load(f).get("annotations", []))
    with output_path.open("r", encoding="utf-8") as f:
        actual = len(json.load(f).get("predictions", []))

    if expected == 0 or actual != expected:
        raise SystemExit(
            f"[FAIL] Incomplete Qwen output for {variant}: "
            f"expected={expected}, actual={actual}"
        )
    print(f"  {variant}: {actual}/{expected} complete")
PY

echo "[2/5] Checking required top-5 and top-all evaluations..."
for variant in "${VARIANTS[@]}"; do
  check_eval_dir \
    "${TOP5_ROOT}/${variant}_product_topn1" \
    "${variant}_top5_qwen_redbox_metrics.json"
  check_eval_dir \
    "${TOPALL_ROOT}/${variant}_product_topn1" \
    "${variant}_topall_qwen_redbox_metrics.json"
done

echo "[3/5] Checking scheduled fusion/top-N ablations..."
for variant in "${VARIANTS[@]}"; do
  for mode in clip_sam clip_only; do
    check_eval_dir \
      "${ABLATION_ROOT}/${variant}_${mode}_topn1" \
      "${variant}_topall_qwen_redbox_metrics.json"
  done
  check_eval_dir \
    "${ABLATION_ROOT}/${variant}_product_topn3" \
    "${variant}_topall_qwen_redbox_metrics.json"
done

echo "[3b/5] Checking scheduled Visual-CLIP ablation..."
for variant in "${VARIANTS[@]}"; do
  check_eval_dir \
    "${VISUAL_ROOT}/${variant}_product_topn1_visual" \
    "${variant}_topall_qwen_redbox_metrics.json"
done

echo "[4/5] Validating AP/AR JSON values..."
python3 - \
  "${TOP5_ROOT}" \
  "${TOPALL_ROOT}" \
  "${ABLATION_ROOT}" \
  "${VISUAL_ROOT}" <<'PY'
import json
import math
import sys
from pathlib import Path

required = {
    "AP", "AP50", "AP75", "APs", "APm", "APl",
    "APr", "APc", "APf",
    "AR@300", "ARs@300", "ARm@300", "ARl@300",
}

paths = []
for root_arg in sys.argv[1:]:
    paths.extend(Path(root_arg).glob("*/*_metrics.json"))

if len(paths) != 24:
    raise SystemExit(
        f"[FAIL] Expected 24 metrics files "
        f"(4 top-5 + 4 top-all + 12 ablations + 4 visual), "
        f"found {len(paths)}"
    )

for path in sorted(paths):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    missing = sorted(required - data.keys())
    if missing:
        raise SystemExit(f"[FAIL] Missing metrics in {path}: {missing}")
    for key in required:
        value = data[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SystemExit(f"[FAIL] Invalid {key}={value!r} in {path}")
    print(f"  OK: {path.parent.name}")
PY

echo "[5/5] Staging compact Phase 17 artifacts..."
while IFS= read -r -d '' path; do
  git add -- "${path#${REPO_ROOT}/}"
done < <(
  find \
    "${TOP5_ROOT}" \
    "${TOPALL_ROOT}" \
    "${ABLATION_ROOT}" \
    "${VISUAL_ROOT}" \
    -type f \
    \( \
      -name "*_metrics.json" -o \
      -name "*_per_category_ap.csv" -o \
      -name "experiments.jsonl" -o \
      -name "eval_stdout.log" \
    \) \
    -print0
)

git add -- \
  "WGSM/run_phase17_visual_ablation.sh" \
  "WGSM/finalize_phase17_and_push.sh" \
  "WGSM/EXPERIMENT_LOG.md" \
  "WGSM/EXPERIMENT_LOG_EN.md"

if git diff --cached --quiet; then
  echo "[INFO] No new Phase 17 changes to commit."
else
  git commit -m "${COMMIT_MESSAGE}"
fi

git push origin "${current_branch}"
echo "[DONE] Phase 17 validation, commit, and push completed on ${current_branch}."
