#!/usr/bin/env bash
set -euo pipefail

# Phase 17 extended reservation:
# evaluate the four controlled top-all variants with CLIP visual crop features.
# Queue this after top-all Qwen labeling and the primary/score-fusion evaluations.

REPO_ROOT="/mnt/nvme1/Jungmin"
SEHER_ROOT="${REPO_ROOT}/Seher_code/SAM_OED-main"
PHASE17_ROOT="${REPO_ROOT}/WGSM/SAM evaluation/phase17_controlled_sam_oed"
SUBSET_GT="${PHASE17_ROOT}/gt/lvis_v1_val_phase14_subset.json"
EMBEDDINGS="${SEHER_ROOT}/outputs/lvis_embeddings/lvis_clip_embeddings_clip-vit-large-patch14.npy"
LABELS_JSON="${SEHER_ROOT}/outputs/lvis_embeddings/lvis_clip_labels_clip-vit-large-patch14.json"
IMAGES_DIR="${REPO_ROOT}/data/val2017"
OUTPUT_ROOT="${PHASE17_ROOT}/eval_lvis_map/topall_visual_subsetgt"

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

for path in "${SUBSET_GT}" "${EMBEDDINGS}" "${LABELS_JSON}"; do
  [[ -s "${path}" ]] || fail "Required file is missing or empty: ${path}"
done
[[ -d "${IMAGES_DIR}" ]] || fail "Image directory is missing: ${IMAGES_DIR}"

python3 - <<'PY'
from lvis import LVIS, LVISResults, LVISEval
print("[OK] LVIS API import")
PY

echo "[1/3] Checking that all top-all Qwen outputs are complete..."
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

echo "[2/3] Running Visual-CLIP top-all evaluation..."
cd "${SEHER_ROOT}"

for variant in "${VARIANTS[@]}"; do
  pred_json="${PHASE17_ROOT}/qwen_redbox/topall/${variant}_topall_qwen_redbox.json"
  out_dir="${OUTPUT_ROOT}/${variant}_product_topn1_visual"
  metrics_path="${out_dir}/${variant}_topall_qwen_redbox_metrics.json"

  if [[ -s "${metrics_path}" ]]; then
    echo "[SKIP] Existing metrics: ${metrics_path}"
    continue
  fi

  mkdir -p "${out_dir}"
  echo "[RUN] ${variant}"

  python3 eval_lvis_map.py \
    --pred-json "${pred_json}" \
    --lvis-gt "${SUBSET_GT}" \
    --embeddings "${EMBEDDINGS}" \
    --labels-json "${LABELS_JSON}" \
    --clip-model "openai/clip-vit-large-patch14" \
    --topk 50 \
    --top-n 1 \
    --fusion-mode product \
    --use-visual \
    --images-dir "${IMAGES_DIR}" \
    --output-dir "${out_dir}" \
    2>&1 | tee "${out_dir}/eval_stdout.log"

  [[ -s "${metrics_path}" ]] || {
    fail "Visual-CLIP metrics were not created for ${variant}"
  }
  if rg -q "LVISEval failed|Traceback|\\[WARN\\]" "${out_dir}/eval_stdout.log"; then
    fail "Evaluation warning or traceback found for ${variant}"
  fi
done

echo "[3/3] Visual-CLIP ablation complete."
find "${OUTPUT_ROOT}" \
  \( -name "*_metrics.json" -o -name "*_per_category_ap.csv" \) \
  -type f | sort

