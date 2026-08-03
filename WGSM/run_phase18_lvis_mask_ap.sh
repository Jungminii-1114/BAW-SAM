#!/usr/bin/env bash
set -euo pipefail

# Run official LVIS segmentation AP/AR for the existing Phase 17 controlled
# predictions.  No SAM, Qwen, or CLIP inference is repeated; this reconnects
# the saved category predictions to the original Phase 14 SAM masks.

REPO_ROOT="/mnt/nvme1/Jungmin"
WGSM_ROOT="${REPO_ROOT}/WGSM"
PHASE17_ROOT="${WGSM_ROOT}/SAM evaluation/phase17_controlled_sam_oed"
GT_PATH="${PHASE17_ROOT}/gt/lvis_v1_val_phase14_subset.json"
EVALUATOR="${WGSM_ROOT}/evaluate_phase17_lvis_mask_ap.py"
OUTPUT_ROOT="${PHASE17_ROOT}/eval_lvis_mask"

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

[[ -s "${GT_PATH}" ]] || fail "Missing subset GT: ${GT_PATH}"
[[ -s "${EVALUATOR}" ]] || fail "Missing evaluator: ${EVALUATOR}"

run_condition() {
  local variant="$1"
  local top_n="$2"
  local bbox_dir="$3"
  local output_dir="$4"
  local qwen_json="${PHASE17_ROOT}/qwen_redbox/topall/${variant}_topall_qwen_redbox.json"
  local mapped_predictions="${bbox_dir}/${variant}_topall_qwen_redbox_lvis_predictions.json"
  local metrics_path="${output_dir}/${variant}_topall_qwen_redbox_mask_metrics.json"

  [[ -s "${qwen_json}" ]] || fail "Missing Qwen JSON: ${qwen_json}"
  [[ -s "${mapped_predictions}" ]] || {
    fail "Missing mapped bbox predictions: ${mapped_predictions}"
  }

  if [[ -s "${metrics_path}" ]]; then
    echo "[SKIP] Existing mask metrics: ${metrics_path}"
    return
  fi

  mkdir -p "${output_dir}"
  echo "[RUN] variant=${variant}, top_n=${top_n}"
  PYTHONUNBUFFERED=1 python3 "${EVALUATOR}" \
    --qwen-json "${qwen_json}" \
    --mapped-predictions "${mapped_predictions}" \
    --lvis-gt "${GT_PATH}" \
    --top-n "${top_n}" \
    --output-dir "${output_dir}" \
    2>&1 | tee "${output_dir}/eval_stdout.log"

  [[ -s "${metrics_path}" ]] || {
    fail "Mask metrics were not created: ${metrics_path}"
  }
}

echo "[1/2] top-all / product / top_n=1 segmentation evaluation"
for variant in "${VARIANTS[@]}"; do
  run_condition \
    "${variant}" \
    1 \
    "${PHASE17_ROOT}/eval_lvis_map/topall_subsetgt/${variant}_product_topn1" \
    "${OUTPUT_ROOT}/topall_product_topn1/${variant}"
done

echo "[2/2] top-all / product / top_n=3 segmentation evaluation"
for variant in "${VARIANTS[@]}"; do
  run_condition \
    "${variant}" \
    3 \
    "${PHASE17_ROOT}/eval_lvis_map/topall_ablation/${variant}_product_topn3" \
    "${OUTPUT_ROOT}/topall_product_topn3/${variant}"
done

echo "[DONE] Phase 18 LVIS mask AP/AR evaluation"
find "${OUTPUT_ROOT}" \
  \( -name "*_mask_metrics.json" -o -name "*_mask_diagnostics.json" \) \
  -type f | sort
