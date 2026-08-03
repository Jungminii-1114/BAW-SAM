#!/usr/bin/env bash
set -euo pipefail

# Phase 21: category Top-N={1,2,3,4} cost/performance curve.
# Top-N=1/3 are frozen Phase 18 results.  We compute Top-N=4 once, derive
# Top-N=2 as its exact prefix, then run official LVIS mask evaluation for 2/4.

REPO_ROOT="/mnt/nvme1/Jungmin"
WGSM_ROOT="${REPO_ROOT}/WGSM"
SEHER_ROOT="${REPO_ROOT}/Seher_code/SAM_OED-main"
PHASE17_ROOT="${WGSM_ROOT}/SAM evaluation/phase17_controlled_sam_oed"
GT_PATH="${PHASE17_ROOT}/gt/lvis_v1_val_phase14_subset.json"
EMBEDDINGS="${SEHER_ROOT}/outputs/lvis_embeddings/lvis_clip_embeddings_clip-vit-large-patch14.npy"
LABELS_JSON="${SEHER_ROOT}/outputs/lvis_embeddings/lvis_clip_labels_clip-vit-large-patch14.json"
MAP_ROOT="${PHASE17_ROOT}/eval_lvis_map/topall_topn_curve"
MASK_ROOT="${PHASE17_ROOT}/eval_lvis_mask"
REPORT_ROOT="${WGSM_ROOT}/SAM evaluation/phase21_category_topn_curve"
MASK_EVALUATOR="${WGSM_ROOT}/evaluate_phase17_lvis_mask_ap.py"
PREFIX_TOOL="${WGSM_ROOT}/prepare_phase21_topn_prefix.py"
ANALYZER="${WGSM_ROOT}/analyze_phase21_topn_curve.py"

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

for path in \
  "${GT_PATH}" \
  "${EMBEDDINGS}" \
  "${LABELS_JSON}" \
  "${MASK_EVALUATOR}" \
  "${PREFIX_TOOL}" \
  "${ANALYZER}"; do
  [[ -s "${path}" ]] || fail "Required file is missing or empty: ${path}"
done

mkdir -p "${MAP_ROOT}" "${REPORT_ROOT}"

echo "[1/4] Generate product-fusion Top-N=4 category mappings"
cd "${SEHER_ROOT}"
for variant in "${VARIANTS[@]}"; do
  qwen_json="${PHASE17_ROOT}/qwen_redbox/topall/${variant}_topall_qwen_redbox.json"
  out_dir="${MAP_ROOT}/${variant}_product_topn4"
  mapped="${out_dir}/${variant}_topall_qwen_redbox_lvis_predictions.json"
  [[ -s "${qwen_json}" ]] || fail "Missing Qwen JSON: ${qwen_json}"
  if [[ -s "${mapped}" ]]; then
    echo "[SKIP] Existing Top-N=4 mapping: ${mapped}"
    continue
  fi
  mkdir -p "${out_dir}"
  echo "[MAP] ${variant} Top-N=4"
  PYTHONUNBUFFERED=1 python3 eval_lvis_map.py \
    --pred-json "${qwen_json}" \
    --lvis-gt "${GT_PATH}" \
    --embeddings "${EMBEDDINGS}" \
    --labels-json "${LABELS_JSON}" \
    --clip-model "openai/clip-vit-large-patch14" \
    --topk 50 \
    --top-n 4 \
    --fusion-mode product \
    --skip-eval \
    --output-dir "${out_dir}" \
    2>&1 | tee "${out_dir}/mapping_stdout.log"
  [[ -s "${mapped}" ]] || fail "Top-N=4 mapping was not created: ${mapped}"
done

echo "[2/4] Validate Top-N=1/3 prefixes and derive Top-N=2"
cd "${WGSM_ROOT}"
for variant in "${VARIANTS[@]}"; do
  top1="${PHASE17_ROOT}/eval_lvis_map/topall_subsetgt/${variant}_product_topn1/${variant}_topall_qwen_redbox_lvis_predictions.json"
  top3="${PHASE17_ROOT}/eval_lvis_map/topall_ablation/${variant}_product_topn3/${variant}_topall_qwen_redbox_lvis_predictions.json"
  top4="${MAP_ROOT}/${variant}_product_topn4/${variant}_topall_qwen_redbox_lvis_predictions.json"
  top2_dir="${MAP_ROOT}/${variant}_product_topn2"
  top2="${top2_dir}/${variant}_topall_qwen_redbox_lvis_predictions.json"
  mkdir -p "${top2_dir}"
  python3 "${PREFIX_TOOL}" \
    --top4 "${top4}" \
    --top2-output "${top2}" \
    --top1 "${top1}" \
    --top3 "${top3}" \
    2>&1 | tee "${top2_dir}/prefix_validation.log"
done

run_mask_eval() {
  local variant="$1"
  local top_n="$2"
  local mapped="${MAP_ROOT}/${variant}_product_topn${top_n}/${variant}_topall_qwen_redbox_lvis_predictions.json"
  local qwen="${PHASE17_ROOT}/qwen_redbox/topall/${variant}_topall_qwen_redbox.json"
  local out_dir="${MASK_ROOT}/topall_product_topn${top_n}/${variant}"
  local metrics="${out_dir}/${variant}_topall_qwen_redbox_mask_metrics.json"
  [[ -s "${mapped}" ]] || fail "Missing Top-N=${top_n} mapping: ${mapped}"
  if [[ -s "${metrics}" ]]; then
    echo "[SKIP] Existing Top-N=${top_n} mask metrics: ${metrics}"
    return
  fi
  mkdir -p "${out_dir}"
  echo "[MASK] ${variant} Top-N=${top_n}"
  PYTHONUNBUFFERED=1 python3 "${MASK_EVALUATOR}" \
    --qwen-json "${qwen}" \
    --mapped-predictions "${mapped}" \
    --lvis-gt "${GT_PATH}" \
    --top-n "${top_n}" \
    --output-dir "${out_dir}" \
    2>&1 | tee "${out_dir}/eval_stdout.log"
  [[ -s "${metrics}" ]] || fail "Mask metrics were not created: ${metrics}"
}

echo "[3/4] Run official LVIS mask AP/AR for Top-N=2/4"
for top_n in 2 4; do
  for variant in "${VARIANTS[@]}"; do
    run_mask_eval "${variant}" "${top_n}"
  done
done

echo "[4/4] Build the unified Top-N=1/2/3/4 report"
python3 "${ANALYZER}" \
  --phase17-root "${PHASE17_ROOT}" \
  --output-dir "${REPORT_ROOT}"

echo "[DONE] Phase 21 category Top-N curve"
find "${REPORT_ROOT}" -maxdepth 1 -type f -printf '%f\n' | sort
