#!/usr/bin/env bash
set -euo pipefail

source /home/etri/miniforge3/etc/profile.d/conda.sh
conda activate /home/etri/khs-jm/.envs/wgsm
cd /home/etri/khs-jm/BAW-SAM

available_kb=$(df -Pk . | awk 'NR==2 {print $4}')
required_kb=$((18 * 1024 * 1024))
if (( available_kb < required_kb )); then
  echo "Refusing to start: at least 18 GiB free space is required." >&2
  df -h . >&2
  exit 1
fi

GT="data/annotations/lvis_v1_minival.json"
IMG="data/val2017"
CKPT="sam2.1_l.pt"
BASE="WGSM/SAM evaluation/minival_proposal_protocol/production_nested_b4096_fullminival_v1"
COMMON=(
  --gt "$GT" --img-dir "$IMG" --checkpoint "$CKPT"
  --total-budget 4096 --points-stride 64
  --production-nested-replacement --replacement-count 256
  --mode custom_amg --points-batch-size 64 --crop-n-layers 0
  --pred-iou-thresh 0.50 --stability-thresh 0.75
  --gen-nms-thresh 0.70 --within-crop-iou 0.70
)

mkdir -p "$BASE"/{swt,fft,sobel,evaluation}

python WGSM/generate_minival_guided_amg_proposals.py \
  "${COMMON[@]}" \
  --include-production-baseline \
  --variants "Hybrid-M32-raw-u0.9375" \
  --response-operator swt_haar_l3 \
  --output-dir "$BASE/swt" \
  --run-name production_nested_swt_fullminival_v1

python WGSM/generate_minival_guided_amg_proposals.py \
  "${COMMON[@]}" \
  --variants "Hybrid-FFT-Energy-u0.9375" \
  --response-operator swt_haar_l3 \
  --output-dir "$BASE/fft" \
  --run-name production_nested_fft_fullminival_v1

python WGSM/generate_minival_guided_amg_proposals.py \
  "${COMMON[@]}" \
  --variants "Hybrid-M32-raw-u0.9375" \
  --response-operator gaussian_sobel_l3 \
  --output-dir "$BASE/sobel" \
  --run-name production_nested_sobel_fullminival_v1

U="$BASE/swt/production_nested_swt_fullminival_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
W="$BASE/swt/production_nested_swt_fullminival_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"
F="$BASE/fft/production_nested_fft_fullminival_v1_Hybrid-FFT-Energy-u0.9375_part00000_custom_amg.jsonl"
S="$BASE/sobel/production_nested_sobel_fullminival_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"

for file in "$U" "$W" "$F" "$S"; do
  test "$(wc -l < "$file")" -eq 4809
done

python WGSM/evaluate_minival_proposal_recall.py \
  --gt "$GT" \
  --proposal "Production-Uniform-B4096=$U" \
  --proposal "SWT-WGSM-256-B4096=$W" \
  --proposal "FFT-256-B4096=$F" \
  --proposal "Sobel-256-B4096=$S" \
  --score-thresholds 0.50 \
  --iou-threshold 0.50 \
  --size-area-source bbox \
  --evaluation-image-ids-from "$U" \
  --selection-missing-gt-policy error \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "Production-Uniform-B4096=4809" \
  --expect-proposal-images "SWT-WGSM-256-B4096=4809" \
  --expect-proposal-images "FFT-256-B4096=4809" \
  --expect-proposal-images "Sobel-256-B4096=4809" \
  --proposal-image-denominator 4809 \
  --proposal-count-scope selected_gt \
  --output-dir "$BASE/evaluation/recall_bbox_area"

date -Is > "$BASE/COMPLETED"
echo "Completed: $BASE"
