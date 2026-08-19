#!/usr/bin/env bash
set -euo pipefail

source /home/etri/miniforge3/etc/profile.d/conda.sh
conda activate /home/etri/khs-jm/.envs/wgsm
cd /home/etri/khs-jm/BAW-SAM

MAX_IMAGES="${1:-1600}"
if ! [[ "$MAX_IMAGES" =~ ^[0-9]+$ ]] || (( MAX_IMAGES < 1 || MAX_IMAGES > 4809 )); then
  echo "Usage: $0 [MAX_IMAGES: 1..4809]" >&2
  exit 2
fi

available_kb=$(df -Pk . | awk 'NR==2 {print $4}')
required_kb=$((8 * 1024 * 1024))
if (( available_kb < required_kb )); then
  echo "Refusing to start: at least 8 GiB free space is required." >&2
  df -h . >&2
  exit 1
fi

GT="data/annotations/lvis_v1_minival.json"
BASE="WGSM/SAM evaluation/minival_proposal_protocol/production_nested_b4096_fullminival_v1"
OUT="$BASE/swt"
RUN="production_nested_swt_fullminival_v1"
mkdir -p "$OUT" "$BASE/evaluation"

python WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GT" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --output-dir "$OUT" \
  --run-name "$RUN" \
  --include-production-baseline \
  --variants "Hybrid-M32-raw-u0.9375" \
  --response-operator swt_haar_l3 \
  --total-budget 4096 \
  --points-stride 64 \
  --production-nested-replacement \
  --replacement-count 256 \
  --max-images "$MAX_IMAGES" \
  --mode custom_amg \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70

U="$OUT/${RUN}_Production-Uniform-AMG_part00000_custom_amg.jsonl"
W="$OUT/${RUN}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"
test "$(wc -l < "$U")" -eq "$MAX_IMAGES"
test "$(wc -l < "$W")" -eq "$MAX_IMAGES"

python WGSM/evaluate_minival_proposal_recall.py \
  --gt "$GT" \
  --proposal "Production-Uniform-B4096=$U" \
  --proposal "SWT-WGSM-256-B4096=$W" \
  --score-thresholds 0.50 \
  --iou-threshold 0.50 \
  --size-area-source bbox \
  --evaluation-image-ids-from "$U" \
  --selection-missing-gt-policy error \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "Production-Uniform-B4096=$MAX_IMAGES" \
  --expect-proposal-images "SWT-WGSM-256-B4096=$MAX_IMAGES" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --output-dir "$BASE/evaluation/recall_bbox_area_pair_${MAX_IMAGES}img"

date -Is > "$BASE/COMPLETED_PAIR_${MAX_IMAGES}img"
echo "Completed Production-vs-SWT pair: $MAX_IMAGES images"
