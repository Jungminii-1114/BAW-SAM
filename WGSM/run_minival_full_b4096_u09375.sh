#!/usr/bin/env bash
set -euo pipefail

cd /mnt/nvme1/Jungmin

RUN_ROOT="WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1"
RUN_NAME="minival_full_b4096_u09375_v1"

mkdir -p "$RUN_ROOT"

echo "[start] $(date '+%F %T %Z') full minival B4096 u0.9375"

CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt data/annotations/lvis_v1_minival.json \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.9375 \
  --total-budget 4096 \
  --mode custom_amg \
  --points-batch-size 128 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70 \
  --max-images 4809 \
  --save-query-provenance

echo "[eval bbox] $(date '+%F %T %Z')"

python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt data/annotations/lvis_v1_minival.json \
  --proposal "$RUN_ROOT/${RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl" \
  --proposal "$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images 4809 \
  --proposal-image-denominator 4809 \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$RUN_ROOT/recall_bbox_area"

echo "[eval annotation] $(date '+%F %T %Z')"

python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt data/annotations/lvis_v1_minival.json \
  --proposal "$RUN_ROOT/${RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl" \
  --proposal "$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images 4809 \
  --proposal-image-denominator 4809 \
  --proposal-count-scope selected_gt \
  --size-area-source annotation \
  --output-dir "$RUN_ROOT/recall_annotation_area"

touch "$RUN_ROOT/MINIVAL_FULL_B4096_U09375_COMPLETE.txt"

echo "[done] $(date '+%F %T %Z') full minival B4096 u0.9375 complete"
