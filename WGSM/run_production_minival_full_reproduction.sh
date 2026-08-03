#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
# This augmented manifest contains all 5,000 COCO val2017 images while retaining
# exactly the 50,672 official LVIS GT annotations.
GENERATION_MANIFEST="$PROJECT_ROOT/data/annotations/lvis_v1_minival.json"
OFFICIAL_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
IMAGE_DIR="$PROJECT_ROOT/data/val2017"
CHECKPOINT="$PROJECT_ROOT/sam2.1_l.pt"
RUN_NAME="${1:-production_uniform_amg_5000_v1}"
OUTPUT_DIR="$PROJECT_ROOT/WGSM/SAM evaluation/minival_proposal_protocol/$RUN_NAME"
RECALL_DIR="$OUTPUT_DIR/recall"

for required_path in "$GENERATION_MANIFEST" "$OFFICIAL_GT" "$IMAGE_DIR" "$CHECKPOINT"; do
  if [[ ! -e "$required_path" ]]; then
    echo "[ERROR] Required path is missing: $required_path" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR" "$RECALL_DIR"
cd "$PROJECT_ROOT"

echo "[1/3] Re-generating the production AMG baseline on all 5,000 images"
CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_MANIFEST" \
  --img-dir "$IMAGE_DIR" \
  --checkpoint "$CHECKPOINT" \
  --include-production-baseline \
  --variants "" \
  --points-stride 64 \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --mode custom_amg \
  --start-index 0 \
  --max-images 5000 \
  --run-name "$RUN_NAME" \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/generation.log"

PRODUCTION_JSONL="$OUTPUT_DIR/${RUN_NAME}_Production-Uniform-AMG_part00000_custom_amg.jsonl"

echo "[2/3] Re-evaluating the exact supervisor Recall-vs-Proposal protocol"
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$OFFICIAL_GT" \
  --proposal Production-Uniform-AMG="$PRODUCTION_JSONL" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images Production-Uniform-AMG=5000 \
  --proposal-count-scope loaded \
  --proposal-image-denominator 5000 \
  --size-area-source annotation \
  --output-dir "$RECALL_DIR" \
  2>&1 | tee "$OUTPUT_DIR/evaluation.log"

echo "[3/3] Comparing the regenerated t=0.50 headline with the recorded baseline"
python3 - "$RECALL_DIR/minival_proposal_recall_by_threshold.csv" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = list(csv.DictReader(path.open(encoding="utf-8")))
row = next(
    item
    for item in rows
    if item["method"] == "Production-Uniform-AMG"
    and abs(float(item["score_threshold"]) - 0.50) < 1e-9
)
observed = {
    "proposals": int(row["proposal_count"]),
    "overall": float(row["overall"]) * 100.0,
    "small": float(row["small"]) * 100.0,
}
expected = {"proposals": 586207, "overall": 70.14, "small": 48.64}
print("metric, observed, expected, delta")
for key in ("proposals", "overall", "small"):
    print(f"{key}, {observed[key]}, {expected[key]}, {observed[key] - expected[key]:+.4f}")
print("CSV:", path)
PY

echo "Completed: $OUTPUT_DIR"
