#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
GT_PATH="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
IMAGE_DIR="$PROJECT_ROOT/data/val2017"
CHECKPOINT="$PROJECT_ROOT/sam2.1_l.pt"
MAX_IMAGES="${1:-50}"
RUN_NAME="${2:-minival50_three_method_v1}"
OUTPUT_DIR="$PROJECT_ROOT/WGSM/SAM evaluation/minival_proposal_protocol/$RUN_NAME"
RECALL_DIR="$OUTPUT_DIR/recall"

for required_path in "$GT_PATH" "$IMAGE_DIR" "$CHECKPOINT"; do
  if [[ ! -e "$required_path" ]]; then
    echo "[ERROR] Required path is missing: $required_path" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_DIR" "$RECALL_DIR"
cd "$PROJECT_ROOT"

echo "[1/3] Generating the same $MAX_IMAGES official-minival images for three methods"
CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GT_PATH" \
  --img-dir "$IMAGE_DIR" \
  --checkpoint "$CHECKPOINT" \
  --include-production-baseline \
  --points-stride 64 \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.75 \
  --total-budget 128 \
  --mode custom_amg \
  --start-index 0 \
  --max-images "$MAX_IMAGES" \
  --run-name "$RUN_NAME" \
  --output-dir "$OUTPUT_DIR" \
  2>&1 | tee "$OUTPUT_DIR/generation.log"

PRODUCTION_JSONL="$OUTPUT_DIR/${RUN_NAME}_Production-Uniform-AMG_part00000_custom_amg.jsonl"
UNIFORM_JSONL="$OUTPUT_DIR/${RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl"
HYBRID_JSONL="$OUTPUT_DIR/${RUN_NAME}_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"

echo "[2/3] Evaluating class-agnostic bbox Recall@IoU 0.50"
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$GT_PATH" \
  --proposal Production-Uniform-AMG="$PRODUCTION_JSONL" \
  --proposal UniformOnly-128="$UNIFORM_JSONL" \
  --proposal Hybrid-M32-raw-u0.75="$HYBRID_JSONL" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images Production-Uniform-AMG="$MAX_IMAGES" \
  --expect-proposal-images UniformOnly-128="$MAX_IMAGES" \
  --expect-proposal-images Hybrid-M32-raw-u0.75="$MAX_IMAGES" \
  --evaluation-image-ids-from "$PRODUCTION_JSONL" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --size-area-source annotation \
  --output-dir "$RECALL_DIR" \
  2>&1 | tee "$OUTPUT_DIR/evaluation.log"

echo "[3/3] Validating output contracts"
python3 - "$RECALL_DIR/minival_proposal_recall_by_threshold.csv" \
  "$PRODUCTION_JSONL" "$UNIFORM_JSONL" "$HYBRID_JSONL" "$MAX_IMAGES" <<'PY'
import csv
import json
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
proposal_paths = [Path(value) for value in sys.argv[2:5]]
expected_images = int(sys.argv[5])
expected_methods = {
    "Production-Uniform-AMG",
    "UniformOnly-128",
    "Hybrid-M32-raw-u0.75",
}

for path in proposal_paths:
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    image_ids = {int(record["image"]["id"]) for record in records}
    assert len(records) == expected_images, (path, len(records), expected_images)
    assert len(image_ids) == expected_images, (path, len(image_ids), expected_images)
    assert all(record["output_proposal_count"] > 0 for record in records), path

rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
methods = {row["method"] for row in rows}
assert methods == expected_methods, methods
assert len(rows) == len(expected_methods) * 7, len(rows)
for method in expected_methods:
    method_rows = sorted(
        (row for row in rows if row["method"] == method),
        key=lambda row: float(row["score_threshold"]),
    )
    proposal_counts = [int(row["proposal_count"]) for row in method_rows]
    recalls = [float(row["overall"]) for row in method_rows]
    assert proposal_counts[0] > 0, (method, proposal_counts)
    assert all(a >= b for a, b in zip(proposal_counts, proposal_counts[1:])), (
        method,
        proposal_counts,
    )
    assert all(a + 1e-12 >= b for a, b in zip(recalls, recalls[1:])), (
        method,
        recalls,
    )
print("PASS: 3 methods x", expected_images, "identical image records")
print("PASS: 7 score thresholds per method")
print("PASS: proposal counts and Recall are monotone across thresholds")
print("CSV:", csv_path)
PY

echo "Completed: $OUTPUT_DIR"
