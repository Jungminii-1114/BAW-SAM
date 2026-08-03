#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
WGSM_DIR="$PROJECT_ROOT/WGSM"
GENERATION_GT="$PROJECT_ROOT/data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
IMAGE_DIR="$PROJECT_ROOT/data/val2017"
CHECKPOINT="$PROJECT_ROOT/sam2.1_l.pt"
PILOT_DIR="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_three_method_v1"
PILOT_PRODUCTION="$PILOT_DIR/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
RUN_NAME="${1:-minival50_prompt_budget_curve_v1}"
BUDGETS_CSV="${2:-128,256,512,1024,4096}"
OUTPUT_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/$RUN_NAME"
COMBINED_RECALL="$OUTPUT_ROOT/combined_recall"
MAX_IMAGES=50

for required_path in \
  "$GENERATION_GT" "$EVALUATION_GT" "$IMAGE_DIR" "$CHECKPOINT" "$PILOT_PRODUCTION"; do
  if [[ ! -e "$required_path" ]]; then
    echo "[ERROR] Required path is missing: $required_path" >&2
    exit 1
  fi
done

IFS=',' read -r -a BUDGETS <<< "$BUDGETS_CSV"
if [[ ${#BUDGETS[@]} -eq 0 ]]; then
  echo "[ERROR] No prompt budgets supplied" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT" "$COMBINED_RECALL"
cd "$PROJECT_ROOT"

declare -a COMBINED_ARGS
COMBINED_ARGS+=(--proposal "Production-AMG-B4096=$PILOT_PRODUCTION")

for budget_raw in "${BUDGETS[@]}"; do
  budget="${budget_raw//[[:space:]]/}"
  if ! [[ "$budget" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] Invalid prompt budget: $budget_raw" >&2
    exit 1
  fi

  budget_run="${RUN_NAME}_B${budget}"
  budget_dir="$OUTPUT_ROOT/B${budget}"
  recall_dir="$budget_dir/recall"
  mkdir -p "$budget_dir" "$recall_dir"

  echo "[B${budget}] Generating DenseGrid, UniformOnly, and WGSM on the paired 50 images"
  CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
    --gt "$GENERATION_GT" \
    --img-dir "$IMAGE_DIR" \
    --checkpoint "$CHECKPOINT" \
    --variants DenseGrid-128,UniformOnly-128,Hybrid-M32-raw-u0.75 \
    --total-budget "$budget" \
    --points-batch-size 64 \
    --crop-n-layers 0 \
    --pred-iou-thresh 0.50 \
    --stability-thresh 0.75 \
    --gen-nms-thresh 0.70 \
    --mode custom_amg \
    --image-ids-from "$PILOT_PRODUCTION" \
    --max-images "$MAX_IMAGES" \
    --save-query-provenance \
    --run-name "$budget_run" \
    --output-dir "$budget_dir" \
    2>&1 | tee "$budget_dir/generation.log"

  dense="$budget_dir/${budget_run}_DenseGrid-128_part00000_custom_amg.jsonl"
  uniform="$budget_dir/${budget_run}_UniformOnly-128_part00000_custom_amg.jsonl"
  hybrid="$budget_dir/${budget_run}_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"

  python3 WGSM/evaluate_minival_proposal_recall.py \
    --gt "$EVALUATION_GT" \
    --proposal "DenseGrid-B${budget}=$dense" \
    --proposal "Uniform-B${budget}=$uniform" \
    --proposal "WGSM-B${budget}=$hybrid" \
    --expect-images 4809 \
    --expect-gt 50672 \
    --expect-proposal-images "DenseGrid-B${budget}=$MAX_IMAGES" \
    --expect-proposal-images "Uniform-B${budget}=$MAX_IMAGES" \
    --expect-proposal-images "WGSM-B${budget}=$MAX_IMAGES" \
    --evaluation-image-ids-from "$PILOT_PRODUCTION" \
    --proposal-image-denominator "$MAX_IMAGES" \
    --proposal-count-scope selected_gt \
    --size-area-source annotation \
    --output-dir "$recall_dir" \
    2>&1 | tee "$budget_dir/evaluation.log"

  COMBINED_ARGS+=(--proposal "DenseGrid-B${budget}=$dense")
  COMBINED_ARGS+=(--proposal "Uniform-B${budget}=$uniform")
  COMBINED_ARGS+=(--proposal "WGSM-B${budget}=$hybrid")
done

echo "[FINAL] Building the combined Recall-vs-Proposal-count table and curve"
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$EVALUATION_GT" \
  "${COMBINED_ARGS[@]}" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --evaluation-image-ids-from "$PILOT_PRODUCTION" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --size-area-source annotation \
  --output-dir "$COMBINED_RECALL" \
  2>&1 | tee "$OUTPUT_ROOT/combined_evaluation.log"

python3 - "$OUTPUT_ROOT" "$BUDGETS_CSV" <<'PY'
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
budgets = [int(value.strip()) for value in sys.argv[2].split(",")]
csv_path = root / "combined_recall" / "minival_proposal_recall_by_threshold.csv"
rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
expected = 1 + 3 * len(budgets)
methods = sorted({row["method"] for row in rows})
if len(methods) != expected:
    raise RuntimeError(f"Expected {expected} methods, found {len(methods)}: {methods}")

headline = [
    row for row in rows if abs(float(row["score_threshold"]) - 0.50) < 1e-12
]
marker = {
    "status": "complete",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "budgets": budgets,
    "paired_image_count": 50,
    "methods": methods,
    "headline_t_0_50": headline,
    "combined_csv": str(csv_path),
    "combined_curve": str(
        root / "combined_recall" / "minival_proposal_recall_curve.png"
    ),
}
(root / "BUDGET_CURVE_COMPLETE.json").write_text(
    json.dumps(marker, indent=2), encoding="utf-8"
)
print("PASS: paired budget curve complete")
print("marker:", root / "BUDGET_CURVE_COMPLETE.json")
PY

echo "Completed: $OUTPUT_ROOT"
