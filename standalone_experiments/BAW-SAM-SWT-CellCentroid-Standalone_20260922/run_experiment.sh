#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATHS_FILE="${PATHS_FILE:-$PACKAGE_DIR/paths.env}"
if [[ ! -f "$PATHS_FILE" ]]; then
  echo "Missing path configuration: $PATHS_FILE" >&2
  echo "Copy paths.env.example to paths.env and edit it first." >&2
  exit 2
fi

# shellcheck disable=SC1090
source "$PATHS_FILE"

: "${LVIS_GT:?LVIS_GT is required in paths.env}"
: "${LVIS_IMAGES:?LVIS_IMAGES is required in paths.env}"
: "${SAM_CHECKPOINT:?SAM_CHECKPOINT is required in paths.env}"
: "${OUTPUT_ROOT:?OUTPUT_ROOT is required in paths.env}"

# The receiver may use any virtual environment or Python installation.
PYTHON_BIN="${PYTHON_BIN:-python}"

MAX_IMAGES="${1:-5}"
MIN_SHIFT="${MIN_SHIFT:-0.20}"
SCORE_POWER="${SCORE_POWER:-1.0}"
POINTS_BATCH_SIZE="${POINTS_BATCH_SIZE:-64}"

if ! [[ "$MAX_IMAGES" =~ ^[0-9]+$ ]] || (( MAX_IMAGES < 1 || MAX_IMAGES > 4809 )); then
  echo "Usage: bash run_experiment.sh [MAX_IMAGES: 1..4809]" >&2
  exit 2
fi

RUN_NAME="production_swt_cell_centroid_shift${MIN_SHIFT}_v1"
RUN_DIR="$OUTPUT_ROOT/shift_${MIN_SHIFT}_${MAX_IMAGES}img"
mkdir -p "$RUN_DIR"

GENERATOR_ARGS=(
  --gt "$LVIS_GT"
  --img-dir "$LVIS_IMAGES"
  --checkpoint "$SAM_CHECKPOINT"
  --output-dir "$RUN_DIR"
  --run-name "$RUN_NAME"
  --max-images "$MAX_IMAGES"
  --points-stride 64
  --points-batch-size "$POINTS_BATCH_SIZE"
  --crop-n-layers 0
  --pred-iou-thresh 0.50
  --stability-thresh 0.75
  --gen-nms-thresh 0.70
  --within-crop-iou 0.70
  --min-shift-cell-fraction "$MIN_SHIFT"
  --score-power "$SCORE_POWER"
  --min-cell-mass 1e-8
)

CENTROID_JSONL="$RUN_DIR/${RUN_NAME}_Production-SWT-CellCentroid-AMG.jsonl"

if [[ -n "${PRODUCTION_UNIFORM_JSONL:-}" && -f "$PRODUCTION_UNIFORM_JSONL" ]]; then
  UNIFORM_JSONL="$PRODUCTION_UNIFORM_JSONL"
  UNIFORM_IMAGES="$(wc -l < "$UNIFORM_JSONL" | tr -d ' ')"
  if (( UNIFORM_IMAGES < MAX_IMAGES )); then
    echo "Existing Production baseline has only $UNIFORM_IMAGES images; need $MAX_IMAGES." >&2
    exit 3
  fi
  echo "Reusing Production baseline: $UNIFORM_JSONL ($UNIFORM_IMAGES images)"
else
  GENERATOR_ARGS+=(--include-production-baseline)
  UNIFORM_JSONL="$RUN_DIR/${RUN_NAME}_Production-Uniform-AMG.jsonl"
  UNIFORM_IMAGES="$MAX_IMAGES"
  echo "A reusable baseline was not configured; generating a paired baseline."
fi

"$PYTHON_BIN" "$PACKAGE_DIR/src/generate_cell_centroid_proposals.py" "${GENERATOR_ARGS[@]}"

test "$(wc -l < "$CENTROID_JSONL" | tr -d ' ')" -eq "$MAX_IMAGES"
test -f "$UNIFORM_JSONL"

DIAGNOSTIC_DIR="$RUN_DIR/movement_diagnostics"
"$PYTHON_BIN" "$PACKAGE_DIR/src/summarize_cell_centroid_results.py" \
  --input "$CENTROID_JSONL" \
  --output-dir "$DIAGNOSTIC_DIR"

EVAL_DIR="$RUN_DIR/recall_bbox_area"
"$PYTHON_BIN" "$PACKAGE_DIR/src/evaluate_minival_proposal_recall.py" \
  --gt "$LVIS_GT" \
  --proposal "Production-Uniform-B4096=$UNIFORM_JSONL" \
  --proposal "Production-SWT-CellCentroid-B4096=$CENTROID_JSONL" \
  --score-thresholds 0.50 \
  --iou-threshold 0.50 \
  --size-area-source bbox \
  --evaluation-image-ids-from "$CENTROID_JSONL" \
  --selection-missing-gt-policy error \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "Production-Uniform-B4096=$UNIFORM_IMAGES" \
  --expect-proposal-images "Production-SWT-CellCentroid-B4096=$MAX_IMAGES" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --output-dir "$EVAL_DIR"

cat "$EVAL_DIR/minival_proposal_recall_by_threshold.csv"
date -Is > "$RUN_DIR/COMPLETED"
echo "Completed: $RUN_DIR"
