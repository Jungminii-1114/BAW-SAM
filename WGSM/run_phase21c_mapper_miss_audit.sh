#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-full}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

case "$MODE" in
  smoke)
    OUTPUT_DIR="SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_smoke_5img_v1"
    EVAL_ARGS=(--max-images 5 --output-dir "$OUTPUT_DIR")
    ;;
  full)
    OUTPUT_DIR="SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1"
    EVAL_ARGS=(--output-dir "$OUTPUT_DIR")
    ;;
  *)
    echo "Usage: $0 [smoke|full]" >&2
    exit 2
    ;;
esac

mkdir -p "$OUTPUT_DIR"
python3 -m py_compile \
  evaluate_phase21c_mapper_misses.py \
  visualize_phase21c_mapper_misses.py

if [[ -f "$OUTPUT_DIR/run_config.json" ]]; then
  EVAL_ARGS+=(--resume)
fi

python3 evaluate_phase21c_mapper_misses.py "${EVAL_ARGS[@]}" \
  2>&1 | tee -a "$OUTPUT_DIR/run.log"

for THRESHOLD in 0.50 0.75; do
  python3 visualize_phase21c_mapper_misses.py \
    --input-dir "$OUTPUT_DIR" \
    --iou-threshold "$THRESHOLD"
done

echo "Phase 21C $MODE complete: $SCRIPT_DIR/$OUTPUT_DIR"
