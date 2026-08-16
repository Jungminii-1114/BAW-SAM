#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/WGSM:$ROOT:${PYTHONPATH:-}"

MAX_IMAGES="${1:-5}"
RUN_NAME="${2:-h2min8_pair_${MAX_IMAGES}img_b512}"
OUT_ROOT="WGSM/SAM evaluation/interiorized_prompt"
RUN_DIR="$OUT_ROOT/$RUN_NAME"

WGSM_SKIP_DUP_PAIR_DIAGNOSTIC=1 \
python WGSM/evaluate_budget_controller_with_sam.py \
  --variants "Hybrid-M32-raw-u0.9375-H2Min8,Hybrid-M32-raw-u0.9375-H2Min8-InteriorD3" \
  --total-budget 512 \
  --max-images "$MAX_IMAGES" \
  --save-masks \
  --output-dir "$OUT_ROOT" \
  --run-name "$RUN_NAME"

WGSM_SKIP_DUP_PAIR_DIAGNOSTIC=1 \
  python WGSM/evaluate_lvis_metrics_for_run.py --run-dir "$RUN_DIR"
WGSM_SKIP_DUP_PAIR_DIAGNOSTIC=1 \
  python WGSM/evaluate_lvis_size_stratified_for_run.py --run-dir "$RUN_DIR"

echo "Completed: $RUN_DIR"
