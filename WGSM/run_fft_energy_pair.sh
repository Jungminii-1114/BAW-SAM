#!/usr/bin/env bash
set -euo pipefail
MAX_IMAGES="${1:-5}"
RUN_NAME="${2:-fft_energy_pair_${MAX_IMAGES}img_b512}"
ROOT="WGSM/SAM evaluation/fft_energy_baseline"
RUN_DIR="${ROOT}/${RUN_NAME}"
export PYTHONPATH="$PWD/WGSM:$PWD:${PYTHONPATH:-}"
export WGSM_SKIP_DUP_PAIR_DIAGNOSTIC=1
python WGSM/evaluate_budget_controller_with_sam.py \
  --variants "UniformOnly-128,Hybrid-M32-raw-u0.9375,Hybrid-FFT-Energy-u0.9375" \
  --total-budget 512 --max-images "$MAX_IMAGES" --save-masks \
  --output-dir "$ROOT" --run-name "$RUN_NAME"
python WGSM/evaluate_lvis_metrics_for_run.py --run-dir "$RUN_DIR"
python WGSM/evaluate_lvis_size_stratified_for_run.py --run-dir "$RUN_DIR"
echo "Completed: $RUN_DIR"
