#!/usr/bin/env bash
set -euo pipefail
RUN_NAME="${1:?Usage: bash WGSM/run_fft_energy_evaluate.sh RUN_NAME}"
RUN_DIR="WGSM/SAM evaluation/fft_energy_baseline/${RUN_NAME}"
test -f "$RUN_DIR/summary.csv" || { echo "Missing: $RUN_DIR/summary.csv" >&2; exit 2; }
export WGSM_SKIP_DUP_PAIR_DIAGNOSTIC=1
python WGSM/evaluate_lvis_metrics_for_run.py --run-dir "$RUN_DIR"
python WGSM/evaluate_lvis_size_stratified_for_run.py --run-dir "$RUN_DIR"
echo "Evaluation completed: $RUN_DIR"
