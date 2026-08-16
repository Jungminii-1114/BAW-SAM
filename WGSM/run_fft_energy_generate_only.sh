#!/usr/bin/env bash
set -euo pipefail
# Proposal-only launcher: safe to use while another run is in CPU evaluation.
MAX_IMAGES="${1:-500}"
RUN_NAME="${2:-fft_energy_pair_${MAX_IMAGES}img_b512}"
ROOT="WGSM/SAM evaluation/fft_energy_baseline"
export PYTHONPATH="$PWD/WGSM:$PWD:${PYTHONPATH:-}"
python WGSM/evaluate_budget_controller_with_sam.py \
  --variants "UniformOnly-128,Hybrid-M32-raw-u0.9375,Hybrid-FFT-Energy-u0.9375" \
  --total-budget 512 --max-images "$MAX_IMAGES" --save-masks \
  --output-dir "$ROOT" --run-name "$RUN_NAME"
echo "Proposal generation completed: ${ROOT}/${RUN_NAME}"
