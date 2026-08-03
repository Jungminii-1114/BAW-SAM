#!/usr/bin/env bash
set -euo pipefail

WGSM_DIR="/mnt/nvme1/Jungmin/WGSM"
PHASE_DIR="${WGSM_DIR}/SAM evaluation/phase22_wavelet_necessity"
VARIANT="Hybrid-M32-raw-u0.75"
MODE="${1:-smoke}"

cd "${WGSM_DIR}"

run_response_tests() {
  python3 test_multiscale_response.py
}

run_visual_smoke() {
  python3 visualize_phase22_response_ablation.py \
    --output-dir "${PHASE_DIR}/response_smoke_5img_v1"
}

run_frontend_50() {
  python3 evaluate_phase22_frontend_diagnostics.py \
    --max-images 50 \
    --output-dir "${PHASE_DIR}/frontend_diagnostic_50img_v1"
}

run_sam_smoke() {
  for operator in swt_haar_l3 gaussian_sobel_l3 gaussian_log_l3; do
    python3 evaluate_budget_controller_with_sam.py \
      --variants "${VARIANT}" \
      --response-operator "${operator}" \
      --max-images 5 \
      --save-masks \
      --output-dir "${PHASE_DIR}/sam_smoke_5img_v1" \
      --run-name "${operator}"
  done
}

run_frozen_400() {
  for operator in swt_haar_l3 gaussian_sobel_l3 gaussian_log_l3; do
    run_dir="${PHASE_DIR}/frozen_config_400img_v1/${operator}"
    python3 evaluate_budget_controller_with_sam.py \
      --variants "${VARIANT}" \
      --response-operator "${operator}" \
      --max-images 400 \
      --save-masks \
      --output-dir "${PHASE_DIR}/frozen_config_400img_v1" \
      --run-name "${operator}"

    python3 evaluate_lvis_metrics_for_run.py --run-dir "${run_dir}"
    python3 evaluate_lvis_size_stratified_for_run.py --run-dir "${run_dir}"
  done
}

case "${MODE}" in
  smoke)
    run_response_tests
    run_visual_smoke
    run_sam_smoke
    ;;
  frontend50)
    run_response_tests
    run_frontend_50
    ;;
  full400)
    run_frozen_400
    ;;
  all)
    run_response_tests
    run_visual_smoke
    run_frontend_50
    run_sam_smoke
    run_frozen_400
    ;;
  *)
    echo "Usage: $0 {smoke|frontend50|full400|all}" >&2
    exit 2
    ;;
esac

