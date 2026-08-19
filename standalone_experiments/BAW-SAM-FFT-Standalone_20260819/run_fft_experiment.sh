#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BAW_SAM_ROOT="$PACKAGE_ROOT/BAW-SAM"
PATHS_FILE="${PATHS_FILE:-$PACKAGE_ROOT/paths.env}"

usage() {
  cat <<'EOF'
Usage:
  bash run_fft_experiment.sh check
  bash run_fft_experiment.sh smoke
  bash run_fft_experiment.sh full
  bash run_fft_experiment.sh status [smoke|full]

The same output directory is resumable. Do not add --overwrite.
EOF
}

MODE="${1:-}"
if [[ -z "$MODE" ]]; then
  usage
  exit 2
fi
if [[ ! -f "$PATHS_FILE" ]]; then
  echo "Missing $PATHS_FILE" >&2
  echo "Run: cp paths.env.example paths.env, then edit paths.env." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$PATHS_FILE"

: "${LVIS_GT:?Set LVIS_GT in paths.env}"
: "${LVIS_IMAGES:?Set LVIS_IMAGES in paths.env}"
: "${SAM_CHECKPOINT:?Set SAM_CHECKPOINT in paths.env}"
: "${FFT_OUTPUT_ROOT:?Set FFT_OUTPUT_ROOT in paths.env}"
POINTS_BATCH_SIZE="${POINTS_BATCH_SIZE:-64}"

export PYTHONPATH="$BAW_SAM_ROOT/WGSM:$BAW_SAM_ROOT:${PYTHONPATH:-}"

verify_setup() {
  if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "No conda environment is active." >&2
    exit 2
  fi
  test -f "$BAW_SAM_ROOT/WGSM/fft_energy_prompting.py"
  test -f "$BAW_SAM_ROOT/WGSM/production_nested_grid.py"
  test -f "$BAW_SAM_ROOT/WGSM/generate_minival_guided_amg_proposals.py"
  test -f "$BAW_SAM_ROOT/WGSM/evaluate_minival_proposal_recall.py"
  test -f "$LVIS_GT"
  test -d "$LVIS_IMAGES"
  test -f "$SAM_CHECKPOINT"

  python - "$LVIS_GT" "$LVIS_IMAGES" "$SAM_CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pywt
import torch
import torchvision
import ultralytics

gt_path = Path(sys.argv[1]).expanduser().resolve()
image_dir = Path(sys.argv[2]).expanduser().resolve()
checkpoint = Path(sys.argv[3]).expanduser().resolve()

if sys.version_info[:2] != (3, 11):
    raise SystemExit(f"Python 3.11 required, got {sys.version.split()[0]}")
if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is False")
if ultralytics.__version__ != "8.4.118":
    raise SystemExit(
        f"Ultralytics must be 8.4.118, got {ultralytics.__version__}"
    )
if checkpoint.stat().st_size < 100 * 1024 * 1024:
    raise SystemExit(f"Checkpoint looks too small: {checkpoint}")

with gt_path.open(encoding="utf-8") as handle:
    gt = json.load(handle)
images = gt.get("images", [])
annotations = gt.get("annotations", [])
if (len(images), len(annotations)) != (4809, 50672):
    raise SystemExit(
        "LVIS contract mismatch: expected 4809 images / 50672 annotations, "
        f"got {len(images)} / {len(annotations)}"
    )

missing = []
for image in images:
    name = image.get("file_name") or f"{int(image['id']):012d}.jpg"
    if not (image_dir / name).is_file():
        missing.append(name)
        if len(missing) == 10:
            break
if missing:
    raise SystemExit(f"Image path mismatch; first missing files: {missing}")

print("SETUP_CHECK: PASS")
print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
print(f"torchvision={torchvision.__version__}")
print(f"gpu={torch.cuda.get_device_name(0)}")
print(f"ultralytics={ultralytics.__version__}")
print(f"opencv={cv2.__version__} numpy={np.__version__} pywavelets={pywt.__version__}")
print(f"lvis_images={len(images)} lvis_annotations={len(annotations)}")
PY

  python -m py_compile \
    "$BAW_SAM_ROOT/config.py" \
    "$BAW_SAM_ROOT/main_execution.py" \
    "$BAW_SAM_ROOT/WGSM/fft_energy_prompting.py" \
    "$BAW_SAM_ROOT/WGSM/production_nested_grid.py" \
    "$BAW_SAM_ROOT/WGSM/generate_minival_guided_amg_proposals.py" \
    "$BAW_SAM_ROOT/WGSM/evaluate_minival_proposal_recall.py"

  python -m unittest discover \
    -s "$BAW_SAM_ROOT/WGSM" \
    -p "test_fft_energy_prompting.py" \
    -v
  grep -q -- "--production-nested-replacement" \
    "$BAW_SAM_ROOT/WGSM/generate_minival_guided_amg_proposals.py"
  grep -q "Hybrid-FFT-Energy-u0.9375" \
    "$BAW_SAM_ROOT/WGSM/evaluate_budget_controller_with_sam.py"
}

case "$MODE" in
  check)
    verify_setup
    exit 0
    ;;
  smoke)
    MAX_IMAGES=5
    RUN_NAME="production_fft256_smoke_5img_v1"
    OUT="$FFT_OUTPUT_ROOT/smoke_5img"
    MIN_FREE_GIB=2
    ;;
  full)
    MAX_IMAGES=4809
    RUN_NAME="production_fft256_fullminival_v1"
    OUT="$FFT_OUTPUT_ROOT/full_4809img"
    MIN_FREE_GIB=12
    ;;
  status)
    TARGET="${2:-full}"
    if [[ "$TARGET" == "smoke" ]]; then
      MAX_IMAGES=5
      RUN_NAME="production_fft256_smoke_5img_v1"
      OUT="$FFT_OUTPUT_ROOT/smoke_5img"
    elif [[ "$TARGET" == "full" ]]; then
      MAX_IMAGES=4809
      RUN_NAME="production_fft256_fullminival_v1"
      OUT="$FFT_OUTPUT_ROOT/full_4809img"
    else
      usage
      exit 2
    fi
    U="$OUT/${RUN_NAME}_Production-Uniform-AMG_part00000_custom_amg.jsonl"
    F="$OUT/${RUN_NAME}_Hybrid-FFT-Energy-u0.9375_part00000_custom_amg.jsonl"
    echo "CONDA_PREFIX=${CONDA_PREFIX:-<inactive>}"
    for path in "$U" "$F"; do
      if [[ -f "$path" ]]; then
        echo "$(basename "$path"): $(wc -l < "$path") / $MAX_IMAGES rows"
      else
        echo "$(basename "$path"): not created"
      fi
    done
    if [[ -f "$OUT/COMPLETED" ]]; then
      echo "STATUS: COMPLETE"
    else
      echo "STATUS: IN PROGRESS OR NOT STARTED"
    fi
    exit 0
    ;;
  *)
    usage
    exit 2
    ;;
esac

verify_setup
mkdir -p "$OUT"
available_kb="$(df -Pk "$OUT" | awk 'NR==2 {print $4}')"
required_kb=$((MIN_FREE_GIB * 1024 * 1024))
if (( available_kb < required_kb )); then
  echo "At least ${MIN_FREE_GIB} GiB free space is required." >&2
  df -h "$OUT" >&2
  exit 2
fi

cd "$BAW_SAM_ROOT"
python WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$LVIS_GT" \
  --img-dir "$LVIS_IMAGES" \
  --checkpoint "$SAM_CHECKPOINT" \
  --output-dir "$OUT" \
  --run-name "$RUN_NAME" \
  --include-production-baseline \
  --variants "Hybrid-FFT-Energy-u0.9375" \
  --total-budget 4096 \
  --points-stride 64 \
  --production-nested-replacement \
  --replacement-count 256 \
  --max-images "$MAX_IMAGES" \
  --mode custom_amg \
  --points-batch-size "$POINTS_BATCH_SIZE" \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70

U="$OUT/${RUN_NAME}_Production-Uniform-AMG_part00000_custom_amg.jsonl"
F="$OUT/${RUN_NAME}_Hybrid-FFT-Energy-u0.9375_part00000_custom_amg.jsonl"
test "$(wc -l < "$U")" -eq "$MAX_IMAGES"
test "$(wc -l < "$F")" -eq "$MAX_IMAGES"

EVAL_DIR="$OUT/evaluation/recall_bbox_area"
python WGSM/evaluate_minival_proposal_recall.py \
  --gt "$LVIS_GT" \
  --proposal "Production-Uniform-B4096=$U" \
  --proposal "Production-FFT256-B4096=$F" \
  --score-thresholds 0.50 \
  --iou-threshold 0.50 \
  --size-area-source bbox \
  --evaluation-image-ids-from "$U" \
  --selection-missing-gt-policy error \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "Production-Uniform-B4096=$MAX_IMAGES" \
  --expect-proposal-images "Production-FFT256-B4096=$MAX_IMAGES" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --output-dir "$EVAL_DIR"

cat "$EVAL_DIR/minival_proposal_recall_by_threshold.csv"
date -Is > "$OUT/COMPLETED"
echo "COMPLETED: $OUT"
