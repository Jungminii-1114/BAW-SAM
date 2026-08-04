#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
WGSM_DIR="$PROJECT_ROOT/WGSM"
RUN_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival500_b4096_m32_v1"
M32_JSONL="$RUN_ROOT/minival500_b4096_m32_v1_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"
PRODUCTION_FULL="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1/production_uniform_amg_5000_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
PRODUCTION_PAIRED="$RUN_ROOT/production_amg_paired_500.jsonl"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
RECALL_DIR="$RUN_ROOT/recall_bbox_area"
COMPLETE_MARKER="$RUN_ROOT/MINIVAL500_M32_COMPLETE.txt"
QUEUE_SCRIPT="$WGSM_DIR/queue_midbudget_mscaled_after_minival500.sh"
QUEUE_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_midbudget_mscaled_diagnostic_v1"
QUEUE_LOG="$QUEUE_ROOT/queue.log"

cd "$PROJECT_ROOT"
mkdir -p "$RECALL_DIR" "$QUEUE_ROOT"

for required in "$M32_JSONL" "$PRODUCTION_FULL" "$EVALUATION_GT" "$QUEUE_SCRIPT"; do
  if [[ ! -f "$required" ]]; then
    echo "ERROR: missing required file: $required" >&2
    exit 1
  fi
done

echo "[1/4] Building exact 500-image Production subset"
python3 - "$M32_JSONL" "$PRODUCTION_FULL" "$PRODUCTION_PAIRED" <<'PY'
import json
import sys
from pathlib import Path

selection_path = Path(sys.argv[1])
production_path = Path(sys.argv[2])
destination = Path(sys.argv[3])

selected_ids = []
with selection_path.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        record = json.loads(line)
        selected_ids.append(int(record["image"]["id"]))
if len(selected_ids) != 500 or len(set(selected_ids)) != 500:
    raise RuntimeError(
        f"Expected 500 unique M32 image records, got rows={len(selected_ids)}, "
        f"unique={len(set(selected_ids))}"
    )

selected_set = set(selected_ids)
records = {}
with production_path.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        record = json.loads(line)
        image_id = int(record["image"]["id"])
        if image_id in selected_set:
            records[image_id] = line if line.endswith("\n") else line + "\n"
missing = selected_set - records.keys()
if missing:
    raise RuntimeError(f"Production run is missing {len(missing)} paired images: {sorted(missing)[:10]}")

with destination.open("w", encoding="utf-8") as handle:
    for image_id in selected_ids:
        handle.write(records[image_id])
print(f"saved {len(selected_ids)} paired Production records: {destination}")
PY

echo "[2/4] Evaluating and counting proposals on the 486-image official-GT intersection"
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$EVALUATION_GT" \
  --proposal "Production-AMG=$PRODUCTION_PAIRED" \
  --proposal "WGSM-M32-B4096=$M32_JSONL" \
  --evaluation-image-ids-from "$M32_JSONL" \
  --selection-missing-gt-policy drop \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images Production-AMG=500 \
  --expect-proposal-images WGSM-M32-B4096=500 \
  --proposal-image-denominator 486 \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$RECALL_DIR"

echo "[3/4] Marking Minival500 generation+evaluation complete"
printf 'MINIVAL500_M32_COMPLETE\n' > "$COMPLETE_MARKER"

echo "[4/4] Ensuring the mid-budget follow-up queue is running"
if pgrep -f '[q]ueue_midbudget_mscaled_after_minival500.sh' >/dev/null; then
  echo "Follow-up queue is already running; no duplicate started."
else
  nohup bash "$QUEUE_SCRIPT" >> "$QUEUE_LOG" 2>&1 &
  echo "Restarted follow-up queue, PID=$!"
fi

echo "Recovery complete. Follow: tail -f '$QUEUE_LOG'"
