#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
WGSM_DIR="$PROJECT_ROOT/WGSM"
PRODUCTION_DIR="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1"
PRODUCTION_JSONL="$PRODUCTION_DIR/production_uniform_amg_5000_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
PRODUCTION_RECALL="$PRODUCTION_DIR/recall/minival_proposal_recall_by_threshold.csv"
BUDGET_RUN_NAME="${1:-minival50_prompt_budget_curve_v1}"
BUDGETS="${2:-128,256,512,1024,4096}"
BUDGET_DIR="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/$BUDGET_RUN_NAME"
COMPLETE_MARKER="$BUDGET_DIR/BUDGET_CURVE_COMPLETE.json"
FAILED_MARKER="$BUDGET_DIR/BUDGET_CURVE_FAILED.txt"
POLL_SECONDS="${POLL_SECONDS:-300}"

mkdir -p "$BUDGET_DIR"
exec 9>"$BUDGET_DIR/.queue.lock"
if ! flock -n 9; then
  echo "[queue] Another budget-curve queue process already owns the lock."
  exit 0
fi

log() {
  printf '[queue] %s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*"
}

production_is_complete() {
  python3 - "$PRODUCTION_JSONL" "$PRODUCTION_RECALL" <<'PY'
import csv
import json
import sys
from pathlib import Path

jsonl = Path(sys.argv[1])
recall = Path(sys.argv[2])
if not jsonl.is_file() or not recall.is_file():
    raise SystemExit(1)

image_ids = set()
records = 0
with jsonl.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        payload = json.loads(line)
        image_ids.add(int(payload["image"]["id"]))
        records += 1
if records != 5000 or len(image_ids) != 5000:
    raise SystemExit(1)

rows = list(csv.DictReader(recall.open(encoding="utf-8")))
matches = [
    row for row in rows
    if row.get("method") == "Production-Uniform-AMG"
    and abs(float(row["score_threshold"]) - 0.50) < 1e-12
]
if len(matches) != 1 or int(matches[0]["proposal_count"]) <= 0:
    raise SystemExit(1)
PY
}

gpu_is_idle() {
  local compute_pids
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)"
  [[ -z "$compute_pids" ]]
}

if [[ -f "$COMPLETE_MARKER" ]]; then
  log "Budget curve is already complete: $COMPLETE_MARKER"
  exit 0
fi

log "Waiting for the full Production reproduction and all currently queued GPU work."
log "Production JSONL: $PRODUCTION_JSONL"
log "Follow-up budgets: $BUDGETS"

while ! production_is_complete; do
  if [[ -f "$PRODUCTION_JSONL" ]]; then
    completed="$(grep -cve '^[[:space:]]*$' "$PRODUCTION_JSONL" || true)"
    log "Production is incomplete: ${completed}/5000 image records."
  else
    log "Production JSONL has not appeared yet."
  fi
  sleep "$POLL_SECONDS"
done

log "Production generation and Recall evaluation passed completion checks."
log "Requiring six consecutive idle GPU checks to avoid racing an existing queued job."
idle_checks=0
while (( idle_checks < 6 )); do
  if gpu_is_idle; then
    idle_checks=$((idle_checks + 1))
    log "GPU idle check ${idle_checks}/6 passed."
  else
    idle_checks=0
    log "GPU is still occupied by existing work; waiting."
  fi
  if (( idle_checks < 6 )); then
    sleep "$POLL_SECONDS"
  fi
done

log "Starting the paired 50-image prompt-budget curve."
rm -f "$FAILED_MARKER"
if bash "$WGSM_DIR/run_minival50_prompt_budget_curve.sh" \
    "$BUDGET_RUN_NAME" "$BUDGETS"; then
  log "Budget curve completed successfully: $COMPLETE_MARKER"
else
  status=$?
  printf 'failed_at=%s\nexit_status=%s\n' "$(date --iso-8601=seconds)" "$status" \
    > "$FAILED_MARKER"
  log "Budget curve failed with status $status: $FAILED_MARKER"
  exit "$status"
fi
