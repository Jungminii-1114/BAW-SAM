#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/nvme1/Jungmin"
cd "$ROOT"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*"
}

CURRENT_RUN="WGSM/SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1"
CURRENT_MARKER="$CURRENT_RUN/MINIVAL4259_B512_U09375_FINAL_COMPLETE.txt"

B4096_BASE="WGSM/SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1"
B4096_RUN="$B4096_BASE/run_b4096_500img_u0875_u09375_v1"
B4096_RUN_NAME="minival500_b4096_transfer_v1"
B4096_SELECTOR="$B4096_BASE/heldout_500_b4096_image_ids.jsonl"
B4096_MARKER="$B4096_RUN/MINIVAL500_B4096_TRANSFER_COMPLETE.txt"

GENERATION_GT="data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"

log "Queue started."
log "Current dependency marker: $CURRENT_MARKER"
log "Next B4096 run dir: $B4096_RUN"

if [[ ! -f "$B4096_SELECTOR" ]]; then
  log "ERROR: B4096 selector not found: $B4096_SELECTOR"
  exit 2
fi

selector_count="$(wc -l < "$B4096_SELECTOR")"
if [[ "$selector_count" != "500" ]]; then
  log "ERROR: expected 500 B4096 selector rows, got $selector_count"
  exit 2
fi

log "Waiting for current full B512 u0.9375 run to finish."
while [[ ! -f "$CURRENT_MARKER" ]]; do
  if [[ -f "$CURRENT_RUN/generation.log" ]]; then
    progress="$(grep -aoE '\[[0-9]+/4259\]' "$CURRENT_RUN/generation.log" | tail -1 || true)"
    log "Still waiting. Latest current-run progress: ${progress:-unknown}"
  else
    log "Still waiting. Current generation log not found yet."
  fi
  sleep 300
done

log "Dependency complete: $CURRENT_MARKER"

log "Quick validation of completed B512 full run outputs."
python3 - <<'PY'
import csv
import json
from pathlib import Path

run = Path("WGSM/SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1")
marker = run / "MINIVAL4259_B512_U09375_FINAL_COMPLETE.txt"
if not marker.exists():
    raise SystemExit(f"missing marker: {marker}")

for p in sorted(run.glob("*_custom_amg.jsonl")):
    valid = 0
    ids = []
    bad = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                bad.append((ln, repr(exc)))
                continue
            valid += 1
            image = obj.get("image", {})
            image_id = image.get("id") or obj.get("image_id")
            if image_id is not None:
                ids.append(int(image_id))
    print(p.name, "valid=", valid, "unique=", len(set(ids)), "duplicate=", valid - len(set(ids)), "bad=", bad[:3])
    if valid != 4259 or len(set(ids)) != 4259 or bad:
        raise SystemExit(f"B512 final JSONL contract failed for {p}")

for sub in ["recall_full_bbox_area", "recall_full_annotation_area"]:
    csv_path = run / sub / "minival_proposal_recall_by_threshold.csv"
    if not csv_path.exists():
        raise SystemExit(f"missing evaluation CSV: {csv_path}")
    rows = list(csv.DictReader(csv_path.open()))
    rows50 = [r for r in rows if abs(float(r["score_threshold"]) - 0.5) < 1e-12]
    if not rows50:
        raise SystemExit(f"missing t=0.50 row: {csv_path}")
    print(sub)
    for r in rows50:
        print(" ", r["method"], "proposals=", r["proposal_count"],
              "overall=", round(float(r["overall"]) * 100, 2),
              "small=", round(float(r["small"]) * 100, 2),
              "medium=", round(float(r["medium"]) * 100, 2),
              "large=", round(float(r["large"]) * 100, 2))
PY

mkdir -p "$B4096_RUN"

if [[ -f "$B4096_MARKER" ]]; then
  log "B4096 transfer marker already exists; skipping generation/evaluation: $B4096_MARKER"
  exit 0
fi

log "Starting B4096 transfer generation: Uniform, u0.875, u0.9375 on frozen 500 images."
CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_GT" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --output-dir "$B4096_RUN" \
  --run-name "$B4096_RUN_NAME" \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.875,Hybrid-M32-raw-u0.9375 \
  --total-budget 4096 \
  --mode custom_amg \
  --points-batch-size 128 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70 \
  --image-ids-from "$B4096_SELECTOR" \
  --max-images 500 \
  --save-query-provenance \
  2>&1 | tee "$B4096_RUN/generation.log"

UNIFORM="$B4096_RUN/${B4096_RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl"
U0875="$B4096_RUN/${B4096_RUN_NAME}_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl"
U09375="$B4096_RUN/${B4096_RUN_NAME}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"

log "Validating B4096 generation contracts."
python3 - "$UNIFORM" "$U0875" "$U09375" "$B4096_RUN/contract_validation.json" <<'PY'
import json
import sys
from pathlib import Path

paths = [
    (Path(sys.argv[1]), "Uniform-B4096", 0, 4096),
    (Path(sys.argv[2]), "WGSM-u0.875-B4096", 512, 4096),
    (Path(sys.argv[3]), "WGSM-u0.9375-B4096", 256, 4096),
]
out = Path(sys.argv[4])
summary = {"status": "PASS", "variants": {}}
for path, name, weighted_budget, total_budget in paths:
    if not path.exists():
        raise SystemExit(f"missing JSONL: {path}")
    records = []
    bad = []
    for ln, line in enumerate(path.open("r", encoding="utf-8", errors="replace"), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except Exception as exc:
            bad.append((ln, repr(exc)))
    ids = [int((record.get("image") or {}).get("id") or record.get("image_id")) for record in records]
    if bad or len(records) != 500 or len(set(ids)) != 500:
        raise SystemExit(f"{name}: expected 500 unique records and no bad lines; got records={len(records)}, unique={len(set(ids))}, bad={bad[:3]}")
    proposals = 0
    final_shortfall = 0
    exact_budget_fallback = 0
    active_regions = []
    for record in records:
        diagnostic = record.get("budget_diagnostic") or {}
        points = int(record.get("input_point_count", -1))
        queries = record.get("final_queries") or []
        if points != total_budget or len(queries) != total_budget:
            raise SystemExit(f"{name}: budget/provenance contract failed on image {record.get('image')}")
        if int(diagnostic.get("weighted_budget", -1)) != weighted_budget:
            raise SystemExit(f"{name}: weighted_budget mismatch on image {record.get('image')}: {diagnostic.get('weighted_budget')}")
        final_shortfall += int(diagnostic.get("final_shortfall", 0))
        exact_budget_fallback += int(diagnostic.get("exact_budget_fallback_count", 0))
        if "active_region_count" in diagnostic:
            active_regions.append(int(diagnostic["active_region_count"]))
        proposals += int(record.get("output_proposal_count", 0))
    if final_shortfall != 0:
        raise SystemExit(f"{name}: final_shortfall={final_shortfall}")
    summary["variants"][name] = {
        "images": 500,
        "points_per_image": total_budget,
        "weighted_budget": weighted_budget,
        "proposals": proposals,
        "proposals_per_image": proposals / 500,
        "final_shortfall": final_shortfall,
        "exact_budget_fallback_count": exact_budget_fallback,
        "active_region_count_mean": (sum(active_regions) / len(active_regions)) if active_regions else None,
        "active_region_count_min": min(active_regions) if active_regions else None,
        "active_region_count_max": max(active_regions) if active_regions else None,
    }
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

log "Evaluating B4096 transfer, bbox area."
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$EVALUATION_GT" \
  --proposal "Uniform-B4096=$UNIFORM" \
  --proposal "WGSM-u0.875-B4096=$U0875" \
  --proposal "WGSM-u0.9375-B4096=$U09375" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "Uniform-B4096=500" \
  --expect-proposal-images "WGSM-u0.875-B4096=500" \
  --expect-proposal-images "WGSM-u0.9375-B4096=500" \
  --evaluation-image-ids-from "$B4096_SELECTOR" \
  --proposal-image-denominator 500 \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$B4096_RUN/recall_bbox_area" \
  2>&1 | tee "$B4096_RUN/evaluation_bbox_area.log"

log "Evaluating B4096 transfer, annotation area."
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$EVALUATION_GT" \
  --proposal "Uniform-B4096=$UNIFORM" \
  --proposal "WGSM-u0.875-B4096=$U0875" \
  --proposal "WGSM-u0.9375-B4096=$U09375" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "Uniform-B4096=500" \
  --expect-proposal-images "WGSM-u0.875-B4096=500" \
  --expect-proposal-images "WGSM-u0.9375-B4096=500" \
  --evaluation-image-ids-from "$B4096_SELECTOR" \
  --proposal-image-denominator 500 \
  --proposal-count-scope selected_gt \
  --size-area-source annotation \
  --output-dir "$B4096_RUN/recall_annotation_area" \
  2>&1 | tee "$B4096_RUN/evaluation_annotation_area.log"

log "B4096 t=0.50 summary."
python3 - <<'PY'
import csv
from pathlib import Path

run = Path("WGSM/SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/run_b4096_500img_u0875_u09375_v1")
for sub in ["recall_bbox_area", "recall_annotation_area"]:
    csv_path = run / sub / "minival_proposal_recall_by_threshold.csv"
    rows = list(csv.DictReader(csv_path.open()))
    print("\n==", sub, "==")
    for r in rows:
        if abs(float(r["score_threshold"]) - 0.5) < 1e-12:
            print(r["method"], "proposals=", r["proposal_count"],
                  "overall=", round(float(r["overall"]) * 100, 2),
                  "small=", round(float(r["small"]) * 100, 2),
                  "medium=", round(float(r["medium"]) * 100, 2),
                  "large=", round(float(r["large"]) * 100, 2))
PY

touch "$B4096_MARKER"
log "PASS: B4096 transfer generation/evaluation complete."
