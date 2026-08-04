#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
WGSM_DIR="$PROJECT_ROOT/WGSM"
WAIT_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival500_b4096_m32_v1"
WAIT_MARKER="$WAIT_ROOT/MINIVAL500_M32_COMPLETE.txt"
GENERATION_GT="$PROJECT_ROOT/data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
IMAGE_DIR="$PROJECT_ROOT/data/val2017"
CHECKPOINT="$PROJECT_ROOT/sam2.1_l.pt"
PILOT_IDS="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_three_method_v1/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
PRIMARY_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected"
RUN_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_midbudget_mscaled_diagnostic_v1"
QUEUE_MARKER="$RUN_ROOT/MIDBUDGET_MSCALED_COMPLETE.json"

mkdir -p "$RUN_ROOT"

timestamp() {
  date '+%Y-%m-%d %H:%M:%S %Z'
}

echo "[$(timestamp)] Waiting for Minival500 M32 completion: $WAIT_MARKER"
while [[ ! -f "$WAIT_MARKER" ]]; do
  if ! pgrep -f '[m]inival500_b4096_m32_v1' >/dev/null; then
    echo "[$(timestamp)] ERROR: Minival500 marker is absent and no matching process is running." >&2
    exit 2
  fi
  sleep 60
done
echo "[$(timestamp)] Minival500 complete; starting mid-budget M-scaled diagnostics."

for required_path in \
  "$GENERATION_GT" "$EVALUATION_GT" "$IMAGE_DIR" "$CHECKPOINT" \
  "$PILOT_IDS" "$PRIMARY_ROOT/BUDGET_CURVE_COMPLETE.json"; do
  if [[ ! -e "$required_path" ]]; then
    echo "[$(timestamp)] ERROR: Missing required path: $required_path" >&2
    exit 3
  fi
done

cd "$PROJECT_ROOT"
python3 -m py_compile \
  WGSM/evaluate_budget_controller_with_sam.py \
  WGSM/generate_minival_guided_amg_proposals.py \
  WGSM/evaluate_minival_proposal_recall.py

python3 - <<'PY'
import sys
sys.path.insert(0, "/mnt/nvme1/Jungmin/WGSM")
from evaluate_budget_controller_with_sam import get_variants
variants = {variant.name: variant for variant in get_variants()}
assert variants["Hybrid-M64-raw-u0.75"].max_active_regions == 64
assert variants["Hybrid-M128-raw-u0.75"].max_active_regions == 128
print("PASS: M64 and M128 diagnostic variants registered")
PY

run_one() {
  local budget="$1"
  local variant="$2"
  local run_name="$3"
  local output_dir="$RUN_ROOT/B${budget}"
  mkdir -p "$output_dir"

  echo "[$(timestamp)] Generating B${budget}/${variant} on paired 50 images"
  CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
    --gt "$GENERATION_GT" \
    --img-dir "$IMAGE_DIR" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$output_dir" \
    --run-name "$run_name" \
    --variants "$variant" \
    --total-budget "$budget" \
    --mode custom_amg \
    --points-batch-size 64 \
    --crop-n-layers 0 \
    --pred-iou-thresh 0.50 \
    --stability-thresh 0.75 \
    --gen-nms-thresh 0.70 \
    --image-ids-from "$PILOT_IDS" \
    --max-images 50 \
    --save-query-provenance
}

run_one 512 "Hybrid-M64-raw-u0.75" "minival50_B512_M64_diagnostic_v1"
run_one 1024 "Hybrid-M128-raw-u0.75" "minival50_B1024_M128_diagnostic_v1"

# A queue may accidentally be launched twice while both processes share the
# same resume JSONL.  Before validation, collapse duplicate image records only
# when their scientific payload is byte-equivalent after removing sam_sec.
# This makes recovery non-destructive while still rejecting conflicting runs.
M64_RAW_JSONL="$RUN_ROOT/B512/minival50_B512_M64_diagnostic_v1_Hybrid-M64-raw-u0.75_part00000_custom_amg.jsonl"
M128_RAW_JSONL="$RUN_ROOT/B1024/minival50_B1024_M128_diagnostic_v1_Hybrid-M128-raw-u0.75_part00000_custom_amg.jsonl"
M64_JSONL="$RUN_ROOT/B512/minival50_B512_M64_diagnostic_v1_Hybrid-M64-raw-u0.75_dedup50.jsonl"
M128_JSONL="$RUN_ROOT/B1024/minival50_B1024_M128_diagnostic_v1_Hybrid-M128-raw-u0.75_dedup50.jsonl"

python3 - "$PILOT_IDS" "$M64_RAW_JSONL" "$M64_JSONL" "$M128_RAW_JSONL" "$M128_JSONL" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

pilot_path = Path(sys.argv[1])
specs = [(Path(sys.argv[2]), Path(sys.argv[3])), (Path(sys.argv[4]), Path(sys.argv[5]))]

pilot_order = []
with pilot_path.open(encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            pilot_order.append(int(json.loads(line)["image"]["id"]))
if len(pilot_order) != 50 or len(set(pilot_order)) != 50:
    raise RuntimeError("Pilot image-ID source must contain exactly 50 unique records")

for source, destination in specs:
    grouped = defaultdict(list)
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                grouped[int(record["image"]["id"])].append(record)
    if set(grouped) != set(pilot_order):
        missing = set(pilot_order) - set(grouped)
        extra = set(grouped) - set(pilot_order)
        raise RuntimeError(
            f"{source}: paired image mismatch, missing={sorted(missing)[:10]}, "
            f"extra={sorted(extra)[:10]}"
        )
    duplicate_count = 0
    selected = []
    for image_id in pilot_order:
        records = grouped[image_id]
        reference = dict(records[0])
        reference.pop("sam_sec", None)
        for candidate in records[1:]:
            comparable = dict(candidate)
            comparable.pop("sam_sec", None)
            if comparable != reference:
                raise RuntimeError(
                    f"{source}: conflicting duplicate payload for image {image_id}"
                )
        duplicate_count += len(records) - 1
        selected.append(records[0])
    with destination.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(
        f"deduplicated {source.name}: rows={sum(map(len, grouped.values()))}, "
        f"unique=50, removed={duplicate_count}, saved={destination}"
    )
PY

python3 - "$RUN_ROOT" <<'PY'
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
specs = [
    (512, "M64", root / "B512/minival50_B512_M64_diagnostic_v1_Hybrid-M64-raw-u0.75_dedup50.jsonl"),
    (1024, "M128", root / "B1024/minival50_B1024_M128_diagnostic_v1_Hybrid-M128-raw-u0.75_dedup50.jsonl"),
]
for budget, label, source in specs:
    records = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
    if len(records) != 50:
        raise RuntimeError(f"{label}: expected 50 records, got {len(records)}")
    rows = []
    histogram = Counter()
    for record in records:
        image = record["image"]
        diagnostic = record["budget_diagnostic"]
        queries = record["final_queries"]
        height, width = int(image["height"]), int(image["width"])
        coordinates = [(round(float(q["x"]), 7), round(float(q["y"]), 7)) for q in queries]
        quotas = [int(value) for value in diagnostic["region_quota"].values() if int(value) > 0]
        histogram.update(quotas)
        row = {
            "image_id": int(image["id"]),
            "input_point_count": int(record["input_point_count"]),
            "query_count": len(queries),
            "unique_query_count": len(set(coordinates)),
            "out_of_bounds_count": sum(
                not (0.0 <= float(q["x"]) < width and 0.0 <= float(q["y"]) < height)
                for q in queries
            ),
            "active_region_count": int(diagnostic["active_region_count"]),
            "positive_quota_region_count": len(quotas),
            "allocated_weighted_quota": sum(quotas),
            "effective_uniform_budget": int(diagnostic["uniform_budget"]),
            "final_shortfall": int(diagnostic["final_shortfall"]),
            "exact_budget_fallback_count": int(diagnostic.get("exact_budget_fallback_count", 0)),
        }
        if row["input_point_count"] != budget or row["query_count"] != budget:
            raise RuntimeError(f"{label}: budget contract failed: {row}")
        if row["unique_query_count"] != budget or row["out_of_bounds_count"] != 0:
            raise RuntimeError(f"{label}: coordinate contract failed: {row}")
        if row["final_shortfall"] != 0:
            raise RuntimeError(f"{label}: shortfall contract failed: {row}")
        rows.append(row)

    def summarize(key):
        values = [row[key] for row in rows]
        return {"min": min(values), "mean": statistics.fmean(values), "max": max(values), "sum": sum(values)}

    payload = {
        "budget": budget,
        "label": label,
        "paired_image_count": 50,
        "metrics": {
            key: summarize(key)
            for key in (
                "active_region_count",
                "positive_quota_region_count",
                "allocated_weighted_quota",
                "effective_uniform_budget",
                "exact_budget_fallback_count",
            )
        },
        "quota_histogram": {str(key): value for key, value in sorted(histogram.items())},
        "rows": rows,
    }
    destination = root / f"B{budget}/allocation_diagnostics.json"
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("saved:", destination)
PY

evaluate_one() {
  local budget="$1"
  local label="$2"
  local variant="$3"
  local diagnostic_jsonl="$4"
  local primary_dir="$PRIMARY_ROOT/B${budget}"
  local output_dir="$RUN_ROOT/B${budget}/comparison_bbox_area"
  local uniform_jsonl="$primary_dir/minival50_prompt_budget_curve_v2_corrected_B${budget}_UniformOnly-128_part00000_custom_amg.jsonl"
  local m32_jsonl="$primary_dir/minival50_prompt_budget_curve_v2_corrected_B${budget}_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"
  mkdir -p "$output_dir"

  echo "[$(timestamp)] Evaluating B${budget}: Uniform vs M32 vs ${label}"
  python3 WGSM/evaluate_minival_proposal_recall.py \
    --gt "$EVALUATION_GT" \
    --proposal "Uniform-B${budget}=$uniform_jsonl" \
    --proposal "WGSM-M32-B${budget}=$m32_jsonl" \
    --proposal "WGSM-${label}-B${budget}=$diagnostic_jsonl" \
    --evaluation-image-ids-from "$PILOT_IDS" \
    --expect-images 4809 \
    --expect-gt 50672 \
    --expect-proposal-images "Uniform-B${budget}=50" \
    --expect-proposal-images "WGSM-M32-B${budget}=50" \
    --expect-proposal-images "WGSM-${label}-B${budget}=50" \
    --proposal-image-denominator 50 \
    --proposal-count-scope selected_gt \
    --size-area-source bbox \
    --output-dir "$output_dir"
}

evaluate_one 512 "M64" "Hybrid-M64-raw-u0.75" "$M64_JSONL"
evaluate_one 1024 "M128" "Hybrid-M128-raw-u0.75" "$M128_JSONL"

python3 - "$RUN_ROOT" <<'PY'
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
headline = {}
for budget in (512, 1024):
    csv_path = root / f"B{budget}/comparison_bbox_area/minival_proposal_recall_by_threshold.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    headline[str(budget)] = [row for row in rows if abs(float(row["score_threshold"]) - 0.50) < 1e-12]
    if len(headline[str(budget)]) != 3:
        raise RuntimeError(f"B{budget}: expected three headline rows")

payload = {
    "status": "complete",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "question": "Does scaling M at B512/B1024 remove the mid-budget WGSM regression?",
    "paired_image_count": 50,
    "size_area_source": "bbox",
    "headline_t_0_50": headline,
}
(root / "MIDBUDGET_MSCALED_COMPLETE.json").write_text(
    json.dumps(payload, indent=2), encoding="utf-8"
)
print("PASS: mid-budget M-scaled diagnostic complete")
PY

echo "[$(timestamp)] All queued diagnostics completed: $QUEUE_MARKER"
