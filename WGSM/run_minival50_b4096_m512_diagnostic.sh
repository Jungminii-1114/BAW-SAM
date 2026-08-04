#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/nvme1/Jungmin"
WGSM_DIR="$PROJECT_ROOT/WGSM"
GENERATION_GT="$PROJECT_ROOT/data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
IMAGE_DIR="$PROJECT_ROOT/data/val2017"
CHECKPOINT="$PROJECT_ROOT/sam2.1_l.pt"
PILOT_PRODUCTION="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_three_method_v1/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
PRIMARY_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected"
PRIMARY_B4096="$PRIMARY_ROOT/B4096"
RUN_NAME="${1:-minival50_b4096_m512_diagnostic_v1}"
OUTPUT_ROOT="$WGSM_DIR/SAM evaluation/minival_proposal_protocol/$RUN_NAME"
RECALL_DIR="$OUTPUT_ROOT/recall_bbox_area"
COMPARISON_DIR="$OUTPUT_ROOT/comparison_bbox_area"
MAX_IMAGES=50
BUDGET=4096

cd "$PROJECT_ROOT"

for required_path in \
  "$GENERATION_GT" "$EVALUATION_GT" "$IMAGE_DIR" "$CHECKPOINT" \
  "$PILOT_PRODUCTION" "$PRIMARY_ROOT/BUDGET_CURVE_COMPLETE.json"; do
  if [[ ! -e "$required_path" ]]; then
    echo "[ERROR] Required path is missing: $required_path" >&2
    exit 1
  fi
done

mkdir -p "$OUTPUT_ROOT" "$RECALL_DIR" "$COMPARISON_DIR"

echo "[preflight] Compile and confirm diagnostic variant"
python3 -m py_compile \
  WGSM/evaluate_budget_controller_with_sam.py \
  WGSM/generate_minival_guided_amg_proposals.py \
  WGSM/evaluate_minival_proposal_recall.py

python3 - <<'PY'
import sys
sys.path.insert(0, "/mnt/nvme1/Jungmin/WGSM")
from evaluate_budget_controller_with_sam import get_variants
variant = next(v for v in get_variants() if v.name == "Hybrid-M512-raw-u0.75")
assert variant.max_active_regions == 512
assert variant.uniform_fraction == 0.75
print("PASS: Hybrid-M512-raw-u0.75 is registered")
PY

echo "[run] B4096/M512 on the exact paired 50-image subset"
CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_GT" \
  --img-dir "$IMAGE_DIR" \
  --checkpoint "$CHECKPOINT" \
  --variants Hybrid-M512-raw-u0.75 \
  --total-budget "$BUDGET" \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --mode custom_amg \
  --image-ids-from "$PILOT_PRODUCTION" \
  --max-images "$MAX_IMAGES" \
  --save-query-provenance \
  --run-name "$RUN_NAME" \
  --output-dir "$OUTPUT_ROOT" \
  2>&1 | tee "$OUTPUT_ROOT/generation.log"

M512_JSONL="$OUTPUT_ROOT/${RUN_NAME}_Hybrid-M512-raw-u0.75_part00000_custom_amg.jsonl"
M32_JSONL="$PRIMARY_B4096/minival50_prompt_budget_curve_v2_corrected_B4096_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"
DENSE_JSONL="$PRIMARY_B4096/minival50_prompt_budget_curve_v2_corrected_B4096_DenseGrid-128_part00000_custom_amg.jsonl"
UNIFORM_JSONL="$PRIMARY_B4096/minival50_prompt_budget_curve_v2_corrected_B4096_UniformOnly-128_part00000_custom_amg.jsonl"

echo "[validate] Query/provenance contract and M diagnostics"
python3 - "$M512_JSONL" "$OUTPUT_ROOT/m512_allocation_diagnostics.json" <<'PY'
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
records = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
if len(records) != 50:
    raise RuntimeError(f"Expected 50 records, got {len(records)}")

rows = []
quota_histogram = Counter()
for record in records:
    image = record["image"]
    diagnostic = record["budget_diagnostic"]
    queries = record["final_queries"]
    height, width = int(image["height"]), int(image["width"])
    coordinates = [(round(float(q["x"]), 7), round(float(q["y"]), 7)) for q in queries]
    positive_quotas = [int(value) for value in diagnostic["region_quota"].values() if int(value) > 0]
    quota_histogram.update(positive_quotas)
    row = {
        "image_id": int(image["id"]),
        "input_point_count": int(record["input_point_count"]),
        "query_count": len(queries),
        "unique_query_count": len(set(coordinates)),
        "out_of_bounds_count": sum(
            not (0.0 <= float(q["x"]) < width and 0.0 <= float(q["y"]) < height)
            for q in queries
        ),
        "weighted_budget": int(diagnostic["weighted_budget"]),
        "effective_uniform_budget": int(diagnostic["uniform_budget"]),
        "active_region_count": int(diagnostic["active_region_count"]),
        "positive_quota_region_count": len(positive_quotas),
        "allocated_weighted_quota": sum(positive_quotas),
        "final_shortfall": int(diagnostic["final_shortfall"]),
        "exact_budget_fallback_count": int(diagnostic.get("exact_budget_fallback_count", 0)),
    }
    if row["input_point_count"] != 4096 or row["query_count"] != 4096:
        raise RuntimeError(f"Budget contract failed: {row}")
    if row["unique_query_count"] != 4096 or row["out_of_bounds_count"] != 0:
        raise RuntimeError(f"Coordinate contract failed: {row}")
    if row["final_shortfall"] != 0:
        raise RuntimeError(f"Shortfall contract failed: {row}")
    rows.append(row)

def summarize(key):
    values = [row[key] for row in rows]
    return {"min": min(values), "mean": statistics.fmean(values), "max": max(values), "sum": sum(values)}

summary = {
    "variant": "Hybrid-M512-raw-u0.75",
    "requested_max_active_regions": 512,
    "total_budget": 4096,
    "paired_image_count": len(rows),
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
    "quota_histogram": {str(key): value for key, value in sorted(quota_histogram.items())},
    "rows": rows,
}
destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("PASS: 50/50 M512 records satisfy query and coordinate contracts")
print("saved:", destination)
PY

echo "[evaluate] M512 alone with supervisor bbox-area buckets"
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$EVALUATION_GT" \
  --proposal "WGSM-M512-B4096=$M512_JSONL" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "WGSM-M512-B4096=$MAX_IMAGES" \
  --evaluation-image-ids-from "$PILOT_PRODUCTION" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$RECALL_DIR" \
  2>&1 | tee "$OUTPUT_ROOT/evaluation_bbox_area.log"

echo "[compare] Existing B4096 methods vs M512 under one bbox-area evaluator"
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$EVALUATION_GT" \
  --proposal "DenseGrid-B4096=$DENSE_JSONL" \
  --proposal "Uniform-B4096=$UNIFORM_JSONL" \
  --proposal "WGSM-M32-B4096=$M32_JSONL" \
  --proposal "WGSM-M512-B4096=$M512_JSONL" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images "DenseGrid-B4096=$MAX_IMAGES" \
  --expect-proposal-images "Uniform-B4096=$MAX_IMAGES" \
  --expect-proposal-images "WGSM-M32-B4096=$MAX_IMAGES" \
  --expect-proposal-images "WGSM-M512-B4096=$MAX_IMAGES" \
  --evaluation-image-ids-from "$PILOT_PRODUCTION" \
  --proposal-image-denominator "$MAX_IMAGES" \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$COMPARISON_DIR" \
  2>&1 | tee "$OUTPUT_ROOT/comparison_bbox_area.log"

python3 - "$OUTPUT_ROOT" <<'PY'
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
csv_path = root / "comparison_bbox_area" / "minival_proposal_recall_by_threshold.csv"
rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
headline = [row for row in rows if abs(float(row["score_threshold"]) - 0.50) < 1e-12]
expected = {"DenseGrid-B4096", "Uniform-B4096", "WGSM-M32-B4096", "WGSM-M512-B4096"}
if {row["method"] for row in headline} != expected:
    raise RuntimeError(f"Unexpected headline methods: {headline}")
marker = {
    "status": "complete",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "question": "Does M=512 alleviate B4096 M=32 capacity saturation/concentration?",
    "paired_image_count": 50,
    "total_budget": 4096,
    "size_area_source": "bbox",
    "headline_t_0_50": headline,
    "comparison_csv": str(csv_path),
}
(root / "M512_DIAGNOSTIC_COMPLETE.json").write_text(
    json.dumps(marker, indent=2), encoding="utf-8"
)
print("PASS: M512 diagnostic complete")
print("marker:", root / "M512_DIAGNOSTIC_COMPLETE.json")
PY

echo "Completed: $OUTPUT_ROOT"
