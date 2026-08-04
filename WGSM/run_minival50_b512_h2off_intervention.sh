#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/nvme1/Jungmin"
cd "$ROOT"

RUN_ROOT="WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_h2off_intervention_v1"
RUN_NAME="minival50_b512_h2off_intervention_v1"
PILOT_IDS="WGSM/SAM evaluation/minival_proposal_protocol/minival50_three_method_v1/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
GENERATION_GT="data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
IMAGE_DIR="data/val2017"
CHECKPOINT="sam2.1_l.pt"

H2OFF_JSONL="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.75-H2Off_part00000_custom_amg.jsonl"
BASE_B512="WGSM/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected/B512"
DENSE_JSONL="$BASE_B512/minival50_prompt_budget_curve_v2_corrected_B512_DenseGrid-128_part00000_custom_amg.jsonl"
UNIFORM_JSONL="$BASE_B512/minival50_prompt_budget_curve_v2_corrected_B512_UniformOnly-128_part00000_custom_amg.jsonl"
ORIGINAL_JSONL="$BASE_B512/minival50_prompt_budget_curve_v2_corrected_B512_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/recall_bbox_area" "$RUN_ROOT/recall_annotation_area"

echo "[1/4] Generate the single H2-off intervention on the frozen 50-image B512 subset"
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_GT" \
  --img-dir "$IMAGE_DIR" \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --variants Hybrid-M32-raw-u0.75-H2Off \
  --total-budget 512 \
  --mode custom_amg \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70 \
  --image-ids-from "$PILOT_IDS" \
  --max-images 50 \
  --save-query-provenance \
  2>&1 | tee "$RUN_ROOT/generation.log"

echo "[2/4] Validate the intervention contract before evaluating recall"
python3 - "$H2OFF_JSONL" "$RUN_ROOT/contract_validation.json" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
records = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
if len(records) != 50:
    raise RuntimeError(f"Expected 50 records, got {len(records)}")
image_ids = [int(record["image"]["id"]) for record in records]
if len(set(image_ids)) != 50:
    raise RuntimeError("H2-off output contains duplicate image IDs")

stage_counts = Counter()
source_counts = Counter()
proposal_count = 0
fallback_count = 0
for record in records:
    settings = record.get("variant_settings") or {}
    if settings.get("disabled_stages") != ["H2"]:
        raise RuntimeError(f"H2-off settings missing in record {record['image']['id']}: {settings}")
    if int(record["input_point_count"]) != 512:
        raise RuntimeError(f"Point budget mismatch: {record['image']['id']}")
    queries = record.get("final_queries") or []
    if len(queries) != 512:
        raise RuntimeError(f"Query provenance mismatch: {record['image']['id']} -> {len(queries)}")
    height = int(record["image"]["height"])
    width = int(record["image"]["width"])
    for query in queries:
        x, y = float(query["x"]), float(query["y"])
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise RuntimeError(f"Out-of-bounds query: image={record['image']['id']} query={query}")
        stage = query.get("source_stage")
        if stage == "H2":
            raise RuntimeError(f"H2 query survived H2-off filtering: image={record['image']['id']}")
        stage_counts[str(stage)] += 1
        source_counts[str(query.get("source"))] += 1
    diagnostic = record.get("budget_diagnostic") or {}
    if int(diagnostic.get("final_shortfall", -1)) != 0:
        raise RuntimeError(f"Budget shortfall: image={record['image']['id']} diagnostic={diagnostic}")
    fallback_count += int(diagnostic.get("exact_budget_fallback_count", 0))
    proposal_count += int(record["output_proposal_count"])

summary = {
    "status": "PASS",
    "variant": "Hybrid-M32-raw-u0.75-H2Off",
    "images": len(records),
    "points_per_image": 512,
    "total_points": 512 * len(records),
    "output_proposals": proposal_count,
    "proposals_per_image": proposal_count / len(records),
    "stage_counts": dict(stage_counts),
    "source_counts": dict(source_counts),
    "exact_budget_fallback_count": fallback_count,
    "h2_query_count": stage_counts.get("H2", 0),
}
destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

COMMON_EVAL=(
  --gt "$EVALUATION_GT"
  --proposal "DenseGrid-B512=$DENSE_JSONL"
  --proposal "Uniform-B512=$UNIFORM_JSONL"
  --proposal "WGSM-Original-B512=$ORIGINAL_JSONL"
  --proposal "WGSM-H2Off-B512=$H2OFF_JSONL"
  --expect-images 4809
  --expect-gt 50672
  --expect-proposal-images "DenseGrid-B512=50"
  --expect-proposal-images "Uniform-B512=50"
  --expect-proposal-images "WGSM-Original-B512=50"
  --expect-proposal-images "WGSM-H2Off-B512=50"
  --evaluation-image-ids-from "$PILOT_IDS"
  --proposal-image-denominator 50
  --proposal-count-scope selected_gt
)

echo "[3/4] Primary supervisor-protocol comparison (GT bbox-area size buckets)"
python3 WGSM/evaluate_minival_proposal_recall.py \
  "${COMMON_EVAL[@]}" \
  --size-area-source bbox \
  --output-dir "$RUN_ROOT/recall_bbox_area" \
  2>&1 | tee "$RUN_ROOT/evaluation_bbox_area.log"

echo "[4/4] Secondary standard LVIS annotation-area comparison"
python3 WGSM/evaluate_minival_proposal_recall.py \
  "${COMMON_EVAL[@]}" \
  --size-area-source annotation \
  --output-dir "$RUN_ROOT/recall_annotation_area" \
  2>&1 | tee "$RUN_ROOT/evaluation_annotation_area.log"

touch "$RUN_ROOT/H2OFF_INTERVENTION_COMPLETE.txt"
echo "PASS: H2-off generation, contract validation, and both evaluations completed"

