#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/nvme1/Jungmin"
cd "$ROOT"

RUN_ROOT="WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_uniform_fraction_refinement_v1"
RUN_NAME="minival50_b512_uniform_fraction_refinement_v1"
PILOT_IDS="WGSM/SAM evaluation/minival_proposal_protocol/minival50_three_method_v1/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
GENERATION_GT="data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
BASE_B512="WGSM/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected/B512"
H2OFF_ROOT="WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_h2off_intervention_v1"

DENSE_JSONL="$BASE_B512/minival50_prompt_budget_curve_v2_corrected_B512_DenseGrid-128_part00000_custom_amg.jsonl"
UNIFORM_JSONL="$BASE_B512/minival50_prompt_budget_curve_v2_corrected_B512_UniformOnly-128_part00000_custom_amg.jsonl"
ORIGINAL_JSONL="$BASE_B512/minival50_prompt_budget_curve_v2_corrected_B512_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"
H2OFF_JSONL="$H2OFF_ROOT/minival50_b512_h2off_intervention_v1_Hybrid-M32-raw-u0.75-H2Off_part00000_custom_amg.jsonl"
U0875_JSONL="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl"
U09375_JSONL="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/recall_bbox_area" "$RUN_ROOT/recall_annotation_area"

echo "[1/4] Generate only the two new B512 uniform-fraction variants"
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_GT" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --variants Hybrid-M32-raw-u0.875,Hybrid-M32-raw-u0.9375 \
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

echo "[2/4] Validate exact budgets and frozen variant settings"
python3 - "$U0875_JSONL" "$U09375_JSONL" "$RUN_ROOT/contract_validation.json" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

specs = [
    (Path(sys.argv[1]), "Hybrid-M32-raw-u0.875", 0.875, 64, 448),
    (Path(sys.argv[2]), "Hybrid-M32-raw-u0.9375", 0.9375, 32, 480),
]
destination = Path(sys.argv[3])
summary = {"status": "PASS", "variants": {}}

for path, name, fraction, expected_weighted, expected_uniform in specs:
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if len(records) != 50 or len({int(r["image"]["id"]) for r in records}) != 50:
        raise RuntimeError(f"{name}: expected 50 unique image records")
    stages, sources = Counter(), Counter()
    proposals = 0
    for record in records:
        settings = record.get("variant_settings") or {}
        if settings.get("disabled_stages") != []:
            raise RuntimeError(f"{name}: stages must remain enabled: {settings}")
        if abs(float(settings.get("uniform_fraction", -1)) - fraction) > 1e-12:
            raise RuntimeError(f"{name}: uniform fraction mismatch: {settings}")
        if int(record["input_point_count"]) != 512:
            raise RuntimeError(f"{name}: point budget mismatch")
        diagnostic = record.get("budget_diagnostic") or {}
        if int(diagnostic.get("weighted_budget", -1)) != expected_weighted:
            raise RuntimeError(f"{name}: weighted budget mismatch: {diagnostic}")
        if int(diagnostic.get("final_shortfall", -1)) != 0:
            raise RuntimeError(f"{name}: final shortfall: {diagnostic}")
        queries = record.get("final_queries") or []
        if len(queries) != 512:
            raise RuntimeError(f"{name}: missing query provenance")
        h, w = int(record["image"]["height"]), int(record["image"]["width"])
        for query in queries:
            x, y = float(query["x"]), float(query["y"])
            if not (0 <= x < w and 0 <= y < h):
                raise RuntimeError(f"{name}: out-of-bounds query")
            stages[str(query.get("source_stage"))] += 1
            sources[str(query.get("source"))] += 1
        proposals += int(record["output_proposal_count"])
    summary["variants"][name] = {
        "images": 50,
        "points_per_image": 512,
        "requested_weighted_budget_per_image": expected_weighted,
        "requested_uniform_budget_per_image": expected_uniform,
        "output_proposals": proposals,
        "proposals_per_image": proposals / 50,
        "stage_counts": dict(stages),
        "source_counts": dict(sources),
    }

destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

COMMON_EVAL=(
  --gt "$EVALUATION_GT"
  --proposal "DenseGrid-B512=$DENSE_JSONL"
  --proposal "Uniform-B512=$UNIFORM_JSONL"
  --proposal "WGSM-u0.75-B512=$ORIGINAL_JSONL"
  --proposal "WGSM-u0.75-H2Off-B512=$H2OFF_JSONL"
  --proposal "WGSM-u0.875-B512=$U0875_JSONL"
  --proposal "WGSM-u0.9375-B512=$U09375_JSONL"
  --expect-images 4809
  --expect-gt 50672
  --expect-proposal-images "DenseGrid-B512=50"
  --expect-proposal-images "Uniform-B512=50"
  --expect-proposal-images "WGSM-u0.75-B512=50"
  --expect-proposal-images "WGSM-u0.75-H2Off-B512=50"
  --expect-proposal-images "WGSM-u0.875-B512=50"
  --expect-proposal-images "WGSM-u0.9375-B512=50"
  --evaluation-image-ids-from "$PILOT_IDS"
  --proposal-image-denominator 50
  --proposal-count-scope selected_gt
)

echo "[3/4] Primary bbox-area comparison"
python3 WGSM/evaluate_minival_proposal_recall.py \
  "${COMMON_EVAL[@]}" \
  --size-area-source bbox \
  --output-dir "$RUN_ROOT/recall_bbox_area" \
  2>&1 | tee "$RUN_ROOT/evaluation_bbox_area.log"

echo "[4/4] Secondary annotation-area comparison"
python3 WGSM/evaluate_minival_proposal_recall.py \
  "${COMMON_EVAL[@]}" \
  --size-area-source annotation \
  --output-dir "$RUN_ROOT/recall_annotation_area" \
  2>&1 | tee "$RUN_ROOT/evaluation_annotation_area.log"

touch "$RUN_ROOT/UNIFORM_FRACTION_REFINEMENT_COMPLETE.txt"
echo "PASS: B512 uniform-fraction refinement completed"

