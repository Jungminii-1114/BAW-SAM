#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/nvme1/Jungmin"
cd "$ROOT"

RUN_ROOT="WGSM/SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1"
RUN_NAME="minival500_b512_uniform_fraction_confirmatory_v1"
GENERATION_GT="data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
PILOT_IDS="WGSM/SAM evaluation/minival_proposal_protocol/minival50_three_method_v1/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
SELECTOR="$RUN_ROOT/heldout_500_official_minival_image_ids.jsonl"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/recall_bbox_area" "$RUN_ROOT/recall_annotation_area"

echo "[1/5] Freeze 500 official-minival images disjoint from the 50-image pilot"
python3 - "$EVALUATION_GT" "$PILOT_IDS" "$SELECTOR" "$RUN_ROOT/heldout_500_selection_summary.json" <<'PY'
import json
import random
import sys
from pathlib import Path

gt_path, pilot_path, selector_path, summary_path = map(Path, sys.argv[1:])
gt = json.load(gt_path.open(encoding="utf-8"))
pilot_ids = {
    int(json.loads(line)["image"]["id"])
    for line in pilot_path.open(encoding="utf-8")
    if line.strip()
}
official = sorted(
    gt["images"],
    key=lambda image: str(image.get("file_name") or f"{int(image['id']):012d}.jpg"),
)
eligible = [image for image in official if int(image["id"]) not in pilot_ids]
selection_seed = 20260804
selected = random.Random(selection_seed).sample(eligible, 500)
# Generation order is deterministic and independent of the random draw order.
selected.sort(key=lambda image: str(image.get("file_name") or f"{int(image['id']):012d}.jpg"))
if len(selected) != 500:
    raise RuntimeError(f"Expected 500 held-out images, got {len(selected)}")
selected_ids = [int(image["id"]) for image in selected]
if pilot_ids & set(selected_ids):
    raise RuntimeError("Held-out selector overlaps the 50-image pilot")

with selector_path.open("w", encoding="utf-8") as handle:
    for image in selected:
        image_id = int(image["id"])
        file_name = image.get("file_name") or f"{image_id:012d}.jpg"
        handle.write(json.dumps({"image": {"id": image_id, "file_name": file_name}}) + "\n")

summary = {
    "selection": "fixed-seed random sample of 500 official LVIS minival images after excluding pilot IDs",
    "selection_seed": selection_seed,
    "official_image_count": len(official),
    "pilot_id_count": len(pilot_ids),
    "selected_image_count": len(selected_ids),
    "pilot_overlap_count": len(pilot_ids & set(selected_ids)),
    "first_ids": selected_ids[:10],
    "last_ids": selected_ids[-10:],
}
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

echo "[2/5] Generate four frozen B512 policies on the held-out 500 images"
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_GT" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.75,Hybrid-M32-raw-u0.875,Hybrid-M32-raw-u0.9375 \
  --total-budget 512 \
  --mode custom_amg \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70 \
  --image-ids-from "$SELECTOR" \
  --max-images 500 \
  --save-query-provenance \
  2>&1 | tee "$RUN_ROOT/generation.log"

UNIFORM="$RUN_ROOT/${RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl"
U075="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"
U0875="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl"
U09375="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"

echo "[3/5] Validate 500 records and exact B512 allocation contracts"
python3 - "$UNIFORM" "$U075" "$U0875" "$U09375" "$RUN_ROOT/contract_validation.json" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

specs = [
    (Path(sys.argv[1]), "Uniform-B512", 0, 512),
    (Path(sys.argv[2]), "WGSM-u0.75-B512", 128, 384),
    (Path(sys.argv[3]), "WGSM-u0.875-B512", 64, 448),
    (Path(sys.argv[4]), "WGSM-u0.9375-B512", 32, 480),
]
destination = Path(sys.argv[5])
summary = {"status": "PASS", "variants": {}}

for path, name, weighted_budget, nominal_uniform_budget in specs:
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    image_ids = [int(record["image"]["id"]) for record in records]
    if len(records) != 500 or len(set(image_ids)) != 500:
        raise RuntimeError(f"{name}: expected 500 unique records, got {len(records)}/{len(set(image_ids))}")
    stages, sources = Counter(), Counter()
    proposals = fallback = 0
    for record in records:
        if int(record["input_point_count"]) != 512:
            raise RuntimeError(f"{name}: input point mismatch")
        diagnostic = record.get("budget_diagnostic") or {}
        if int(diagnostic.get("weighted_budget", -1)) != weighted_budget:
            raise RuntimeError(f"{name}: weighted budget mismatch: {diagnostic}")
        if int(diagnostic.get("final_shortfall", -1)) != 0:
            raise RuntimeError(f"{name}: final shortfall: {diagnostic}")
        queries = record.get("final_queries") or []
        if len(queries) != 512:
            raise RuntimeError(f"{name}: query provenance mismatch")
        h, w = int(record["image"]["height"]), int(record["image"]["width"])
        for query in queries:
            x, y = float(query["x"]), float(query["y"])
            if not (0 <= x < w and 0 <= y < h):
                raise RuntimeError(f"{name}: out-of-bounds query")
            stages[str(query.get("source_stage"))] += 1
            sources[str(query.get("source"))] += 1
        proposals += int(record["output_proposal_count"])
        fallback += int(diagnostic.get("exact_budget_fallback_count", 0))
    summary["variants"][name] = {
        "images": 500,
        "points_per_image": 512,
        "weighted_budget_per_image": weighted_budget,
        "nominal_uniform_budget_per_image": nominal_uniform_budget,
        "output_proposals": proposals,
        "proposals_per_image": proposals / 500,
        "exact_budget_fallback_count": fallback,
        "stage_counts": dict(stages),
        "source_counts": dict(sources),
    }

destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

COMMON_EVAL=(
  --gt "$EVALUATION_GT"
  --proposal "Uniform-B512=$UNIFORM"
  --proposal "WGSM-u0.75-B512=$U075"
  --proposal "WGSM-u0.875-B512=$U0875"
  --proposal "WGSM-u0.9375-B512=$U09375"
  --expect-images 4809
  --expect-gt 50672
  --expect-proposal-images "Uniform-B512=500"
  --expect-proposal-images "WGSM-u0.75-B512=500"
  --expect-proposal-images "WGSM-u0.875-B512=500"
  --expect-proposal-images "WGSM-u0.9375-B512=500"
  --evaluation-image-ids-from "$SELECTOR"
  --proposal-image-denominator 500
  --proposal-count-scope selected_gt
)

echo "[4/5] Primary supervisor bbox-area evaluation"
python3 WGSM/evaluate_minival_proposal_recall.py \
  "${COMMON_EVAL[@]}" \
  --size-area-source bbox \
  --output-dir "$RUN_ROOT/recall_bbox_area" \
  2>&1 | tee "$RUN_ROOT/evaluation_bbox_area.log"

echo "[5/5] Secondary annotation-area evaluation"
python3 WGSM/evaluate_minival_proposal_recall.py \
  "${COMMON_EVAL[@]}" \
  --size-area-source annotation \
  --output-dir "$RUN_ROOT/recall_annotation_area" \
  2>&1 | tee "$RUN_ROOT/evaluation_annotation_area.log"

touch "$RUN_ROOT/MINIVAL500_B512_CONFIRMATORY_COMPLETE.txt"
echo "PASS: held-out 500-image B512 confirmatory experiment completed"
