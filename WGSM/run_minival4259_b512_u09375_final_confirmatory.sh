#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/nvme1/Jungmin"
cd "$ROOT"

RUN_ROOT="WGSM/SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1"
RUN_NAME="minival4259_b512_u09375_final_v1"
GENERATION_GT="data/annotations/lvis_v1_minival.json"
EVALUATION_GT="/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json"
PILOT_ROOT="WGSM/SAM evaluation/minival_proposal_protocol"
PILOT_IDS="$PILOT_ROOT/minival50_three_method_v1/minival50_three_method_v1_Production-Uniform-AMG_part00000_custom_amg.jsonl"
CONFIRM_IDS="$PILOT_ROOT/minival500_b512_uniform_fraction_confirmatory_v1/heldout_500_official_minival_image_ids.jsonl"
SELECTOR="$RUN_ROOT/heldout_4259_official_minival_image_ids.jsonl"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/recall_remaining_bbox_area" \
  "$RUN_ROOT/recall_remaining_annotation_area" "$RUN_ROOT/recall_full_bbox_area" \
  "$RUN_ROOT/recall_full_annotation_area"

echo "[1/7] Freeze the remaining 4,259 official-minival images"
python3 - "$EVALUATION_GT" "$PILOT_IDS" "$CONFIRM_IDS" "$SELECTOR" "$RUN_ROOT/selection_summary.json" <<'PY'
import json, sys
from pathlib import Path

gt_path, pilot_path, confirm_path, selector_path, summary_path = map(Path, sys.argv[1:])
gt = json.load(gt_path.open(encoding="utf-8"))
official = {int(image["id"]): image for image in gt["images"]}

def ids_from_jsonl(path):
    ids = set()
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record.get("image"), dict):
            ids.add(int(record["image"]["id"]))
    return ids

pilot = ids_from_jsonl(pilot_path) & set(official)
confirm = ids_from_jsonl(confirm_path) & set(official)
if len(pilot) != 50 or len(confirm) != 500 or pilot & confirm:
    raise RuntimeError(
        f"Split contract failed: pilot={len(pilot)}, confirm={len(confirm)}, overlap={len(pilot & confirm)}"
    )
remaining = set(official) - pilot - confirm
if len(remaining) != 4259:
    raise RuntimeError(f"Expected 4,259 remaining official images, got {len(remaining)}")
selected = sorted(remaining, key=lambda image_id: str(official[image_id].get("file_name") or f"{image_id:012d}.jpg"))
with selector_path.open("w", encoding="utf-8") as handle:
    for image_id in selected:
        image = official[image_id]
        handle.write(json.dumps({"image": {"id": image_id, "file_name": image.get("file_name") or f"{image_id:012d}.jpg"}}) + "\n")
summary = {
    "official_images": len(official), "pilot": len(pilot), "confirmatory": len(confirm),
    "remaining": len(selected), "all_pairwise_disjoint": True,
}
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

echo "[2/7] Generate Uniform and u0.9375 at the frozen B512 setting"
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$GENERATION_GT" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --output-dir "$RUN_ROOT" \
  --run-name "$RUN_NAME" \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.9375 \
  --total-budget 512 \
  --mode custom_amg \
  --points-batch-size 64 \
  --crop-n-layers 0 \
  --pred-iou-thresh 0.50 \
  --stability-thresh 0.75 \
  --gen-nms-thresh 0.70 \
  --within-crop-iou 0.70 \
  --image-ids-from "$SELECTOR" \
  --max-images 4259 \
  --save-query-provenance \
  2>&1 | tee "$RUN_ROOT/generation.log"

UNIFORM="$RUN_ROOT/${RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl"
U09375="$RUN_ROOT/${RUN_NAME}_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"

echo "[3/7] Validate generation contracts"
python3 - "$UNIFORM" "$U09375" "$RUN_ROOT/contract_validation.json" <<'PY'
import json, sys
from pathlib import Path

paths = [(Path(sys.argv[1]), "Uniform-B512", 0), (Path(sys.argv[2]), "WGSM-u0.9375-B512", 32)]
out = Path(sys.argv[3])
summary = {"status": "PASS", "variants": {}}
for path, name, weighted_budget in paths:
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    ids = [int(record["image"]["id"]) for record in records]
    if len(records) != 4259 or len(set(ids)) != 4259:
        raise RuntimeError(f"{name}: expected 4,259 unique records, got {len(records)}/{len(set(ids))}")
    proposals = fallbacks = 0
    for record in records:
        diagnostic = record.get("budget_diagnostic") or {}
        if int(record["input_point_count"]) != 512 or len(record.get("final_queries") or []) != 512:
            raise RuntimeError(f"{name}: B512/provenance contract failed")
        if int(diagnostic.get("weighted_budget", -1)) != weighted_budget:
            raise RuntimeError(f"{name}: weighted budget mismatch")
        if int(diagnostic.get("final_shortfall", -1)) != 0:
            raise RuntimeError(f"{name}: final shortfall")
        proposals += int(record["output_proposal_count"])
        fallbacks += int(diagnostic.get("exact_budget_fallback_count", 0))
    summary["variants"][name] = {
        "images": 4259, "points_per_image": 512, "weighted_budget": weighted_budget,
        "proposals": proposals, "proposals_per_image": proposals / 4259,
        "exact_budget_fallback_count": fallbacks,
    }
out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

evaluate_pair () {
  local area="$1" output="$2" selector="$3" denominator="$4"
  shift 4
  local selection_args=()
  if [[ -n "$selector" ]]; then
    selection_args=(--evaluation-image-ids-from "$selector")
  fi
  python3 WGSM/evaluate_minival_proposal_recall.py \
    --gt "$EVALUATION_GT" "$@" \
    --expect-images 4809 --expect-gt 50672 \
    "${selection_args[@]}" \
    --proposal-image-denominator "$denominator" \
    --proposal-count-scope selected_gt \
    --size-area-source "$area" --output-dir "$output"
}

echo "[4/7] Evaluate the untouched 4,259-image final split (bbox area)"
evaluate_pair bbox "$RUN_ROOT/recall_remaining_bbox_area" "$SELECTOR" 4259 \
  --proposal "Uniform-B512=$UNIFORM" --proposal "WGSM-u0.9375-B512=$U09375" \
  2>&1 | tee "$RUN_ROOT/evaluation_remaining_bbox.log"

echo "[5/7] Evaluate the untouched 4,259-image final split (annotation area)"
evaluate_pair annotation "$RUN_ROOT/recall_remaining_annotation_area" "$SELECTOR" 4259 \
  --proposal "Uniform-B512=$UNIFORM" --proposal "WGSM-u0.9375-B512=$U09375" \
  2>&1 | tee "$RUN_ROOT/evaluation_remaining_annotation.log"

PILOT_UNIFORM="$PILOT_ROOT/minival50_prompt_budget_curve_v2_corrected/B512/minival50_prompt_budget_curve_v2_corrected_B512_UniformOnly-128_part00000_custom_amg.jsonl"
PILOT_U09375="$PILOT_ROOT/minival50_b512_uniform_fraction_refinement_v1/minival50_b512_uniform_fraction_refinement_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"
CONFIRM_ROOT="$PILOT_ROOT/minival500_b512_uniform_fraction_confirmatory_v1"
CONFIRM_UNIFORM="$CONFIRM_ROOT/minival500_b512_uniform_fraction_confirmatory_v1_UniformOnly-128_part00000_custom_amg.jsonl"
CONFIRM_U09375="$CONFIRM_ROOT/minival500_b512_uniform_fraction_confirmatory_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl"

echo "[6/7] Evaluate the combined official 4,809-image set (bbox area)"
evaluate_pair bbox "$RUN_ROOT/recall_full_bbox_area" "" 4809 \
  --proposal "Uniform-B512=$PILOT_UNIFORM" --proposal "Uniform-B512=$CONFIRM_UNIFORM" --proposal "Uniform-B512=$UNIFORM" \
  --proposal "WGSM-u0.9375-B512=$PILOT_U09375" --proposal "WGSM-u0.9375-B512=$CONFIRM_U09375" --proposal "WGSM-u0.9375-B512=$U09375" \
  2>&1 | tee "$RUN_ROOT/evaluation_full_bbox.log"

echo "[7/7] Evaluate the combined official 4,809-image set (annotation area)"
evaluate_pair annotation "$RUN_ROOT/recall_full_annotation_area" "" 4809 \
  --proposal "Uniform-B512=$PILOT_UNIFORM" --proposal "Uniform-B512=$CONFIRM_UNIFORM" --proposal "Uniform-B512=$UNIFORM" \
  --proposal "WGSM-u0.9375-B512=$PILOT_U09375" --proposal "WGSM-u0.9375-B512=$CONFIRM_U09375" --proposal "WGSM-u0.9375-B512=$U09375" \
  2>&1 | tee "$RUN_ROOT/evaluation_full_annotation.log"

touch "$RUN_ROOT/MINIVAL4259_B512_U09375_FINAL_COMPLETE.txt"
echo "PASS: disjoint 4,259-image final confirmation and combined 4,809-image evaluation completed"
