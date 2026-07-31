"""
Prepare a small, variant-balanced COCO-style proposal JSON for VLM labeling smoke tests.

Input:
    Seher-style proposal JSON exported by export_wgsm_sam_proposals_to_seher.py.

Output:
    A smaller COCO-style JSON containing:
      selected_images × selected_variants × top_proposals_per_variant_per_image

The annotation ids are preserved so qwen_label_crops.py output can be joined
back to the full proposal JSON and WGSM provenance.

Selection modes:
    top_score:
        Original behavior.  For each image/variant, choose top-K proposals by
        SAM/proposal score.  This is simple but biased toward easy, high-score
        proposals and can under-sample WGSM weighted branches.

    stage_balanced:
        For each image/variant, choose a requested number of proposals from
        source/stage buckets such as uniform, H1, H2, H3.  This is intended for
        VLM smoke tests that ask whether WGSM-weighted proposals are actually
        labelable by the VLM.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    THIS_DIR
    / "SAM evaluation/phase12_seher_proposal_export/wgsm_sam_100img_core4_proposals_seher_style.json"
)
DEFAULT_OUTPUT = (
    THIS_DIR
    / "SAM evaluation/phase13_vlm_labeling_smoke/core4_5img_top5_vlm_input.json"
)
DEFAULT_VARIANTS = [
    "DenseGrid-128",
    "Hybrid-M32-rank_percentile",
    "Hybrid-M32-rank_percentile-u0.75",
    "Hybrid-M32-raw-u0.75",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a variant-balanced VLM labeling smoke subset."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated variant list.",
    )
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--top-per-variant-image", type=int, default=5)
    parser.add_argument(
        "--selection-mode",
        choices=["top_score", "stage_balanced"],
        default="top_score",
        help="Proposal selection strategy.",
    )
    parser.add_argument(
        "--stage-targets",
        default="uniform:2,H1:1,H2:1,H3:2",
        help=(
            "For --selection-mode stage_balanced, comma-separated bucket targets, "
            "e.g. 'uniform:2,H1:1,H2:1,H3:2'."
        ),
    )
    parser.add_argument(
        "--require-stage-targets",
        action="store_true",
        help=(
            "For stage_balanced mode, select only image/variant pairs that can "
            "satisfy all requested bucket targets."
        ),
    )
    parser.add_argument(
        "--image-ids",
        default=None,
        help="Optional comma-separated image ids. If omitted, choose first max-images shared images.",
    )
    return parser.parse_args()


def resolve_path(path_like):
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def parse_stage_targets(text):
    targets = {}
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"Invalid stage target '{chunk}'. Expected name:count.")
        key, value = chunk.split(":", 1)
        key = key.strip()
        count = int(value.strip())
        if count < 0:
            raise ValueError(f"Invalid negative target for {key}: {count}")
        if key:
            targets[key] = count
    if not targets:
        raise ValueError("At least one stage target is required.")
    return targets


def stage_bucket(ann):
    stage = ann.get("source_stage")
    if stage in {"H1", "H2", "H3"}:
        return stage
    source = ann.get("source")
    if source:
        return str(source)
    return "none"


def can_satisfy_targets(anns, targets):
    counts = defaultdict(int)
    for ann in anns:
        counts[stage_bucket(ann)] += 1
    return all(counts.get(bucket, 0) >= target for bucket, target in targets.items())


def pick_top_score(anns, limit):
    return list(anns[:limit])


def pick_stage_balanced(anns, targets):
    by_bucket = defaultdict(list)
    for ann in anns:
        by_bucket[stage_bucket(ann)].append(ann)

    picked = []
    used_ids = set()
    bucket_counts = {}
    bucket_shortfalls = {}

    for bucket, target in targets.items():
        candidates = by_bucket.get(bucket, [])
        selected = candidates[:target]
        picked.extend(selected)
        used_ids.update(ann["id"] for ann in selected)
        bucket_counts[bucket] = len(selected)
        bucket_shortfalls[bucket] = max(0, target - len(selected))

    # If a bucket is short, fill from remaining proposals by score.  This keeps
    # the per-image proposal count stable while recording the target shortfall.
    total_target = sum(targets.values())
    if len(picked) < total_target:
        for ann in anns:
            if ann["id"] in used_ids:
                continue
            picked.append(ann)
            used_ids.add(ann["id"])
            if len(picked) >= total_target:
                break

    return picked, bucket_counts, bucket_shortfalls


def main():
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    stage_targets = parse_stage_targets(args.stage_targets)
    data = json.load(open(input_path, "r", encoding="utf-8"))

    anns_by_variant_image = defaultdict(list)
    for ann in data["annotations"]:
        variant = ann.get("variant")
        if variant not in variants:
            continue
        anns_by_variant_image[(variant, ann["image_id"])].append(ann)

    for key in anns_by_variant_image:
        anns_by_variant_image[key].sort(key=lambda a: float(a.get("score", 0.0)), reverse=True)

    if args.image_ids:
        selected_image_ids = [int(x) for x in args.image_ids.split(",") if x.strip()]
    else:
        image_ids_by_variant = []
        for variant in variants:
            image_ids = {image_id for (v, image_id) in anns_by_variant_image if v == variant}
            image_ids_by_variant.append(image_ids)
        shared = set.intersection(*image_ids_by_variant)
        selected_image_ids = []
        for image_id in sorted(shared):
            if args.selection_mode == "stage_balanced" and args.require_stage_targets:
                ok = True
                for variant in variants:
                    anns = anns_by_variant_image.get((variant, image_id), [])
                    if not can_satisfy_targets(anns, stage_targets):
                        ok = False
                        break
                if not ok:
                    continue
            selected_image_ids.append(image_id)
            if len(selected_image_ids) >= args.max_images:
                break

    selected_annotations = []
    selection_counts = defaultdict(int)
    selection_bucket_counts = defaultdict(dict)
    selection_bucket_shortfalls = defaultdict(dict)
    for image_id in selected_image_ids:
        for variant in variants:
            anns = anns_by_variant_image.get((variant, image_id), [])
            if args.selection_mode == "stage_balanced":
                picked, bucket_counts, bucket_shortfalls = pick_stage_balanced(
                    anns, stage_targets
                )
                selection_bucket_counts[(variant, image_id)] = bucket_counts
                selection_bucket_shortfalls[(variant, image_id)] = bucket_shortfalls
            else:
                picked = pick_top_score(anns, args.top_per_variant_image)
                bucket_counts = defaultdict(int)
                for ann in picked:
                    bucket_counts[stage_bucket(ann)] += 1
                selection_bucket_counts[(variant, image_id)] = dict(bucket_counts)
                selection_bucket_shortfalls[(variant, image_id)] = {}
            selected_annotations.extend(picked)
            selection_counts[(variant, image_id)] = len(picked)

    selected_bucket_total = defaultdict(int)
    for ann in selected_annotations:
        selected_bucket_total[stage_bucket(ann)] += 1

    selected_image_id_set = {ann["image_id"] for ann in selected_annotations}
    selected_images = [img for img in data["images"] if img["id"] in selected_image_id_set]

    subset = {
        **data,
        "info": {
            **data.get("info", {}),
            "description": "Variant-balanced VLM labeling smoke subset",
            "source_proposal_json": str(input_path),
            "selected_variants": variants,
            "selected_image_ids": selected_image_ids,
            "selection_mode": args.selection_mode,
            "top_per_variant_image": args.top_per_variant_image,
            "stage_targets": stage_targets if args.selection_mode == "stage_balanced" else None,
            "require_stage_targets": args.require_stage_targets,
            "annotation_ids_preserved": True,
        },
        "images": selected_images,
        "annotations": selected_annotations,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2, ensure_ascii=False)

    summary_path = output_path.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input": str(input_path),
                "output": str(output_path),
                "variants": variants,
                "selected_image_ids": selected_image_ids,
                "selection_mode": args.selection_mode,
                "top_per_variant_image": args.top_per_variant_image,
                "stage_targets": stage_targets if args.selection_mode == "stage_balanced" else None,
                "require_stage_targets": args.require_stage_targets,
                "images": len(selected_images),
                "annotations": len(selected_annotations),
                "selected_bucket_total": dict(sorted(selected_bucket_total.items())),
                "selection_counts": {
                    f"{variant}/{image_id}": count
                    for (variant, image_id), count in sorted(selection_counts.items())
                },
                "selection_bucket_counts": {
                    f"{variant}/{image_id}": counts
                    for (variant, image_id), counts in sorted(selection_bucket_counts.items())
                },
                "selection_bucket_shortfalls": {
                    f"{variant}/{image_id}": counts
                    for (variant, image_id), counts in sorted(selection_bucket_shortfalls.items())
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("saved subset:", output_path)
    print("saved summary:", summary_path)
    print("images:", len(selected_images))
    print("annotations:", len(selected_annotations))
    print("variants:", variants)
    print("image_ids:", selected_image_ids)
    print("selection_mode:", args.selection_mode)
    print("selected_bucket_total:", dict(sorted(selected_bucket_total.items())))


if __name__ == "__main__":
    main()
