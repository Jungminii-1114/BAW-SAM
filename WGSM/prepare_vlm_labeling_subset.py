"""
Prepare a small, variant-balanced COCO-style proposal JSON for VLM labeling smoke tests.

Input:
    Seher-style proposal JSON exported by export_wgsm_sam_proposals_to_seher.py.

Output:
    A smaller COCO-style JSON containing:
      selected_images × selected_variants × top_proposals_per_variant_per_image

The annotation ids are preserved so qwen_label_crops.py output can be joined
back to the full proposal JSON and WGSM provenance.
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


def main():
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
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
        selected_image_ids = sorted(shared)[: args.max_images]

    selected_annotations = []
    selection_counts = defaultdict(int)
    for image_id in selected_image_ids:
        for variant in variants:
            picked = anns_by_variant_image.get((variant, image_id), [])[: args.top_per_variant_image]
            selected_annotations.extend(picked)
            selection_counts[(variant, image_id)] = len(picked)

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
            "top_per_variant_image": args.top_per_variant_image,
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
                "images": len(selected_images),
                "annotations": len(selected_annotations),
                "selection_counts": {
                    f"{variant}/{image_id}": count
                    for (variant, image_id), count in sorted(selection_counts.items())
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


if __name__ == "__main__":
    main()
