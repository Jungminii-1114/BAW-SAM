"""
Export saved WGSM/SAM point-prompt results to a Seher/SAM-OED-style proposal JSON.

This is an adapter, not a new SAM runner. It reuses existing run folders produced
by evaluate_budget_controller_with_sam.py:

    <run-dir>/<variant>/<image_stem>/masks.npz
    <run-dir>/<variant>/<image_stem>/smoke_report.json

For each case, it:

1. Loads raw SAM masks/scores from masks.npz.
2. Re-applies Postprocessor(PostprocessConfig()).
3. Converts each kept mask to a bbox proposal.
4. Preserves query provenance from smoke_report["final_queries"] via kept_indices.
5. Writes a COCO-like proposal JSON compatible with Seher-style proposal tooling.

The output intentionally keeps category_id=1 / category="object" because this is
still class-agnostic object proposal generation, not open-vocabulary detection.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(THIS_DIR))

from config import PostprocessConfig
from postprocess import Postprocessor


DEFAULT_RUN_DIRS = [
    THIS_DIR / "SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1",
    THIS_DIR / "SAM evaluation/phase12_rank_u075_ablation/run_100img_rank_percentile_u075_v1",
    THIS_DIR / "SAM evaluation/phase12_densegrid_baseline/run_100img_densegrid128_v1",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export WGSM/SAM saved masks to Seher-style class-agnostic proposal JSON."
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        default=None,
        help=(
            "Run directory to export. Can be passed multiple times. "
            "Defaults to Phase10 + Phase12A + Phase12B 100-image runs."
        ),
    )
    parser.add_argument(
        "--variants",
        default=None,
        help="Optional comma-separated variant allowlist.",
    )
    parser.add_argument(
        "--img-dir",
        default=str(ROOT / "data/val2017"),
        help="Image directory used to populate COCO image entries and optional shape fallback.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(THIS_DIR / "SAM evaluation/phase12_seher_proposal_export"),
        help="Output directory.",
    )
    parser.add_argument(
        "--output-name",
        default="wgsm_sam_100img_proposals_seher_style.json",
        help="Output JSON filename.",
    )
    parser.add_argument(
        "--skip-existing-variant-image",
        action="store_true",
        help=(
            "If duplicate variant/image cases are found across run dirs, keep the first "
            "and skip later duplicates. Default is to raise an error."
        ),
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional quick-test limit on number of variant/image cases to export.",
    )
    return parser.parse_args()


def resolve_path(path_like):
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def coco_skeleton(run_dirs, variants):
    return {
        "info": {
            "description": "WGSM/SAM class-agnostic mask proposals exported in Seher-style COCO format",
            "date_created": time.strftime("%Y/%m/%d"),
            "source_run_dirs": [str(p) for p in run_dirs],
            "variants": sorted(variants),
            "postprocess": asdict(PostprocessConfig()),
            "note": (
                "category_id is fixed to 1 ('object'); labels are not predicted. "
                "Extra provenance fields are non-COCO metadata for analysis."
            ),
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "object", "supercategory": "object"}],
    }


def image_entry(image_id, file_name, h, w):
    return {"id": int(image_id), "file_name": file_name, "height": int(h), "width": int(w)}


def bbox_xywh_from_mask(mask):
    ys, xs = np.where(mask.astype(bool))
    if xs.size == 0 or ys.size == 0:
        return None
    x1 = int(xs.min())
    x2 = int(xs.max())
    y1 = int(ys.min())
    y2 = int(ys.max())
    return [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]


def mask_fill_ratio(mask, bbox):
    _, _, bw, bh = bbox
    bbox_area = max(float(bw * bh), 1.0)
    mask_area = float(mask.astype(bool).sum())
    return mask_area / bbox_area, mask_area


def collect_cases(run_dirs, variant_allowlist, skip_existing):
    cases = []
    seen = set()

    for run_dir in run_dirs:
        for mask_path in sorted(run_dir.glob("*/*/masks.npz")):
            variant = mask_path.parent.parent.name
            image_stem = mask_path.parent.name
            if variant_allowlist is not None and variant not in variant_allowlist:
                continue

            key = (variant, image_stem)
            if key in seen:
                if skip_existing:
                    continue
                raise RuntimeError(
                    f"Duplicate variant/image case found: {variant}/{image_stem}. "
                    "Use --skip-existing-variant-image to keep the first."
                )
            seen.add(key)

            smoke_path = mask_path.parent / "smoke_report.json"
            if not smoke_path.exists():
                raise RuntimeError(f"Missing smoke_report.json for {mask_path}")

            cases.append(
                {
                    "run_dir": run_dir,
                    "variant": variant,
                    "image_stem": image_stem,
                    "mask_path": mask_path,
                    "smoke_path": smoke_path,
                }
            )

    return cases


def load_image_shape_from_smoke_or_disk(smoke, img_dir):
    if "img_shape" in smoke and len(smoke["img_shape"]) >= 2:
        h, w = smoke["img_shape"][:2]
        return int(h), int(w)

    image_path = Path(smoke.get("image_path", ""))
    if not image_path.exists():
        image_path = img_dir / smoke["image"]
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Could not infer image shape for {smoke.get('image')}")
    h, w = img.shape[:2]
    return h, w


def main():
    args = parse_args()
    run_dirs = [resolve_path(p) for p in (args.run_dir or DEFAULT_RUN_DIRS)]
    img_dir = resolve_path(args.img_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / args.output_name

    variant_allowlist = None
    if args.variants:
        variant_allowlist = {v.strip() for v in args.variants.split(",") if v.strip()}

    cases = collect_cases(
        run_dirs=run_dirs,
        variant_allowlist=variant_allowlist,
        skip_existing=args.skip_existing_variant_image,
    )
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    if not cases:
        raise RuntimeError("No masks.npz cases found for export.")

    variants = {case["variant"] for case in cases}
    coco = coco_skeleton(run_dirs, variants)
    pp = Postprocessor(PostprocessConfig())

    image_keys_seen = set()
    ann_id = 1
    exported_cases = []
    skipped_empty = []

    for case_idx, case in enumerate(cases, start=1):
        print(
            f"[{case_idx}/{len(cases)}] {case['variant']} / {case['image_stem']}",
            flush=True,
        )
        with case["smoke_path"].open("r", encoding="utf-8") as f:
            smoke = json.load(f)

        image_stem = case["image_stem"]
        image_id = int(image_stem)
        image_name = smoke.get("image", f"{image_stem}.jpg")
        h, w = load_image_shape_from_smoke_or_disk(smoke, img_dir)

        if image_id not in image_keys_seen:
            coco["images"].append(image_entry(image_id, image_name, h, w))
            image_keys_seen.add(image_id)

        data = np.load(case["mask_path"])
        masks = data["masks"]
        scores = data["scores"]
        result = pp.apply(masks, scores, (h, w))

        final_queries = smoke.get("final_queries", [])
        if final_queries and len(final_queries) != masks.shape[0]:
            raise RuntimeError(
                f"final_queries length mismatch for {case['mask_path']}: "
                f"{len(final_queries)} vs masks {masks.shape[0]}"
            )

        n_exported = 0
        for local_idx, (mask, score, original_idx) in enumerate(
            zip(result.masks, result.scores, result.kept_indices)
        ):
            bbox = bbox_xywh_from_mask(mask)
            if bbox is None:
                skipped_empty.append(
                    {
                        "variant": case["variant"],
                        "image_stem": image_stem,
                        "original_mask_index": int(original_idx),
                    }
                )
                continue

            fill_ratio, mask_area = mask_fill_ratio(mask, bbox)
            rel_area = mask_area / max(float(h * w), 1.0)
            query = final_queries[int(original_idx)] if final_queries else {}

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [round(float(v), 2) for v in bbox],
                    "area": round(float(mask_area), 2),
                    "score": round(float(score), 6),
                    "fill_ratio": round(float(fill_ratio), 6),
                    "rel_area": round(float(rel_area), 8),
                    "segmentation": [],
                    "iscrowd": 0,
                    "variant": case["variant"],
                    "run_dir": str(case["run_dir"]),
                    "proposal_index": int(local_idx),
                    "original_mask_index": int(original_idx),
                    "query_index": query.get("query_index", int(original_idx)),
                    "query_x": query.get("x"),
                    "query_y": query.get("y"),
                    "source": query.get("source"),
                    "source_stage": query.get("source_stage"),
                    "region_id": query.get("region_id"),
                    "query_quality": query.get("quality"),
                    "query_metadata": query.get("metadata", {}),
                }
            )
            ann_id += 1
            n_exported += 1

        exported_cases.append(
            {
                "variant": case["variant"],
                "image_stem": image_stem,
                "masks_before": int(masks.shape[0]),
                "masks_after_postprocess": int(result.masks.shape[0]),
                "annotations_exported": int(n_exported),
                "postprocess": asdict(result.diagnostics),
            }
        )

    summary_path = output_dir / output_path.with_suffix(".summary.json").name
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "output_path": str(output_path),
                "run_dirs": [str(p) for p in run_dirs],
                "num_images": len(coco["images"]),
                "num_annotations": len(coco["annotations"]),
                "num_cases": len(exported_cases),
                "variants": sorted(variants),
                "cases": exported_cases,
                "skipped_empty": skipped_empty,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("saved proposals:", output_path)
    print("saved summary:", summary_path)
    print("images:", len(coco["images"]))
    print("annotations:", len(coco["annotations"]))
    print("cases:", len(exported_cases))
    print("variants:")
    for variant in sorted(variants):
        count = sum(1 for c in exported_cases if c["variant"] == variant)
        anns = sum(c["annotations_exported"] for c in exported_cases if c["variant"] == variant)
        print(" ", variant, "cases=", count, "annotations=", anns)


if __name__ == "__main__":
    main()
