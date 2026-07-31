"""
Phase 9 — LVIS size-stratified recall evaluation for a saved SAM run.

This script reuses an existing run directory produced by
evaluate_budget_controller_with_sam.py, e.g.

    WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/

For every <variant>/<image_stem>/masks.npz case, it:

1. Loads raw SAM masks and scores.
2. Re-applies the current Postprocessor(PostprocessConfig()).
3. Loads LVIS GT masks.
4. Buckets GT masks by decoded mask area:
      small:  area < 32^2
      medium: 32^2 <= area < 96^2
      large:  area >= 96^2
5. Computes class-agnostic recall per image × variant × size bucket.
6. Aggregates both macro and micro summaries per variant × size bucket.

Why both macro and micro?
LVIS has large per-image GT-count variance. A dense image such as 2157 can
dominate GT-pooled micro averages. Macro keeps each image closer to one vote,
while micro reflects object-instance-weighted performance. Phase 8 already
showed that these two views can disagree, so Phase 9 intentionally reports both.
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(THIS_DIR))

from config import PostprocessConfig
from postprocess import Postprocessor


SIZE_BUCKETS = ("small", "medium", "large")
THRESHOLDS = np.arange(0.50, 0.951, 0.05)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate postprocessed SAM masks against LVIS GT masks by GT object size."
    )
    parser.add_argument(
        "--run-dir",
        default=str(THIS_DIR / "SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1"),
        help="Run directory containing <variant>/<image_stem>/masks.npz",
    )
    parser.add_argument(
        "--ann",
        default=str(ROOT / "data/annotations/lvis_v1_val.json"),
        help="LVIS annotation JSON path",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to <run-dir>/lvis_metrics",
    )
    parser.add_argument(
        "--include-empty-size-rows",
        action="store_true",
        help=(
            "Write image×variant×size rows even when that image has zero GT "
            "objects in the size bucket. Default: skip empty buckets."
        ),
    )
    return parser.parse_args()


def resolve_path(path_like, base=Path.cwd()):
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def decode_lvis_ann(ann, h, w):
    seg = ann["segmentation"]

    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg.get("counts"), list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg

    return mask_utils.decode(rle).astype(bool)


def size_bucket_from_area(area):
    if area < 32**2:
        return "small"
    if area < 96**2:
        return "medium"
    return "large"


def mask_iou(mask_a, mask_b):
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union > 0 else 0.0


def compute_best_ious(pred_masks, gt_masks):
    best_ious = []
    for gt in gt_masks:
        if pred_masks.shape[0] == 0:
            best_ious.append(0.0)
        else:
            best_ious.append(max(mask_iou(pred, gt) for pred in pred_masks))
    return best_ious


def metric_from_best_ious(best_ious):
    gt_count = len(best_ious)
    if gt_count == 0:
        return {
            "gt_count": 0,
            "hit_50": 0,
            "hit_75": 0,
            "hits_by_threshold": {f"{t:.2f}": 0 for t in THRESHOLDS},
            "recall_50": 0.0,
            "recall_75": 0.0,
            "mean_recall_50_95": 0.0,
            "max_iou_mean": 0.0,
            "max_iou_max": 0.0,
        }

    hits_by_threshold = {
        f"{threshold:.2f}": int(sum(iou >= threshold for iou in best_ious))
        for threshold in THRESHOLDS
    }
    recalls = [hits_by_threshold[f"{threshold:.2f}"] / gt_count for threshold in THRESHOLDS]

    return {
        "gt_count": gt_count,
        "hit_50": hits_by_threshold["0.50"],
        "hit_75": hits_by_threshold["0.75"],
        "hits_by_threshold": hits_by_threshold,
        "recall_50": float(recalls[0]),
        "recall_75": float(recalls[5]),
        "mean_recall_50_95": float(np.mean(recalls)),
        "max_iou_mean": float(np.mean(best_ious)),
        "max_iou_max": float(np.max(best_ious)),
    }


def collect_cases(run_dir: Path):
    cases = []
    for mask_path in sorted(run_dir.glob("*/*/masks.npz")):
        variant = mask_path.parent.parent.name
        image_stem = mask_path.parent.name
        try:
            image_id = int(image_stem)
        except ValueError:
            continue
        cases.append((variant, image_id, image_stem, mask_path))
    return cases


def load_lvis_gt_by_size(lvis, image_id, anns_by_image, images_by_id):
    img = images_by_id[image_id]
    h, w = img["height"], img["width"]
    by_size = {bucket: [] for bucket in SIZE_BUCKETS}
    details = []

    for ann_idx, ann in enumerate(anns_by_image.get(image_id, [])):
        mask = decode_lvis_ann(ann, h, w)
        decoded_area = int(mask.sum())
        bucket = size_bucket_from_area(decoded_area)
        by_size[bucket].append(mask)
        details.append(
            {
                "ann_idx": ann_idx,
                "category_id": ann.get("category_id"),
                "ann_area": ann.get("area"),
                "decoded_area": decoded_area,
                "size": bucket,
            }
        )

    return by_size, details


def build_case_row(
    *,
    image_id,
    image_stem,
    variant,
    size,
    pred_before,
    pred_after,
    post,
    metric,
):
    return {
        "image_id": image_id,
        "image_stem": image_stem,
        "variant": variant,
        "size": size,
        "gt_count": metric["gt_count"],
        "pred_before": pred_before,
        "pred_after": pred_after,
        "hit_50": metric["hit_50"],
        "hit_75": metric["hit_75"],
        "max_iou_mean": metric["max_iou_mean"],
        "max_iou_max": metric["max_iou_max"],
        "recall_50": metric["recall_50"],
        "recall_75": metric["recall_75"],
        "mean_recall_50_95": metric["mean_recall_50_95"],
        "removed_by_quality": post["removed_by_quality_count"],
        "removed_by_size": post["removed_by_size_count"],
        "removed_by_duplicate": post["removed_by_duplicate_count"],
        "dup_before": post["duplicate_iou_098_count_before"],
        "dup_after": post["duplicate_iou_098_count_after"],
    }


def macro_average(values):
    return float(sum(values) / len(values)) if values else 0.0


def aggregate_by_variant_size(rows, details):
    detail_lookup = {
        (d["variant"], d["image_id"], d["size"]): d
        for d in details
    }
    aggregate_rows = []

    variants = sorted({row["variant"] for row in rows})
    for variant in variants:
        for size in SIZE_BUCKETS:
            rs = [row for row in rows if row["variant"] == variant and row["size"] == size]
            if not rs:
                continue

            gt_total = sum(row["gt_count"] for row in rs)
            hit_50_total = sum(row["hit_50"] for row in rs)
            hit_75_total = sum(row["hit_75"] for row in rs)

            threshold_hits_total = {f"{t:.2f}": 0 for t in THRESHOLDS}
            for row in rs:
                detail = detail_lookup[(row["variant"], row["image_id"], row["size"])]
                for threshold, hit_count in detail["hits_by_threshold"].items():
                    threshold_hits_total[threshold] += hit_count

            if gt_total > 0:
                micro_recalls = [
                    threshold_hits_total[f"{threshold:.2f}"] / gt_total
                    for threshold in THRESHOLDS
                ]
                recall_50_micro = hit_50_total / gt_total
                recall_75_micro = hit_75_total / gt_total
                mean_recall_micro = float(np.mean(micro_recalls))
            else:
                recall_50_micro = 0.0
                recall_75_micro = 0.0
                mean_recall_micro = 0.0

            aggregate_rows.append(
                {
                    "variant": variant,
                    "size": size,
                    "n_images_with_gt": len(rs),
                    "gt_count_sum": gt_total,
                    "pred_after_mean": macro_average([row["pred_after"] for row in rs]),
                    "recall_50_macro": macro_average([row["recall_50"] for row in rs]),
                    "recall_75_macro": macro_average([row["recall_75"] for row in rs]),
                    "mean_recall_50_95_macro": macro_average(
                        [row["mean_recall_50_95"] for row in rs]
                    ),
                    "recall_50_micro": recall_50_micro,
                    "recall_75_micro": recall_75_micro,
                    "mean_recall_50_95_micro": mean_recall_micro,
                    "max_iou_mean_macro": macro_average([row["max_iou_mean"] for row in rs]),
                    "hit_50_sum": hit_50_total,
                    "hit_75_sum": hit_75_total,
                    "removed_duplicate_mean": macro_average(
                        [row["removed_by_duplicate"] for row in rs]
                    ),
                    "dup_before_mean": macro_average([row["dup_before"] for row in rs]),
                    "dup_after_mean": macro_average([row["dup_after"] for row in rs]),
                }
            )

    return aggregate_rows


def main():
    args = parse_args()
    run_dir = resolve_path(args.run_dir)
    ann_path = resolve_path(args.ann)
    output_dir = resolve_path(args.output_dir) if args.output_dir else run_dir / "lvis_metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    with ann_path.open("r", encoding="utf-8") as f:
        lvis = json.load(f)

    images_by_id = {img["id"]: img for img in lvis["images"]}
    anns_by_image = {}
    for ann in lvis["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    cases = collect_cases(run_dir)
    if not cases:
        raise RuntimeError(f"No masks.npz files found under {run_dir}")

    pp = Postprocessor(PostprocessConfig())
    rows = []
    details = []
    skipped = []
    gt_cache = {}

    for variant, image_id, image_stem, mask_path in cases:
        if image_id not in images_by_id:
            skipped.append(
                {
                    "variant": variant,
                    "image_id": image_id,
                    "image_stem": image_stem,
                    "reason": "image_id_not_in_lvis_val",
                    "mask_path": str(mask_path),
                }
            )
            continue

        if image_id not in gt_cache:
            gt_cache[image_id] = load_lvis_gt_by_size(
                lvis=lvis,
                image_id=image_id,
                anns_by_image=anns_by_image,
                images_by_id=images_by_id,
            )

        gt_by_size, gt_details = gt_cache[image_id]
        data = np.load(mask_path)
        masks = data["masks"]
        scores = data["scores"]

        res = pp.apply(masks, scores, masks.shape[1:])
        pred_masks = res.masks
        post = asdict(res.diagnostics)

        for size in SIZE_BUCKETS:
            gt_masks = gt_by_size[size]
            if not gt_masks and not args.include_empty_size_rows:
                continue

            best_ious = compute_best_ious(pred_masks, gt_masks)
            metric = metric_from_best_ious(best_ious)
            row = build_case_row(
                image_id=image_id,
                image_stem=image_stem,
                variant=variant,
                size=size,
                pred_before=int(masks.shape[0]),
                pred_after=int(pred_masks.shape[0]),
                post=post,
                metric=metric,
            )
            rows.append(row)
            details.append(
                {
                    **row,
                    "hits_by_threshold": metric["hits_by_threshold"],
                    "max_iou_per_gt": best_ious,
                    "kept_indices": res.kept_indices.tolist(),
                    "gt_details_for_image": gt_details,
                    "postprocess": post,
                    "mask_path": str(mask_path),
                }
            )

    if not rows:
        raise RuntimeError("All cases were skipped; no size-stratified rows were produced.")

    by_variant_size = aggregate_by_variant_size(rows, details)

    out_case = output_dir / "lvis_gt_metric_by_case_size.csv"
    out_variant = output_dir / "lvis_gt_metric_by_variant_size.csv"
    out_details = output_dir / "lvis_gt_metric_size_details.json"
    out_skipped = output_dir / "lvis_gt_metric_size_skipped.json"

    with out_case.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with out_variant.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(by_variant_size[0].keys()))
        writer.writeheader()
        writer.writerows(by_variant_size)

    with out_details.open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    with out_skipped.open("w", encoding="utf-8") as f:
        json.dump(skipped, f, indent=2, ensure_ascii=False)

    print("run_dir:", run_dir)
    print("evaluated size rows:", len(rows))
    print("skipped cases:", len(skipped))
    print("saved:", out_case)
    print("saved:", out_variant)
    print("saved:", out_details)
    print("saved:", out_skipped)
    print("\nBy variant × size:")
    for row in by_variant_size:
        print(
            row["variant"],
            row["size"],
            "n=",
            row["n_images_with_gt"],
            "gt=",
            row["gt_count_sum"],
            "R50_macro=",
            round(row["recall_50_macro"], 4),
            "R75_macro=",
            round(row["recall_75_macro"], 4),
            "mR_macro=",
            round(row["mean_recall_50_95_macro"], 4),
            "R50_micro=",
            round(row["recall_50_micro"], 4),
            "R75_micro=",
            round(row["recall_75_micro"], 4),
            "mR_micro=",
            round(row["mean_recall_50_95_micro"], 4),
        )


if __name__ == "__main__":
    main()
