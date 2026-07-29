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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate postprocessed SAM masks in a run folder against LVIS GT masks."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory containing <variant>/<image_stem>/masks.npz")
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
    return parser.parse_args()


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


def mask_iou(mask_a, mask_b):
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union > 0 else 0.0


def eval_class_agnostic_recall(pred_masks, gt_masks):
    thresholds = np.arange(0.50, 0.951, 0.05)

    if len(gt_masks) == 0:
        return {
            "gt_count": 0,
            "max_iou_mean": 0.0,
            "max_iou_max": 0.0,
            "recall_50": 0.0,
            "recall_75": 0.0,
            "mean_recall_50_95": 0.0,
            "max_iou_per_gt": [],
        }

    max_iou_per_gt = []
    for gt in gt_masks:
        if pred_masks.shape[0] == 0:
            max_iou_per_gt.append(0.0)
        else:
            max_iou_per_gt.append(max(mask_iou(pred, gt) for pred in pred_masks))

    recalls = []
    for threshold in thresholds:
        recalls.append(sum(v >= threshold for v in max_iou_per_gt) / len(gt_masks))

    return {
        "gt_count": len(gt_masks),
        "max_iou_mean": float(np.mean(max_iou_per_gt)),
        "max_iou_max": float(np.max(max_iou_per_gt)),
        "recall_50": float(recalls[0]),
        "recall_75": float(recalls[5]),
        "mean_recall_50_95": float(np.mean(recalls)),
        "max_iou_per_gt": max_iou_per_gt,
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


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (Path.cwd() / run_dir).resolve()

    ann_path = Path(args.ann)
    if not ann_path.is_absolute():
        ann_path = (Path.cwd() / ann_path).resolve()

    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "lvis_metrics"
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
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
            img = images_by_id[image_id]
            h, w = img["height"], img["width"]
            anns = anns_by_image.get(image_id, [])
            gt_cache[image_id] = [decode_lvis_ann(ann, h, w) for ann in anns]

        gt_masks = gt_cache[image_id]
        data = np.load(mask_path)
        masks = data["masks"]
        scores = data["scores"]

        res = pp.apply(masks, scores, masks.shape[1:])
        pred_masks = res.masks
        metric = eval_class_agnostic_recall(pred_masks, gt_masks)
        post = asdict(res.diagnostics)

        row = {
            "image_id": image_id,
            "image_stem": image_stem,
            "variant": variant,
            "gt_count": metric["gt_count"],
            "pred_before": int(masks.shape[0]),
            "pred_after": int(pred_masks.shape[0]),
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
        rows.append(row)
        details.append(
            {
                **row,
                "max_iou_per_gt": metric["max_iou_per_gt"],
                "kept_indices": res.kept_indices.tolist(),
                "postprocess": post,
            }
        )

    if not rows:
        raise RuntimeError("All cases were skipped; no LVIS-evaluable rows were produced.")

    out_csv = output_dir / "lvis_gt_metric_by_case.csv"
    out_avg = output_dir / "lvis_gt_metric_by_variant.csv"
    out_json = output_dir / "lvis_gt_metric_details.json"
    out_skipped = output_dir / "lvis_gt_metric_skipped.json"

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    with out_skipped.open("w", encoding="utf-8") as f:
        json.dump(skipped, f, indent=2, ensure_ascii=False)

    avg_rows = []
    for variant in sorted({r["variant"] for r in rows}):
        rs = [r for r in rows if r["variant"] == variant]
        avg = {
            "variant": variant,
            "n_images": len(rs),
            "gt_count_sum": sum(r["gt_count"] for r in rs),
            "pred_after_mean": sum(r["pred_after"] for r in rs) / len(rs),
            "max_iou_mean_avg": sum(r["max_iou_mean"] for r in rs) / len(rs),
            "max_iou_max_avg": sum(r["max_iou_max"] for r in rs) / len(rs),
            "recall_50_avg": sum(r["recall_50"] for r in rs) / len(rs),
            "recall_75_avg": sum(r["recall_75"] for r in rs) / len(rs),
            "mean_recall_50_95_avg": sum(r["mean_recall_50_95"] for r in rs) / len(rs),
            "removed_duplicate_mean": sum(r["removed_by_duplicate"] for r in rs) / len(rs),
            "dup_before_mean": sum(r["dup_before"] for r in rs) / len(rs),
            "dup_after_mean": sum(r["dup_after"] for r in rs) / len(rs),
        }
        avg_rows.append(avg)

    with out_avg.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(avg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(avg_rows)

    print("run_dir:", run_dir)
    print("evaluated rows:", len(rows))
    print("skipped rows:", len(skipped))
    print("saved:", out_csv)
    print("saved:", out_avg)
    print("saved:", out_json)
    print("saved:", out_skipped)
    print("\nBy variant:")
    for row in avg_rows:
        print(
            row["variant"],
            "n=",
            row["n_images"],
            "pred_after_mean=",
            round(row["pred_after_mean"], 2),
            "R50=",
            round(row["recall_50_avg"], 4),
            "R75=",
            round(row["recall_75_avg"], 4),
            "mR=",
            round(row["mean_recall_50_95_avg"], 4),
            "dup_before=",
            round(row["dup_before_mean"], 2),
        )


if __name__ == "__main__":
    main()
