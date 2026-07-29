import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


ROOT = Path("/mnt/nvme1/Jungmin")
WGSM_DIR = ROOT / "WGSM"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WGSM_DIR))

from config import PostprocessConfig
from postprocess import Postprocessor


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


def main():
    ann_path = ROOT / "data/annotations/lvis_v1_val.json"
    with ann_path.open("r", encoding="utf-8") as f:
        lvis = json.load(f)

    images_by_id = {img["id"]: img for img in lvis["images"]}
    anns_by_image = {}
    for ann in lvis["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    image_ids = [139, 285, 632, 724, 776]
    phase5 = WGSM_DIR / "SAM evaluation/phase5_postprocess"
    phase6_ablation = WGSM_DIR / "SAM evaluation/phase6_uniform_fraction_ablation/m32_raw_u025_u075_5img"

    cases = [
        (
            "UniformOnly-128",
            phase5 / "phase5_postprocess_uniform_scores_5img" / "UniformOnly-128",
        ),
        (
            "Hybrid-M32-raw-u0.25",
            phase6_ablation / "Hybrid-M32-raw-u0.25",
        ),
        (
            "Hybrid-M32-raw-u0.50",
            phase5 / "phase5_postprocess_hybrid_m32_raw_rank_5img" / "Hybrid-M32-raw",
        ),
        (
            "Hybrid-M32-raw-u0.75",
            phase6_ablation / "Hybrid-M32-raw-u0.75",
        ),
    ]

    pp = Postprocessor(PostprocessConfig())
    rows = []
    details = []

    for image_id in image_ids:
        img = images_by_id[image_id]
        h, w = img["height"], img["width"]
        anns = anns_by_image.get(image_id, [])
        gt_masks = [decode_lvis_ann(ann, h, w) for ann in anns]
        image_stem = f"{image_id:012d}"

        for variant, variant_dir in cases:
            mask_path = variant_dir / image_stem / "masks.npz"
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

    out_dir = WGSM_DIR / "SAM evaluation/phase6_uniform_fraction_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "lvis_gt_metric_5img_uniform_fraction_ablation.csv"
    out_avg = out_dir / "lvis_gt_metric_5img_uniform_fraction_ablation_by_variant.csv"
    out_json = out_dir / "lvis_gt_metric_5img_uniform_fraction_ablation_details.json"

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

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

    print("saved:", out_csv)
    print("saved:", out_avg)
    print("saved:", out_json)
    print("\nBy variant:")
    for row in avg_rows:
        print(
            row["variant"],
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

    print("\nPer image:")
    for row in rows:
        print(
            row["image_stem"],
            row["variant"],
            "GT=",
            row["gt_count"],
            "pred_after=",
            row["pred_after"],
            "R50=",
            round(row["recall_50"], 4),
            "R75=",
            round(row["recall_75"], 4),
            "mR=",
            round(row["mean_recall_50_95"], 4),
        )


if __name__ == "__main__":
    main()
