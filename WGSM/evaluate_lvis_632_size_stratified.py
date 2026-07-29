import json
import sys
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


def size_bucket(area):
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def recall_for_group(pred_masks, gt_items):
    thresholds = np.arange(0.50, 0.951, 0.05)

    if len(gt_items) == 0:
        return {
            "gt_count": 0,
            "r50": None,
            "r75": None,
            "mr_50_95": None,
            "mean_max_iou": None,
        }

    max_iou_per_gt = []
    for item in gt_items:
        gt = item["mask"]
        if pred_masks.shape[0] == 0:
            max_iou_per_gt.append(0.0)
        else:
            max_iou_per_gt.append(max(mask_iou(pred, gt) for pred in pred_masks))

    recalls = []
    for t in thresholds:
        recalls.append(sum(v >= t for v in max_iou_per_gt) / len(max_iou_per_gt))

    return {
        "gt_count": len(gt_items),
        "r50": recalls[0],
        "r75": recalls[5],
        "mr_50_95": float(np.mean(recalls)),
        "mean_max_iou": float(np.mean(max_iou_per_gt)),
    }


def main():
    image_id = 632
    image_stem = f"{image_id:012d}"

    ann_path = ROOT / "data/annotations/lvis_v1_val.json"
    with ann_path.open("r", encoding="utf-8") as f:
        lvis = json.load(f)

    img = next(x for x in lvis["images"] if x["id"] == image_id)
    h, w = img["height"], img["width"]
    anns = [a for a in lvis["annotations"] if a["image_id"] == image_id]

    gt_items = []
    for ann in anns:
        area = float(ann.get("area", 0.0))
        gt_items.append({
            "ann_id": ann["id"],
            "category_id": ann["category_id"],
            "area": area,
            "bucket": size_bucket(area),
            "mask": decode_lvis_ann(ann, h, w),
        })

    phase5 = WGSM_DIR / "SAM evaluation/phase5_postprocess"

    cases = [
        (
            "UniformOnly-128",
            phase5 / "phase5_postprocess_uniform_scores_5img" / "UniformOnly-128" / image_stem / "masks.npz",
        ),
        (
            "Hybrid-M32-raw",
            phase5 / "phase5_postprocess_hybrid_m32_raw_rank_5img" / "Hybrid-M32-raw" / image_stem / "masks.npz",
        ),
        (
            "Hybrid-M32-rank_percentile",
            phase5 / "phase5_postprocess_hybrid_m32_raw_rank_5img" / "Hybrid-M32-rank_percentile" / image_stem / "masks.npz",
        ),
    ]

    pp = Postprocessor(PostprocessConfig())

    print("image:", image_stem)
    print("GT total:", len(gt_items))
    for bucket in ["small", "medium", "large"]:
        print(bucket, "GT:", sum(1 for x in gt_items if x["bucket"] == bucket))

    print("\nresults:")
    for variant, mask_path in cases:
        data = np.load(mask_path)
        masks = data["masks"]
        scores = data["scores"]

        res = pp.apply(masks, scores, masks.shape[1:])
        pred_masks = res.masks

        print("\n", variant, "pred_after:", pred_masks.shape[0])
        for bucket in ["small", "medium", "large"]:
            group = [x for x in gt_items if x["bucket"] == bucket]
            m = recall_for_group(pred_masks, group)
            print(
                bucket,
                "gt=", m["gt_count"],
                "R50=", None if m["r50"] is None else round(m["r50"], 4),
                "R75=", None if m["r75"] is None else round(m["r75"], 4),
                "mR=", None if m["mr_50_95"] is None else round(m["mr_50_95"], 4),
                "meanMaxIoU=", None if m["mean_max_iou"] is None else round(m["mean_max_iou"], 4),
            )


if __name__ == "__main__":
    main()
