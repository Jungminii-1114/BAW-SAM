import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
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


def main():
    phase5 = WGSM_DIR / "SAM evaluation/phase5_postprocess"
    out_dir = WGSM_DIR / "SAM evaluation/phase6_lvis_gt_metric_smoke/phase6_632_overlay_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_id = 632
    image_stem = f"{image_id:012d}"
    image_path = ROOT / f"data/val2017/{image_stem}.jpg"
    ann_path = ROOT / "data/annotations/lvis_v1_val.json"

    cases = [
        (
            "UniformOnly-128",
            phase5 / "phase5_postprocess_uniform_scores_5img" / "UniformOnly-128" / image_stem / "masks.npz",
        ),
        (
            "Hybrid-M32-raw",
            phase5
            / "phase5_postprocess_hybrid_m32_raw_rank_5img"
            / "Hybrid-M32-raw"
            / image_stem
            / "masks.npz",
        ),
        (
            "Hybrid-M32-rank_percentile",
            phase5
            / "phase5_postprocess_hybrid_m32_raw_rank_5img"
            / "Hybrid-M32-rank_percentile"
            / image_stem
            / "masks.npz",
        ),
    ]

    with ann_path.open("r", encoding="utf-8") as f:
        lvis = json.load(f)

    img_meta = next(x for x in lvis["images"] if x["id"] == image_id)
    anns = [a for a in lvis["annotations"] if a["image_id"] == image_id]
    h, w = img_meta["height"], img_meta["width"]
    gt_masks = [decode_lvis_ann(a, h, w) for a in anns]

    image = np.array(Image.open(image_path).convert("RGB"))
    pp = Postprocessor(PostprocessConfig())

    panels = []

    gt_overlay = image.copy()
    gt_union = np.any(np.stack(gt_masks, axis=0), axis=0) if gt_masks else np.zeros(image.shape[:2], dtype=bool)
    red = np.zeros_like(image)
    red[..., 0] = 255
    gt_overlay[gt_union] = (0.55 * gt_overlay[gt_union] + 0.45 * red[gt_union]).astype(np.uint8)

    for ann in anns:
        x, y, bw, bh = ann.get("bbox", [0, 0, 0, 0])
        cv2.rectangle(gt_overlay, (int(x), int(y)), (int(x + bw), int(y + bh)), (255, 200, 200), 1)

    gt_panel = Image.fromarray(gt_overlay)
    draw = ImageDraw.Draw(gt_panel)
    draw.rectangle([0, 0, gt_panel.width, 30], fill=(0, 0, 0))
    draw.text((8, 8), f"LVIS GT union | GT={len(gt_masks)}", fill=(255, 255, 255))
    panels.append(gt_panel)

    summary = []

    for variant, mask_path in cases:
        data = np.load(mask_path)
        masks = data["masks"]
        scores = data["scores"]
        points = data["points"]

        res = pp.apply(masks, scores, masks.shape[1:])
        pred_masks = res.masks
        post = asdict(res.diagnostics)

        max_iou_per_gt = []
        for gt in gt_masks:
            max_iou_per_gt.append(max([mask_iou(pred, gt) for pred in pred_masks], default=0.0))

        r50 = sum(v >= 0.5 for v in max_iou_per_gt) / len(max_iou_per_gt)
        r75 = sum(v >= 0.75 for v in max_iou_per_gt) / len(max_iou_per_gt)

        overlay = image.copy()
        pred_union = np.any(pred_masks, axis=0) if pred_masks.shape[0] else np.zeros(image.shape[:2], dtype=bool)
        green = np.zeros_like(image)
        green[..., 1] = 255
        overlay[pred_union] = (0.55 * overlay[pred_union] + 0.45 * green[pred_union]).astype(np.uint8)

        for idx in res.kept_indices:
            x, y = points[int(idx)]
            cv2.circle(overlay, (int(round(x)), int(round(y))), 4, (255, 255, 0), -1)
            cv2.circle(overlay, (int(round(x)), int(round(y))), 6, (0, 0, 0), 1)

        variant_overlay_path = out_dir / f"{image_stem}_{variant}_postprocess_after_overlay.png"
        Image.fromarray(overlay).save(variant_overlay_path)

        panel = Image.fromarray(overlay)
        draw = ImageDraw.Draw(panel)
        label = f"{variant} | kept={post['masks_after']} | R50={r50:.3f} R75={r75:.3f}"
        draw.rectangle([0, 0, panel.width, 30], fill=(0, 0, 0))
        draw.text((8, 8), label, fill=(255, 255, 255))
        panels.append(panel)

        summary.append(
            {
                "variant": variant,
                "overlay": str(variant_overlay_path),
                "gt_count": len(gt_masks),
                "pred_after": int(pred_masks.shape[0]),
                "r50": float(r50),
                "r75": float(r75),
                "mean_max_iou": float(np.mean(max_iou_per_gt)),
                "below_50_gt_count": int(sum(v < 0.5 for v in max_iou_per_gt)),
                "max_iou_per_gt": max_iou_per_gt,
                "kept_indices": res.kept_indices.tolist(),
                "postprocess": post,
            }
        )

    panel_w, panel_h = panels[0].size
    canvas = Image.new("RGB", (panel_w * len(panels), panel_h), (255, 255, 255))
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * panel_w, 0))

    compare_path = out_dir / f"{image_stem}_gt_and_3variant_postprocess_overlay.png"
    summary_path = out_dir / f"{image_stem}_gt_and_3variant_postprocess_overlay_summary.json"

    canvas.save(compare_path)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("saved comparison:", compare_path)
    print("saved summary:", summary_path)
    for item in summary:
        print(
            item["variant"],
            "pred_after",
            item["pred_after"],
            "R50",
            round(item["r50"], 4),
            "R75",
            round(item["r75"], 4),
            "below50",
            item["below_50_gt_count"],
            "meanMaxIoU",
            round(item["mean_max_iou"], 4),
        )


if __name__ == "__main__":
    main()
