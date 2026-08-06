"""Visualize the boundary-bias failure mode: small GT where the nearest WGSM
weighted query point sits close to the object boundary (|signed dist| small)
and fails to produce a hit, contrasted with the predicted box it actually
produced. Complements visualize_minival_b512_small_object_gap.py, which
showed the concentration/redundancy failure mode instead.
"""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/mnt/nvme1/Jungmin")
WGSM_DIR = ROOT / "WGSM"
IMAGES_DIR = ROOT / "data/val2017"
OFFICIAL_GT = Path("/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json")
POINT_PROMPT_DIR = (
    WGSM_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_mode_ablation_b512_v1/point_prompt"
)
WGSM_JSONL = (
    POINT_PROMPT_DIR
    / "minival50_mode_ablation_b512_point_prompt_v1_Hybrid-M32-raw-u0.75_part00000_point_prompt.jsonl"
)
OUT_DIR = (
    WGSM_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_boundary_bias_failure_examples_v1"
)

SMALL_AREA_MAX = 32 * 32
IOU_HIT = 0.50
NEAR_BOUNDARY_PX = 10.0
STAGE_COLOR = {
    "H1": (255, 140, 0, 255),
    "H2": (200, 60, 220, 255),
    "H3": (255, 230, 0, 255),
    None: (0, 255, 180, 255),
}


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def iou_xyxy(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gt = json.load(OFFICIAL_GT.open())
    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)
    img_meta = {int(im["id"]): im for im in gt["images"]}

    wgsm_records = {}
    with WGSM_JSONL.open() as f:
        for line in f:
            rec = json.loads(line)
            wgsm_records[int(rec["image"]["id"])] = rec

    candidates = []  # (severity, image_id, gt_ann, nearest_query, nearest_pred_box, best_iou)

    for image_id, rec in wgsm_records.items():
        if image_id not in gt_by_image:
            continue
        meta = img_meta[image_id]
        h, w = meta["height"], meta["width"]
        gts = gt_by_image[image_id]
        small_gts = [a for a in gts if a["bbox"][2] * a["bbox"][3] < SMALL_AREA_MAX]
        if not small_gts:
            continue

        union_mask = np.zeros((h, w), dtype=bool)
        for a in gts:
            x0, y0, bw, bh = a["bbox"]
            x0i, y0i = max(0, int(round(x0))), max(0, int(round(y0)))
            x1i, y1i = min(w, int(round(x0 + bw))), min(h, int(round(y0 + bh)))
            if x1i > x0i and y1i > y0i:
                union_mask[y0i:y1i, x0i:x1i] = True
        inside_dt = cv2.distanceTransform(union_mask.astype(np.uint8), cv2.DIST_L2, 5)
        outside_dt = cv2.distanceTransform((~union_mask).astype(np.uint8), cv2.DIST_L2, 5)

        queries = rec["final_queries"]
        anns = rec["annotations"]
        n = min(len(queries), len(anns))
        weighted_idx = [
            i for i in range(n) if queries[i].get("source") == "weighted"
        ]
        if not weighted_idx:
            continue

        for gt_ann in small_gts:
            gt_box = xywh_to_xyxy(gt_ann["bbox"])
            gcx = gt_ann["bbox"][0] + gt_ann["bbox"][2] / 2.0
            gcy = gt_ann["bbox"][1] + gt_ann["bbox"][3] / 2.0

            best_dist_to_gt = None
            nearest_i = None
            for i in weighted_idx:
                qx, qy = queries[i]["x"], queries[i]["y"]
                d = ((qx - gcx) ** 2 + (qy - gcy) ** 2) ** 0.5
                if best_dist_to_gt is None or d < best_dist_to_gt:
                    best_dist_to_gt = d
                    nearest_i = i
            if nearest_i is None:
                continue

            q = queries[nearest_i]
            a = anns[nearest_i]
            pred_box = xywh_to_xyxy(a["bbox"])
            best_iou = iou_xyxy(pred_box, gt_box)
            hit = best_iou >= IOU_HIT

            qx, qy = q["x"], q["y"]
            xi, yi = int(np.clip(qx, 0, w - 1)), int(np.clip(qy, 0, h - 1))
            inside_obj = bool(union_mask[yi, xi])
            signed_dist = float(inside_dt[yi, xi]) if inside_obj else -float(outside_dt[yi, xi])

            if hit or abs(signed_dist) > NEAR_BOUNDARY_PX:
                continue
            severity = -abs(signed_dist)  # closer to boundary = more severe (less negative)
            candidates.append(
                (severity, image_id, gt_ann, q, nearest_i, a, best_iou, signed_dist, w, h)
            )

    candidates.sort(key=lambda c: c[0], reverse=True)
    seen_images = set()
    selected = []
    for c in candidates:
        image_id = c[1]
        if image_id in seen_images:
            continue
        seen_images.add(image_id)
        selected.append(c)
        if len(selected) >= 5:
            break

    print(f"boundary-adjacent small-GT failure candidates found: {len(candidates)}")
    print(f"selected {len(selected)} images (1 example per image)")

    font = load_font(13)
    header_font = load_font(15)
    panels = []

    for severity, image_id, gt_ann, q, qi, ann, best_iou, signed_dist, w, h in selected:
        image_path = IMAGES_DIR / f"{image_id:012d}.jpg"
        base = np.array(Image.open(image_path).convert("RGB"))
        panel = Image.fromarray(base)
        draw = ImageDraw.Draw(panel, "RGBA")

        gx0, gy0, gx1, gy1 = xywh_to_xyxy(gt_ann["bbox"])
        draw.rectangle([gx0, gy0, gx1, gy1], outline=(255, 40, 40, 255), width=3)

        px0, py0, px1, py1 = xywh_to_xyxy(ann["bbox"])
        draw.rectangle([px0, py0, px1, py1], outline=(0, 160, 255, 220), width=2)

        stage = q.get("source_stage")
        color = STAGE_COLOR.get(stage, STAGE_COLOR[None])
        qx, qy = q["x"], q["y"]
        r = 5
        draw.ellipse([qx - r, qy - r, qx + r, qy + r], fill=color, outline=(0, 0, 0, 255))

        label = f"{stage} dist={signed_dist:+.1f}px IoU={best_iou:.2f} score={ann['score']:.2f}"
        tb = draw.textbbox((gx0, max(0, gy0 - 16)), label, font=font)
        draw.rectangle(tb, fill=(0, 0, 0, 200))
        draw.text((gx0, max(0, gy0 - 16)), label, fill=(255, 255, 255, 255), font=font)

        header_h = 26
        header = Image.new("RGB", (panel.width, header_h), (0, 0, 0))
        hdraw = ImageDraw.Draw(header)
        hdraw.text(
            (6, 4),
            f"{image_id:012d}.jpg | GT area={gt_ann['bbox'][2]*gt_ann['bbox'][3]:.0f}px^2"
            f" | red=missed small GT, blue=predicted box from nearest weighted point"
            f" | dot=that point (color=stage)",
            fill=(255, 255, 255),
            font=header_font,
        )
        canvas = Image.new("RGB", (panel.width, panel.height + header_h))
        canvas.paste(header, (0, 0))
        canvas.paste(panel, (0, header_h))

        out_path = OUT_DIR / f"{image_id:012d}_boundary_bias_example.png"
        canvas.save(out_path)
        panels.append(canvas)
        print("saved:", out_path, f"(stage={stage}, signed_dist={signed_dist:.2f}px, IoU={best_iou:.3f})")

    if panels:
        thumb_w = 700
        scaled = [im.resize((thumb_w, int(im.height * thumb_w / im.width))) for im in panels]
        montage_h = sum(im.height for im in scaled) + 8 * (len(scaled) - 1)
        montage = Image.new("RGB", (thumb_w, montage_h), (10, 10, 10))
        y = 0
        for im in scaled:
            montage.paste(im, (0, y))
            y += im.height + 8
        montage_path = OUT_DIR / "montage_boundary_bias_examples.png"
        montage.save(montage_path)
        print("saved montage:", montage_path)


if __name__ == "__main__":
    main()
