"""Visualize why WGSM loses small-object recall to Uniform at B512 (minival, custom_amg).

For each of the 50 pilot images, computes which small GT boxes (bbox area < 32^2)
each method "hits" (score>=0.5 proposal with IoU>=0.5) vs "misses". Ranks images by
how many small GT Uniform hits but WGSM misses, then renders side-by-side panels
(Uniform | WGSM) for the most illustrative cases: GT boxes colored by hit/miss,
query points overlaid, kept (score>=0.5) proposal boxes drawn thin.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/mnt/nvme1/Jungmin")
WGSM_DIR = ROOT / "WGSM"
IMAGES_DIR = ROOT / "data/val2017"
OFFICIAL_GT = Path("/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json")
BASELINE_DIR = (
    WGSM_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected/B512"
)
UNIFORM_JSONL = (
    BASELINE_DIR
    / "minival50_prompt_budget_curve_v2_corrected_B512_UniformOnly-128_part00000_custom_amg.jsonl"
)
WGSM_JSONL = (
    BASELINE_DIR
    / "minival50_prompt_budget_curve_v2_corrected_B512_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl"
)
OUT_DIR = (
    WGSM_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_small_object_gap_visualization_v1"
)

SMALL_AREA_MAX = 32 * 32
SCORE_THRESH = 0.50
IOU_THRESH = 0.50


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


def load_records(path):
    records = {}
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            records[int(rec["image"]["id"])] = rec
    return records


def load_font(size):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gt = json.load(OFFICIAL_GT.open())
    gt_by_image = {}
    for ann in gt["annotations"]:
        gt_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    uniform_records = load_records(UNIFORM_JSONL)
    wgsm_records = load_records(WGSM_JSONL)

    common_ids = sorted(set(uniform_records) & set(wgsm_records) & set(gt_by_image))
    print(f"images with GT + both methods: {len(common_ids)}")

    ranked = []
    per_image_stats = {}
    for image_id in common_ids:
        small_gt = [
            ann
            for ann in gt_by_image[image_id]
            if ann["bbox"][2] * ann["bbox"][3] < SMALL_AREA_MAX
        ]
        if not small_gt:
            continue

        def kept_boxes(rec):
            return [
                xywh_to_xyxy(a["bbox"])
                for a in rec["annotations"]
                if a["score"] >= SCORE_THRESH
            ]

        u_boxes = kept_boxes(uniform_records[image_id])
        w_boxes = kept_boxes(wgsm_records[image_id])

        u_hits, w_hits = 0, 0
        gt_hit_flags = []
        for ann in small_gt:
            gt_box = xywh_to_xyxy(ann["bbox"])
            u_hit = any(iou_xyxy(gt_box, b) >= IOU_THRESH for b in u_boxes)
            w_hit = any(iou_xyxy(gt_box, b) >= IOU_THRESH for b in w_boxes)
            u_hits += int(u_hit)
            w_hits += int(w_hit)
            gt_hit_flags.append((ann, u_hit, w_hit))

        per_image_stats[image_id] = gt_hit_flags
        ranked.append((u_hits - w_hits, len(small_gt), image_id))

    ranked.sort(reverse=True)
    top = [r for r in ranked if r[0] > 0][:6]
    print("selected images (uniform_hits - wgsm_hits, n_small_gt, image_id):")
    for r in top:
        print(" ", r)

    font = load_font(13)
    header_font = load_font(15)

    panel_thumbs = []
    for gap, n_small, image_id in top:
        image_path = IMAGES_DIR / f"{image_id:012d}.jpg"
        base = np.array(Image.open(image_path).convert("RGB"))
        gt_hit_flags = per_image_stats[image_id]

        panels = []
        for method_name, rec, hit_key in (
            ("Uniform", uniform_records[image_id], 1),
            ("WGSM", wgsm_records[image_id], 2),
        ):
            overlay = base.copy()
            panel = Image.fromarray(overlay)
            draw = ImageDraw.Draw(panel, "RGBA")

            # kept proposal boxes (thin, translucent)
            for ann in rec["annotations"]:
                if ann["score"] >= SCORE_THRESH:
                    x0, y0, x1, y1 = xywh_to_xyxy(ann["bbox"])
                    draw.rectangle([x0, y0, x1, y1], outline=(0, 160, 255, 90), width=1)

            # query points
            for q in rec["final_queries"]:
                x, y = q["x"], q["y"]
                color = (255, 255, 0, 220) if q["source"] == "weighted" else (0, 255, 180, 160)
                r = 2.2
                draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

            # GT small boxes colored by this method's hit/miss
            hit_n, miss_n = 0, 0
            for ann, u_hit, w_hit in gt_hit_flags:
                hit = u_hit if hit_key == 1 else w_hit
                x0, y0, x1, y1 = xywh_to_xyxy(ann["bbox"])
                color = (60, 220, 60, 255) if hit else (255, 40, 40, 255)
                draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
                hit_n += int(hit)
                miss_n += int(not hit)

            header_h = 26
            header = Image.new("RGB", (panel.width, header_h), (0, 0, 0))
            hdraw = ImageDraw.Draw(header)
            hdraw.text(
                (6, 4),
                f"{method_name} | small GT hit={hit_n}/{hit_n + miss_n}",
                fill=(255, 255, 255),
                font=header_font,
            )
            canvas = Image.new("RGB", (panel.width, panel.height + header_h))
            canvas.paste(header, (0, 0))
            canvas.paste(panel, (0, header_h))
            panels.append(canvas)

        pair = Image.new("RGB", (panels[0].width * 2 + 8, panels[0].height), (30, 30, 30))
        pair.paste(panels[0], (0, 0))
        pair.paste(panels[1], (panels[0].width + 8, 0))

        top_bar_h = 24
        top_bar = Image.new("RGB", (pair.width, top_bar_h), (20, 20, 20))
        tdraw = ImageDraw.Draw(top_bar)
        tdraw.text(
            (6, 4),
            f"{image_id:012d}.jpg | small GT={n_small} | Uniform-WGSM hit gap={gap}"
            f" | yellow dot=weighted point, teal dot=uniform point"
            f" | green box=hit, red box=missed (score>=0.5, IoU>=0.5)",
            fill=(255, 255, 255),
            font=font,
        )
        final_img = Image.new("RGB", (pair.width, pair.height + top_bar_h), (20, 20, 20))
        final_img.paste(top_bar, (0, 0))
        final_img.paste(pair, (0, top_bar_h))

        out_path = OUT_DIR / f"{image_id:012d}_uniform_vs_wgsm_small_gt.png"
        final_img.save(out_path)
        panel_thumbs.append((final_img, image_id))
        print("saved:", out_path)

    if panel_thumbs:
        thumb_w = 900
        scaled = []
        for img, image_id in panel_thumbs:
            scale = thumb_w / img.width
            scaled.append(img.resize((thumb_w, int(img.height * scale))))
        montage_h = sum(im.height for im in scaled) + 10 * (len(scaled) - 1)
        montage = Image.new("RGB", (thumb_w, montage_h), (10, 10, 10))
        y = 0
        for im in scaled:
            montage.paste(im, (0, y))
            y += im.height + 10
        montage_path = OUT_DIR / "montage_uniform_vs_wgsm_small_gt.png"
        montage.save(montage_path)
        print("saved montage:", montage_path)


if __name__ == "__main__":
    main()
