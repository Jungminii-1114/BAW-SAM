"""Render one GT overlay PNG per image for the full Phase 17/19 389-image subset.

Each output shows every LVIS GT instance for that image as a distinct
semi-transparent color fill + outline, with a category-name label. A CSV
manifest indexes all outputs (image_id, filename, gt_count, categories).
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

ROOT = Path("/mnt/nvme1/Jungmin")
WGSM_DIR = ROOT / "WGSM"
GT_JSON = WGSM_DIR / "SAM evaluation/phase17_controlled_sam_oed/gt/lvis_v1_val_phase14_subset.json"
IMAGES_DIR = ROOT / "data/val2017"
OUT_DIR = WGSM_DIR / "SAM evaluation/GT"

PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
    (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
    (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
]


def decode_segmentation(seg, h, w):
    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg.get("counts"), list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_utils.decode(rle).astype(bool)


def load_font(size):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    category_names = {c["id"]: c["name"] for c in gt["categories"]}
    anns_by_image = {}
    for ann in gt["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    images = sorted(gt["images"], key=lambda x: x["id"])
    font = load_font(13)
    header_font = load_font(15)

    manifest_rows = []
    for i, img_meta in enumerate(images, start=1):
        image_id = img_meta["id"]
        h, w = img_meta["height"], img_meta["width"]
        stem = f"{image_id:012d}"
        image_path = IMAGES_DIR / f"{stem}.jpg"
        if not image_path.is_file():
            print(f"[skip] missing image file: {image_path}")
            continue

        base = np.array(Image.open(image_path).convert("RGB"))
        overlay = base.copy()
        anns = anns_by_image.get(image_id, [])

        for idx, ann in enumerate(anns):
            color = np.array(PALETTE[idx % len(PALETTE)], dtype=np.uint8)
            mask = decode_segmentation(ann["segmentation"], h, w)
            overlay[mask] = (0.55 * overlay[mask] + 0.45 * color).astype(np.uint8)

        panel = Image.fromarray(overlay)
        draw = ImageDraw.Draw(panel, "RGBA")

        categories_present = set()
        for idx, ann in enumerate(anns):
            color = PALETTE[idx % len(PALETTE)]
            x, y, bw, bh = ann["bbox"]
            x0, y0, x1, y1 = int(x), int(y), int(x + bw), int(y + bh)
            draw.rectangle([x0, y0, x1, y1], outline=color + (255,), width=2)
            name = category_names.get(ann["category_id"], str(ann["category_id"]))
            categories_present.add(name)
            text_pos = (x0 + 2, max(0, y0 - 15))
            text_bbox = draw.textbbox(text_pos, name, font=font)
            draw.rectangle(text_bbox, fill=(0, 0, 0, 200))
            draw.text(text_pos, name, fill=(255, 255, 255, 255), font=font)

        header_h = 26
        header = Image.new("RGB", (panel.width, header_h), (0, 0, 0))
        header_draw = ImageDraw.Draw(header)
        header_draw.text(
            (6, 4),
            f"{stem}.jpg | GT={len(anns)} | categories={len(categories_present)}",
            fill=(255, 255, 255),
            font=header_font,
        )
        canvas = Image.new("RGB", (panel.width, panel.height + header_h))
        canvas.paste(header, (0, 0))
        canvas.paste(panel, (0, header_h))

        out_path = OUT_DIR / f"{stem}_gt_overlay.png"
        canvas.save(out_path)

        manifest_rows.append(
            {
                "image_id": image_id,
                "filename": f"{stem}.jpg",
                "width": w,
                "height": h,
                "gt_count": len(anns),
                "category_count": len(categories_present),
                "categories": ";".join(sorted(categories_present)),
                "output_path": str(out_path.relative_to(WGSM_DIR)),
            }
        )

        if i % 25 == 0 or i == len(images):
            print(f"[progress] {i}/{len(images)} images rendered")

    manifest_path = OUT_DIR / "gt_visualization_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"[done] {len(manifest_rows)} GT overlays saved to {OUT_DIR}")
    print(f"[done] manifest: {manifest_path}")


if __name__ == "__main__":
    main()
