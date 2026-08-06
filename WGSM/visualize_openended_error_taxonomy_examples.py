#!/usr/bin/env python3
"""Create qualitative photo overlays for Phase 17 error taxonomy examples."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent

DEFAULT_PROPOSAL_CSV = (
    THIS_DIR
    / "SAM evaluation/phase16_openended_correctness_smoke/"
    / "trackA_50img_top5_redbox_phase15e_norm_v2/"
    / "openended_label_correctness_by_proposal.csv"
)
DEFAULT_ANN = ROOT / "data" / "annotations" / "lvis_v1_val.json"
DEFAULT_RUN_DIR = (
    THIS_DIR / "SAM evaluation/phase14_lvis_400img/run_400img_core5_v1"
)
DEFAULT_IMG_DIR = ROOT / "data" / "val2017"
DEFAULT_OUTPUT_DIR = (
    THIS_DIR
    / "SAM evaluation/phase17_openended_error_taxonomy/"
    / "trackA_50img_top5_redbox_phase15e_norm_v2/"
    / "qualitative_examples"
)

EVALUABLE_STATUSES = {"valid_lvis", "synonym_mapped"}

BUCKET_TITLES = {
    "good_mask_correct_label": "Good mask + correct label",
    "good_mask_wrong_label": "Good mask + wrong label",
    "good_mask_nonevaluable_label": "Good mask + non-evaluable label",
    "bad_mask_evaluable_label": "Bad mask + evaluable label",
    "bad_mask_nonevaluable_label": "Bad mask + non-evaluable label",
}

BUCKET_COLORS = {
    "good_mask_correct_label": (40, 160, 90),
    "good_mask_wrong_label": (230, 120, 30),
    "good_mask_nonevaluable_label": (210, 160, 20),
    "bad_mask_evaluable_label": (40, 120, 200),
    "bad_mask_nonevaluable_label": (120, 120, 120),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render qualitative image overlays for Phase 17 taxonomy examples."
    )
    parser.add_argument("--proposal-csv", default=str(DEFAULT_PROPOSAL_CSV))
    parser.add_argument("--ann", default=str(DEFAULT_ANN))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--img-dir", default=str(DEFAULT_IMG_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--panel-width", type=int, default=520)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value: str | None, default: float = 0.0) -> float:
    if value in {"", None}:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def safe_int(value: str | None, default: int = -1) -> int:
    if value in {"", None}:
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def is_evaluable(row: dict[str, str]) -> bool:
    return (
        row.get("label_status") in EVALUABLE_STATUSES
        and row.get("pred_lvis_category_id", "") not in {"", "None", "null"}
    )


def is_correct(row: dict[str, str]) -> bool:
    return row.get("label_category_correct") in {"1", "true", "True"}


def assign_bucket(row: dict[str, str], threshold: float) -> str:
    good_mask = safe_float(row.get("best_iou")) >= threshold
    evaluable = is_evaluable(row)
    correct = is_correct(row)
    if good_mask:
        if evaluable and correct:
            return "good_mask_correct_label"
        if evaluable:
            return "good_mask_wrong_label"
        return "good_mask_nonevaluable_label"
    if evaluable:
        return "bad_mask_evaluable_label"
    return "bad_mask_nonevaluable_label"


def load_lvis_ann(path: Path) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    anns = {int(ann["id"]): ann for ann in data["annotations"]}
    cats = {int(cat["id"]): cat for cat in data["categories"]}
    return anns, cats


def polygon_mask(segmentation: Any, size: tuple[int, int]) -> Image.Image:
    width, height = size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    if isinstance(segmentation, list):
        for poly in segmentation:
            if not poly or len(poly) < 6:
                continue
            pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
            draw.polygon(pts, fill=255)
    return mask


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def draw_text_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    lines: list[str],
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    x, y = xy
    padding = 7
    line_h = 15
    width = max(draw.textlength(line, font=font) for line in lines)
    height = line_h * len(lines)
    draw.rounded_rectangle(
        [x, y, x + int(width) + padding * 2, y + height + padding * 2],
        radius=7,
        fill=(0, 0, 0),
        outline=fill,
        width=2,
    )
    for i, line in enumerate(lines):
        draw.text((x + padding, y + padding + i * line_h), line, fill=(255, 255, 255), font=font)


def load_font(size: int = 15) -> ImageFont.ImageFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_text(text: str, max_chars: int = 72) -> str:
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def overlay_masks(
    image: Image.Image,
    proposal_mask: np.ndarray,
    gt_mask: Image.Image | None,
    bucket: str,
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))

    proposal = Image.fromarray((proposal_mask.astype(np.uint8) * 255), mode="L")
    proposal_layer = Image.new("RGBA", base.size, (0, 220, 255, 95))
    overlay.alpha_composite(Image.composite(proposal_layer, Image.new("RGBA", base.size, (0, 0, 0, 0)), proposal))

    if gt_mask is not None:
        gt_layer = Image.new("RGBA", base.size, (255, 0, 180, 95))
        overlay.alpha_composite(Image.composite(gt_layer, Image.new("RGBA", base.size, (0, 0, 0, 0)), gt_mask))

        proposal_bool = np.array(proposal) > 0
        gt_bool = np.array(gt_mask) > 0
        inter = proposal_bool & gt_bool
        inter_mask = Image.fromarray((inter.astype(np.uint8) * 255), mode="L")
        inter_layer = Image.new("RGBA", base.size, (255, 235, 0, 125))
        overlay.alpha_composite(
            Image.composite(inter_layer, Image.new("RGBA", base.size, (0, 0, 0, 0)), inter_mask)
        )

    out = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(out)

    bbox = mask_bbox(proposal_mask)
    if bbox:
        draw.rectangle(bbox, outline=(0, 220, 255), width=3)

    if gt_mask is not None:
        gt_bbox = mask_bbox(np.array(gt_mask) > 0)
        if gt_bbox:
            draw.rectangle(gt_bbox, outline=(255, 0, 180), width=3)

    color = BUCKET_COLORS[bucket]
    draw.rectangle([0, 0, out.width - 1, out.height - 1], outline=color, width=8)
    return out.convert("RGB")


def union_bbox(*boxes: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    valid = [box for box in boxes if box is not None]
    if not valid:
        return None
    return (
        min(box[0] for box in valid),
        min(box[1] for box in valid),
        max(box[2] for box in valid),
        max(box[3] for box in valid),
    )


def expand_bbox(
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    margin_ratio: float = 0.35,
    min_size: int = 180,
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1 + 1)
    bh = max(1, y2 - y1 + 1)
    side_pad = int(round(max(bw, bh) * margin_ratio))
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    crop_w = max(bw + 2 * side_pad, min_size)
    crop_h = max(bh + 2 * side_pad, min_size)
    x1 = int(round(cx - crop_w / 2))
    x2 = int(round(cx + crop_w / 2))
    y1 = int(round(cy - crop_h / 2))
    y2 = int(round(cy + crop_h / 2))
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > width:
        x1 -= x2 - width
        x2 = width
    if y2 > height:
        y1 -= y2 - height
        y2 = height
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def crop_inputs(
    image: Image.Image,
    proposal_mask: np.ndarray,
    gt_mask: Image.Image | None,
) -> tuple[Image.Image, np.ndarray, Image.Image | None]:
    proposal_box = mask_bbox(proposal_mask)
    gt_box = mask_bbox(np.array(gt_mask) > 0) if gt_mask is not None else None
    box = union_bbox(proposal_box, gt_box)
    if box is None:
        return image, proposal_mask, gt_mask
    x1, y1, x2, y2 = expand_bbox(box, image.size)
    cropped_image = image.crop((x1, y1, x2, y2))
    cropped_proposal = proposal_mask[y1:y2, x1:x2]
    cropped_gt = gt_mask.crop((x1, y1, x2, y2)) if gt_mask is not None else None
    return cropped_image, cropped_proposal, cropped_gt


def pick_examples(rows: list[dict[str, str]], threshold: float) -> list[dict[str, str]]:
    by_bucket: dict[str, list[dict[str, str]]] = {bucket: [] for bucket in BUCKET_TITLES}
    for row in rows:
        bucket = assign_bucket(row, threshold)
        by_bucket[bucket].append(row)

    examples: list[dict[str, str]] = []

    # Prefer examples that are visually diagnostic and include at least one H3 case.
    preferences = {
        "good_mask_correct_label": lambda r: (
            r.get("source_stage_bucket") == "H3",
            safe_float(r.get("best_iou")),
        ),
        "good_mask_wrong_label": lambda r: (
            r.get("source_stage_bucket") == "H3",
            safe_float(r.get("best_iou")),
        ),
        "good_mask_nonevaluable_label": lambda r: (
            r.get("label_status") in {"unknown", "invalid", "generic"},
            safe_float(r.get("best_iou")),
        ),
        "bad_mask_evaluable_label": lambda r: (
            -abs(safe_float(r.get("best_iou")) - threshold),
            safe_float(r.get("sam_score")),
        ),
        "bad_mask_nonevaluable_label": lambda r: (
            -abs(safe_float(r.get("best_iou")) - threshold),
            safe_float(r.get("sam_score")),
        ),
    }

    for bucket in BUCKET_TITLES:
        candidates = by_bucket[bucket]
        if not candidates:
            continue
        examples.append(max(candidates, key=preferences[bucket]))
    return examples


def resize_panel(img: Image.Image, width: int) -> Image.Image:
    ratio = width / img.width
    height = int(round(img.height * ratio))
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    return img.resize((width, height), resample)


def render_example(
    row: dict[str, str],
    anns: dict[int, dict[str, Any]],
    cats: dict[int, dict[str, Any]],
    run_dir: Path,
    img_dir: Path,
    output_dir: Path,
    panel_width: int,
) -> tuple[Path, Image.Image]:
    image_id = safe_int(row["image_id"])
    image_stem = f"{image_id:012d}"
    variant = row["variant"]
    image_path = img_dir / f"{image_stem}.jpg"
    mask_path = run_dir / variant / image_stem / "masks.npz"

    image = Image.open(image_path).convert("RGB")
    masks = np.load(mask_path, allow_pickle=True)["masks"]
    mask_index = safe_int(row["original_mask_index"])
    proposal_mask = masks[mask_index].astype(bool)

    gt_ann = anns.get(safe_int(row.get("best_gt_ann_id")))
    gt_mask = polygon_mask(gt_ann.get("segmentation"), image.size) if gt_ann else None
    gt_cat = cats.get(safe_int(row.get("best_gt_category_id")))
    gt_name = row.get("best_gt_category_name") or (gt_cat or {}).get("name", "")

    bucket = assign_bucket(row, safe_float(row.get("threshold"), 0.5))
    if "threshold" not in row:
        bucket = assign_bucket(row, 0.5)

    image, proposal_mask, gt_mask = crop_inputs(image, proposal_mask, gt_mask)
    canvas = overlay_masks(image, proposal_mask, gt_mask, bucket)

    stage = row.get("source_stage_bucket") or row.get("source_stage") or row.get("source") or "none"
    vlm = row.get("vlm_label", "")
    norm = row.get("normalized_label", "") or "N/A"
    status = row.get("label_status", "")
    iou = safe_float(row.get("best_iou"))
    score = safe_float(row.get("sam_score"))
    lines = [
        BUCKET_TITLES[bucket],
        f"image {image_stem} | {stage}",
        f"VLM: {vlm} -> {norm} ({status})",
        f"GT: {gt_name}",
        f"IoU={iou:.3f} | SAM={score:.3f}",
        "cyan=SAM, magenta=GT, yellow=overlap",
    ]

    resized = resize_panel(canvas, panel_width)
    header_h = 116
    panel = Image.new("RGB", (panel_width, header_h + resized.height), (245, 245, 245))
    header = Image.new("RGB", (panel_width, header_h), (18, 18, 18))
    header_draw = ImageDraw.Draw(header)
    font_title = load_font(17)
    font_body = load_font(13)
    color = BUCKET_COLORS[bucket]
    header_draw.rectangle([0, 0, panel_width - 1, header_h - 1], outline=color, width=6)
    header_draw.text((12, 10), fit_text(lines[0], 52), fill=(255, 255, 255), font=font_title)
    y = 34
    for line in lines[1:]:
        header_draw.text((12, y), fit_text(line, 68), fill=(235, 235, 235), font=font_body)
        y += 16
    panel.paste(header, (0, 0))
    panel.paste(resized, (0, header_h))

    out_name = f"{image_stem}_{bucket}_ann{row.get('id')}.png"
    out_path = output_dir / out_name
    panel.save(out_path)
    return out_path, panel


def make_montage(panels: list[Image.Image], output_path: Path, cols: int = 2) -> None:
    if not panels:
        return
    rows = (len(panels) + cols - 1) // cols
    gap = 18
    label_h = 0
    cell_w = max(p.width for p in panels)
    cell_h = max(p.height for p in panels)
    canvas = Image.new(
        "RGB",
        (cols * cell_w + (cols + 1) * gap, rows * (cell_h + label_h) + (rows + 1) * gap),
        (245, 245, 245),
    )
    for idx, panel in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x = gap + c * (cell_w + gap)
        y = gap + r * (cell_h + label_h + gap)
        canvas.paste(panel, (x, y))
    canvas.save(output_path)


def main() -> None:
    args = parse_args()
    proposal_csv = Path(args.proposal_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    img_dir = Path(args.img_dir).resolve()
    ann_path = Path(args.ann).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(proposal_csv)
    for row in rows:
        row["threshold"] = str(args.threshold)
    examples = pick_examples(rows, args.threshold)
    anns, cats = load_lvis_ann(ann_path)

    panels: list[Image.Image] = []
    output_paths: list[Path] = []
    for row in examples:
        out_path, panel = render_example(
            row,
            anns,
            cats,
            run_dir,
            img_dir,
            output_dir,
            args.panel_width,
        )
        output_paths.append(out_path)
        panels.append(panel)

    montage_path = output_dir / "phase17_error_taxonomy_qualitative_montage.png"
    make_montage(panels, montage_path, cols=2)

    manifest = {
        "proposal_csv": str(proposal_csv),
        "threshold": args.threshold,
        "output_dir": str(output_dir),
        "montage": str(montage_path),
        "examples": [
            {
                "path": str(path),
                "image_id": row.get("image_id"),
                "ann_id": row.get("id"),
                "bucket": assign_bucket(row, args.threshold),
                "vlm_label": row.get("vlm_label"),
                "normalized_label": row.get("normalized_label"),
                "label_status": row.get("label_status"),
                "gt": row.get("best_gt_category_name"),
                "best_iou": safe_float(row.get("best_iou")),
                "source_stage_bucket": row.get("source_stage_bucket"),
            }
            for path, row in zip(output_paths, examples)
        ],
    }
    (output_dir / "phase17_error_taxonomy_qualitative_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("saved montage:", montage_path)
    print("saved manifest:", output_dir / "phase17_error_taxonomy_qualitative_manifest.json")
    for path in output_paths:
        print("saved example:", path)


if __name__ == "__main__":
    main()
