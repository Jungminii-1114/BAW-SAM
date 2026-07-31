#!/usr/bin/env python3
"""
Create WGSM-oriented visualizations for VLM/Open-ended smoke results.

Compared with Seher's default visualization, this script keeps research
provenance visible on the image:

  - VLM label and VLM score
  - SAM/proposal score
  - WGSM source/source_stage
  - query index and proposal index

This is meant for qualitative debugging, not for metric computation.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE_DIR = THIS_DIR.parent / "data" / "val2017"


STAGE_COLORS = {
    "H1": (80, 220, 80),
    "H2": (80, 180, 255),
    "H3": (255, 180, 60),
    "uniform": (220, 120, 255),
    "dense_grid": (255, 120, 120),
    "weighted": (120, 255, 180),
    "unknown": (180, 180, 180),
    "none": (230, 230, 60),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize VLM smoke predictions with WGSM provenance overlays."
    )
    parser.add_argument("--input", required=True, help="Qwen/VLM output JSON.")
    parser.add_argument(
        "--image-dir",
        default=str(DEFAULT_IMAGE_DIR),
        help="Directory containing COCO/LVIS image files.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: <input_parent>/wgsm_vlm_visualizations/<input_stem>/",
    )
    parser.add_argument(
        "--draw-query-point",
        action="store_true",
        help="Also draw query_x/query_y as a small circle when available.",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=3,
        help="Bounding box thickness.",
    )
    return parser.parse_args()


def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def load_records(input_path: Path) -> list[dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "predictions" in data:
        return list(data["predictions"])
    if "annotations" in data:
        return list(data["annotations"])
    raise KeyError("Input JSON must contain either 'predictions' or 'annotations'.")


def norm_text(value: Any, fallback: str = "none") -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return fallback
    return text


def proposal_score(record: dict[str, Any]) -> Any:
    if "sam_score" in record:
        return record.get("sam_score")
    return record.get("score")


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fmt_score(value: Any) -> str:
    val = safe_float(value)
    if val is None:
        return "NA"
    return f"{val:.2f}"


def image_file_name(record: dict[str, Any]) -> str:
    file_name = norm_text(record.get("file_name"), "")
    if file_name:
        return file_name
    image_id = int(record["image_id"])
    return f"{image_id:012d}.jpg"


def stage_key(record: dict[str, Any]) -> str:
    stage = norm_text(record.get("source_stage"), "")
    if stage:
        return stage
    source = norm_text(record.get("source"), "")
    if source:
        return source
    return "none"


def color_for(record: dict[str, Any]) -> tuple[int, int, int]:
    key = stage_key(record)
    return STAGE_COLORS.get(key, STAGE_COLORS.get(key.lower(), STAGE_COLORS["unknown"]))


def clamp_bbox(bbox: list[Any], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = [safe_float(v, 0.0) or 0.0 for v in bbox[:4]]
    x1 = max(0, min(width - 1, int(round(x))))
    y1 = max(0, min(height - 1, int(round(y))))
    x2 = max(0, min(width - 1, int(round(x + w))))
    y2 = max(0, min(height - 1, int(round(y + h))))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return x1, y1, x2, y2


def put_label_block(
    image: np.ndarray,
    x1: int,
    y1: int,
    lines: list[str],
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.43
    thickness = 1
    pad = 4
    line_gap = 4

    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    block_w = max(w for w, h in sizes) + pad * 2
    line_h = max(h for w, h in sizes)
    block_h = len(lines) * line_h + (len(lines) - 1) * line_gap + pad * 2

    img_h, img_w = image.shape[:2]
    tx1 = min(max(0, x1), max(0, img_w - block_w - 1))
    ty1 = y1 - block_h - 2
    if ty1 < 0:
        ty1 = min(img_h - block_h - 1, y1 + 2)
    ty1 = max(0, ty1)
    tx2 = min(img_w - 1, tx1 + block_w)
    ty2 = min(img_h - 1, ty1 + block_h)

    overlay = image.copy()
    cv2.rectangle(overlay, (tx1, ty1), (tx2, ty2), color, -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)

    text_color = (0, 0, 0)
    y = ty1 + pad + line_h
    for line in lines:
        cv2.putText(image, line, (tx1 + pad, y), font, scale, text_color, thickness, cv2.LINE_AA)
        y += line_h + line_gap


def draw_prediction(
    image: np.ndarray,
    record: dict[str, Any],
    thickness: int,
    draw_query_point: bool,
) -> None:
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(record["bbox"], img_w, img_h)
    color = color_for(record)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    label = norm_text(record.get("vlm_label"), "unlabeled")
    vlm_score = fmt_score(record.get("vlm_score"))
    sam_score = fmt_score(proposal_score(record))
    source = norm_text(record.get("source"), "none")
    stage = norm_text(record.get("source_stage"), "none")
    qidx = norm_text(record.get("query_index"), "NA")
    pidx = norm_text(record.get("proposal_index"), "NA")

    lines = [
        f"{label} | vlm {vlm_score}",
        f"sam {sam_score} | {stage}/{source}",
        f"q {qidx} | p {pidx}",
    ]
    put_label_block(image, x1, y1, lines, color)

    if draw_query_point:
        qx = safe_float(record.get("query_x"))
        qy = safe_float(record.get("query_y"))
        if qx is not None and qy is not None:
            cx = max(0, min(img_w - 1, int(round(qx))))
            cy = max(0, min(img_h - 1, int(round(qy))))
            cv2.circle(image, (cx, cy), 5, color, -1)
            cv2.circle(image, (cx, cy), 8, (0, 0, 0), 2)


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    image_dir = resolve_path(args.image_dir)
    records = load_records(input_path)

    if args.output_dir:
        output_dir = resolve_path(args.output_dir)
    else:
        output_dir = input_path.parent / "wgsm_vlm_visualizations" / input_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("vlm_label"):
            by_image[int(record["image_id"])].append(record)

    saved_paths = []
    for image_id, image_records in sorted(by_image.items()):
        file_name = image_file_name(image_records[0])
        image_path = image_dir / file_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print("warning: failed to read image:", image_path)
            continue

        # Draw larger boxes first, smaller boxes later so part proposals remain visible.
        image_records = sorted(
            image_records,
            key=lambda r: safe_float(r.get("area"), 0.0) or 0.0,
            reverse=True,
        )
        for record in image_records:
            draw_prediction(
                image,
                record,
                thickness=max(1, args.line_thickness),
                draw_query_point=args.draw_query_point,
            )

        out_path = output_dir / f"{image_id:012d}_wgsm_vlm_overlay.jpg"
        cv2.imwrite(str(out_path), image)
        saved_paths.append(out_path)

    summary = {
        "input": str(input_path),
        "image_dir": str(image_dir),
        "output_dir": str(output_dir),
        "images_visualized": len(saved_paths),
        "records_labeled": sum(len(v) for v in by_image.values()),
        "draw_query_point": args.draw_query_point,
        "saved_paths": [str(p) for p in saved_paths],
        "legend_bgr": STAGE_COLORS,
    }
    summary_path = output_dir / "wgsm_vlm_visualization_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("input:", input_path)
    print("images_visualized:", len(saved_paths))
    print("records_labeled:", summary["records_labeled"])
    print("saved summary:", summary_path)
    for path in saved_paths:
        print("saved:", path)


if __name__ == "__main__":
    main()
