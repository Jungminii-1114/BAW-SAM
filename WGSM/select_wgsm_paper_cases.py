#!/usr/bin/env python3
"""Select and render paper-quality qualitative cases across WGSM ratios.

This script is GPU-free. It compares class-agnostic COCO-style proposal JSON
files against LVIS GT boxes, ranks informative small-object cases, copies the
source image, and renders a zoomed panel showing the GT and each method's
best-overlapping proposal.

Expected proposal format: a JSON list of annotations, or a dictionary whose
``annotations`` or ``results`` member is such a list. Each proposal must have
``image_id`` and ``bbox`` in COCO xywh format. Scores are optional.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class Match:
    iou: float
    bbox_xywh: tuple[float, float, float, float] | None
    score: float | None


@dataclass(frozen=True)
class Case:
    category: str
    rank_score: float
    image_id: int
    file_name: str
    annotation_id: int
    category_id: int
    category_name: str
    gt_bbox: tuple[float, float, float, float]
    gt_area: float
    matches: dict[str, Match]


def parse_variant(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=/path/to/proposals.json")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name or not path.strip():
        raise argparse.ArgumentTypeError("Variant name and path must be non-empty")
    return name, Path(path).expanduser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lvis-json", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument(
        "--variant",
        action="append",
        required=True,
        type=parse_variant,
        help="Repeat NAME=/path/to/proposals.json; first must be Uniform.",
    )
    parser.add_argument("--reference", default="Uniform")
    parser.add_argument("--primary", default="u0.9375")
    parser.add_argument("--secondary", default="u0.875")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--hit-iou", type=float, default=0.50)
    parser.add_argument("--strong-iou", type=float, default=0.75)
    parser.add_argument("--small-area-max", type=float, default=32.0**2)
    parser.add_argument("--crop-scale", type=float, default=4.0)
    parser.add_argument("--min-crop-size", type=int, default=160)
    parser.add_argument("--max-proposals-per-image", type=int, default=0)
    args = parser.parse_args()
    names = [name for name, _ in args.variant]
    if len(names) != len(set(names)):
        parser.error("Variant names must be unique")
    for required in (args.reference, args.primary, args.secondary):
        if required not in names:
            parser.error(f"Required variant {required!r} is absent: {names}")
    if args.top_k < 1 or args.crop_scale <= 0 or args.min_crop_size < 32:
        parser.error("Invalid top-k/crop settings")
    return args


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def proposal_rows(payload) -> list[dict]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("annotations", "results", "proposals"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    raise ValueError("Proposal JSON must be a list or contain annotations/results/proposals")


def valid_bbox(raw) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    bbox = tuple(float(value) for value in raw)
    if not all(math.isfinite(value) for value in bbox):
        return None
    if bbox[2] <= 0 or bbox[3] <= 0:
        return None
    return bbox


def load_proposals(path: Path, max_per_image: int) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    skipped = 0
    for row in proposal_rows(load_json(path)):
        bbox = valid_bbox(row.get("bbox"))
        try:
            image_id = int(row["image_id"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if bbox is None:
            skipped += 1
            continue
        score = row.get("score")
        score = float(score) if score is not None else None
        grouped[image_id].append({"bbox": bbox, "score": score})
    if max_per_image > 0:
        for image_id, rows in grouped.items():
            if all(row["score"] is not None for row in rows):
                rows.sort(key=lambda row: row["score"], reverse=True)
            grouped[image_id] = rows[:max_per_image]
    print(f"Loaded {path}: {sum(map(len, grouped.values())):,} proposals, skipped={skipped}")
    return dict(grouped)


def bbox_iou_xywh(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def best_match(gt_bbox, proposals: Iterable[dict]) -> Match:
    best_iou = 0.0
    best_row = None
    for row in proposals:
        iou = bbox_iou_xywh(gt_bbox, row["bbox"])
        if iou > best_iou:
            best_iou = iou
            best_row = row
    return Match(
        iou=best_iou,
        bbox_xywh=best_row["bbox"] if best_row else None,
        score=best_row["score"] if best_row else None,
    )


def classify_case(matches: dict[str, Match], args) -> list[tuple[str, float]]:
    ref = matches[args.reference].iou
    primary = matches[args.primary].iou
    secondary = matches[args.secondary].iou
    hit = args.hit_iou
    strong = args.strong_iou
    categories = []
    if ref < hit and primary >= hit and secondary >= hit:
        categories.append(("stable_wgsm_success", min(primary, secondary) - ref))
    if ref < hit and primary >= strong:
        categories.append(("strong_primary_success", primary - ref))
    if ref < hit and secondary < hit and primary >= hit:
        categories.append(("primary_only_success", primary - max(ref, secondary)))
    if primary >= hit and secondary < hit:
        categories.append(("conservative_ratio_advantage", primary - secondary))
    if secondary >= hit and primary < hit:
        categories.append(("aggressive_ratio_advantage", secondary - primary))
    if ref >= hit and primary < hit:
        categories.append(("primary_regression", ref - primary))
    if ref < hit and primary < hit and secondary < hit:
        # Prefer visible small GTs and failures clearly below the threshold.
        hardest = max(ref, primary, secondary)
        categories.append(("shared_small_failure", math.sqrt(args._gt_area) * (hit - hardest)))
    return categories


def choose_distinct_images(cases: list[Case], top_k: int) -> list[Case]:
    selected = []
    used_images = set()
    for case in sorted(cases, key=lambda item: item.rank_score, reverse=True):
        if case.image_id in used_images:
            continue
        selected.append(case)
        used_images.add(case.image_id)
        if len(selected) == top_k:
            break
    return selected


def clip_xyxy(box, width: int, height: int):
    x, y, w, h = box
    x1 = max(0, min(width - 1, int(math.floor(x))))
    y1 = max(0, min(height - 1, int(math.floor(y))))
    x2 = max(x1 + 1, min(width, int(math.ceil(x + w))))
    y2 = max(y1 + 1, min(height, int(math.ceil(y + h))))
    return x1, y1, x2, y2


def crop_bounds(gt_bbox, width, height, scale, min_size):
    x, y, w, h = gt_bbox
    crop_w = min(width, max(float(min_size), w * scale))
    crop_h = min(height, max(float(min_size), h * scale))
    cx, cy = x + w / 2.0, y + h / 2.0
    x1 = max(0.0, min(width - crop_w, cx - crop_w / 2.0))
    y1 = max(0.0, min(height - crop_h, cy - crop_h / 2.0))
    return int(x1), int(y1), int(math.ceil(x1 + crop_w)), int(math.ceil(y1 + crop_h))


def draw_bbox(image, bbox, color, thickness=3):
    if bbox is None:
        return
    h, w = image.shape[:2]
    x1, y1, x2, y2 = clip_xyxy(bbox, w, h)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, thickness, cv2.LINE_AA)


def render_case(case: Case, image_path: Path, output_path: Path, variant_names, args):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = crop_bounds(
        case.gt_bbox, width, height, args.crop_scale, args.min_crop_size
    )
    panels = []
    labels = [("GT", None)] + [(name, case.matches[name]) for name in variant_names]
    for label, match in labels:
        panel = image.copy()
        draw_bbox(panel, case.gt_bbox, (0, 255, 255), 3)
        if match is not None:
            draw_bbox(panel, match.bbox_xywh, (0, 220, 0), 3)
        panel = panel[y1:y2, x1:x2].copy()
        target_h = 360
        scale = target_h / max(1, panel.shape[0])
        panel = cv2.resize(panel, (max(1, int(panel.shape[1] * scale)), target_h))
        header = np.full((58, panel.shape[1], 3), 255, dtype=np.uint8)
        if match is None:
            text = f"GT | {case.category_name} | area={case.gt_area:.0f}"
        else:
            status = "R75" if match.iou >= 0.75 else "R50" if match.iou >= 0.50 else "MISS"
            text = f"{label} | IoU={match.iou:.3f} | {status}"
        cv2.putText(header, text, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
        panels.append(np.vstack([header, panel]))
    max_height = max(panel.shape[0] for panel in panels)
    normalized = []
    for panel in panels:
        if panel.shape[0] < max_height:
            panel = cv2.copyMakeBorder(panel, 0, max_height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        normalized.append(panel)
    canvas = cv2.hconcat(normalized)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not save {output_path}")


def resolve_image(image_dir: Path, file_name: str, image_id: int) -> Path:
    candidates = [
        image_dir / file_name,
        image_dir / f"{image_id:012d}.jpg",
        image_dir / f"{image_id}.jpg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No image found for image_id={image_id}, file_name={file_name}")


def main() -> None:
    args = parse_args()
    lvis = load_json(args.lvis_json.expanduser())
    images = {int(row["id"]): row for row in lvis["images"]}
    categories = {int(row["id"]): row.get("name", str(row["id"])) for row in lvis.get("categories", [])}
    variant_names = [name for name, _ in args.variant]
    proposal_sets = {
        name: load_proposals(path.expanduser(), args.max_proposals_per_image)
        for name, path in args.variant
    }
    by_category: dict[str, list[Case]] = defaultdict(list)
    eligible_gt = 0
    for annotation in lvis["annotations"]:
        if annotation.get("ignore", 0):
            continue
        bbox = valid_bbox(annotation.get("bbox"))
        if bbox is None:
            continue
        area = float(annotation.get("area", bbox[2] * bbox[3]))
        if area >= args.small_area_max:
            continue
        image_id = int(annotation["image_id"])
        if image_id not in images:
            continue
        eligible_gt += 1
        matches = {
            name: best_match(bbox, proposals.get(image_id, []))
            for name, proposals in proposal_sets.items()
        }
        args._gt_area = area
        for category, score in classify_case(matches, args):
            image_row = images[image_id]
            by_category[category].append(
                Case(
                    category=category,
                    rank_score=float(score),
                    image_id=image_id,
                    file_name=image_row.get("file_name", f"{image_id:012d}.jpg"),
                    annotation_id=int(annotation.get("id", -1)),
                    category_id=int(annotation.get("category_id", -1)),
                    category_name=categories.get(int(annotation.get("category_id", -1)), "unknown"),
                    gt_bbox=bbox,
                    gt_area=area,
                    matches=matches,
                )
            )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    for category in sorted(by_category):
        chosen = choose_distinct_images(by_category[category], args.top_k)
        print(f"{category}: candidates={len(by_category[category])}, selected={len(chosen)}")
        for rank, case in enumerate(chosen, start=1):
            category_dir = output_dir / category
            image_path = resolve_image(args.image_dir.expanduser(), case.file_name, case.image_id)
            stem = f"rank{rank:02d}_img{case.image_id:012d}_ann{case.annotation_id}"
            original_path = category_dir / f"{stem}_original{image_path.suffix.lower()}"
            category_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, original_path)
            render_case(
                case,
                image_path,
                category_dir / f"{stem}_comparison.jpg",
                variant_names,
                args,
            )
            selected.append((rank, case, str(original_path.relative_to(output_dir))))

    fields = [
        "category", "rank", "rank_score", "image_id", "file_name",
        "annotation_id", "category_id", "category_name", "gt_area", "gt_bbox",
        "original_copy",
    ]
    for name in variant_names:
        fields += [f"{name}_iou", f"{name}_best_bbox", f"{name}_score"]
    with (output_dir / "selected_cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, case, original_copy in selected:
            row = {
                "category": case.category,
                "rank": rank,
                "rank_score": case.rank_score,
                "image_id": case.image_id,
                "file_name": case.file_name,
                "annotation_id": case.annotation_id,
                "category_id": case.category_id,
                "category_name": case.category_name,
                "gt_area": case.gt_area,
                "gt_bbox": json.dumps(case.gt_bbox),
                "original_copy": original_copy,
            }
            for name, match in case.matches.items():
                row[f"{name}_iou"] = match.iou
                row[f"{name}_best_bbox"] = json.dumps(match.bbox_xywh)
                row[f"{name}_score"] = match.score
            writer.writerow(row)

    metadata = {
        "lvis_json": str(args.lvis_json.expanduser().resolve()),
        "image_dir": str(args.image_dir.expanduser().resolve()),
        "variants": {name: str(path.expanduser().resolve()) for name, path in args.variant},
        "reference": args.reference,
        "primary": args.primary,
        "secondary": args.secondary,
        "hit_iou": args.hit_iou,
        "strong_iou": args.strong_iou,
        "small_area_max": args.small_area_max,
        "eligible_small_gt": eligible_gt,
        "category_candidate_counts": {key: len(value) for key, value in by_category.items()},
        "selected_count": len(selected),
    }
    (output_dir / "selection_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {len(selected)} cases to: {output_dir}")
    print(f"Manifest: {output_dir / 'selected_cases.csv'}")


if __name__ == "__main__":
    main()
