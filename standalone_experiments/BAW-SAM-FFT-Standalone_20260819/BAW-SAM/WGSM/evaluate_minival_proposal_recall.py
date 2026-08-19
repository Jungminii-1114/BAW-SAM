#!/usr/bin/env python3
"""Evaluate class-agnostic proposal recall on the supervisor LVIS minival protocol.

The metric intentionally does *not* use LVISEval matching or predicted labels.
For every GT box, it finds the highest proposal score among boxes whose bbox
IoU with that GT is at least ``--iou-threshold``.  At score threshold ``t``, a
GT is recovered iff that best score is >= t.

This directly produces the requested Recall-vs-Number-of-Proposals table:

    score threshold, proposals, overall, rare, common, frequent,
    small, medium, large

Accepted proposal formats
-------------------------
1. COCO-like JSON from ``SAM_box_proposal.py`` (top-level ``annotations``).
2. Qwen/Seher JSON (top-level ``predictions``), using ``sam_score`` fallback.
3. JSONL emitted by ``generate_minival_guided_amg_proposals.py``.  Each line
   contains one image and its proposal annotations.

Multiple parts can be assigned to one method by repeating ``--proposal``:

    --proposal Production=/path/sam_raw_gpu0.json \
    --proposal Production=/path/sam_raw_gpu1.json

This script is GT-read-only and never applies WGSM ``postprocess.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_THRESHOLDS = "0.50,0.60,0.70,0.75,0.80,0.85,0.90"


@dataclass(frozen=True)
class ProposalSpec:
    name: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Class-agnostic LVIS minival proposal Recall-vs-count evaluator."
    )
    parser.add_argument("--gt", required=True, help="LVIS minival annotation JSON.")
    parser.add_argument(
        "--proposal",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Method name and proposal JSON/JSONL. Repeat to merge split files.",
    )
    parser.add_argument("--score-thresholds", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Evaluate GT images from this file-name-sorted index (smoke/debug only).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Restrict GT to this many images after --start-index (smoke/debug only).",
    )
    parser.add_argument(
        "--size-area-source",
        choices=("annotation", "bbox"),
        default="annotation",
        help=(
            "Area used for small/medium/large buckets. LVIS/COCO convention is "
            "annotation area; use bbox only to reproduce a baseline that explicitly "
            "bucketed by GT-box area."
        ),
    )
    parser.add_argument(
        "--evaluation-image-ids-from",
        default=None,
        help=(
            "Proposal JSON/JSONL whose image IDs define the evaluated GT subset. "
            "Use this for exact same-image pilot evaluation; it overrides "
            "--start-index/--max-images selection."
        ),
    )
    parser.add_argument(
        "--selection-missing-gt-policy",
        choices=("error", "drop"),
        default="error",
        help=(
            "How to handle image IDs selected by --evaluation-image-ids-from that "
            "are absent from the GT image universe. 'error' preserves the strict "
            "default; 'drop' is required when a 5,000-image generation manifest is "
            "evaluated against official LVIS minival's 4,809 GT images."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="SAM evaluation/minival_proposal_recall",
    )
    parser.add_argument(
        "--expect-images",
        type=int,
        default=None,
        help="Optional strict expected number of GT images (e.g. 5000).",
    )
    parser.add_argument(
        "--expect-gt",
        type=int,
        default=None,
        help="Optional strict expected number of GT boxes (e.g. 50672).",
    )
    parser.add_argument(
        "--expect-proposals",
        action="append",
        default=[],
        metavar="NAME=COUNT",
        help="Optional strict proposal count check, repeat per method.",
    )
    parser.add_argument(
        "--expect-proposal-images",
        action="append",
        default=[],
        metavar="NAME=COUNT",
        help="Optional strict unique proposal-image count check, repeat per method.",
    )
    parser.add_argument(
        "--proposal-image-denominator",
        type=int,
        default=None,
        help=(
            "Dataset image denominator for proposals/image. Defaults to selected GT images. "
            "Use 5000 for the production run generated on all COCO val2017 images."
        ),
    )
    parser.add_argument(
        "--proposal-count-scope",
        choices=("loaded", "selected_gt"),
        default="selected_gt",
        help=(
            "Which proposals enter the reported count/curve. 'loaded' reproduces the "
            "production 5,000-image total even though official LVIS minival has 4,809 "
            "image records; 'selected_gt' is the fair same-image comparison."
        ),
    )
    return parser.parse_args()


def parse_named_path(raw: str) -> ProposalSpec:
    if "=" not in raw:
        raise ValueError(f"--proposal must be NAME=PATH, got {raw!r}")
    name, path = raw.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"--proposal must be NAME=PATH, got {raw!r}")
    return ProposalSpec(name=name, path=Path(path).expanduser().resolve())


def parse_expected_counts(raw_items: Iterable[str]) -> dict[str, int]:
    expected: dict[str, int] = {}
    for raw in raw_items:
        if "=" not in raw:
            raise ValueError(f"--expect-proposals must be NAME=COUNT, got {raw!r}")
        name, count = raw.split("=", 1)
        expected[name.strip()] = int(count)
    return expected


def parse_thresholds(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("At least one score threshold is required.")
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"Non-finite score threshold in {values}")
    return values


def normalize_annotation(record: dict) -> dict:
    bbox = record.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Proposal has invalid bbox: {bbox!r}")
    score = record.get("score")
    if score is None:
        score = record.get("sam_score")
    if score is None:
        raise ValueError("Proposal has neither 'score' nor 'sam_score'.")
    return {
        "image_id": int(record["image_id"]),
        "bbox": [float(value) for value in bbox],
        "score": float(score),
    }


def load_proposals(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records: list[dict] = []
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                annotations = payload.get("annotations", [])
                for annotation in annotations:
                    try:
                        records.append(normalize_annotation(annotation))
                    except Exception as exc:
                        raise ValueError(f"{path}:{line_no}: {exc}") from exc
        return records

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        raw_records = payload
    elif "annotations" in payload:
        raw_records = payload["annotations"]
    elif "predictions" in payload:
        raw_records = payload["predictions"]
    else:
        raise ValueError(
            f"Unsupported proposal JSON schema in {path}; expected annotations or predictions."
        )
    return [normalize_annotation(record) for record in raw_records]


def load_selection_image_ids(path: Path) -> set[int]:
    """Load image IDs from either proposal JSON/JSONL or an image-only selector.

    Experiment selectors are intentionally lightweight JSONL records of the
    form ``{"image": {"id": ...}}``.  Reusing ``load_proposals`` for those
    files silently produced an empty ID set because they contain no proposal
    annotations.  This loader keeps the selector contract separate while still
    accepting proposal files for backward compatibility.
    """
    if not path.is_file():
        raise FileNotFoundError(path)

    selected_ids: set[int] = set()

    def consume(payload: object) -> None:
        if isinstance(payload, list):
            for item in payload:
                consume(item)
            return
        if not isinstance(payload, dict):
            return
        image = payload.get("image")
        if isinstance(image, dict) and image.get("id") is not None:
            selected_ids.add(int(image["id"]))
        if payload.get("image_id") is not None:
            selected_ids.add(int(payload["image_id"]))
        for key in ("annotations", "predictions"):
            records = payload.get(key)
            if isinstance(records, list):
                for record in records:
                    if isinstance(record, dict) and record.get("image_id") is not None:
                        selected_ids.add(int(record["image_id"]))

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    consume(json.loads(line))
                except Exception as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    else:
        with path.open("r", encoding="utf-8") as handle:
            consume(json.load(handle))

    if not selected_ids:
        raise RuntimeError(f"Selection file contains no image IDs: {path}")
    return selected_ids


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    result = boxes.astype(np.float64, copy=True)
    result[:, 2] = result[:, 0] + np.maximum(result[:, 2], 0.0)
    result[:, 3] = result[:, 1] + np.maximum(result[:, 3], 0.0)
    return result


def iou_matrix_xywh(proposals: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    if proposals.size == 0 or gt_boxes.size == 0:
        return np.zeros((len(proposals), len(gt_boxes)), dtype=np.float64)
    p = xywh_to_xyxy(proposals)
    g = xywh_to_xyxy(gt_boxes)
    inter_x1 = np.maximum(p[:, None, 0], g[None, :, 0])
    inter_y1 = np.maximum(p[:, None, 1], g[None, :, 1])
    inter_x2 = np.minimum(p[:, None, 2], g[None, :, 2])
    inter_y2 = np.minimum(p[:, None, 3], g[None, :, 3])
    inter_w = np.maximum(inter_x2 - inter_x1, 0.0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0.0)
    intersection = inter_w * inter_h
    p_area = np.maximum(p[:, 2] - p[:, 0], 0.0) * np.maximum(p[:, 3] - p[:, 1], 0.0)
    g_area = np.maximum(g[:, 2] - g[:, 0], 0.0) * np.maximum(g[:, 3] - g[:, 1], 0.0)
    union = p_area[:, None] + g_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def gt_size(annotation: dict, area_source: str) -> str:
    area = float(annotation.get("area", 0.0)) if area_source == "annotation" else 0.0
    if area <= 0.0:
        _, _, width, height = annotation["bbox"]
        area = max(float(width), 0.0) * max(float(height), 0.0)
    if area < 32.0**2:
        return "small"
    if area < 96.0**2:
        return "medium"
    return "large"


def safe_recall(
    best_scores: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> float | None:
    denominator = int(mask.sum())
    if denominator == 0:
        return None
    return float(np.logical_and(mask, best_scores >= threshold).sum() / denominator)


def evaluate_method(
    proposals: list[dict],
    gt_annotations: list[dict],
    gt_image_ids: set[int],
    category_frequency: dict[int, str],
    thresholds: list[float],
    iou_threshold: float,
    size_area_source: str,
    proposal_count_scope: str,
) -> tuple[list[dict], dict]:
    all_proposals = proposals
    proposals = [record for record in all_proposals if record["image_id"] in gt_image_ids]
    proposals_by_image: dict[int, list[dict]] = defaultdict(list)
    for record in proposals:
        proposals_by_image[record["image_id"]].append(record)
    gt_by_image: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for index, annotation in enumerate(gt_annotations):
        gt_by_image[int(annotation["image_id"])].append((index, annotation))

    best_scores = np.full(len(gt_annotations), -np.inf, dtype=np.float64)
    for image_id, indexed_gt in gt_by_image.items():
        image_proposals = proposals_by_image.get(image_id, [])
        if not image_proposals:
            continue
        proposal_boxes = np.asarray([record["bbox"] for record in image_proposals], dtype=np.float64)
        proposal_scores = np.asarray([record["score"] for record in image_proposals], dtype=np.float64)
        gt_boxes = np.asarray([annotation["bbox"] for _, annotation in indexed_gt], dtype=np.float64)
        ious = iou_matrix_xywh(proposal_boxes, gt_boxes)
        matched_scores = np.where(ious >= iou_threshold, proposal_scores[:, None], -np.inf)
        image_best = matched_scores.max(axis=0)
        for (global_index, _), score in zip(indexed_gt, image_best):
            best_scores[global_index] = float(score)

    frequencies = np.asarray(
        [category_frequency.get(int(annotation["category_id"]), "f") for annotation in gt_annotations]
    )
    sizes = np.asarray(
        [gt_size(annotation, size_area_source) for annotation in gt_annotations]
    )
    all_mask = np.ones(len(gt_annotations), dtype=bool)
    rows: list[dict] = []
    count_proposals = all_proposals if proposal_count_scope == "loaded" else proposals
    all_scores = np.asarray([record["score"] for record in count_proposals], dtype=np.float64)
    for threshold in thresholds:
        row = {
            "score_threshold": threshold,
            "proposal_count": int((all_scores >= threshold).sum()),
            "overall": safe_recall(best_scores, all_mask, threshold),
            "rare": safe_recall(best_scores, frequencies == "r", threshold),
            "common": safe_recall(best_scores, frequencies == "c", threshold),
            "frequent": safe_recall(best_scores, frequencies == "f", threshold),
            "small": safe_recall(best_scores, sizes == "small", threshold),
            "medium": safe_recall(best_scores, sizes == "medium", threshold),
            "large": safe_recall(best_scores, sizes == "large", threshold),
        }
        rows.append(row)
    diagnostics = {
        "loaded_proposal_count": len(all_proposals),
        "proposal_count_on_selected_gt_images": len(proposals),
        "proposal_count_outside_selected_gt_images": len(all_proposals) - len(proposals),
        "loaded_proposal_image_count": len(
            {int(record["image_id"]) for record in all_proposals}
        ),
        "proposal_image_count": len(proposals_by_image),
        "gt_image_count": len(gt_image_ids),
        "gt_count": len(gt_annotations),
        "gt_with_any_iou_match": int(np.isfinite(best_scores).sum()),
        "gt_without_any_iou_match": int((~np.isfinite(best_scores)).sum()),
        "gt_frequency_counts": {
            key: int((frequencies == key).sum()) for key in ("r", "c", "f")
        },
        "gt_size_counts": {
            key: int((sizes == key).sum()) for key in ("small", "medium", "large")
        },
        "size_area_source": size_area_source,
        "proposal_count_scope": proposal_count_scope,
    }
    return rows, diagnostics


def format_percent(value: float | None) -> str:
    return "n/a" if value is None or not math.isfinite(value) else f"{value * 100:.2f}%"


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "score_threshold",
        "proposal_count",
        "proposals_per_gt_image",
        "proposals_per_dataset_image",
        "overall",
        "rare",
        "common",
        "frequent",
        "small",
        "medium",
        "large",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path: Path, rows: list[dict]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional visualization dependency
        print(f"[WARN] Plot skipped because matplotlib is unavailable: {exc}")
        return
    figure, axis = plt.subplots(figsize=(8.8, 5.4))
    methods = list(dict.fromkeys(row["method"] for row in rows))
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        method_rows.sort(key=lambda row: row["proposal_count"])
        axis.plot(
            [row["proposal_count"] for row in method_rows],
            [
                row["overall"] * 100 if row["overall"] is not None else np.nan
                for row in method_rows
            ],
            marker="o",
            linewidth=2,
            label=method,
        )
    axis.set_xlabel("Number of proposals")
    axis.set_ylabel("Class-agnostic Recall@0.50 (%)")
    axis.set_title("LVIS Minival Proposal Recall vs Proposal Count")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    gt_path = Path(args.gt).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = parse_thresholds(args.score_thresholds)
    specs = [parse_named_path(raw) for raw in args.proposal]
    expected_proposals = parse_expected_counts(args.expect_proposals)
    expected_proposal_images = parse_expected_counts(args.expect_proposal_images)

    with gt_path.open("r", encoding="utf-8") as handle:
        gt = json.load(handle)
    all_gt_images = gt.get("images", [])
    all_gt_annotations = gt.get("annotations", [])
    categories = gt.get("categories", [])
    category_frequency = {
        int(category["id"]): str(category.get("frequency", "f")) for category in categories
    }

    if args.expect_images is not None and len(all_gt_images) != args.expect_images:
        raise RuntimeError(
            f"GT image count mismatch: expected {args.expect_images}, got {len(all_gt_images)}"
        )
    if args.expect_gt is not None and len(all_gt_annotations) != args.expect_gt:
        raise RuntimeError(
            f"GT annotation count mismatch: expected {args.expect_gt}, got {len(all_gt_annotations)}"
        )

    if args.start_index < 0:
        raise ValueError("--start-index must be >= 0")
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("--max-images must be > 0")
    selection_requested_image_count = None
    selection_unknown_ids: list[int] = []
    if args.evaluation_image_ids_from is not None:
        if args.start_index != 0 or args.max_images is not None:
            raise ValueError(
                "--evaluation-image-ids-from cannot be combined with "
                "--start-index/--max-images"
            )
        selection_path = Path(args.evaluation_image_ids_from).expanduser().resolve()
        selected_ids = load_selection_image_ids(selection_path)
        selection_requested_image_count = len(selected_ids)
        all_gt_image_ids = {int(image["id"]) for image in all_gt_images}
        unknown_ids = selected_ids - all_gt_image_ids
        if unknown_ids:
            selection_unknown_ids = sorted(unknown_ids)
            if args.selection_missing_gt_policy == "error":
                raise RuntimeError(
                    f"Selection proposal contains {len(unknown_ids)} image IDs absent from GT; "
                    f"first IDs={selection_unknown_ids[:10]}"
                )
            selected_ids &= all_gt_image_ids
            print(
                "Selection/GT intersection: dropped "
                f"{len(selection_unknown_ids)} image IDs absent from official GT; "
                f"first IDs={selection_unknown_ids[:10]}"
            )
        gt_images = [
            image for image in all_gt_images if int(image["id"]) in selected_ids
        ]
    else:
        selection_path = None
        gt_images = sorted(
            all_gt_images,
            key=lambda image: str(
                image.get("file_name") or f"{int(image['id']):012d}.jpg"
            ),
        )[args.start_index :]
        if args.max_images is not None:
            gt_images = gt_images[: args.max_images]
    gt_image_ids = {int(image["id"]) for image in gt_images}
    gt_annotations = [
        annotation
        for annotation in all_gt_annotations
        if int(annotation["image_id"]) in gt_image_ids
    ]
    if not gt_images or not gt_annotations:
        raise RuntimeError("The selected GT image range contains no evaluable annotations.")

    grouped_specs: dict[str, list[ProposalSpec]] = defaultdict(list)
    for spec in specs:
        grouped_specs[spec.name].append(spec)

    output_rows: list[dict] = []
    all_diagnostics: dict[str, dict] = {}
    for method, method_specs in grouped_specs.items():
        proposals: list[dict] = []
        for spec in method_specs:
            loaded = load_proposals(spec.path)
            proposals.extend(loaded)
            print(f"Loaded {len(loaded):,} proposals: {method} <- {spec.path}")
        if method in expected_proposals and len(proposals) != expected_proposals[method]:
            raise RuntimeError(
                f"Proposal count mismatch for {method}: expected {expected_proposals[method]:,}, "
                f"got {len(proposals):,}"
            )
        proposal_image_count = len({int(record["image_id"]) for record in proposals})
        if (
            method in expected_proposal_images
            and proposal_image_count != expected_proposal_images[method]
        ):
            raise RuntimeError(
                f"Proposal image count mismatch for {method}: expected "
                f"{expected_proposal_images[method]:,}, got {proposal_image_count:,}"
            )
        method_rows, diagnostics = evaluate_method(
            proposals=proposals,
            gt_annotations=gt_annotations,
            gt_image_ids=gt_image_ids,
            category_frequency=category_frequency,
            thresholds=thresholds,
            iou_threshold=args.iou_threshold,
            size_area_source=args.size_area_source,
            proposal_count_scope=args.proposal_count_scope,
        )
        diagnostics["source_files"] = [str(spec.path) for spec in method_specs]
        all_diagnostics[method] = diagnostics
        for row in method_rows:
            output_rows.append(
                {
                    "method": method,
                    **row,
                    "proposals_per_gt_image": row["proposal_count"] / max(len(gt_images), 1),
                    "proposals_per_dataset_image": row["proposal_count"]
                    / max(args.proposal_image_denominator or len(gt_images), 1),
                }
            )

    csv_path = output_dir / "minival_proposal_recall_by_threshold.csv"
    json_path = output_dir / "minival_proposal_recall_details.json"
    plot_path = output_dir / "minival_proposal_recall_curve.png"
    save_csv(csv_path, output_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "gt": str(gt_path),
                "iou_threshold": args.iou_threshold,
                "size_area_source": args.size_area_source,
                "gt_selection": {
                    "start_index": args.start_index,
                    "max_images": args.max_images,
                    "evaluation_image_ids_from": str(selection_path)
                    if selection_path is not None
                    else None,
                    "selected_images": len(gt_images),
                    "selected_annotations": len(gt_annotations),
                    "selection_missing_gt_policy": args.selection_missing_gt_policy,
                    "selection_requested_images": selection_requested_image_count,
                    "selection_ids_absent_from_gt_count": len(selection_unknown_ids),
                    "selection_ids_absent_from_gt": selection_unknown_ids,
                },
                "score_thresholds": thresholds,
                "proposal_image_denominator": args.proposal_image_denominator
                or len(gt_images),
                "proposal_count_scope": args.proposal_count_scope,
                "results": output_rows,
                "diagnostics": all_diagnostics,
            },
            handle,
            indent=2,
            allow_nan=False,
        )
    save_plot(plot_path, output_rows)

    print("\nClass-Agnostic Proposal Recall")
    print(
        f"GT images={len(gt_images):,}, GT boxes={len(gt_annotations):,}, "
        f"bbox IoU>={args.iou_threshold:.2f}"
    )
    for row in output_rows:
        print(
            f"{row['method']:<32} t={row['score_threshold']:.2f} "
            f"proposals={row['proposal_count']:,} "
            f"overall={format_percent(row['overall'])} "
            f"small={format_percent(row['small'])} "
            f"medium={format_percent(row['medium'])} "
            f"large={format_percent(row['large'])}"
        )
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    if plot_path.exists():
        print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()
