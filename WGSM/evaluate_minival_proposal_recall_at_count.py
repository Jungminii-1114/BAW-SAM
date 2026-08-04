#!/usr/bin/env python3
"""Evaluate class-agnostic minival proposal recall at identical global counts.

This complements ``evaluate_minival_proposal_recall.py``.  The threshold-based
curve is the production protocol, but different methods can retain slightly
different proposal counts at the same SAM score threshold.  Here every method
is globally sorted by SAM score and deterministically truncated to the same K.
The metric remains class-agnostic bbox Recall@IoU=0.50.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evaluate_minival_proposal_recall import (
    gt_size,
    iou_matrix_xywh,
    load_proposals,
    parse_named_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LVIS minival class-agnostic bbox Recall at matched proposal counts."
    )
    parser.add_argument("--gt", required=True)
    parser.add_argument(
        "--proposal", action="append", required=True, metavar="NAME=PATH"
    )
    parser.add_argument(
        "--evaluation-image-ids-from",
        required=True,
        help="Proposal JSON/JSONL defining the paired image subset.",
    )
    parser.add_argument(
        "--proposal-counts",
        required=True,
        help="Comma-separated global K values, identical for every method.",
    )
    parser.add_argument("--score-floor", type=float, default=0.50)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument(
        "--size-area-source", choices=("annotation", "bbox"), default="bbox"
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def parse_counts(raw: str) -> list[int]:
    counts = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not counts or counts[0] <= 0:
        raise ValueError("--proposal-counts must contain positive integers")
    return counts


def deterministic_top_k(records: list[dict], k: int) -> list[dict]:
    indexed = list(enumerate(records))
    indexed.sort(
        key=lambda pair: (
            -float(pair[1]["score"]),
            int(pair[1]["image_id"]),
            pair[0],
        )
    )
    return [record for _, record in indexed[:k]]


def evaluate_at_k(
    proposals: list[dict],
    gt_annotations: list[dict],
    category_frequency: dict[int, str],
    iou_threshold: float,
    size_area_source: str,
) -> dict:
    proposals_by_image: dict[int, list[dict]] = defaultdict(list)
    for proposal in proposals:
        proposals_by_image[int(proposal["image_id"])].append(proposal)

    gt_by_image: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for index, annotation in enumerate(gt_annotations):
        gt_by_image[int(annotation["image_id"])].append((index, annotation))

    hit = np.zeros(len(gt_annotations), dtype=bool)
    for image_id, indexed_gt in gt_by_image.items():
        image_proposals = proposals_by_image.get(image_id, [])
        if not image_proposals:
            continue
        proposal_boxes = np.asarray(
            [record["bbox"] for record in image_proposals], dtype=np.float64
        )
        gt_boxes = np.asarray(
            [annotation["bbox"] for _, annotation in indexed_gt], dtype=np.float64
        )
        matched = (iou_matrix_xywh(proposal_boxes, gt_boxes) >= iou_threshold).any(axis=0)
        for (global_index, _), is_hit in zip(indexed_gt, matched):
            hit[global_index] = bool(is_hit)

    frequencies = np.asarray(
        [
            category_frequency.get(int(annotation["category_id"]), "f")
            for annotation in gt_annotations
        ]
    )
    sizes = np.asarray(
        [gt_size(annotation, size_area_source) for annotation in gt_annotations]
    )

    def recall(mask: np.ndarray) -> float | None:
        denominator = int(mask.sum())
        return None if denominator == 0 else float(hit[mask].sum() / denominator)

    all_mask = np.ones(len(gt_annotations), dtype=bool)
    return {
        "overall": recall(all_mask),
        "rare": recall(frequencies == "r"),
        "common": recall(frequencies == "c"),
        "frequent": recall(frequencies == "f"),
        "small": recall(sizes == "small"),
        "medium": recall(sizes == "medium"),
        "large": recall(sizes == "large"),
        "hit_count": int(hit.sum()),
    }


def save_plot(path: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for method in sorted({row["method"] for row in rows}):
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["proposal_count"]),
        )
        counts = [int(row["proposal_count"]) for row in method_rows]
        axes[0].plot(counts, [100 * row["overall"] for row in method_rows], marker="o", label=method)
        axes[1].plot(counts, [100 * row["small"] for row in method_rows], marker="o", label=method)
    axes[0].set_title("Overall Recall@0.50")
    axes[1].set_title("Small-object Recall@0.50")
    for axis in axes:
        axis.set_xlabel("Globally retained proposals (exact K)")
        axis.set_ylabel("Recall (%)")
        axis.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    gt_path = Path(args.gt).expanduser().resolve()
    selection_path = Path(args.evaluation_image_ids_from).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = parse_counts(args.proposal_counts)

    with gt_path.open("r", encoding="utf-8") as handle:
        gt = json.load(handle)
    all_gt_image_ids = {int(image["id"]) for image in gt.get("images", [])}
    selected_ids = {
        int(record["image_id"]) for record in load_proposals(selection_path)
    }
    unknown_ids = sorted(selected_ids - all_gt_image_ids)
    if unknown_ids:
        raise RuntimeError(
            f"Selection contains {len(unknown_ids)} image IDs absent from GT: {unknown_ids[:10]}"
        )
    gt_annotations = [
        annotation
        for annotation in gt.get("annotations", [])
        if int(annotation["image_id"]) in selected_ids
    ]
    if not gt_annotations:
        raise RuntimeError("Selected image set contains no GT annotations")
    category_frequency = {
        int(category["id"]): str(category.get("frequency", "f"))
        for category in gt.get("categories", [])
    }

    grouped_paths: dict[str, list[Path]] = defaultdict(list)
    for raw in args.proposal:
        spec = parse_named_path(raw)
        grouped_paths[spec.name].append(spec.path)

    rows: list[dict] = []
    diagnostics: dict[str, dict] = {}
    for method, paths in grouped_paths.items():
        loaded = [record for path in paths for record in load_proposals(path)]
        selected = [
            record
            for record in loaded
            if int(record["image_id"]) in selected_ids
            and float(record["score"]) >= args.score_floor
        ]
        if len(selected) < max(counts):
            raise RuntimeError(
                f"{method} has only {len(selected)} selected proposals at score >= "
                f"{args.score_floor}, fewer than requested K={max(counts)}"
            )
        diagnostics[method] = {
            "source_files": [str(path) for path in paths],
            "loaded_proposals": len(loaded),
            "selected_proposals_at_score_floor": len(selected),
            "selected_proposal_images": len({int(record["image_id"]) for record in selected}),
        }
        for k in counts:
            retained = deterministic_top_k(selected, k)
            metric = evaluate_at_k(
                retained,
                gt_annotations,
                category_frequency,
                args.iou_threshold,
                args.size_area_source,
            )
            kth_score = min(float(record["score"]) for record in retained)
            rows.append(
                {
                    "method": method,
                    "proposal_count": k,
                    "proposals_per_image": k / len(selected_ids),
                    "kth_score": kth_score,
                    **metric,
                }
            )

    csv_path = output_dir / "minival_proposal_recall_at_matched_count.csv"
    json_path = output_dir / "minival_proposal_recall_at_matched_count.json"
    plot_path = output_dir / "minival_proposal_recall_at_matched_count.png"
    fieldnames = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "protocol": "global deterministic top-K after SAM score floor",
                "gt": str(gt_path),
                "selection": str(selection_path),
                "selected_images": len(selected_ids),
                "selected_gt": len(gt_annotations),
                "score_floor": args.score_floor,
                "iou_threshold": args.iou_threshold,
                "size_area_source": args.size_area_source,
                "proposal_counts": counts,
                "results": rows,
                "diagnostics": diagnostics,
            },
            handle,
            indent=2,
            allow_nan=False,
        )
    save_plot(plot_path, rows)

    print(f"selected images: {len(selected_ids)} | GT: {len(gt_annotations)}")
    for row in rows:
        print(
            row["method"],
            f"K={row['proposal_count']}",
            f"overall={100 * row['overall']:.2f}%",
            f"small={100 * row['small']:.2f}%",
            f"medium={100 * row['medium']:.2f}%",
            f"large={100 * row['large']:.2f}%",
        )
    print(f"saved: {csv_path}")
    print(f"saved: {json_path}")
    print(f"saved: {plot_path}")


if __name__ == "__main__":
    main()
