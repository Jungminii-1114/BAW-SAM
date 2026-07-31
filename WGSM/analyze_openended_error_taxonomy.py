#!/usr/bin/env python3
"""Analyze open-ended proposal failures as mask/label error buckets.

This script consumes the proposal-level CSV produced by
evaluate_openended_label_correctness.py and splits each proposal into an
interpretable error taxonomy:

    good_mask_correct_label
    good_mask_wrong_label
    good_mask_nonevaluable_label
    bad_mask_evaluable_label
    bad_mask_nonevaluable_label

The goal is to separate proposal/mask failures from VLM label failures and
label-space normalization failures.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = (
    THIS_DIR
    / "SAM evaluation/phase16_openended_correctness_smoke/"
    / "trackA_50img_top5_redbox_phase15e_norm_v2/"
    / "openended_label_correctness_by_proposal.csv"
)

DEFAULT_OUTPUT_DIR = (
    THIS_DIR
    / "SAM evaluation/phase17_openended_error_taxonomy/"
    / "trackA_50img_top5_redbox_phase15e_norm_v2"
)

EVALUABLE_STATUSES = {"valid_lvis", "synonym_mapped"}

BUCKETS = [
    "good_mask_correct_label",
    "good_mask_wrong_label",
    "good_mask_nonevaluable_label",
    "bad_mask_evaluable_label",
    "bad_mask_nonevaluable_label",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split open-ended proposal outcomes into mask/label error buckets."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Proposal-level CSV from evaluate_openended_label_correctness.py.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where taxonomy CSV/JSON files will be written.",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.5, 0.75],
        help="IoU thresholds used to define a good mask.",
    )
    parser.add_argument(
        "--examples-per-bucket",
        type=int,
        default=12,
        help="Maximum number of representative rows saved per threshold/bucket.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def is_evaluable(row: dict[str, str]) -> bool:
    return (
        row.get("label_status") in EVALUABLE_STATUSES
        and row.get("pred_lvis_category_id", "") not in {"", "None", "null"}
    )


def is_correct(row: dict[str, str]) -> bool:
    return row.get("label_category_correct") in {"1", "True", "true"}


def source_stage_bucket(row: dict[str, str]) -> str:
    value = row.get("source_stage_bucket") or row.get("source_stage") or row.get("source")
    if value in {"", "None", "none", None}:
        return "none"
    return str(value)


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


def init_bucket_counter() -> dict[str, int]:
    return {bucket: 0 for bucket in BUCKETS}


def bucket_counts(rows: list[dict[str, str]], threshold: float) -> dict[str, int]:
    counts = init_bucket_counter()
    for row in rows:
        counts[assign_bucket(row, threshold)] += 1
    return counts


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compact_example(row: dict[str, str], threshold: float, bucket: str) -> dict[str, Any]:
    return {
        "threshold": threshold,
        "bucket": bucket,
        "id": row.get("id"),
        "image_id": row.get("image_id"),
        "variant": row.get("variant"),
        "source": row.get("source"),
        "source_stage": row.get("source_stage"),
        "source_stage_bucket": source_stage_bucket(row),
        "vlm_label": row.get("vlm_label"),
        "normalized_label": row.get("normalized_label"),
        "label_status": row.get("label_status"),
        "best_iou": safe_float(row.get("best_iou")),
        "best_gt_category_name": row.get("best_gt_category_name"),
        "pred_lvis_category_id": row.get("pred_lvis_category_id"),
        "best_gt_category_id": row.get("best_gt_category_id"),
        "label_category_correct": is_correct(row),
        "sam_score": safe_float(row.get("sam_score")),
        "original_mask_index": row.get("original_mask_index"),
        "query_index": row.get("query_index"),
    }


def build_group_rows(
    rows: list[dict[str, str]],
    thresholds: list[float],
    group_name: str,
    group_fn,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(group_fn(row))].append(row)

    out: list[dict[str, Any]] = []
    for threshold in thresholds:
        for group_value, group_rows in sorted(grouped.items()):
            counts = bucket_counts(group_rows, threshold)
            total = len(group_rows)
            base: dict[str, Any] = {
                "threshold": threshold,
                group_name: group_value,
                "proposal_count": total,
                "evaluable_label_count": sum(is_evaluable(r) for r in group_rows),
                "matched_count": sum(
                    safe_float(r.get("best_iou")) >= threshold for r in group_rows
                ),
                "correct_count": sum(
                    safe_float(r.get("best_iou")) >= threshold and is_correct(r)
                    for r in group_rows
                ),
            }
            for bucket in BUCKETS:
                base[bucket] = counts[bucket]
                base[f"{bucket}_rate"] = counts[bucket] / total if total else 0.0
            out.append(base)
    return out


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    thresholds = [float(t) for t in args.thresholds]

    rows = read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "proposal_count": len(rows),
        "thresholds": thresholds,
        "evaluable_label_count": sum(is_evaluable(r) for r in rows),
        "label_status_counts": dict(Counter(r.get("label_status", "") for r in rows)),
        "source_stage_bucket_counts": dict(Counter(source_stage_bucket(r) for r in rows)),
        "by_threshold": {},
    }

    by_bucket_rows: list[dict[str, Any]] = []
    examples: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for threshold in thresholds:
        counts = bucket_counts(rows, threshold)
        total = len(rows)
        matched = sum(safe_float(r.get("best_iou")) >= threshold for r in rows)
        correct = sum(
            safe_float(r.get("best_iou")) >= threshold and is_correct(r) for r in rows
        )
        threshold_key = f"{threshold:.2f}"
        summary["by_threshold"][threshold_key] = {
            "matched_count": matched,
            "matched_rate": matched / total if total else 0.0,
            "correct_count": correct,
            "correct_rate_over_all": correct / total if total else 0.0,
            "bucket_counts": counts,
            "bucket_rates": {
                bucket: counts[bucket] / total if total else 0.0 for bucket in BUCKETS
            },
        }

        for bucket in BUCKETS:
            by_bucket_rows.append(
                {
                    "threshold": threshold,
                    "bucket": bucket,
                    "count": counts[bucket],
                    "rate": counts[bucket] / total if total else 0.0,
                }
            )

        examples[threshold_key] = {}
        for bucket in BUCKETS:
            bucket_rows = [r for r in rows if assign_bucket(r, threshold) == bucket]
            # For good-mask examples, show strongest IoUs first. For bad-mask examples,
            # show near-misses first because they are usually more diagnostic.
            reverse = bucket.startswith("good_mask")
            bucket_rows = sorted(
                bucket_rows,
                key=lambda r: safe_float(r.get("best_iou")),
                reverse=reverse,
            )
            if bucket.startswith("bad_mask"):
                bucket_rows = list(reversed(bucket_rows))
            examples[threshold_key][bucket] = [
                compact_example(r, threshold, bucket)
                for r in bucket_rows[: args.examples_per_bucket]
            ]

    by_source_stage_rows = build_group_rows(
        rows, thresholds, "source_stage_bucket", source_stage_bucket
    )
    by_status_rows = build_group_rows(
        rows, thresholds, "label_status", lambda r: r.get("label_status", "")
    )
    by_image_rows = build_group_rows(
        rows, thresholds, "image_id", lambda r: r.get("image_id", "")
    )

    (output_dir / "openended_error_taxonomy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "openended_error_taxonomy_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_csv(
        output_dir / "openended_error_taxonomy_by_bucket.csv",
        by_bucket_rows,
        ["threshold", "bucket", "count", "rate"],
    )

    group_fieldnames = [
        "threshold",
        "source_stage_bucket",
        "proposal_count",
        "evaluable_label_count",
        "matched_count",
        "correct_count",
    ]
    for bucket in BUCKETS:
        group_fieldnames.extend([bucket, f"{bucket}_rate"])

    write_csv(
        output_dir / "openended_error_taxonomy_by_source_stage.csv",
        by_source_stage_rows,
        group_fieldnames,
    )

    status_fieldnames = group_fieldnames.copy()
    status_fieldnames[1] = "label_status"
    write_csv(
        output_dir / "openended_error_taxonomy_by_label_status.csv",
        by_status_rows,
        status_fieldnames,
    )

    image_fieldnames = group_fieldnames.copy()
    image_fieldnames[1] = "image_id"
    write_csv(
        output_dir / "openended_error_taxonomy_by_image.csv",
        by_image_rows,
        image_fieldnames,
    )

    print("input:", input_path)
    print("output_dir:", output_dir)
    print("proposal_count:", len(rows))
    print("evaluable_label_count:", summary["evaluable_label_count"])
    for threshold in thresholds:
        key = f"{threshold:.2f}"
        data = summary["by_threshold"][key]
        print("\nthreshold:", key)
        print("matched:", data["matched_count"], f"({data['matched_rate']:.4f})")
        print(
            "correct:",
            data["correct_count"],
            f"({data['correct_rate_over_all']:.4f})",
        )
        for bucket in BUCKETS:
            print(
                " ",
                bucket,
                data["bucket_counts"][bucket],
                f"({data['bucket_rates'][bucket]:.4f})",
            )

    print("\nsaved:")
    for name in [
        "openended_error_taxonomy_summary.json",
        "openended_error_taxonomy_by_bucket.csv",
        "openended_error_taxonomy_by_source_stage.csv",
        "openended_error_taxonomy_by_label_status.csv",
        "openended_error_taxonomy_by_image.csv",
        "openended_error_taxonomy_examples.json",
    ]:
        print(" ", output_dir / name)


if __name__ == "__main__":
    main()
