#!/usr/bin/env python3
"""
Analyze a small Qwen/VLM labeling smoke-test output.

Purpose
-------
This script is intentionally lightweight.  It does not evaluate open-ended
detection accuracy yet; it verifies that the proposal -> VLM labeling bridge
preserves the fields we need for later analysis.

Expected input
--------------
qwen_label_crops.py output JSON, usually:

    {
      "info": {...},
      "predictions": [
        {
          "id": ...,
          "image_id": ...,
          "bbox": ...,
          "score": ...,
          "variant": ...,
          "source": ...,
          "source_stage": ...,
          "vlm_label": ...,
          "vlm_score": ...
        },
        ...
      ]
    }

The script also accepts COCO-style files with "annotations" as a fallback.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR_NAME = "vlm_smoke_analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Qwen/VLM smoke labeling output and provenance preservation."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to qwen_label_crops.py output JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for summary files. "
            "Default: <input_parent>/vlm_smoke_analysis/<input_stem>/"
        ),
    )
    parser.add_argument(
        "--print-predictions",
        action="store_true",
        help="Print every labeled prediction line for quick terminal inspection.",
    )
    return parser.parse_args()


def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def load_records(input_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "predictions" in data:
        return data, list(data.get("predictions") or []), "predictions"
    if "annotations" in data:
        return data, list(data.get("annotations") or []), "annotations"
    raise KeyError("Input JSON must contain either 'predictions' or 'annotations'.")


def normalize_label(label: Any) -> str:
    if label is None:
        return ""
    return str(label).strip().lower()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def is_labeled(record: dict[str, Any]) -> bool:
    return bool(normalize_label(record.get("vlm_label")))


def proposal_score(record: dict[str, Any]) -> Any:
    """Return SAM/proposal score across both original and qwen output schemas."""
    if "score" in record:
        return record.get("score")
    return record.get("sam_score")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    data, records, record_key = load_records(input_path)

    if args.output_dir:
        output_dir = resolve_path(args.output_dir)
    else:
        output_dir = input_path.parent / DEFAULT_OUTPUT_DIR_NAME / input_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    labeled = [r for r in records if is_labeled(r)]
    unlabeled = [r for r in records if not is_labeled(r)]
    unknown = [r for r in labeled if normalize_label(r.get("vlm_label")) == "unknown"]
    non_unknown = [r for r in labeled if normalize_label(r.get("vlm_label")) != "unknown"]

    labels = Counter(normalize_label(r.get("vlm_label")) for r in labeled)
    variants = Counter(str(r.get("variant", "missing")) for r in labeled)
    sources = Counter(str(r.get("source", "missing")) for r in labeled)
    stages = Counter(str(r.get("source_stage", "none")) for r in labeled)

    by_image = defaultdict(lambda: {"total": 0, "labeled": 0, "unknown": 0})
    by_variant = defaultdict(lambda: {"total": 0, "labeled": 0, "unknown": 0})
    by_stage = defaultdict(lambda: {"total": 0, "labeled": 0, "unknown": 0})

    for r in records:
        image_id = str(r.get("image_id", "missing"))
        variant = str(r.get("variant", "missing"))
        stage = str(r.get("source_stage", "none"))
        label = normalize_label(r.get("vlm_label"))
        for bucket, key in [(by_image, image_id), (by_variant, variant), (by_stage, stage)]:
            bucket[key]["total"] += 1
            if label:
                bucket[key]["labeled"] += 1
            if label == "unknown":
                bucket[key]["unknown"] += 1

    required_provenance_fields = [
        "id",
        "image_id",
        "bbox",
        "score",
        "sam_score",
        "variant",
        "proposal_index",
        "original_mask_index",
        "query_index",
        "query_x",
        "query_y",
        "source",
        "source_stage",
        "region_id",
        "vlm_label",
    ]
    missing_field_counts = {
        field: sum(1 for r in labeled if field not in r)
        for field in required_provenance_fields
    }

    score_values = [safe_float(proposal_score(r)) for r in labeled if proposal_score(r) is not None]
    vlm_score_values = [
        safe_float(r.get("vlm_score")) for r in labeled if r.get("vlm_score") is not None
    ]

    summary = {
        "input": str(input_path),
        "record_key": record_key,
        "records_total": len(records),
        "labeled_count": len(labeled),
        "unlabeled_count": len(unlabeled),
        "unknown_count": len(unknown),
        "non_unknown_count": len(non_unknown),
        "unknown_rate_among_labeled": (len(unknown) / len(labeled)) if labeled else None,
        "image_count_labeled": len({r.get("image_id") for r in labeled}),
        "variant_counts": dict(sorted(variants.items())),
        "source_counts": dict(sorted(sources.items())),
        "source_stage_counts": dict(sorted(stages.items())),
        "label_counts_top20": labels.most_common(20),
        "missing_field_counts_among_labeled": missing_field_counts,
        "sam_score_min": min(score_values) if score_values else None,
        "sam_score_mean": sum(score_values) / len(score_values) if score_values else None,
        "sam_score_max": max(score_values) if score_values else None,
        "vlm_score_min": min(vlm_score_values) if vlm_score_values else None,
        "vlm_score_mean": (
            sum(vlm_score_values) / len(vlm_score_values) if vlm_score_values else None
        ),
        "vlm_score_max": max(vlm_score_values) if vlm_score_values else None,
    }

    summary_path = output_dir / "vlm_smoke_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    label_rows = [
        {"label": label, "count": count}
        for label, count in labels.most_common()
    ]
    write_csv(output_dir / "vlm_label_counts.csv", label_rows, ["label", "count"])

    def bucket_rows(bucket: dict[str, dict[str, int]], key_name: str) -> list[dict[str, Any]]:
        rows = []
        for key, stats in sorted(bucket.items()):
            total = stats["total"]
            labeled_count = stats["labeled"]
            unknown_count = stats["unknown"]
            rows.append(
                {
                    key_name: key,
                    "total": total,
                    "labeled": labeled_count,
                    "unknown": unknown_count,
                    "labeled_rate": labeled_count / total if total else 0.0,
                    "unknown_rate_among_labeled": (
                        unknown_count / labeled_count if labeled_count else 0.0
                    ),
                }
            )
        return rows

    write_csv(
        output_dir / "vlm_by_image.csv",
        bucket_rows(by_image, "image_id"),
        ["image_id", "total", "labeled", "unknown", "labeled_rate", "unknown_rate_among_labeled"],
    )
    write_csv(
        output_dir / "vlm_by_variant.csv",
        bucket_rows(by_variant, "variant"),
        ["variant", "total", "labeled", "unknown", "labeled_rate", "unknown_rate_among_labeled"],
    )
    write_csv(
        output_dir / "vlm_by_source_stage.csv",
        bucket_rows(by_stage, "source_stage"),
        [
            "source_stage",
            "total",
            "labeled",
            "unknown",
            "labeled_rate",
            "unknown_rate_among_labeled",
        ],
    )

    if args.print_predictions:
        print("\nPredictions:")
        for r in labeled:
            print(
                "ann_id=",
                r.get("id"),
                "image_id=",
                r.get("image_id"),
                "variant=",
                r.get("variant"),
                "source_stage=",
                r.get("source_stage"),
                "sam_score=",
                proposal_score(r),
                "vlm_label=",
                r.get("vlm_label"),
                "vlm_score=",
                r.get("vlm_score"),
            )

    print("input:", input_path)
    print("record_key:", record_key)
    print("records_total:", len(records))
    print("labeled:", len(labeled))
    print("unknown:", len(unknown))
    print("non_unknown:", len(non_unknown))
    print("top labels:", labels.most_common(10))
    print("source_stage_counts:", dict(sorted(stages.items())))
    print("saved:", summary_path)
    print("saved:", output_dir / "vlm_label_counts.csv")
    print("saved:", output_dir / "vlm_by_image.csv")
    print("saved:", output_dir / "vlm_by_variant.csv")
    print("saved:", output_dir / "vlm_by_source_stage.csv")


if __name__ == "__main__":
    main()
