#!/usr/bin/env python3
"""Aggregate movement diagnostics from centroid proposal JSONL."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FIELDS = (
    "moved_point_count",
    "moved_fraction",
    "retained_master_count",
    "empty_or_low_mass_cell_count",
    "below_shift_threshold_count",
    "mean_shift_pixels",
    "max_shift_pixels",
    "mean_shift_cell_fraction",
    "max_shift_cell_fraction",
    "mean_cell_mass",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen: set[int] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            image_id = int(payload["image"]["id"])
            if image_id in seen:
                raise ValueError(f"Duplicate image ID {image_id} at line {line_no}")
            seen.add(image_id)
            diagnostic = payload["cell_centroid_diagnostic"]
            rows.append(
                {
                    "image_id": image_id,
                    "file_name": payload["image"]["file_name"],
                    "proposal_count": int(payload["output_proposal_count"]),
                    "sam_sec": float(payload["sam_sec"]),
                    **{field: diagnostic[field] for field in FIELDS},
                }
            )
    if not rows:
        raise ValueError(f"No records found in {source}")

    per_image = output_dir / "cell_centroid_movement_by_image.csv"
    with per_image.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    aggregate: dict = {
        "source": str(source),
        "image_count": len(rows),
        "total_input_points": len(rows) * 4096,
        "total_moved_points": int(sum(int(row["moved_point_count"]) for row in rows)),
        "total_proposals": int(sum(int(row["proposal_count"]) for row in rows)),
        "total_sam_seconds": float(sum(float(row["sam_sec"]) for row in rows)),
        "metrics": {},
    }
    aggregate["overall_moved_fraction"] = (
        aggregate["total_moved_points"] / aggregate["total_input_points"]
    )
    for field in FIELDS:
        values = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
        aggregate["metrics"][field] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p05": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    aggregate_path = output_dir / "cell_centroid_movement_summary.json"
    aggregate_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    print(f"Saved: {per_image}")
    print(f"Saved: {aggregate_path}")
    print(
        f"images={aggregate['image_count']} "
        f"moved={aggregate['total_moved_points']}/{aggregate['total_input_points']} "
        f"({100.0 * aggregate['overall_moved_fraction']:.2f}%) "
        f"proposals={aggregate['total_proposals']}"
    )


if __name__ == "__main__":
    main()
