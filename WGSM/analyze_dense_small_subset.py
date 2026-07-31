"""
Phase 11 — Dense-small-instance subset analysis.

This script does not rerun SAM. It reuses Phase 10 metric CSV files:

    lvis_gt_metric_by_case.csv
    lvis_gt_metric_by_case_size.csv

It defines a dense-small subset using the UniformOnly-128 small-size rows:

    small_gt_count >= --small-gt-threshold

Then it reports:

1. Which images are in the subset.
2. Overall metrics by variant on those images.
3. Small/medium/large size-stratified metrics by variant on those images.

The goal is to test the main Phase 10 caveat:

    Does dense-small-heavy LVIS content favor raw/u0.75/uniform over
    rank_percentile?
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = THIS_DIR / "SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1"
SIZE_BUCKETS = ("small", "medium", "large")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze dense-small-heavy subset from an existing LVIS metric run."
    )
    parser.add_argument(
        "--run-dir",
        default=str(DEFAULT_RUN_DIR),
        help="Run directory containing lvis_metrics/*.csv",
    )
    parser.add_argument(
        "--small-gt-threshold",
        type=int,
        default=20,
        help="Dense-small subset threshold: include images with small_gt_count >= this value.",
    )
    parser.add_argument(
        "--reference-variant",
        default="UniformOnly-128",
        help=(
            "Variant used only to identify image-level small GT counts. "
            "GT counts are variant-independent, so any evaluated variant should work."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to <run-dir>/lvis_metrics.",
    )
    return parser.parse_args()


def resolve_path(path_like):
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def f(row, key):
    return float(row[key])


def i(row, key):
    return int(float(row[key]))


def macro_average(rows, key):
    return float(sum(f(row, key) for row in rows) / len(rows)) if rows else 0.0


def sum_int(rows, key):
    return int(sum(i(row, key) for row in rows))


def aggregate_metric_rows(rows, group_keys):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)

    out_rows = []
    for key, rs in sorted(grouped.items()):
        gt_sum = sum_int(rs, "gt_count")
        hit_50_sum = sum_int(rs, "hit_50") if "hit_50" in rs[0] else None
        hit_75_sum = sum_int(rs, "hit_75") if "hit_75" in rs[0] else None

        out = {group_keys[idx]: value for idx, value in enumerate(key)}
        out.update(
            {
                "n_images": len(rs),
                "gt_count_sum": gt_sum,
                "pred_after_mean": macro_average(rs, "pred_after"),
                "recall_50_macro": macro_average(rs, "recall_50"),
                "recall_75_macro": macro_average(rs, "recall_75"),
                "mean_recall_50_95_macro": macro_average(rs, "mean_recall_50_95"),
                "max_iou_mean_macro": macro_average(rs, "max_iou_mean"),
                "dup_before_mean": macro_average(rs, "dup_before"),
                "dup_after_mean": macro_average(rs, "dup_after"),
            }
        )

        if hit_50_sum is not None and gt_sum > 0:
            out.update(
                {
                    "hit_50_sum": hit_50_sum,
                    "hit_75_sum": hit_75_sum,
                    "recall_50_micro": hit_50_sum / gt_sum,
                    "recall_75_micro": hit_75_sum / gt_sum,
                }
            )
        else:
            out.update(
                {
                    "hit_50_sum": "",
                    "hit_75_sum": "",
                    "recall_50_micro": "",
                    "recall_75_micro": "",
                }
            )

        out_rows.append(out)

    return out_rows


def add_hit_counts_to_overall_rows(overall_rows, size_rows):
    """Overall metric CSV lacks hit_50/hit_75. Recover them by summing size rows."""
    hits_by_case = {}
    for row in size_rows:
        key = (row["variant"], row["image_stem"])
        hits_by_case.setdefault(key, {"hit_50": 0, "hit_75": 0})
        hits_by_case[key]["hit_50"] += i(row, "hit_50")
        hits_by_case[key]["hit_75"] += i(row, "hit_75")

    enriched = []
    for row in overall_rows:
        row = dict(row)
        key = (row["variant"], row["image_stem"])
        hits = hits_by_case.get(key)
        if hits is None:
            row["hit_50"] = ""
            row["hit_75"] = ""
        else:
            row["hit_50"] = hits["hit_50"]
            row["hit_75"] = hits["hit_75"]
        enriched.append(row)
    return enriched


def main():
    args = parse_args()
    run_dir = resolve_path(args.run_dir)
    metrics_dir = run_dir / "lvis_metrics"
    output_dir = resolve_path(args.output_dir) if args.output_dir else metrics_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    overall_csv = metrics_dir / "lvis_gt_metric_by_case.csv"
    size_csv = metrics_dir / "lvis_gt_metric_by_case_size.csv"

    overall_rows = read_csv(overall_csv)
    size_rows = read_csv(size_csv)
    overall_rows = add_hit_counts_to_overall_rows(overall_rows, size_rows)

    reference_small_rows = [
        row
        for row in size_rows
        if row["variant"] == args.reference_variant
        and row["size"] == "small"
        and i(row, "gt_count") >= args.small_gt_threshold
    ]
    if not reference_small_rows:
        raise RuntimeError(
            "No dense-small images found. Try lowering --small-gt-threshold "
            f"(current={args.small_gt_threshold})."
        )

    dense_image_stems = {row["image_stem"] for row in reference_small_rows}
    dense_images = sorted(
        [
            {
                "image_id": i(row, "image_id"),
                "image_stem": row["image_stem"],
                "small_gt_count": i(row, "gt_count"),
            }
            for row in reference_small_rows
        ],
        key=lambda x: (-x["small_gt_count"], x["image_stem"]),
    )

    subset_overall_rows = [
        row for row in overall_rows if row["image_stem"] in dense_image_stems
    ]
    subset_size_rows = [
        row for row in size_rows if row["image_stem"] in dense_image_stems
    ]

    by_variant = aggregate_metric_rows(subset_overall_rows, ["variant"])
    by_variant_size = aggregate_metric_rows(subset_size_rows, ["variant", "size"])

    threshold_tag = f"smallgte{args.small_gt_threshold}"
    out_images = output_dir / f"dense_small_subset_images_{threshold_tag}.json"
    out_by_case = output_dir / f"dense_small_subset_by_case_{threshold_tag}.csv"
    out_by_case_size = output_dir / f"dense_small_subset_by_case_size_{threshold_tag}.csv"
    out_by_variant = output_dir / f"dense_small_subset_by_variant_{threshold_tag}.csv"
    out_by_variant_size = output_dir / f"dense_small_subset_by_variant_size_{threshold_tag}.csv"

    with out_images.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "run_dir": str(run_dir),
                "small_gt_threshold": args.small_gt_threshold,
                "reference_variant": args.reference_variant,
                "num_dense_images": len(dense_images),
                "images": dense_images,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    write_csv(out_by_case, subset_overall_rows)
    write_csv(out_by_case_size, subset_size_rows)
    write_csv(out_by_variant, by_variant)
    write_csv(out_by_variant_size, by_variant_size)

    print("run_dir:", run_dir)
    print("small_gt_threshold:", args.small_gt_threshold)
    print("dense images:", len(dense_images))
    print("saved:", out_images)
    print("saved:", out_by_case)
    print("saved:", out_by_case_size)
    print("saved:", out_by_variant)
    print("saved:", out_by_variant_size)

    print("\nDense images:")
    for image in dense_images:
        print(image["image_stem"], "small_gt=", image["small_gt_count"])

    print("\nOverall by variant:")
    for row in by_variant:
        print(
            row["variant"],
            "n=",
            row["n_images"],
            "gt=",
            row["gt_count_sum"],
            "R50_macro=",
            round(float(row["recall_50_macro"]), 4),
            "R75_macro=",
            round(float(row["recall_75_macro"]), 4),
            "mR_macro=",
            round(float(row["mean_recall_50_95_macro"]), 4),
            "R50_micro=",
            round(float(row["recall_50_micro"]), 4),
            "R75_micro=",
            round(float(row["recall_75_micro"]), 4),
        )

    print("\nSmall-size rows by variant:")
    for row in by_variant_size:
        if row["size"] != "small":
            continue
        print(
            row["variant"],
            "small_gt=",
            row["gt_count_sum"],
            "R50_macro=",
            round(float(row["recall_50_macro"]), 4),
            "R75_macro=",
            round(float(row["recall_75_macro"]), 4),
            "mR_macro=",
            round(float(row["mean_recall_50_95_macro"]), 4),
            "R50_micro=",
            round(float(row["recall_50_micro"]), 4),
            "R75_micro=",
            round(float(row["recall_75_micro"]), 4),
        )


if __name__ == "__main__":
    main()
