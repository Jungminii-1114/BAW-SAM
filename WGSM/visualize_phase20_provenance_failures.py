#!/usr/bin/env python3
"""Create report figures from Phase 20 provenance failure decomposition."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VARIANT_ORDER = (
    "DenseGrid-128",
    "UniformOnly-128",
    "Hybrid-M32-raw-u0.75",
    "Hybrid-M32-rank_percentile-u0.75",
)
SHORT = {
    "DenseGrid-128": "DenseGrid",
    "UniformOnly-128": "Uniform",
    "Hybrid-M32-raw-u0.75": "Hybrid Raw",
    "Hybrid-M32-rank_percentile-u0.75": "Hybrid Rank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def coarse_failure(stage: str) -> str:
    if stage == "success":
        return "Success"
    if stage == "no_usable_raw_mask_no_point":
        return "No raw mask / no point"
    if stage == "no_usable_raw_mask_with_point":
        return "No raw mask / point present"
    if stage.startswith("postprocess_"):
        return "Postprocess"
    return "VLM / mapping"


def plot_failure_taxonomy(run_dir: Path) -> Path:
    rows = read_csv(run_dir / "phase20_failure_summary.csv")
    selected = [
        row
        for row in rows
        if float(row["iou_threshold"]) == 0.5 and row["size_bucket"] == "all"
    ]
    variants = [variant for variant in VARIANT_ORDER if any(r["variant"] == variant for r in selected)]
    categories = (
        "Success",
        "No raw mask / no point",
        "No raw mask / point present",
        "Postprocess",
        "VLM / mapping",
    )
    colors = ("#54A24B", "#E45756", "#F2CF5B", "#4C78A8", "#B279A2")
    values = {variant: defaultdict(float) for variant in variants}
    for row in selected:
        values[row["variant"]][coarse_failure(row["failure_stage"])] += float(row["rate"])

    fig, axis = plt.subplots(figsize=(11.5, 6.2))
    x = np.arange(len(variants))
    bottom = np.zeros(len(variants))
    for category, color in zip(categories, colors):
        heights = np.asarray([values[variant][category] * 100.0 for variant in variants])
        bars = axis.bar(x, heights, bottom=bottom, label=category, color=color)
        for bar, height, base in zip(bars, heights, bottom):
            if height >= 5:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + height / 2,
                    f"{height:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        bottom += heights
    axis.set_xticks(x, [SHORT[variant] for variant in variants])
    axis.set_ylabel("Fraction of LVIS GT annotations (%)")
    axis.set_title("Phase 20 Earliest Failure Stage at IoU 0.50", fontweight="bold")
    axis.set_ylim(0, 100)
    axis.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    output = run_dir / "phase20_failure_taxonomy_iou50.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_stage_oracles(run_dir: Path) -> Path:
    rows = read_csv(run_dir / "phase20_oracle_stage_summary.csv")
    variants = [variant for variant in VARIANT_ORDER if any(r["variant"] == variant for r in rows)]
    sizes = ("small", "medium", "large", "all")
    stages = (
        ("raw_any_mask_oracle_rate", "Any raw SAM mask"),
        ("postprocess_mask_oracle_rate", "Postprocess mask oracle"),
        ("final_class_aware_hit_rate", "Final class-aware hit"),
    )
    lookup = {
        (row["variant"], row["size_bucket"]): row
        for row in rows
        if float(row["iou_threshold"]) == 0.5
    }
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), sharey=True)
    colors = ("#4C78A8", "#F58518", "#54A24B", "#B279A2")
    x = np.arange(len(stages))
    for axis, size in zip(axes.ravel(), sizes):
        for variant, color in zip(variants, colors):
            row = lookup[(variant, size)]
            axis.plot(
                x,
                [float(row[key]) * 100.0 for key, _ in stages],
                marker="o",
                linewidth=2,
                label=SHORT[variant],
                color=color,
            )
        axis.set_xticks(x, [label for _, label in stages], rotation=20, ha="right")
        axis.set_title(f"{size.capitalize()} GT", fontweight="bold")
        axis.set_ylabel("Oracle/hit rate (%)")
        axis.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "Phase 20 Causal Stage Oracles at IoU 0.50",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output = run_dir / "phase20_stage_oracles_iou50.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_paired_outcomes(run_dir: Path) -> Path:
    rows = read_csv(run_dir / "phase20_paired_gt_outcome_summary.csv")
    comparators = sorted({row["comparator"] for row in rows}, key=lambda x: VARIANT_ORDER.index(x))
    sizes = ("all", "small", "medium", "large")
    lookup = defaultdict(int)
    for row in rows:
        if float(row["iou_threshold"]) == 0.5:
            lookup[(row["comparator"], row["size_bucket"], row["outcome"])] = int(row["count"])
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 5.2), sharey=True)
    x = np.arange(len(comparators))
    width = 0.36
    for axis, size in zip(axes, sizes):
        raw_only = [lookup[(variant, size, "raw_only")] for variant in comparators]
        other_only = [lookup[(variant, size, "comparator_only")] for variant in comparators]
        axis.bar(x - width / 2, raw_only, width, label="Raw only", color="#54A24B")
        axis.bar(x + width / 2, other_only, width, label="Comparator only", color="#E45756")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, [SHORT[v] for v in comparators], rotation=25, ha="right")
        axis.set_title(size.capitalize(), fontweight="bold")
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("GT annotations")
    axes[0].legend(fontsize=8)
    fig.suptitle("Phase 20 Paired GT Wins and Losses at IoU 0.50", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output = run_dir / "phase20_paired_wins_losses_iou50.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    outputs = (
        plot_failure_taxonomy(run_dir),
        plot_stage_oracles(run_dir),
        plot_paired_outcomes(run_dir),
    )
    for output in outputs:
        print(f"saved: {output}")


if __name__ == "__main__":
    main()
