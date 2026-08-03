#!/usr/bin/env python3
"""Create publication-oriented figures from Phase 21B rank attribution."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TOP_N = 4
VARIANT_LABELS = {
    "DenseGrid-128": "DenseGrid",
    "UniformOnly-128": "Uniform",
    "Hybrid-M32-raw-u0.75": "Hybrid-Raw",
    "Hybrid-M32-rank_percentile-u0.75": "Hybrid-Rank",
}
COLORS = {
    "DenseGrid-128": "#4C78A8",
    "UniformOnly-128": "#9C9C9C",
    "Hybrid-M32-raw-u0.75": "#E45756",
    "Hybrid-M32-rank_percentile-u0.75": "#72B7B2",
}
STAGE_COLORS = {
    "dense_grid": "#4C78A8",
    "uniform": "#9C9C9C",
    "H1": "#F2CF5B",
    "H2": "#B279A2",
    "H3": "#59A14F",
    "none": "#BAB0AC",
}


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default = here / "SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.50, choices=(0.50, 0.75))
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {path}")


def plot_cumulative(rows: list[dict[str, str]], threshold: float, output: Path) -> None:
    selected = [
        row for row in rows
        if abs(float(row["iou_threshold"]) - threshold) < 1e-8
    ]
    sizes = ("all", "small", "medium", "large")
    titles = ("All GT", "Small", "Medium", "Large")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), sharex=True)
    for ax, size, title in zip(axes.flat, sizes, titles):
        for variant in VARIANT_LABELS:
            data = sorted(
                [r for r in selected if r["variant"] == variant and r["size_bucket"] == size],
                key=lambda r: int(r["category_top_n"]),
            )
            if not data:
                continue
            x = [int(r["category_top_n"]) for r in data]
            y = [100 * float(r["cumulative_hit_rate"]) for r in data]
            ax.plot(x, y, marker="o", linewidth=2.2, color=COLORS[variant], label=VARIANT_LABELS[variant])
        ax.set_title(title, fontweight="bold")
        ax.set_xticks((1, 2, 3, 4))
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylabel("GT recovered (%)")
    axes[1, 0].set_xlabel("Category Top-N")
    axes[1, 1].set_xlabel("Category Top-N")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle(f"Phase 21B — Cumulative GT Recovery by Category Rank (IoU {threshold:.2f})", y=1.055, fontsize=15, fontweight="bold")
    fig.text(0.5, -0.01, "Recall attribution only; this is not official LVIS AP (false positives and score ordering are excluded).", ha="center", fontsize=9, color="#444444")
    fig.tight_layout()
    save(fig, output / f"phase21b_cumulative_recovery_iou{int(threshold*100):02d}.png")


def plot_incremental(rows: list[dict[str, str]], threshold: float, output: Path) -> None:
    variant = "Hybrid-M32-raw-u0.75"
    sizes = ("small", "medium", "large")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, size in zip(axes, sizes):
        data = sorted(
            [
                row for row in rows
                if row["variant"] == variant
                and row["size_bucket"] == size
                and abs(float(row["iou_threshold"]) - threshold) < 1e-8
            ],
            key=lambda row: int(row["category_top_n"]),
        )
        ranks = [int(row["category_top_n"]) for row in data]
        values = [100 * float(row["incremental_recovered_rate"]) for row in data]
        bars = ax.bar(ranks, values, color=["#E45756", "#F28E2B", "#EDC948", "#76B7B2"])
        for bar, row in zip(bars, data):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, row["incremental_recovered_count"], ha="center", va="bottom", fontsize=9)
        ax.set_title(size.capitalize(), fontweight="bold")
        ax.set_xticks((1, 2, 3, 4))
        ax.set_xlabel("First correct category rank")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Incrementally recovered GT / all GT (%)")
    fig.suptitle(f"Hybrid-Raw: Where New GT Recoveries Enter (IoU {threshold:.2f})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, output / f"phase21b_rank_by_size_iou{int(threshold*100):02d}.png")


def plot_source_stage(rows: list[dict[str, str]], threshold: float, output: Path) -> None:
    variant = "Hybrid-M32-raw-u0.75"
    selected = [
        row for row in rows
        if row["variant"] == variant
        and row["size_bucket"] == "all"
        and abs(float(row["iou_threshold"]) - threshold) < 1e-8
    ]
    stages = [stage for stage in ("uniform", "H1", "H2", "H3", "dense_grid", "none") if any(r["stage_or_source"] == stage for r in selected)]
    by_key = {(int(r["first_recovery_rank"]), r["stage_or_source"]): int(r["count"]) for r in selected}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bottoms = np.zeros(4)
    for stage in stages:
        values = np.asarray([by_key.get((rank, stage), 0) for rank in range(1, 5)])
        ax.bar(range(1, 5), values, bottom=bottoms, label=stage, color=STAGE_COLORS.get(stage, "#BAB0AC"))
        bottoms += values
    ax.set_xticks((1, 2, 3, 4))
    ax.set_xlabel("First correct category rank")
    ax.set_ylabel("Recovered GT count")
    ax.set_title(f"Hybrid-Raw Recovery Provenance (IoU {threshold:.2f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(title="Representative source/stage", frameon=False, ncol=3)
    fig.tight_layout()
    save(fig, output / f"phase21b_rank_by_source_stage_iou{int(threshold*100):02d}.png")


def plot_bottleneck_decomposition(
    rows: list[dict[str, str]], threshold: float, output: Path
) -> None:
    """Separate proposal/mask failure from Top-4 category-mapping failure."""
    sizes = ("all", "small", "medium", "large")
    titles = ("All GT", "Small", "Medium", "Large")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, size, title in zip(axes.flat, sizes, titles):
        data = {
            row["variant"]: row
            for row in rows
            if row["size_bucket"] == size
            and int(row["category_top_n"]) == TOP_N
            and abs(float(row["iou_threshold"]) - threshold) < 1e-8
        }
        variants = list(VARIANT_LABELS)
        recovered = np.asarray(
            [100 * float(data[v]["mapping_top4_hit_rate"]) for v in variants]
        )
        mapping_miss = np.asarray(
            [
                100
                * (
                    float(data[v]["mask_reachable_rate"])
                    - float(data[v]["mapping_top4_hit_rate"])
                )
                for v in variants
            ]
        )
        mask_unreachable = 100 - recovered - mapping_miss
        x = np.arange(len(variants))
        ax.bar(x, recovered, color="#59A14F", label="Recovered within Top-4")
        ax.bar(x, mapping_miss, bottom=recovered, color="#F28E2B", label="Mapping miss within Top-4")
        ax.bar(x, mask_unreachable, bottom=recovered + mapping_miss, color="#D9D9D9", label="Mask unreachable")
        ax.set_xticks(x, [VARIANT_LABELS[v] for v in variants], rotation=18, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylabel("GT share (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle(
        f"Phase 21B — Mask vs Category-Mapping Bottlenecks (IoU {threshold:.2f})",
        y=1.055,
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, output / f"phase21b_bottleneck_decomposition_iou{int(threshold*100):02d}.png")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir or input_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cumulative = read_csv(input_dir / "phase21b_cumulative_recovery.csv")
    source = read_csv(input_dir / "phase21b_rank_by_source_stage.csv")
    plot_cumulative(cumulative, args.iou_threshold, output_dir)
    plot_incremental(cumulative, args.iou_threshold, output_dir)
    plot_source_stage(source, args.iou_threshold, output_dir)
    plot_bottleneck_decomposition(cumulative, args.iou_threshold, output_dir)


if __name__ == "__main__":
    main()
