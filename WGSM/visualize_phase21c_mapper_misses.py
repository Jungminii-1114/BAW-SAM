#!/usr/bin/env python3
"""Visualize Phase 21C mapper-miss causal audit outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RAW = "Hybrid-M32-raw-u0.75"
VARIANTS = (
    "DenseGrid-128",
    "UniformOnly-128",
    RAW,
    "Hybrid-M32-rank_percentile-u0.75",
)
VARIANT_LABELS = {
    "DenseGrid-128": "DenseGrid",
    "UniformOnly-128": "Uniform",
    RAW: "Hybrid-Raw",
    "Hybrid-M32-rank_percentile-u0.75": "Hybrid-Rank",
}
CAUSES = (
    "mapper_retrieval_or_fusion_miss",
    "vlm_wrong_lvis_category",
    "vlm_non_lvis_or_unevaluable",
    "vlm_unknown",
    "vlm_missing",
)
CAUSE_LABELS = {
    "mapper_retrieval_or_fusion_miss": "Mapper retrieval/fusion",
    "vlm_wrong_lvis_category": "Wrong LVIS category",
    "vlm_non_lvis_or_unevaluable": "Non-LVIS / unevaluable",
    "vlm_unknown": "Unknown",
    "vlm_missing": "Missing",
}
CAUSE_COLORS = {
    "mapper_retrieval_or_fusion_miss": "#4C78A8",
    "vlm_wrong_lvis_category": "#E45756",
    "vlm_non_lvis_or_unevaluable": "#F2CF5B",
    "vlm_unknown": "#B279A2",
    "vlm_missing": "#BAB0AC",
}


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default = here / "SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.50, choices=(0.50, 0.75))
    parser.add_argument("--top-confusions", type=int, default=15)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {path}")


def cause_lookup(rows: list[dict[str, str]], threshold: float) -> dict[tuple, float]:
    return {
        (row["variant"], row["size_bucket"], row["primary_cause"]): 100
        * float(row["rate_among_mapping_misses"])
        for row in rows
        if abs(float(row["iou_threshold"]) - threshold) < 1e-8
    }


def plot_cause_decomposition(
    rows: list[dict[str, str]], threshold: float, output: Path
) -> None:
    lookup = cause_lookup(rows, threshold)
    sizes = ("all", "small", "medium", "large")
    titles = ("All mapping misses", "Small", "Medium", "Large")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, size, title in zip(axes.flat, sizes, titles):
        x = np.arange(len(VARIANTS))
        bottom = np.zeros(len(VARIANTS))
        for cause in CAUSES:
            values = np.asarray([lookup.get((v, size, cause), 0.0) for v in VARIANTS])
            ax.bar(
                x,
                values,
                bottom=bottom,
                color=CAUSE_COLORS[cause],
                label=CAUSE_LABELS[cause],
            )
            bottom += values
        ax.set_xticks(x, [VARIANT_LABELS[v] for v in VARIANTS], rotation=18, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of Top-4 mapping misses (%)")
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        f"Phase 21C — Why Top-4 Category Mapping Fails (IoU {threshold:.2f})",
        y=1.07,
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, output / f"phase21c_cause_decomposition_iou{int(threshold*100):02d}.png")


def plot_raw_cause_by_size(
    rows: list[dict[str, str]], threshold: float, output: Path
) -> None:
    lookup = cause_lookup(rows, threshold)
    sizes = ("small", "medium", "large")
    x = np.arange(len(sizes))
    bottom = np.zeros(len(sizes))
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for cause in CAUSES:
        values = np.asarray([lookup.get((RAW, size, cause), 0.0) for size in sizes])
        ax.bar(x, values, bottom=bottom, color=CAUSE_COLORS[cause], label=CAUSE_LABELS[cause])
        bottom += values
    ax.set_xticks(x, [size.capitalize() for size in sizes])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of Top-4 mapping misses (%)")
    ax.set_title(f"Hybrid-Raw Mapper-Miss Causes by Object Size (IoU {threshold:.2f})", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    save(fig, output / f"phase21c_cause_by_size_iou{int(threshold*100):02d}.png")


def plot_headroom(rows: list[dict[str, str]], threshold: float, output: Path) -> None:
    selected = {
        (row["variant"], row["size_bucket"]): row
        for row in rows
        if abs(float(row["iou_threshold"]) - threshold) < 1e-8
    }
    sizes = ("all", "small", "medium", "large")
    titles = ("All GT", "Small", "Medium", "Large")
    stack = (
        ("current_hit4_rate", "Current Top-4 hit", "#59A14F"),
        ("mapper_fix_headroom_rate", "Mapper-fix headroom", "#4C78A8"),
        ("vlm_semantics_headroom_rate", "VLM/semantic headroom", "#F28E2B"),
        ("mask_unreachable_rate", "Mask unreachable", "#D9D9D9"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, size, title in zip(axes.flat, sizes, titles):
        x = np.arange(len(VARIANTS))
        bottom = np.zeros(len(VARIANTS))
        for field, label, color in stack:
            values = np.asarray(
                [
                    100 * float(selected[(v, size)][field])
                    if (v, size) in selected
                    else 0.0
                    for v in VARIANTS
                ]
            )
            ax.bar(x, values, bottom=bottom, color=color, label=label)
            bottom += values
        ax.set_xticks(x, [VARIANT_LABELS[v] for v in VARIANTS], rotation=18, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_ylabel("GT share (%)")
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        f"Phase 21C — Current Recovery and Causal Headroom (IoU {threshold:.2f})",
        y=1.07,
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.005,
        "GT-recall oracle decomposition only; these segments are not AP gains.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout()
    save(fig, output / f"phase21c_headroom_oracle_iou{int(threshold*100):02d}.png")


def plot_confusions(
    rows: list[dict[str, str]], threshold: float, output: Path, top_n: int
) -> None:
    selected = [
        row
        for row in rows
        if row["variant"] == RAW
        and abs(float(row["iou_threshold"]) - threshold) < 1e-8
    ]
    selected.sort(key=lambda row: int(row["count"]), reverse=True)
    selected = selected[:top_n]
    if not selected:
        print("No wrong-LVIS-category confusion rows to plot.")
        return
    labels = [
        f"{row['gt_category_name']}  ←  {row['vlm_category_name']}"
        for row in selected
    ][::-1]
    values = [int(row["count"]) for row in selected][::-1]
    fig, ax = plt.subplots(figsize=(10.5, max(5.0, 0.38 * len(selected) + 1.8)))
    bars = ax.barh(np.arange(len(labels)), values, color="#E45756")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("GT mapping-miss count")
    ax.set_title(
        f"Hybrid-Raw: Most Frequent VLM→GT Category Confusions (IoU {threshold:.2f})",
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.22)
    for bar, value in zip(bars, values):
        ax.text(value + 0.1, bar.get_y() + bar.get_height() / 2, str(value), va="center")
    fig.tight_layout()
    save(fig, output / f"phase21c_top_confusions_iou{int(threshold*100):02d}.png")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir or input_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    causes = read_csv(input_dir / "phase21c_cause_summary.csv")
    headroom = read_csv(input_dir / "phase21c_headroom_oracle.csv")
    confusion_path = input_dir / "phase21c_vlm_gt_confusion.csv"
    confusions = read_csv(confusion_path) if confusion_path.exists() else []
    plot_cause_decomposition(causes, args.iou_threshold, output_dir)
    plot_raw_cause_by_size(causes, args.iou_threshold, output_dir)
    plot_headroom(headroom, args.iou_threshold, output_dir)
    plot_confusions(confusions, args.iou_threshold, output_dir, args.top_confusions)


if __name__ == "__main__":
    main()
