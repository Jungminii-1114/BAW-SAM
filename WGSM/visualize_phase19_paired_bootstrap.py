#!/usr/bin/env python3
"""Visualize the pre-registered Phase 19 paired-bootstrap outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RAW = "Hybrid-M32-raw-u0.75"
UNIFORM = "UniformOnly-128"
DISPLAY = {
    "DenseGrid-128": "DenseGrid",
    "UniformOnly-128": "Uniform",
    "Hybrid-M32-raw-u0.75": "Hybrid Raw",
    "Hybrid-M32-rank_percentile-u0.75": "Hybrid Rank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Phase 19 bootstrap distribution and forest plots."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def primary_distributions(run_dir: Path) -> Path:
    rows = read_csv(run_dir / "paired_differences_by_replicate.csv")
    uniform_rows = [
        row
        for row in rows
        if row["left_variant"] == RAW and row["right_variant"] == UNIFORM
    ]
    if not uniform_rows:
        raise RuntimeError("Raw-vs-Uniform bootstrap differences are missing.")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4))
    panels = (
        ("AP", "H1 primary: AP"),
        ("APs", "H2 gated key-secondary: APs"),
    )
    colors = ("#4C78A8", "#E45756")
    for axis, (metric, title), color in zip(axes, panels, colors):
        values = np.asarray([float(row[metric]) for row in uniform_rows])
        lower, upper = np.percentile(values, [2.5, 97.5])
        mean = float(np.mean(values))
        bins = max(12, min(45, int(np.sqrt(values.size) * 2)))
        axis.hist(values, bins=bins, color=color, alpha=0.78, edgecolor="white")
        axis.axvline(0.0, color="black", linestyle="--", linewidth=1.3, label="No difference")
        axis.axvline(mean, color="#222222", linewidth=1.8, label=f"Mean {mean:+.3f}")
        axis.axvspan(lower, upper, color=color, alpha=0.14, label="95% percentile CI")
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel("Hybrid Raw − Uniform (percentage points)")
        axis.set_ylabel("Bootstrap replicates")
        axis.grid(axis="y", alpha=0.22)
        axis.legend(fontsize=8)
        axis.text(
            0.02,
            0.97,
            f"B={values.size}\n95% CI [{lower:+.3f}, {upper:+.3f}]\n"
            f"P(Δ>0)={np.mean(values > 0):.3f}",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "#BBBBBB"},
        )

    fig.suptitle(
        "Phase 19 Paired Image Bootstrap: Confirmatory Effects",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Same resampled image occurrences are used for every variant; category Top-N=1.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.93))
    output = run_dir / "phase19_primary_delta_distributions.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def effect_forest(run_dir: Path) -> Path:
    rows = read_csv(run_dir / "phase19_paired_bootstrap_summary.csv")
    selected = [
        row
        for row in rows
        if row["family"]
        in {"confirmatory_fixed_sequence", "method_selection_secondary"}
    ]
    if not selected:
        raise RuntimeError("No confirmatory/method-selection rows were found.")

    labels = []
    observed = []
    lower = []
    upper = []
    colors = []
    for row in selected:
        labels.append(
            f"{row['metric']}: Raw − {DISPLAY.get(row['right_variant'], row['right_variant'])}"
        )
        observed.append(float(row["observed_delta_pp"]))
        lower.append(float(row["ci95_low_pp"]))
        upper.append(float(row["ci95_high_pp"]))
        colors.append(
            "#E45756"
            if row["family"] == "confirmatory_fixed_sequence"
            else "#4C78A8"
        )

    y = np.arange(len(selected))[::-1]
    fig, axis = plt.subplots(figsize=(11.8, 6.2))
    for index, position in enumerate(y):
        axis.errorbar(
            observed[index],
            position,
            xerr=[
                [observed[index] - lower[index]],
                [upper[index] - observed[index]],
            ],
            fmt="o",
            color=colors[index],
            ecolor=colors[index],
            capsize=4,
            linewidth=1.7,
        )
        axis.text(
            upper[index],
            position + 0.16,
            f"[{lower[index]:+.3f}, {upper[index]:+.3f}]",
            fontsize=8,
            ha="right",
        )
    axis.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    axis.set_yticks(y, labels)
    axis.set_xlabel("Observed effect with paired 95% bootstrap CI (%p)")
    axis.set_title(
        "Phase 19 Confirmatory and Method-Selection Effects",
        fontsize=15,
        fontweight="bold",
    )
    axis.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    output = run_dir / "phase19_effect_forest.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    first = primary_distributions(run_dir)
    second = effect_forest(run_dir)
    print(f"saved: {first}")
    print(f"saved: {second}")


if __name__ == "__main__":
    main()
