"""Presentation figures for the Phase 22 50-image front-end diagnostic."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OPERATORS = ("swt_haar_l3", "gaussian_sobel_l3", "gaussian_log_l3")
LABELS = ("SWT-Haar-L3", "Gaussian-Sobel-L3", "Gaussian-LoG-L3")
COLORS = ("#2F5597", "#70AD47", "#ED7D31")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default=(
            "SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1/"
            "phase22_candidate_count_by_operator.csv"
        ),
    )
    p.add_argument(
        "--output-dir",
        default="SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1",
    )
    return p.parse_args()


def mean(rows: list[dict], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(open(args.input, encoding="utf-8")))
    by_operator = {
        operator: [row for row in rows if row["operator"] == operator]
        for operator in OPERATORS
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    region_values = [mean(by_operator[o], "region_count") for o in OPERATORS]
    axes[0].bar(LABELS, region_values, color=COLORS)
    axes[0].set_title("Final sampling regions")
    axes[0].set_ylabel("Mean count / image")

    x = np.arange(len(LABELS))
    width = 0.25
    for offset, stage, color in zip((-width, 0, width), ("H1", "H2", "H3"), ("#5B9BD5", "#A5A5A5", "#FFC000")):
        values = [mean(by_operator[o], f"{stage}_candidate_count") for o in OPERATORS]
        axes[1].bar(x + offset, values, width, label=stage, color=color)
    axes[1].set_xticks(x, LABELS, rotation=15, ha="right")
    axes[1].set_title("Candidate-pool density")
    axes[1].set_ylabel("Mean candidates / image")
    axes[1].legend(frameon=False)

    runtime_values = [mean(by_operator[o], "front_end_sec") for o in OPERATORS]
    axes[2].bar(LABELS, runtime_values, color=COLORS)
    axes[2].set_title("Front-end runtime")
    axes[2].set_ylabel("Seconds / image")
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Phase 22B: Frozen Threshold Produces Operator-Specific Candidate Density", fontsize=14, weight="bold")
    fig.tight_layout()
    path1 = out / "phase22_frontend_candidate_flow.png"
    fig.savefig(path1, dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(3)
    width = 0.24
    for index, (operator, label, color) in enumerate(zip(OPERATORS, LABELS, COLORS)):
        selected = by_operator[operator]
        cap_rates = [
            100.0 * np.mean([row[f"L{level}_cap_applied"].lower() == "true" for row in selected])
            for level in (1, 2, 3)
        ]
        removed = [mean(selected, f"L{level}_cap_removed_count") for level in (1, 2, 3)]
        axes[0].bar(x + (index - 1) * width, cap_rates, width, label=label, color=color)
        axes[1].bar(x + (index - 1) * width, removed, width, label=label, color=color)
    axes[0].set_title("Component-cap activation")
    axes[0].set_ylabel("Images with cap active (%)")
    axes[1].set_title("Components removed by cap")
    axes[1].set_ylabel("Mean count / image")
    for ax in axes:
        ax.set_xticks(x, ("Level 1", "Level 2", "Level 3"))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Phase 22B: Component Cap Is a Major Mediator", fontsize=14, weight="bold")
    fig.tight_layout()
    path2 = out / "phase22_component_cap_profile.png"
    fig.savefig(path2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path1.resolve()}")
    print(f"saved: {path2.resolve()}")


if __name__ == "__main__":
    main()
