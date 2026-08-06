#!/usr/bin/env python3
"""Create representative visualizations for Phase 17 error taxonomy."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_TAXONOMY_DIR = (
    THIS_DIR
    / "SAM evaluation/phase17_openended_error_taxonomy/"
    / "trackA_50img_top5_redbox_phase15e_norm_v2"
)

BUCKETS = [
    "good_mask_correct_label",
    "good_mask_wrong_label",
    "good_mask_nonevaluable_label",
    "bad_mask_evaluable_label",
    "bad_mask_nonevaluable_label",
]

BUCKET_LABELS = {
    "good_mask_correct_label": "Good mask\ncorrect label",
    "good_mask_wrong_label": "Good mask\nwrong label",
    "good_mask_nonevaluable_label": "Good mask\nnon-evaluable",
    "bad_mask_evaluable_label": "Bad mask\nevaluable label",
    "bad_mask_nonevaluable_label": "Bad mask\nnon-evaluable",
}

COLORS = {
    "good_mask_correct_label": "#2ca25f",
    "good_mask_wrong_label": "#fdae61",
    "good_mask_nonevaluable_label": "#fee08b",
    "bad_mask_evaluable_label": "#80b1d3",
    "bad_mask_nonevaluable_label": "#bdbdbd",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize Phase 17 open-ended error taxonomy results."
    )
    parser.add_argument(
        "--taxonomy-dir",
        default=str(DEFAULT_TAXONOMY_DIR),
        help="Directory containing Phase 17 taxonomy CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Visualization output directory. Default: <taxonomy-dir>/visualizations.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in {"", None} else 0.0


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return int(float(value)) if value not in {"", None} else 0


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_bucket_overview(taxonomy_dir: Path, output_dir: Path) -> Path:
    rows = read_csv(taxonomy_dir / "openended_error_taxonomy_by_bucket.csv")
    thresholds = sorted({row["threshold"] for row in rows}, key=float)
    by_threshold = {threshold: {} for threshold in thresholds}
    for row in rows:
        by_threshold[row["threshold"]][row["bucket"]] = as_float(row, "rate")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    left = [0.0 for _ in thresholds]
    y = list(range(len(thresholds)))

    for bucket in BUCKETS:
        values = [by_threshold[t].get(bucket, 0.0) for t in thresholds]
        bars = ax.barh(
            y,
            values,
            left=left,
            color=COLORS[bucket],
            edgecolor="white",
            linewidth=0.8,
            label=BUCKET_LABELS[bucket].replace("\n", " "),
        )
        for i, (bar, value) in enumerate(zip(bars, values)):
            if value >= 0.045:
                ax.text(
                    left[i] + value / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value*100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )
        left = [l + v for l, v in zip(left, values)]

    ax.set_yticks(y, [f"IoU ≥ {float(t):.2f}" for t in thresholds])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of proposals")
    ax.set_title("Phase 17 Error Taxonomy: overall bucket split")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()

    out = output_dir / "phase17_error_taxonomy_bucket_overview.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def save_group_stacked(
    taxonomy_dir: Path,
    output_dir: Path,
    csv_name: str,
    group_key: str,
    title: str,
    out_name: str,
    threshold: float = 0.5,
) -> Path:
    rows = [
        row
        for row in read_csv(taxonomy_dir / csv_name)
        if abs(float(row["threshold"]) - threshold) < 1e-9
    ]

    # Put source stages in pipeline order; status labels by diagnostic relevance.
    if group_key == "source_stage_bucket":
        order = ["H1", "H2", "H3", "uniform"]
    elif group_key == "label_status":
        order = [
            "valid_lvis",
            "synonym_mapped",
            "unknown",
            "invalid",
            "generic",
            "background",
            "part",
        ]
    else:
        order = sorted(row[group_key] for row in rows)
    rank = {name: i for i, name in enumerate(order)}
    rows = sorted(rows, key=lambda row: rank.get(row[group_key], 999))

    groups = [row[group_key] for row in rows]
    y = list(range(len(groups)))
    fig_height = max(4.5, 0.55 * len(groups) + 1.5)
    fig, ax = plt.subplots(figsize=(9.6, fig_height))

    left = [0.0 for _ in rows]
    for bucket in BUCKETS:
        rate_key = f"{bucket}_rate"
        values = [as_float(row, rate_key) for row in rows]
        bars = ax.barh(
            y,
            values,
            left=left,
            color=COLORS[bucket],
            edgecolor="white",
            linewidth=0.8,
            label=BUCKET_LABELS[bucket].replace("\n", " "),
        )
        for i, (bar, value) in enumerate(zip(bars, values)):
            if value >= 0.08:
                ax.text(
                    left[i] + value / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value*100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )
        left = [l + v for l, v in zip(left, values)]

    labels = [
        f"{group}\n(n={as_int(row, 'proposal_count')})" for group, row in zip(groups, rows)
    ]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share within group")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()

    out = output_dir / out_name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    args = parse_args()
    taxonomy_dir = Path(args.taxonomy_dir).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else taxonomy_dir / "visualizations"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    outputs = [
        save_bucket_overview(taxonomy_dir, output_dir),
        save_group_stacked(
            taxonomy_dir,
            output_dir,
            "openended_error_taxonomy_by_source_stage.csv",
            "source_stage_bucket",
            "Phase 17 Error Taxonomy by source/stage (IoU ≥ 0.50)",
            "phase17_error_taxonomy_by_source_stage_iou050.png",
        ),
        save_group_stacked(
            taxonomy_dir,
            output_dir,
            "openended_error_taxonomy_by_label_status.csv",
            "label_status",
            "Phase 17 Error Taxonomy by label status (IoU ≥ 0.50)",
            "phase17_error_taxonomy_by_label_status_iou050.png",
        ),
    ]

    print("saved visualizations:")
    for out in outputs:
        print(out)


if __name__ == "__main__":
    main()
