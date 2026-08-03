#!/usr/bin/env python3
"""Create reproducible report figures for Phase 18 official LVIS mask AP/AR."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REMOTE_ROOT = Path(
    "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/phase17_controlled_sam_oed"
)
CODEX_MOUNT_ROOT = Path(
    "/home/ljm/Documents/Codex/remote/Jungmin/WGSM/"
    "SAM evaluation/phase17_controlled_sam_oed"
)
ROOT = REMOTE_ROOT if REMOTE_ROOT.is_dir() else CODEX_MOUNT_ROOT
OUTPUT = ROOT / "report_visualizations"

VARIANTS = [
    "DenseGrid-128",
    "UniformOnly-128",
    "Hybrid-M32-raw-u0.75",
    "Hybrid-M32-rank_percentile-u0.75",
]
SHORT = {
    "DenseGrid-128": "DenseGrid",
    "UniformOnly-128": "Uniform",
    "Hybrid-M32-raw-u0.75": "Hybrid Raw",
    "Hybrid-M32-rank_percentile-u0.75": "Hybrid Rank",
}
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
MAIN_KEYS = ["AP", "AP50", "AP75"]
SIZE_AP_KEYS = ["APs", "APm", "APl"]
SIZE_AR_KEYS = ["ARs@300", "ARm@300", "ARl@300"]
ALL_KEYS = [
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "APr",
    "APc",
    "APf",
    "AR@300",
    "ARs@300",
    "ARm@300",
    "ARl@300",
]


def load_one(folder: Path, pattern: str) -> dict:
    paths = list(folder.glob(pattern))
    if len(paths) != 1:
        raise RuntimeError(
            f"Expected exactly one {pattern!r} in {folder}, found {len(paths)}"
        )
    with paths[0].open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_results() -> tuple[dict, dict, dict]:
    mask: dict[int, dict[str, dict]] = {1: {}, 3: {}}
    bbox: dict[int, dict[str, dict]] = {1: {}, 3: {}}
    diagnostics: dict[int, dict[str, dict]] = {1: {}, 3: {}}

    for top_n in (1, 3):
        for variant in VARIANTS:
            mask_folder = (
                ROOT
                / "eval_lvis_mask"
                / f"topall_product_topn{top_n}"
                / variant
            )
            mask[top_n][variant] = load_one(mask_folder, "*_mask_metrics.json")
            diagnostics[top_n][variant] = load_one(
                mask_folder, "*_mask_diagnostics.json"
            )

            if top_n == 1:
                bbox_folder = (
                    ROOT
                    / "eval_lvis_map"
                    / "topall_subsetgt"
                    / f"{variant}_product_topn1"
                )
            else:
                bbox_folder = (
                    ROOT
                    / "eval_lvis_map"
                    / "topall_ablation"
                    / f"{variant}_product_topn3"
                )
            bbox[top_n][variant] = load_one(bbox_folder, "*_metrics.json")

    return mask, bbox, diagnostics


def annotate_bars(axis, bars, offset: float = 0.12) -> None:
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )


def plot_mask_overview(mask: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.7), sharey=True)
    x = np.arange(len(MAIN_KEYS))
    width = 0.19

    for axis, top_n in zip(axes, (1, 3)):
        for index, (variant, color) in enumerate(zip(VARIANTS, COLORS)):
            values = [mask[top_n][variant][key] * 100.0 for key in MAIN_KEYS]
            bars = axis.bar(
                x + (index - 1.5) * width,
                values,
                width,
                label=SHORT[variant],
                color=color,
            )
            annotate_bars(axis, bars)
        axis.set_xticks(x, MAIN_KEYS)
        axis.set_title(f"Top-all / product / category top-N={top_n}", fontweight="bold")
        axis.set_ylim(0, 23.5)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    axes[0].set_ylabel("Official LVIS segmentation metric (%)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Phase 18: Official LVIS Segmentation AP",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Same 389-image subset, SAM checkpoint, 128-point budget, postprocessor, "
        "Qwen labels, and CLIP-to-LVIS mapping.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(OUTPUT / "phase18_mask_ap_overview.png", dpi=180)
    plt.close(fig)


def plot_size_tradeoff(mask: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    width = 0.19
    x = np.arange(3)

    panels = [
        (axes[0, 0], 1, SIZE_AP_KEYS, "Mask AP by object size"),
        (axes[0, 1], 1, SIZE_AR_KEYS, "Mask AR@300 by object size"),
        (axes[1, 0], 3, SIZE_AP_KEYS, "Mask AP by object size"),
        (axes[1, 1], 3, SIZE_AR_KEYS, "Mask AR@300 by object size"),
    ]
    for axis, top_n, keys, title in panels:
        for index, (variant, color) in enumerate(zip(VARIANTS, COLORS)):
            values = [mask[top_n][variant][key] * 100.0 for key in keys]
            bars = axis.bar(
                x + (index - 1.5) * width,
                values,
                width,
                label=SHORT[variant],
                color=color,
            )
            annotate_bars(axis, bars)
        axis.set_xticks(x, ["Small", "Medium", "Large"])
        axis.set_title(f"Top-N={top_n}: {title}", fontweight="bold")
        axis.set_ylabel("Metric (%)")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Phase 18 Size-Stratified Segmentation Trade-off",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUTPUT / "phase18_mask_size_stratified_metrics.png", dpi=180)
    plt.close(fig)


def plot_mask_bbox_delta(mask: dict, bbox: dict) -> None:
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR@300"]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), sharey=True)

    all_values = []
    matrices = {}
    for top_n in (1, 3):
        matrix = np.array(
            [
                [
                    100.0 * (mask[top_n][variant][key] - bbox[top_n][variant][key])
                    for key in keys
                ]
                for variant in VARIANTS
            ]
        )
        matrices[top_n] = matrix
        all_values.extend(matrix.ravel().tolist())

    limit = max(abs(min(all_values)), abs(max(all_values)))
    for axis, top_n in zip(axes, (1, 3)):
        matrix = matrices[top_n]
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set_xticks(np.arange(len(keys)), keys, rotation=35, ha="right")
        axis.set_yticks(
            np.arange(len(VARIANTS)), [SHORT[variant] for variant in VARIANTS]
        )
        axis.set_title(f"Top-N={top_n}: mask minus bbox (%p)", fontweight="bold")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > limit * 0.48 else "black",
                )

    fig.suptitle(
        "Phase 18 Diagnostic: Official Mask Metric vs Bbox Metric",
        fontsize=16,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.09, right=0.89, bottom=0.19, top=0.86, wspace=0.17)
    color_axis = fig.add_axes([0.92, 0.21, 0.015, 0.58])
    fig.colorbar(
        image,
        cax=color_axis,
        label="percentage-point difference",
    )
    fig.savefig(OUTPUT / "phase18_mask_vs_bbox_delta.png", dpi=180)
    plt.close(fig)


def plot_bbox_mask_side_by_side(mask: dict, bbox: dict) -> None:
    keys = ["AP", "AP50", "AP75", "AR@300"]
    labels = [SHORT[variant] for variant in VARIANTS]
    x = np.arange(len(VARIANTS))
    width = 0.36
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 8.8), sharey="row")

    for row, top_n in enumerate((1, 3)):
        row_max = max(
            100.0 * source[top_n][variant][key]
            for source in (bbox, mask)
            for variant in VARIANTS
            for key in keys
        )
        for column, key in enumerate(keys):
            axis = axes[row, column]
            bbox_values = [bbox[top_n][variant][key] * 100.0 for variant in VARIANTS]
            mask_values = [mask[top_n][variant][key] * 100.0 for variant in VARIANTS]
            bbox_bars = axis.bar(
                x - width / 2,
                bbox_values,
                width,
                color="#4C78A8",
                label="Bbox",
            )
            mask_bars = axis.bar(
                x + width / 2,
                mask_values,
                width,
                color="#54A24B",
                label="Mask",
            )
            annotate_bars(axis, bbox_bars, offset=0.10)
            annotate_bars(axis, mask_bars, offset=0.10)
            axis.set_title(f"{key}", fontsize=12, fontweight="bold")
            axis.set_xticks(x, labels, rotation=22, ha="right")
            axis.set_ylim(0, row_max + 4.0)
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
            if column == 0:
                axis.set_ylabel(f"Top-N={top_n}\nMetric (%)")

    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Phase 18: Official LVIS Bbox and Segmentation Metrics Side by Side",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.012,
        "Same predictions and category scores; bbox and mask use different IoU "
        "geometries, so their numeric gap is diagnostic rather than a direct "
        "contour-improvement measure.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.94))
    fig.savefig(OUTPUT / "phase18_bbox_vs_mask_side_by_side.png", dpi=180)
    plt.close(fig)


def write_summary(mask: dict, bbox: dict, diagnostics: dict) -> None:
    summary_path = OUTPUT / "phase18_mask_metrics_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["top_n", "variant", *ALL_KEYS],
            lineterminator="\n",
        )
        writer.writeheader()
        for top_n in (1, 3):
            for variant in VARIANTS:
                row = {"top_n": top_n, "variant": variant}
                row.update({key: mask[top_n][variant][key] * 100.0 for key in ALL_KEYS})
                writer.writerow(row)

    delta_path = OUTPUT / "phase18_mask_vs_bbox_delta.csv"
    with delta_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["top_n", "variant", *ALL_KEYS],
            lineterminator="\n",
        )
        writer.writeheader()
        for top_n in (1, 3):
            for variant in VARIANTS:
                row = {"top_n": top_n, "variant": variant}
                row.update(
                    {
                        key: 100.0
                        * (mask[top_n][variant][key] - bbox[top_n][variant][key])
                        for key in ALL_KEYS
                    }
                )
                writer.writerow(row)

    diagnostics_path = OUTPUT / "phase18_mask_integrity_summary.json"
    compact = {"top_n": {}}
    for top_n in (1, 3):
        compact["top_n"][str(top_n)] = {}
        for variant in VARIANTS:
            source = diagnostics[top_n][variant]
            compact["top_n"][str(top_n)][variant] = {
                key: source[key]
                for key in [
                    "mapped_prediction_count",
                    "segmentation_prediction_count",
                    "mask_files_loaded",
                    "encoded_source_mask_count",
                    "bbox_mismatch_count",
                    "area_mismatch_count",
                    "shape_mismatch_count",
                ]
            }
    with diagnostics_path.open("w", encoding="utf-8") as handle:
        json.dump(compact, handle, indent=2, ensure_ascii=False)


def main() -> None:
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Phase 17 controlled result root not found: {ROOT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mask, bbox, diagnostics = load_results()
    plot_mask_overview(mask)
    plot_size_tradeoff(mask)
    plot_bbox_mask_side_by_side(mask, bbox)
    plot_mask_bbox_delta(mask, bbox)
    write_summary(mask, bbox, diagnostics)
    print(f"saved: {OUTPUT / 'phase18_mask_ap_overview.png'}")
    print(f"saved: {OUTPUT / 'phase18_mask_size_stratified_metrics.png'}")
    print(f"saved: {OUTPUT / 'phase18_bbox_vs_mask_side_by_side.png'}")
    print(f"saved: {OUTPUT / 'phase18_mask_vs_bbox_delta.png'}")
    print(f"saved: {OUTPUT / 'phase18_mask_metrics_summary.csv'}")
    print(f"saved: {OUTPUT / 'phase18_mask_vs_bbox_delta.csv'}")
    print(f"saved: {OUTPUT / 'phase18_mask_integrity_summary.json'}")


if __name__ == "__main__":
    main()
