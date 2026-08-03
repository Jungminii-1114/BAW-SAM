#!/usr/bin/env python3
"""Create report figures for the Phase 17B controlled SAM-OED evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


def load_metrics(folder: Path) -> dict:
    paths = list(folder.glob("*_metrics.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one metrics JSON in {folder}, found {len(paths)}")
    with paths[0].open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric_sets() -> tuple[dict, dict, dict, dict, dict, dict]:
    top5 = {}
    top1 = {}
    top3 = {}
    clip_only = {}
    clip_sam = {}
    visual = {}
    eval_root = ROOT / "eval_lvis_map"
    for variant in VARIANTS:
        top5[variant] = load_metrics(
            eval_root / "top5_subsetgt" / f"{variant}_product_topn1"
        )
        top1[variant] = load_metrics(
            eval_root / "topall_subsetgt" / f"{variant}_product_topn1"
        )
        top3[variant] = load_metrics(
            eval_root / "topall_ablation" / f"{variant}_product_topn3"
        )
        clip_only[variant] = load_metrics(
            eval_root / "topall_ablation" / f"{variant}_clip_only_topn1"
        )
        clip_sam[variant] = load_metrics(
            eval_root / "topall_ablation" / f"{variant}_clip_sam_topn1"
        )
        visual[variant] = load_metrics(
            eval_root
            / "topall_visual_subsetgt"
            / f"{variant}_product_topn1_visual"
        )
    return top5, top1, top3, clip_only, clip_sam, visual


def annotate_bars(axis, bars, decimals: int = 2) -> None:
    for bar in bars:
        value = bar.get_height()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.15,
            f"{value:.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )


def plot_overview(top5: dict, top1: dict, top3: dict) -> None:
    conditions = [
        ("Top-5 / product / top-N=1", top5),
        ("Top-all / product / top-N=1", top1),
        ("Top-all / product / top-N=3", top3),
    ]
    keys = ["AP", "AP50", "AP75"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    x = np.arange(len(keys))
    width = 0.19

    for axis, (title, data) in zip(axes, conditions):
        for index, (variant, color) in enumerate(zip(VARIANTS, COLORS)):
            values = [data[variant][key] * 100.0 for key in keys]
            bars = axis.bar(
                x + (index - 1.5) * width,
                values,
                width,
                color=color,
                label=SHORT[variant],
            )
            annotate_bars(axis, bars)
        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.set_xticks(x, keys)
        axis.set_ylim(0, 24.5)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    axes[0].set_ylabel("LVIS bbox metric (%)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Phase 17B Controlled SAM-OED: Proposal and Category-Budget Effects",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Same SAM checkpoint, point budget=128, postprocessor, Qwen red-box labeling, "
        "CLIP-to-LVIS mapping, and 389-image LVIS subset.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(OUTPUT / "phase17b_bbox_ap_overview.png", dpi=180)
    plt.close(fig)


def plot_size_tradeoff(top1: dict) -> None:
    groups = [
        ("AP by object size", ["APs", "APm", "APl"]),
        ("AR@300 by object size", ["ARs@300", "ARm@300", "ARl@300"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    width = 0.19
    x = np.arange(3)

    for axis, (title, keys) in zip(axes, groups):
        for index, (variant, color) in enumerate(zip(VARIANTS, COLORS)):
            values = [top1[variant][key] * 100.0 for key in keys]
            bars = axis.bar(
                x + (index - 1.5) * width,
                values,
                width,
                color=color,
                label=SHORT[variant],
            )
            annotate_bars(axis, bars)
        axis.set_xticks(x, ["Small", "Medium", "Large"])
        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.set_ylabel("Metric (%)")

    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Top-all / Product / Top-N=1: Size-Stratified Trade-off",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUTPUT / "phase17b_size_stratified_bbox_metrics.png", dpi=180)
    plt.close(fig)


def plot_ablations(
    top1: dict,
    top3: dict,
    clip_only: dict,
    clip_sam: dict,
    visual: dict,
) -> None:
    labels = [SHORT[variant] for variant in VARIANTS]
    x = np.arange(len(VARIANTS))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.7))
    fusion_series = [
        ("CLIP only", clip_only, "#9D9D9D"),
        ("CLIP x SAM", clip_sam, "#72B7B2"),
        ("CLIP x SAM x VLM", top1, "#E45756"),
    ]
    for index, (name, data, color) in enumerate(fusion_series):
        values = [data[variant]["AP"] * 100.0 for variant in VARIANTS]
        bars = axes[0].bar(
            x + (index - 1) * 0.24,
            values,
            0.24,
            color=color,
            label=name,
        )
        annotate_bars(axes[0], bars)
    axes[0].set_title("Score-fusion ablation", fontweight="bold")
    axes[0].set_ylim(0, 16.5)
    axes[0].set_xticks(x, labels, rotation=15)
    axes[0].set_ylabel("LVIS bbox AP (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)

    structural_series = [
        ("Text top-N=1", top1, "#4C78A8"),
        ("Text top-N=3", top3, "#54A24B"),
        ("Visual+Text top-N=1", visual, "#F58518"),
    ]
    for index, (name, data, color) in enumerate(structural_series):
        values = [data[variant]["AP"] * 100.0 for variant in VARIANTS]
        bars = axes[1].bar(
            x + (index - 1) * 0.24,
            values,
            0.24,
            color=color,
            label=name,
        )
        annotate_bars(axes[1], bars)
    axes[1].set_title("Category-hypothesis and visual-fusion ablation", fontweight="bold")
    axes[1].set_ylim(0, 18.5)
    axes[1].set_xticks(x, labels, rotation=15)
    axes[1].set_ylabel("LVIS bbox AP (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)

    fig.suptitle("Phase 17B Ablation Summary", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUTPUT / "phase17b_bbox_ablation_summary.png", dpi=180)
    plt.close(fig)


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def make_montage(image_id: int = 632) -> None:
    visual_root = ROOT / "qwen_redbox" / "topall" / "visualizations"
    folder_names = {
        "DenseGrid-128": "phase17_controlled_DenseGrid-128_topall_redbox",
        "UniformOnly-128": "phase17_controlled_UniformOnly-128_topall_redbox",
        "Hybrid-M32-raw-u0.75": "phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox",
        "Hybrid-M32-rank_percentile-u0.75": (
            "phase17_controlled_Hybrid-M32-rank_percentile-u0.75_topall_redbox"
        ),
    }
    images = []
    for variant in VARIANTS:
        path = visual_root / folder_names[variant] / f"{image_id:012d}.jpg"
        if not path.is_file():
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB"))

    cell_width = max(image.width for image in images)
    cell_height = max(image.height for image in images)
    header_height = 48
    canvas = Image.new(
        "RGB",
        (cell_width * 2, (cell_height + header_height) * 2),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = load_font(22)

    for index, (variant, image) in enumerate(zip(VARIANTS, images)):
        row, column = divmod(index, 2)
        x = column * cell_width
        y = row * (cell_height + header_height)
        canvas.paste(image, (x, y + header_height))
        draw.rectangle([x, y, x + cell_width, y + header_height], fill="#20242A")
        draw.text((x + 14, y + 11), SHORT[variant], font=font, fill="white")

    output_path = OUTPUT / f"phase17b_{image_id:012d}_topall_4variant_montage.jpg"
    canvas.save(output_path, quality=94)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    top5, top1, top3, clip_only, clip_sam, visual = metric_sets()
    plot_overview(top5, top1, top3)
    plot_size_tradeoff(top1)
    plot_ablations(top1, top3, clip_only, clip_sam, visual)
    make_montage(632)
    for path in sorted(OUTPUT.iterdir()):
        print(f"saved: {path}")


if __name__ == "__main__":
    main()
