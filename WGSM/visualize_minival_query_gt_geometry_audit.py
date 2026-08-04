"""Create the compact Phase 23F geometry-audit result figure."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_DIR = (
    SCRIPT_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_query_gt_geometry_audit_v2_segmentation"
)
SUMMARY_PATH = AUDIT_DIR / "query_gt_geometry_audit_summary.json"
OUT_PATH = AUDIT_DIR / "query_gt_geometry_audit_key_findings.png"


def main():
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    boundary = data["boundary_bins"]
    boundary_labels = ["deep\nbackground", "-20 to -5", "-5 to 0", "0 to 5", "5 to 20", "deep\ninside"]
    boundary_values = [row["hit_pct"] for row in boundary.values()]
    boundary_n = [row["n"] for row in boundary.values()]

    stages = ["Uniform", "WGSM-uniform", "WGSM-H1", "WGSM-H2", "WGSM-H3"]
    stage_values = [data["small_bucket_summary"][stage]["hit_pct"] for stage in stages]
    stage_n = [data["small_bucket_summary"][stage]["n"] for stage in stages]

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    x = np.arange(len(boundary_labels))
    colors = ["#4c78a8", "#6b8fb5", "#9ab6ce", "#72b7b2", "#54a46d", "#2d7f4f"]
    axes[0].bar(x, boundary_values, color=colors)
    axes[0].set_xticks(x, boundary_labels)
    axes[0].set_ylim(0, 80)
    axes[0].set_ylabel("Proposal-hit query rate (%)")
    axes[0].set_xlabel("Signed distance to true LVIS segmentation boundary (px)")
    axes[0].set_title("Queries become useful after moving inside the object")
    axes[0].grid(axis="y", alpha=0.22)
    for i, (value, n) in enumerate(zip(boundary_values, boundary_n)):
        axes[0].text(i, value + 2, f"{value:.1f}%\nn={n}", ha="center", va="bottom", fontsize=9)

    stage_colors = ["#4c78a8", "#72b7b2", "#f28e2b", "#d45087", "#eeca3b"]
    y = np.arange(len(stages))
    axes[1].barh(y, stage_values, color=stage_colors)
    axes[1].set_yticks(y, stages)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 32)
    axes[1].set_xlabel("Small-GT query hit rate (%)")
    axes[1].set_title("H1/H3 are useful per query; H2 is the clear weak stage")
    axes[1].grid(axis="x", alpha=0.22)
    for i, (value, n) in enumerate(zip(stage_values, stage_n)):
        axes[1].text(value + 0.5, i, f"{value:.1f}%  (n={n})", va="center", fontsize=9)

    fig.suptitle(
        "Minival-50 B512 query geometry audit — true segmentation masks, score≥0.50",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(OUT_PATH, dpi=180, facecolor="white")
    plt.close(fig)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
