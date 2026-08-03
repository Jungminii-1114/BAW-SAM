#!/usr/bin/env python3
"""Analyze the Phase 21 category Top-N={1,2,3,4} mask AP/AR curve.

The report combines official LVIS segmentation metrics with the actual mapped
category-prediction budget.  It also diagnoses images whose prediction count
exceeds LVIS maxDets=300, because those hypotheses are subject to evaluator
truncation and are not free additional recall opportunities.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VARIANTS = (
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
COLORS = {
    "DenseGrid-128": "#4C78A8",
    "UniformOnly-128": "#F58518",
    "Hybrid-M32-raw-u0.75": "#54A24B",
    "Hybrid-M32-rank_percentile-u0.75": "#B279A2",
}
TOP_NS = (1, 2, 3, 4)
METRICS = (
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "AR@300",
    "ARs@300",
    "ARm@300",
    "ARl@300",
)
MAX_DETS = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase17-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one {pattern!r} in {folder}, found {len(matches)}"
        )
    return matches[0]


def resolve_mapped_path(path_value: str, phase17: Path) -> Path:
    """Resolve remote absolute diagnostics paths through a mounted repo too."""
    path = Path(path_value)
    if path.is_file():
        return path
    parts = path.parts
    if "eval_lvis_map" in parts:
        index = parts.index("eval_lvis_map")
        mounted = phase17 / Path(*parts[index:])
        if mounted.is_file():
            return mounted
    raise SystemExit(f"Mapped predictions not found: {path}")


def percentile(values: list[int], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile))


def collect(phase17: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    image_sets: dict[tuple[str, int], set[int]] = {}
    source_counts: dict[str, int] = {}
    per_image_base: dict[str, dict[int, int]] = {}

    for top_n in TOP_NS:
        for variant in VARIANTS:
            folder = phase17 / "eval_lvis_mask" / f"topall_product_topn{top_n}" / variant
            metrics_path = find_one(folder, "*_mask_metrics.json")
            diagnostics_path = find_one(folder, "*_mask_diagnostics.json")
            metrics = load_json(metrics_path)
            diagnostics = load_json(diagnostics_path)
            mapped_path = resolve_mapped_path(
                str(diagnostics["mapped_predictions"]), phase17
            )
            mapped = load_json(mapped_path)
            if not isinstance(mapped, list):
                raise SystemExit(f"Mapped prediction payload is not a list: {mapped_path}")

            declared_top_n = int(diagnostics["top_n"])
            source_count = int(diagnostics["valid_source_proposal_count"])
            mapped_count = int(diagnostics["mapped_prediction_count"])
            if declared_top_n != top_n:
                raise SystemExit(
                    f"Top-N mismatch for {variant}: folder={top_n}, diagnostics={declared_top_n}"
                )
            if mapped_count != len(mapped) or mapped_count != source_count * top_n:
                raise SystemExit(
                    f"Prediction budget mismatch for {variant}/Top-{top_n}: "
                    f"declared={mapped_count}, json={len(mapped)}, "
                    f"source*top_n={source_count * top_n}"
                )
            if variant in source_counts and source_counts[variant] != source_count:
                raise SystemExit(
                    f"Source proposal count changed across Top-N for {variant}: "
                    f"{source_counts[variant]} != {source_count}"
                )
            source_counts[variant] = source_count

            counts = Counter(int(item["image_id"]) for item in mapped)
            image_sets[(variant, top_n)] = set(counts)
            values = list(counts.values())
            if not values:
                raise SystemExit(f"No mapped predictions for {variant}/Top-{top_n}")
            if top_n == 1:
                per_image_base[variant] = dict(counts)
            else:
                expected = {
                    image_id: count * top_n
                    for image_id, count in per_image_base[variant].items()
                }
                if dict(counts) != expected:
                    raise SystemExit(
                        f"Per-image prediction counts are not an exact Top-{top_n} "
                        f"multiple for {variant}"
                    )

            metric_values = {key: float(metrics[key]) * 100.0 for key in METRICS}
            if not all(math.isfinite(value) for value in metric_values.values()):
                raise SystemExit(f"Non-finite LVIS metric for {variant}/Top-{top_n}")
            rows.append(
                {
                    "top_n": top_n,
                    "variant": variant,
                    "image_count": len(counts),
                    "valid_source_proposal_count": source_count,
                    "category_prediction_count": mapped_count,
                    "predictions_per_image_mean": mapped_count / len(counts),
                    "predictions_per_image_p95": percentile(values, 95),
                    "predictions_per_image_max": max(values),
                    "images_over_maxdets_300": sum(count > MAX_DETS for count in values),
                    "predictions_above_maxdets_300": sum(max(0, count - MAX_DETS) for count in values),
                    **metric_values,
                }
            )

    for variant in VARIANTS:
        reference = image_sets[(variant, 1)]
        for top_n in TOP_NS[1:]:
            if image_sets[(variant, top_n)] != reference:
                raise SystemExit(f"Mapped image set changed for {variant}/Top-{top_n}")

    diagnostics = {
        "phase": 21,
        "purpose": "Category Top-N cost/performance curve with fixed proposals and mappings.",
        "top_n_values": list(TOP_NS),
        "variants": list(VARIANTS),
        "max_dets": MAX_DETS,
        "metric_units": "percentage points",
        "integrity": {
            "all_metric_files_present": True,
            "source_proposal_counts_invariant_across_top_n": True,
            "per_image_category_counts_are_exact_top_n_multiples": True,
            "mapped_image_sets_invariant_across_top_n": True,
        },
    }
    return rows, diagnostics


def marginal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(row["variant"], int(row["top_n"])): row for row in rows}
    output = []
    for variant in VARIANTS:
        base = lookup[(variant, 1)]
        for top_n in TOP_NS:
            row = lookup[(variant, top_n)]
            previous = lookup[(variant, top_n - 1)] if top_n > 1 else None
            item = {
                "top_n": top_n,
                "variant": variant,
                "category_prediction_count": row["category_prediction_count"],
                "predictions_per_image_mean": row["predictions_per_image_mean"],
                "images_over_maxdets_300": row["images_over_maxdets_300"],
            }
            for metric in METRICS:
                item[metric] = row[metric]
                item[f"{metric}_delta_vs_top1_pp"] = row[metric] - base[metric]
                item[f"{metric}_incremental_delta_pp"] = (
                    0.0 if previous is None else row[metric] - previous[metric]
                )
            output.append(item)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise SystemExit(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_metric_curves(rows: list[dict[str, Any]], output: Path) -> None:
    lookup = {(row["variant"], int(row["top_n"])): row for row in rows}
    panels = (("AP", "Mask AP"), ("APs", "Small AP"), ("APm", "Medium AP"), ("AR@300", "Mask AR@300"))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    for axis, (metric, title) in zip(axes.ravel(), panels):
        for variant in VARIANTS:
            axis.plot(
                TOP_NS,
                [lookup[(variant, top_n)][metric] for top_n in TOP_NS],
                marker="o",
                linewidth=2.2,
                color=COLORS[variant],
                label=SHORT[variant],
            )
        axis.set_xticks(TOP_NS)
        axis.set_xlabel("Category Top-N per source proposal")
        axis.set_ylabel(f"{title} (%)")
        axis.set_title(title, fontweight="bold")
        axis.grid(alpha=0.24)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Phase 21 Category Top-N Performance Curve", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_budget_efficiency(rows: list[dict[str, Any]], output: Path) -> None:
    lookup = {(row["variant"], int(row["top_n"])): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))
    for axis, metric, title in (
        (axes[0], "AP", "Overall mask AP vs category budget"),
        (axes[1], "APs", "Small-object AP vs category budget"),
    ):
        for variant in VARIANTS:
            xs = [lookup[(variant, top_n)]["predictions_per_image_mean"] for top_n in TOP_NS]
            ys = [lookup[(variant, top_n)][metric] for top_n in TOP_NS]
            axis.plot(xs, ys, marker="o", linewidth=2.2, color=COLORS[variant], label=SHORT[variant])
            for top_n, x, y in zip(TOP_NS, xs, ys):
                axis.annotate(f"N={top_n}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        axis.set_xlabel("Mean category predictions per image")
        axis.set_ylabel(f"{metric} (%)")
        axis.set_title(title, fontweight="bold")
        axis.grid(alpha=0.24)
    axes[0].legend(fontsize=8)
    top4 = [row for row in rows if int(row["top_n"]) == 4]
    maxima = ", ".join(
        f"{SHORT[row['variant']]}={int(row['predictions_per_image_max'])}"
        for row in top4
    )
    over_count = sum(int(row["images_over_maxdets_300"]) for row in top4)
    fig.suptitle("Phase 21 Category-Budget Efficiency", fontsize=15, fontweight="bold")
    fig.text(
        0.5,
        0.015,
        f"LVIS maxDets=300 is a per-image cap (x-axis shows means). "
        f"Top-N=4 per-image maxima: {maxima}; total variant-image cases over 300: {over_count}.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_marginal(rows: list[dict[str, Any]], output: Path) -> None:
    lookup = {(row["variant"], int(row["top_n"])): row for row in rows}
    transitions = ((1, 2), (2, 3), (3, 4))
    x = np.arange(len(transitions))
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), sharex=True)
    for axis, metric, title in (
        (axes[0], "AP", "Incremental AP gain"),
        (axes[1], "APs", "Incremental small-AP gain"),
    ):
        for index, variant in enumerate(VARIANTS):
            values = [
                lookup[(variant, right)][metric] - lookup[(variant, left)][metric]
                for left, right in transitions
            ]
            axis.bar(
                x + (index - 1.5) * width,
                values,
                width,
                label=SHORT[variant],
                color=COLORS[variant],
            )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, [f"N={left}→{right}" for left, right in transitions])
        axis.set_ylabel("Incremental gain (%p)")
        axis.set_title(title, fontweight="bold")
        axis.grid(axis="y", alpha=0.24)
    axes[0].legend(fontsize=8)
    fig.suptitle("Phase 21 Marginal Value of Additional Category Hypotheses", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def print_summary(rows: list[dict[str, Any]]) -> None:
    lookup = {(row["variant"], int(row["top_n"])): row for row in rows}
    print("\nPhase 21 summary (%):")
    for variant in VARIANTS:
        print(f"\n{variant}")
        for top_n in TOP_NS:
            row = lookup[(variant, top_n)]
            print(
                f"  N={top_n} pred/img={row['predictions_per_image_mean']:.2f} "
                f"AP={row['AP']:.4f} APs={row['APs']:.4f} "
                f"APm={row['APm']:.4f} AR={row['AR@300']:.4f} "
                f"over300_images={row['images_over_maxdets_300']}"
            )


def main() -> None:
    args = parse_args()
    phase17 = args.phase17_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, diagnostics = collect(phase17)
    marginal = marginal_rows(rows)

    summary_csv = output / "phase21_topn_curve_summary.csv"
    marginal_csv = output / "phase21_topn_curve_marginal.csv"
    diagnostics_json = output / "phase21_topn_curve_diagnostics.json"
    performance_png = output / "phase21_topn_performance_curve.png"
    efficiency_png = output / "phase21_topn_budget_efficiency.png"
    marginal_png = output / "phase21_topn_marginal_gain.png"

    write_csv(summary_csv, rows)
    write_csv(marginal_csv, marginal)
    with diagnostics_json.open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2, ensure_ascii=False)
    plot_metric_curves(rows, performance_png)
    plot_budget_efficiency(rows, efficiency_png)
    plot_marginal(rows, marginal_png)
    print_summary(rows)
    for path in (summary_csv, marginal_csv, diagnostics_json, performance_png, efficiency_png, marginal_png):
        print(f"saved: {path}")


if __name__ == "__main__":
    main()
