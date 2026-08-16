#!/usr/bin/env python3
"""Paired, image-level statistical analysis for WGSM LVIS run CSV files.

This script is deliberately GPU-free and depends only on Python's standard
library plus NumPy.  It never reads masks or reruns postprocessing.  Instead,
it consumes the per-image metric CSVs already produced by
``evaluate_lvis_metrics_for_run.py`` and
``evaluate_lvis_size_stratified_for_run.py``.

The experimental unit is an image.  Every comparison is paired by image ID;
the script refuses duplicate (image, variant) rows and reports non-overlapping
image IDs instead of silently treating runs as independent samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


METRIC_ALIASES = {
    "R50": ("recall_50", "recall_50_avg", "recall_50_macro"),
    "R75": ("recall_75", "recall_75_avg", "recall_75_macro"),
    "mR": (
        "mean_recall_50_95",
        "mean_recall_50_95_avg",
        "mean_recall_50_95_macro",
    ),
}
IMAGE_ALIASES = ("image", "image_id", "file_name")
VARIANT_ALIASES = ("variant", "method")
SIZE_ALIASES = ("size", "size_group", "area_range")


@dataclass(frozen=True)
class PairResult:
    scope: str
    treatment: str
    reference: str
    metric: str
    n_pairs: int
    reference_mean: float
    treatment_mean: float
    delta_mean: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float
    wins: int
    ties: int
    losses: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-free paired bootstrap analysis of LVIS by-case CSVs."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--treatment", required=True)
    parser.add_argument("--references", required=True, nargs="+")
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--permutations", type=int, default=50_000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <run-dir>/paired_statistics",
    )
    args = parser.parse_args()
    if args.bootstrap < 1 or args.permutations < 1:
        parser.error("--bootstrap and --permutations must be positive")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be in (0, 1)")
    if args.treatment in args.references:
        parser.error("treatment must not also appear in references")
    if len(set(args.references)) != len(args.references):
        parser.error("references must not contain duplicates")
    return args


def first_present(fieldnames: Sequence[str], aliases: Iterable[str], label: str) -> str:
    for name in aliases:
        if name in fieldnames:
            return name
    raise ValueError(f"Could not find {label}; columns={list(fieldnames)}")


def resolve_metrics(fieldnames: Sequence[str]) -> dict[str, str]:
    resolved = {}
    for label, aliases in METRIC_ALIASES.items():
        resolved[label] = first_present(fieldnames, aliases, label)
    return resolved


def finite_float(value: str, *, column: str, path: Path, row_number: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Non-numeric {column!r} at {path}:{row_number}: {value!r}"
        ) from exc
    if not math.isfinite(result):
        raise ValueError(
            f"Non-finite {column!r} at {path}:{row_number}: {value!r}"
        )
    return result


def load_case_csv(path: Path, *, has_size: bool) -> tuple[dict, dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        image_col = first_present(fields, IMAGE_ALIASES, "image column")
        variant_col = first_present(fields, VARIANT_ALIASES, "variant column")
        size_col = first_present(fields, SIZE_ALIASES, "size column") if has_size else None
        metric_cols = resolve_metrics(fields)
        rows = {}
        for row_number, row in enumerate(reader, start=2):
            image = row[image_col].strip()
            variant = row[variant_col].strip()
            size = row[size_col].strip().lower() if size_col else "overall"
            if not image or not variant or not size:
                raise ValueError(f"Empty key field at {path}:{row_number}")
            key = (size, image, variant)
            if key in rows:
                raise ValueError(f"Duplicate row {key!r} in {path}")
            rows[key] = {
                label: finite_float(row[column], column=column, path=path, row_number=row_number)
                for label, column in metric_cols.items()
            }
    metadata = {
        "path": str(path.resolve()),
        "row_count": len(rows),
        "columns": fields,
        "metric_columns": metric_cols,
    }
    return rows, metadata


def variant_images(rows: dict, scope: str, variant: str) -> set[str]:
    return {image for size, image, name in rows if size == scope and name == variant}


def paired_arrays(
    rows: dict, scope: str, treatment: str, reference: str, metric: str
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    treatment_images = variant_images(rows, scope, treatment)
    reference_images = variant_images(rows, scope, reference)
    common = sorted(treatment_images & reference_images)
    if not common:
        raise ValueError(
            f"No paired images for {scope}: {treatment!r} vs {reference!r}"
        )
    treatment_values = np.asarray(
        [rows[(scope, image, treatment)][metric] for image in common], dtype=np.float64
    )
    reference_values = np.asarray(
        [rows[(scope, image, reference)][metric] for image in common], dtype=np.float64
    )
    pairing = {
        "scope": scope,
        "treatment": treatment,
        "reference": reference,
        "treatment_image_count": len(treatment_images),
        "reference_image_count": len(reference_images),
        "paired_image_count": len(common),
        "missing_from_treatment": sorted(reference_images - treatment_images),
        "missing_from_reference": sorted(treatment_images - reference_images),
    }
    return treatment_values, reference_values, common, pairing


def bootstrap_mean_ci(
    differences: np.ndarray,
    *,
    samples: int,
    confidence: float,
    rng: np.random.Generator,
    chunk_size: int = 2_000,
) -> tuple[float, float]:
    n = differences.size
    estimates = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, chunk_size):
        stop = min(start + chunk_size, samples)
        indices = rng.integers(0, n, size=(stop - start, n))
        estimates[start:stop] = differences[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def paired_sign_flip_pvalue(
    differences: np.ndarray,
    *,
    permutations: int,
    rng: np.random.Generator,
    chunk_size: int = 2_000,
) -> float:
    """Monte-Carlo two-sided paired randomization test with +1 correction."""
    observed = abs(float(differences.mean()))
    exceedances = 0
    n = differences.size
    for start in range(0, permutations, chunk_size):
        count = min(chunk_size, permutations - start)
        signs = rng.integers(0, 2, size=(count, n), dtype=np.int8) * 2 - 1
        permuted = np.abs((signs * differences).mean(axis=1))
        exceedances += int(np.count_nonzero(permuted >= observed - 1e-15))
    return float((exceedances + 1) / (permutations + 1))


def analyze_pair(
    treatment_values: np.ndarray,
    reference_values: np.ndarray,
    *,
    scope: str,
    treatment: str,
    reference: str,
    metric: str,
    bootstrap: int,
    permutations: int,
    confidence: float,
    seed: int,
) -> PairResult:
    differences = treatment_values - reference_values
    # Independent streams per comparison/metric make results stable if CLI order changes.
    stable_key = sum(ord(ch) for ch in f"{scope}|{treatment}|{reference}|{metric}")
    bootstrap_rng = np.random.default_rng(seed + 2 * stable_key)
    permutation_rng = np.random.default_rng(seed + 2 * stable_key + 1)
    ci_low, ci_high = bootstrap_mean_ci(
        differences,
        samples=bootstrap,
        confidence=confidence,
        rng=bootstrap_rng,
    )
    p_value = paired_sign_flip_pvalue(
        differences,
        permutations=permutations,
        rng=permutation_rng,
    )
    tolerance = 1e-12
    return PairResult(
        scope=scope,
        treatment=treatment,
        reference=reference,
        metric=metric,
        n_pairs=int(differences.size),
        reference_mean=float(reference_values.mean()),
        treatment_mean=float(treatment_values.mean()),
        delta_mean=float(differences.mean()),
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        p_holm=float("nan"),
        wins=int(np.count_nonzero(differences > tolerance)),
        ties=int(np.count_nonzero(np.abs(differences) <= tolerance)),
        losses=int(np.count_nonzero(differences < -tolerance)),
    )


def write_csv(path: Path, results: Sequence[PairResult]) -> None:
    fields = list(PairResult.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result.as_dict() for result in results)


def apply_holm_correction(results: Sequence[PairResult]) -> list[PairResult]:
    """Return results with Holm-adjusted p-values across all reported tests."""
    from dataclasses import replace

    order = np.argsort([result.p_value for result in results])
    adjusted = np.empty(len(results), dtype=np.float64)
    running_max = 0.0
    for rank, result_index in enumerate(order):
        candidate = (len(results) - rank) * results[result_index].p_value
        running_max = max(running_max, candidate)
        adjusted[result_index] = min(1.0, running_max)
    return [replace(result, p_holm=float(adjusted[index])) for index, result in enumerate(results)]


def pct(value: float) -> str:
    return f"{100.0 * value:.4f}"


def write_markdown(
    path: Path,
    results: Sequence[PairResult],
    pairing_reports: Sequence[dict],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Paired LVIS statistical analysis",
        "",
        f"- Treatment: `{args.treatment}`",
        f"- References: {', '.join(f'`{name}`' for name in args.references)}",
        f"- Bootstrap resamples: {args.bootstrap:,}",
        f"- Sign-flip permutations: {args.permutations:,}",
        f"- Confidence level: {100 * args.confidence:.1f}%",
        f"- Random seed: {args.seed}",
        "- Experimental unit: image (paired by image ID)",
        "- Reported means and deltas below are macro averages over paired images.",
        "",
        "## Pairing validation",
        "",
        "| Scope | Comparison | Treatment rows | Reference rows | Pairs | Missing treatment | Missing reference |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for report in pairing_reports:
        lines.append(
            "| {scope} | {treatment} vs {reference} | {treatment_image_count} | "
            "{reference_image_count} | {paired_image_count} | {mt} | {mr} |".format(
                **report,
                mt=len(report["missing_from_treatment"]),
                mr=len(report["missing_from_reference"]),
            )
        )
    lines += [
        "",
        "## Results",
        "",
        "All recall values are shown as percentages; Δ and its CI are percentage points.",
        "",
        "| Scope | Comparison | Metric | N | Reference | Treatment | Δ | 95% CI | p | Holm p | W/T/L |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result.scope} | {result.treatment} vs {result.reference} | "
            f"{result.metric} | {result.n_pairs} | {pct(result.reference_mean)} | "
            f"{pct(result.treatment_mean)} | {100 * result.delta_mean:+.4f} | "
            f"[{pct(result.ci_low)}, {pct(result.ci_high)}] | "
            f"{result.p_value:.6g} | {result.p_holm:.6g} | "
            f"{result.wins}/{result.ties}/{result.losses} |"
        )
    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- A confidence interval excluding zero supports a non-zero paired macro-average effect for this sampled subset.",
        "- A confidence interval including zero is inconclusive; it does not prove equivalence.",
        "- Win/tie/loss counts measure image-level direction, not GT-instance-weighted effect.",
        "- Size rows use only images containing GT objects in that size group.",
        "- These B512 mask-IoU statistics must not be numerically compared as if they were the supervisor's Production B4096 bbox-recall protocol.",
        "- Multiple metrics and comparisons are reported; claims should emphasize effect sizes and CIs rather than p-values alone.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    metrics_dir = run_dir / "lvis_metrics"
    overall_path = metrics_dir / "lvis_gt_metric_by_case.csv"
    size_path = metrics_dir / "lvis_gt_metric_by_case_size.csv"
    overall_rows, overall_metadata = load_case_csv(overall_path, has_size=False)
    size_rows, size_metadata = load_case_csv(size_path, has_size=True)

    all_results: list[PairResult] = []
    pairing_reports: list[dict] = []
    paired_image_lists: dict[str, list[str]] = {}
    for scope, rows in [("overall", overall_rows), ("small", size_rows), ("medium", size_rows), ("large", size_rows)]:
        for reference in args.references:
            for metric in METRIC_ALIASES:
                treatment_values, reference_values, images, pairing = paired_arrays(
                    rows, scope, args.treatment, reference, metric
                )
                if metric == "R50":
                    pairing_reports.append(pairing)
                    paired_image_lists[f"{scope}|{args.treatment}|{reference}"] = images
                all_results.append(
                    analyze_pair(
                        treatment_values,
                        reference_values,
                        scope=scope,
                        treatment=args.treatment,
                        reference=reference,
                        metric=metric,
                        bootstrap=args.bootstrap,
                        permutations=args.permutations,
                        confidence=args.confidence,
                        seed=args.seed,
                    )
                )

    all_results = apply_holm_correction(all_results)

    output_dir = (args.output_dir or run_dir / "paired_statistics").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "paired_bootstrap_results.csv", all_results)
    report = {
        "configuration": {
            "run_dir": str(run_dir),
            "treatment": args.treatment,
            "references": args.references,
            "bootstrap": args.bootstrap,
            "permutations": args.permutations,
            "confidence": args.confidence,
            "seed": args.seed,
        },
        "input_metadata": {
            "overall": overall_metadata,
            "size": size_metadata,
        },
        "pairing": pairing_reports,
        "paired_images": paired_image_lists,
        "results": [result.as_dict() for result in all_results],
    }
    (output_dir / "paired_bootstrap_details.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown(
        output_dir / "paired_bootstrap_report.md",
        all_results,
        pairing_reports,
        args,
    )

    print(f"Validated overall rows: {len(overall_rows)}")
    print(f"Validated size rows: {len(size_rows)}")
    print(f"Comparisons written: {len(all_results)}")
    print(f"Saved: {output_dir / 'paired_bootstrap_results.csv'}")
    print(f"Saved: {output_dir / 'paired_bootstrap_details.json'}")
    print(f"Saved: {output_dir / 'paired_bootstrap_report.md'}")
    print("\nOverall paired results (percentage points):")
    for result in all_results:
        if result.scope == "overall":
            print(
                f"{result.treatment} vs {result.reference} {result.metric}: "
                f"delta={100 * result.delta_mean:+.4f} "
                f"CI=[{100 * result.ci_low:+.4f}, {100 * result.ci_high:+.4f}] "
                f"p={result.p_value:.6g} Holm-p={result.p_holm:.6g} "
                f"W/T/L={result.wins}/{result.ties}/{result.losses}"
            )


if __name__ == "__main__":
    main()
