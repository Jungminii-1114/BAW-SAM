"""Run the low-cost Phase 22 front-end diagnostic without SAM inference."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from multiscale_response import ResponseOperator
from visualize_phase22_response_ablation import ROOT, THIS_DIR, run_operator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", default=str(ROOT / "data" / "val2017"))
    parser.add_argument("--max-images", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        default=str(
            THIS_DIR
            / "SAM evaluation"
            / "phase22_wavelet_necessity"
            / "frontend_diagnostic_50img_v1"
        ),
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(rows: list[dict], key: str) -> float:
    return float(statistics.fmean(float(row[key]) for row in rows))


def main() -> None:
    args = parse_args()
    image_paths = sorted(Path(args.img_dir).glob("*.jpg"))[: args.max_images]
    if not image_paths:
        raise RuntimeError(f"No jpg images found under {args.img_dir}")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []
    for image_index, image_path in enumerate(image_paths, start=1):
        print(f"[{image_index:03d}/{len(image_paths):03d}] {image_path.name}", flush=True)
        for operator in ResponseOperator:
            try:
                _, diagnostic, _, _ = run_operator(str(image_path), operator)
                row = {
                    "image": image_path.name,
                    "operator": operator.value,
                    "status": "ok",
                    "error": "",
                    "response_sec": diagnostic["response_sec"],
                    "front_end_sec": diagnostic["front_end_sec"],
                    "region_count": diagnostic["sampling_region"]["output_region_count"],
                    "singleton_region_count": diagnostic["sampling_region"]["singleton_region_count"],
                    "multilevel_region_count": diagnostic["sampling_region"]["multilevel_region_count"],
                    "association_primary_edge_count": diagnostic["association"]["primary_edge_count"],
                    "H1_candidate_count": diagnostic["candidate_counts"]["H1"],
                    "H2_candidate_count": diagnostic["candidate_counts"]["H2"],
                    "H3_candidate_count": diagnostic["candidate_counts"]["H3"],
                }
                for level in (1, 2, 3):
                    ld = diagnostic["per_level"][str(level)]
                    row[f"L{level}_foreground_ratio"] = ld["foreground_ratio"]
                    row[f"L{level}_raw_cc_count"] = ld["raw_cc_count"]
                    row[f"L{level}_filtered_cc_count"] = ld["filtered_cc_count"]
                    row[f"L{level}_cap_applied"] = ld["component_cap_applied"]
                    row[f"L{level}_cap_removed_count"] = ld["component_cap_removed_count"]
                rows.append(row)
            except Exception as exc:
                failures.append(
                    {"image": image_path.name, "operator": operator.value, "error": repr(exc)}
                )

    if not rows:
        raise RuntimeError(f"All cases failed: {failures[:3]}")
    by_case_path = output_dir / "phase22_candidate_count_by_operator.csv"
    write_csv(by_case_path, rows)

    aggregate_rows = []
    numeric_keys = [
        "response_sec",
        "front_end_sec",
        "region_count",
        "singleton_region_count",
        "multilevel_region_count",
        "association_primary_edge_count",
        "H1_candidate_count",
        "H2_candidate_count",
        "H3_candidate_count",
    ] + [
        f"L{level}_{suffix}"
        for level in (1, 2, 3)
        for suffix in ("foreground_ratio", "raw_cc_count", "filtered_cc_count", "cap_removed_count")
    ]
    for operator in ResponseOperator:
        selected = [row for row in rows if row["operator"] == operator.value]
        if not selected:
            continue
        aggregate = {
            "operator": operator.value,
            "n_images": len(selected),
            **{f"{key}_mean": mean(selected, key) for key in numeric_keys},
        }
        aggregate_rows.append(aggregate)
    aggregate_path = output_dir / "phase22_candidate_count_by_operator_summary.csv"
    write_csv(aggregate_path, aggregate_rows)

    summary = {
        "purpose": (
            "Measure response-density, component-count, region-count, candidate-count, "
            "and runtime confounds before any SAM/LVIS outcome comparison."
        ),
        "requested_images": len(image_paths),
        "successful_cases": len(rows),
        "failed_cases": len(failures),
        "frozen_gaussian_sigmas": [1.0, 2.0, 4.0],
        "aggregate": aggregate_rows,
        "failures": failures,
    }
    summary_path = output_dir / "phase22_frontend_diagnostic_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {by_case_path}")
    print(f"saved: {aggregate_path}")
    print(f"saved: {summary_path}")
    for row in aggregate_rows:
        print(
            row["operator"],
            "n=", row["n_images"],
            "regions=", round(row["region_count_mean"], 2),
            "H1/H2/H3=",
            round(row["H1_candidate_count_mean"], 1),
            round(row["H2_candidate_count_mean"], 1),
            round(row["H3_candidate_count_mean"], 1),
            "front_end_sec=", round(row["front_end_sec_mean"], 3),
        )


if __name__ == "__main__":
    main()
