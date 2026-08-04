#!/usr/bin/env python3
"""Paired confirmatory analysis for the disjoint 500-image B512 run."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_minival50_b512_policy_uncertainty import (
    BOOTSTRAP_SEED,
    bootstrap_differences,
    build_best_scores,
    load_jsonl,
)


WGSM = Path(__file__).resolve().parent
ROOT = WGSM.parent
RUN = WGSM / "SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1"
GT_PATH = ROOT / "data/annotations/lvis_v1_minival.json"
OUT = RUN / "confirmatory_analysis"
METHOD_PATHS = {
    "Uniform-B512": RUN / "minival500_b512_uniform_fraction_confirmatory_v1_UniformOnly-128_part00000_custom_amg.jsonl",
    "WGSM-u0.75-B512": RUN / "minival500_b512_uniform_fraction_confirmatory_v1_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl",
    "WGSM-u0.875-B512": RUN / "minival500_b512_uniform_fraction_confirmatory_v1_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl",
    "WGSM-u0.9375-B512": RUN / "minival500_b512_uniform_fraction_confirmatory_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)

    methods = {name: load_jsonl(path) for name, path in METHOD_PATHS.items()}
    image_ids = sorted(set.intersection(*(set(rows) for rows in methods.values())) & set(gt_by_image))
    # The frozen selector contains 500 official image records, but four have no
    # evaluable GT annotation in the local annotation map. They contribute a
    # zero denominator to recall and are excluded from the paired resampling.
    if len(image_ids) != 496:
        raise RuntimeError(f"Expected 496 common evaluable images from 500 selected, got {len(image_ids)}")
    methods = {name: {i: rows[i] for i in image_ids} for name, rows in methods.items()}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for area in ("bbox", "annotation"):
        best = {name: build_best_scores(records, gt_by_image, area) for name, records in methods.items()}
        for candidate in ("WGSM-u0.75-B512", "WGSM-u0.875-B512", "WGSM-u0.9375-B512"):
            for size in ("overall", "small", "medium", "large"):
                result = bootstrap_differences(
                    best["Uniform-B512"], best[candidate], image_ids, size, rng
                )
                rows.append({"area_source": area, "candidate": candidate, "size": size, **result})

    csv_path = OUT / "paired_bootstrap_vs_uniform.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "selected_images": 500,
        "evaluable_images": len(image_ids),
        "bootstrap_replicates": 10_000,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "primary": "bbox small: WGSM-u0.875-B512 minus Uniform-B512",
        "rows": rows,
    }
    (OUT / "confirmatory_bootstrap_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("saved:", csv_path)
    for row in rows:
        if row["area_source"] == "bbox" and row["size"] in {"overall", "small"}:
            print(
                row["candidate"], row["size"],
                f"delta={100*row['observed_delta']:+.2f}pp",
                f"CI=[{100*row['ci_low']:+.2f},{100*row['ci_high']:+.2f}]",
                f"P(>0)={row['probability_delta_gt_zero']:.4f}",
            )


if __name__ == "__main__":
    main()
