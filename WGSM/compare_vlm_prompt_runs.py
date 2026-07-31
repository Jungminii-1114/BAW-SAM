#!/usr/bin/env python3
"""
Compare two VLM labeling runs on the same proposal IDs.

Designed for Phase 15D:
  baseline: 50-image top-score H3 red-box labels
  candidate: same H3 proposal IDs relabeled with two-image CoT

The script normalizes both runs internally using the same LVIS category mapping
logic as normalize_vlm_labels.py, then reports pairwise status transitions.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from normalize_vlm_labels import (
    DEFAULT_LVIS_ANN,
    load_lvis_categories,
    load_vlm_records,
    normalize_one,
)


EVALUABLE_STATUSES = {"valid_lvis", "synonym_mapped"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two VLM prompt runs pairwise.")
    parser.add_argument("--baseline", required=True, help="Baseline VLM output JSON.")
    parser.add_argument("--candidate", required=True, help="Candidate VLM output JSON.")
    parser.add_argument(
        "--lvis-ann",
        default=str(DEFAULT_LVIS_ANN),
        help="LVIS annotation JSON containing categories.",
    )
    parser.add_argument(
        "--source-stage",
        default=None,
        help="Optional stage filter, e.g. H3. Applied to both runs before pairing.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: <candidate_parent>/prompt_comparison/<baseline_stem>__vs__<candidate_stem>/",
    )
    return parser.parse_args()


def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def load_and_normalize(path: Path, categories_by_name, synonym_to_name) -> dict[int, dict[str, Any]]:
    data, records, _ = load_vlm_records(path)
    out = {}
    for record in records:
        enriched = dict(record)
        enriched.update(normalize_one(record.get("vlm_label"), categories_by_name, synonym_to_name))
        out[int(enriched["id"])] = enriched
    return out


def is_evaluable(record: dict[str, Any]) -> bool:
    return record.get("label_status") in EVALUABLE_STATUSES


def status_group(record: dict[str, Any] | None) -> str:
    if record is None:
        return "missing"
    return str(record.get("label_status", "missing"))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    baseline_path = resolve_path(args.baseline)
    candidate_path = resolve_path(args.candidate)
    lvis_path = resolve_path(args.lvis_ann)

    if args.output_dir:
        output_dir = resolve_path(args.output_dir)
    else:
        output_dir = (
            candidate_path.parent
            / "prompt_comparison"
            / f"{baseline_path.stem}__vs__{candidate_path.stem}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    categories_by_name, synonym_to_name = load_lvis_categories(lvis_path)
    baseline = load_and_normalize(baseline_path, categories_by_name, synonym_to_name)
    candidate = load_and_normalize(candidate_path, categories_by_name, synonym_to_name)

    common_ids = sorted(set(baseline) & set(candidate))
    if args.source_stage is not None:
        common_ids = [
            aid for aid in common_ids
            if baseline[aid].get("source_stage") == args.source_stage
            and candidate[aid].get("source_stage") == args.source_stage
        ]

    pair_rows = []
    transition_counts = Counter()
    label_transition_counts = Counter()
    improved = []
    degraded = []
    same_evaluable = []
    still_nonevaluable = []

    for aid in common_ids:
        b = baseline[aid]
        c = candidate[aid]
        b_eval = is_evaluable(b)
        c_eval = is_evaluable(c)
        transition = f"{status_group(b)} -> {status_group(c)}"
        transition_counts[transition] += 1
        label_transition_counts[
            (
                str(b.get("vlm_label")),
                str(b.get("normalized_label")),
                status_group(b),
                str(c.get("vlm_label")),
                str(c.get("normalized_label")),
                status_group(c),
            )
        ] += 1

        if not b_eval and c_eval:
            bucket = improved
        elif b_eval and not c_eval:
            bucket = degraded
        elif b_eval and c_eval:
            bucket = same_evaluable
        else:
            bucket = still_nonevaluable
        bucket.append(aid)

        pair_rows.append(
            {
                "id": aid,
                "image_id": b.get("image_id"),
                "source": b.get("source"),
                "source_stage": b.get("source_stage"),
                "proposal_index": b.get("proposal_index"),
                "query_index": b.get("query_index"),
                "sam_score": b.get("sam_score", b.get("score")),
                "baseline_label": b.get("vlm_label"),
                "baseline_status": b.get("label_status"),
                "baseline_normalized": b.get("normalized_label"),
                "candidate_label": c.get("vlm_label"),
                "candidate_status": c.get("label_status"),
                "candidate_normalized": c.get("normalized_label"),
                "transition": transition,
                "evaluable_improved": int(not b_eval and c_eval),
                "evaluable_degraded": int(b_eval and not c_eval),
                "bbox": json.dumps(b.get("bbox"), ensure_ascii=False),
            }
        )

    summary = {
        "baseline": str(baseline_path),
        "candidate": str(candidate_path),
        "lvis_ann": str(lvis_path),
        "source_stage_filter": args.source_stage,
        "baseline_records": len(baseline),
        "candidate_records": len(candidate),
        "paired_count": len(common_ids),
        "baseline_evaluable": sum(is_evaluable(baseline[aid]) for aid in common_ids),
        "candidate_evaluable": sum(is_evaluable(candidate[aid]) for aid in common_ids),
        "improved_count": len(improved),
        "degraded_count": len(degraded),
        "same_evaluable_count": len(same_evaluable),
        "still_nonevaluable_count": len(still_nonevaluable),
        "transition_counts": dict(sorted(transition_counts.items())),
    }
    summary["baseline_evaluable_rate"] = (
        summary["baseline_evaluable"] / summary["paired_count"]
        if summary["paired_count"]
        else 0.0
    )
    summary["candidate_evaluable_rate"] = (
        summary["candidate_evaluable"] / summary["paired_count"]
        if summary["paired_count"]
        else 0.0
    )

    summary_path = output_dir / "prompt_comparison_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    write_csv(
        output_dir / "prompt_comparison_pairs.csv",
        pair_rows,
        [
            "id",
            "image_id",
            "source",
            "source_stage",
            "proposal_index",
            "query_index",
            "sam_score",
            "baseline_label",
            "baseline_status",
            "baseline_normalized",
            "candidate_label",
            "candidate_status",
            "candidate_normalized",
            "transition",
            "evaluable_improved",
            "evaluable_degraded",
            "bbox",
        ],
    )

    transition_rows = [
        {"transition": transition, "count": count}
        for transition, count in transition_counts.most_common()
    ]
    write_csv(
        output_dir / "prompt_comparison_transitions.csv",
        transition_rows,
        ["transition", "count"],
    )

    label_transition_rows = [
        {
            "baseline_label": item[0],
            "baseline_normalized": item[1],
            "baseline_status": item[2],
            "candidate_label": item[3],
            "candidate_normalized": item[4],
            "candidate_status": item[5],
            "count": count,
        }
        for item, count in label_transition_counts.most_common()
    ]
    write_csv(
        output_dir / "prompt_comparison_label_transitions.csv",
        label_transition_rows,
        [
            "baseline_label",
            "baseline_normalized",
            "baseline_status",
            "candidate_label",
            "candidate_normalized",
            "candidate_status",
            "count",
        ],
    )

    print("baseline:", baseline_path)
    print("candidate:", candidate_path)
    print("paired_count:", summary["paired_count"])
    print(
        "baseline_evaluable:",
        summary["baseline_evaluable"],
        "rate=",
        round(summary["baseline_evaluable_rate"], 4),
    )
    print(
        "candidate_evaluable:",
        summary["candidate_evaluable"],
        "rate=",
        round(summary["candidate_evaluable_rate"], 4),
    )
    print("improved_count:", summary["improved_count"])
    print("degraded_count:", summary["degraded_count"])
    print("transition_counts:", summary["transition_counts"])
    print("saved:", summary_path)
    print("saved:", output_dir / "prompt_comparison_pairs.csv")
    print("saved:", output_dir / "prompt_comparison_transitions.csv")
    print("saved:", output_dir / "prompt_comparison_label_transitions.csv")


if __name__ == "__main__":
    main()
