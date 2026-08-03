#!/usr/bin/env python3
"""Derive Top-N=2 mappings from Top-N=4 and validate prefix consistency.

``eval_lvis_map.py`` emits N consecutive category hypotheses for each source
proposal.  Phase 21 computes Top-N=4 once, derives Top-N=2 by taking the first
two entries of every four-entry chunk, and verifies that the frozen Top-N=1/3
artifacts are exact prefixes of the new Top-N=4 mapping.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top4", type=Path, required=True)
    parser.add_argument("--top2-output", type=Path, required=True)
    parser.add_argument("--top1", type=Path, required=True)
    parser.add_argument("--top3", type=Path, required=True)
    parser.add_argument("--score-tolerance", type=float, default=1e-6)
    return parser.parse_args()


def load_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Required prediction JSON not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise SystemExit(f"Expected a JSON list: {path}")
    return payload


def same_bbox(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != 4 or len(right) != 4:
        return False
    return all(math.isclose(float(a), float(b), abs_tol=tolerance) for a, b in zip(left, right))


def assert_same_prediction(
    expected: dict[str, Any],
    actual: dict[str, Any],
    *,
    source_index: int,
    rank: int,
    label: str,
    score_tolerance: float,
) -> None:
    for key in ("image_id", "category_id"):
        if int(expected[key]) != int(actual[key]):
            raise SystemExit(
                f"{label} prefix mismatch at source={source_index}, rank={rank}, "
                f"key={key}: expected={expected[key]}, actual={actual[key]}"
            )
    if not same_bbox(expected.get("bbox"), actual.get("bbox")):
        raise SystemExit(
            f"{label} bbox mismatch at source={source_index}, rank={rank}: "
            f"expected={expected.get('bbox')}, actual={actual.get('bbox')}"
        )
    if not math.isclose(
        float(expected["score"]),
        float(actual["score"]),
        rel_tol=0.0,
        abs_tol=score_tolerance,
    ):
        raise SystemExit(
            f"{label} score mismatch at source={source_index}, rank={rank}: "
            f"expected={expected['score']}, actual={actual['score']}"
        )


def chunk_predictions(predictions: list[dict[str, Any]], top_n: int) -> list[list[dict[str, Any]]]:
    if len(predictions) % top_n:
        raise SystemExit(
            f"Prediction count {len(predictions)} is not divisible by top_n={top_n}"
        )
    chunks = [predictions[offset : offset + top_n] for offset in range(0, len(predictions), top_n)]
    for source_index, chunk in enumerate(chunks):
        image_ids = {int(item["image_id"]) for item in chunk}
        bboxes = [item.get("bbox") for item in chunk]
        if len(image_ids) != 1 or any(not same_bbox(bboxes[0], bbox) for bbox in bboxes[1:]):
            raise SystemExit(
                f"Top-{top_n} chunk contract failed at source={source_index}: "
                f"image_ids={sorted(image_ids)}, bboxes={bboxes}"
            )
    return chunks


def validate_prefix(
    reference_chunks: list[list[dict[str, Any]]],
    candidate: list[dict[str, Any]],
    candidate_n: int,
    label: str,
    score_tolerance: float,
) -> None:
    chunks = chunk_predictions(candidate, candidate_n)
    if len(chunks) != len(reference_chunks):
        raise SystemExit(
            f"{label} source count mismatch: {len(chunks)} != {len(reference_chunks)}"
        )
    for source_index, (reference, actual) in enumerate(zip(reference_chunks, chunks)):
        for rank in range(candidate_n):
            assert_same_prediction(
                reference[rank],
                actual[rank],
                source_index=source_index,
                rank=rank,
                label=label,
                score_tolerance=score_tolerance,
            )


def main() -> None:
    args = parse_args()
    top4 = load_predictions(args.top4.resolve())
    top1 = load_predictions(args.top1.resolve())
    top3 = load_predictions(args.top3.resolve())
    chunks4 = chunk_predictions(top4, 4)

    validate_prefix(chunks4, top1, 1, "Top-1", args.score_tolerance)
    validate_prefix(chunks4, top3, 3, "Top-3", args.score_tolerance)

    top2 = [item for chunk in chunks4 for item in chunk[:2]]
    output = args.top2_output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        existing = load_predictions(output)
        validate_prefix(chunks4, existing, 2, "existing Top-2", args.score_tolerance)
        action = "validated existing"
    else:
        with output.open("w", encoding="utf-8") as handle:
            json.dump(top2, handle, indent=2)
        action = "created"

    print(f"Top-4 predictions : {len(top4)}")
    print(f"Source proposals  : {len(chunks4)}")
    print(f"Top-1 prefix      : PASS ({len(top1)})")
    print(f"Top-3 prefix      : PASS ({len(top3)})")
    print(f"Top-2 output      : {action} ({len(top2)})")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
