#!/usr/bin/env python3
"""Verify native points_stride=64 and explicit master-grid AMG equivalence."""

import argparse
import json
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("run_dir", type=Path)
args = parser.parse_args()
native_path = next(args.run_dir.glob("*Production-Uniform-AMG*.jsonl"))
explicit_path = next(args.run_dir.glob("*UniformOnly-128*.jsonl"))


def load(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8") as handle:
        return {int(row["image"]["id"]): row for row in map(json.loads, handle)}


native = load(native_path)
explicit = load(explicit_path)
if native.keys() != explicit.keys():
    raise SystemExit("FAIL: image sets differ")

for image_id in native:
    ann_a = native[image_id]["annotations"]
    ann_b = explicit[image_id]["annotations"]
    box_a = np.asarray([row["bbox"] for row in ann_a], dtype=np.float64)
    box_b = np.asarray([row["bbox"] for row in ann_b], dtype=np.float64)
    score_a = np.asarray([row["score"] for row in ann_a], dtype=np.float64)
    score_b = np.asarray([row["score"] for row in ann_b], dtype=np.float64)
    if box_a.shape != box_b.shape or score_a.shape != score_b.shape:
        raise SystemExit(f"FAIL image={image_id}: proposal counts differ")
    if not np.array_equal(box_a, box_b) or not np.array_equal(score_a, score_b):
        box_delta = float(np.max(np.abs(box_a - box_b))) if box_a.size else 0.0
        score_delta = float(np.max(np.abs(score_a - score_b))) if score_a.size else 0.0
        raise SystemExit(
            f"FAIL image={image_id}: outputs differ, box_delta={box_delta}, score_delta={score_delta}"
        )
    diagnostic = explicit[image_id].get("production_nested_diagnostic") or {}
    if diagnostic.get("guided_replaced_count") != 0:
        raise SystemExit(f"FAIL image={image_id}: uniform control replaced guided slots")

print(f"PRODUCTION_EXPLICIT_GRID_CONTRACT: PASS ({len(native)} images)")
print("native:", native_path)
print("explicit:", explicit_path)
