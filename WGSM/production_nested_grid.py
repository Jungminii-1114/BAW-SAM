"""Construct an auditable Production-64x64 grid with fixed guided replacements."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from ultralytics.models.sam.amg import build_all_layer_point_grids


def _slot_indices(points_stride: int, replacement_count: int) -> np.ndarray:
    """Return a spatially uniform, method-independent set of master-grid slots.

    The definitive B4096 protocol replaces the centre-phase point of every
    4x4 master-grid block.  For a 64x64 grid this is exactly 16x16 = 256 slots.
    """
    if points_stride <= 0 or points_stride % 4:
        raise ValueError("points_stride must be positive and divisible by 4")
    indices = np.asarray(
        [
            row * points_stride + col
            for row in range(2, points_stride, 4)
            for col in range(2, points_stride, 4)
        ],
        dtype=np.int64,
    )
    if replacement_count < 0 or replacement_count > len(indices):
        raise ValueError(
            f"replacement_count must be in [0, {len(indices)}], got {replacement_count}"
        )
    return indices[:replacement_count]


def build_production_nested_grid(
    final_queries: Iterable,
    image_shape: tuple[int, int],
    *,
    points_stride: int = 64,
    replacement_count: int = 256,
    crop_n_layers: int = 0,
) -> tuple[np.ndarray, dict]:
    """Replace fixed Production-grid slots with selected guided queries.

    Only queries with non-null ``source_stage`` are eligible.  Therefore the
    BudgetController's separately generated uniform branch can never leak into
    the replacement set.  Invalid or exact-duplicate guided coordinates are
    skipped deterministically.  Any unfilled slot retains its original
    Production coordinate, preserving the exact 4096-point budget.
    """
    if crop_n_layers != 0:
        raise ValueError("The nested-replacement protocol currently requires crop_n_layers=0")
    height, width = map(int, image_shape)
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image_shape={image_shape}")

    master = np.asarray(
        build_all_layer_point_grids(points_stride, crop_n_layers, 1)[0],
        dtype=np.float64,
    )
    expected = points_stride**2
    if master.shape != (expected, 2):
        raise RuntimeError(f"Production grid shape mismatch: {master.shape} != {(expected, 2)}")

    slots = _slot_indices(points_stride, replacement_count)
    retained_mask = np.ones(expected, dtype=bool)
    retained_mask[slots] = False
    # Quantized keys are used only for exact/near-exact collision auditing.
    key_scale = 1_000_000_000
    occupied = {
        tuple(np.rint(point * key_scale).astype(np.int64))
        for point in master[retained_mask]
    }

    accepted: list[np.ndarray] = []
    candidate_count = 0
    invalid_count = 0
    collision_count = 0
    for query in final_queries:
        if getattr(query, "source_stage", None) is None:
            continue
        candidate_count += 1
        point = np.asarray(
            [float(query.x) / float(width), float(query.y) / float(height)],
            dtype=np.float64,
        )
        if not np.isfinite(point).all() or np.any(point < 0.0) or np.any(point > 1.0):
            invalid_count += 1
            continue
        key = tuple(np.rint(point * key_scale).astype(np.int64))
        if key in occupied:
            collision_count += 1
            continue
        occupied.add(key)
        accepted.append(point)
        if len(accepted) == replacement_count:
            break

    grid = master.copy()
    replaced = len(accepted)
    if replaced:
        grid[slots[:replaced]] = np.stack(accepted, axis=0)

    unchanged = np.ones(expected, dtype=bool)
    unchanged[slots[:replaced]] = False
    if not np.array_equal(grid[unchanged], master[unchanged]):
        raise RuntimeError("Production master-grid preservation invariant failed")
    if grid.shape != (expected, 2) or not np.isfinite(grid).all():
        raise RuntimeError("Final nested grid failed shape/finite invariant")

    diagnostic = {
        "protocol": "production_64x64_fixed_16x16_replacement_v1",
        "points_stride": int(points_stride),
        "master_point_count": int(expected),
        "requested_replacement_count": int(replacement_count),
        "guided_candidate_count": int(candidate_count),
        "guided_replaced_count": int(replaced),
        "production_fallback_count": int(replacement_count - replaced),
        "guided_invalid_count": int(invalid_count),
        "guided_collision_count": int(collision_count),
        "retained_master_count": int(expected - replaced),
        "slot_phase": "row=2(mod4),col=2(mod4),row-major",
        "fixed_slot_indices": slots.tolist(),
    }
    return grid, diagnostic
