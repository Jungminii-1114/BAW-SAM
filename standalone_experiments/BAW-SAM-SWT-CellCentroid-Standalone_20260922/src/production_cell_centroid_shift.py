"""Shift Production grid points toward wavelet-response centroids per cell.

This module implements a deliberately simple alternative to the full WGSM
region/candidate/budget pipeline.  Each point of the native Production grid
owns one rectangular image cell.  The normalized multi-scale response maps
are averaged into one score map, and the point moves to the score-weighted
centroid of its own cell only when the displacement is sufficiently large.

Because every point remains inside its original, non-overlapping cell, the
method preserves image-wide grid coverage and the exact 4096-point budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class CellCentroidShiftConfig:
    points_stride: int = 64
    min_shift_cell_fraction: float = 0.20
    score_power: float = 1.0
    min_cell_mass: float = 1e-8

    def validate(self) -> None:
        if self.points_stride <= 0:
            raise ValueError("points_stride must be positive")
        if not 0.0 <= self.min_shift_cell_fraction <= 0.5:
            raise ValueError("min_shift_cell_fraction must be in [0, 0.5]")
        if self.score_power <= 0.0:
            raise ValueError("score_power must be positive")
        if self.min_cell_mass < 0.0:
            raise ValueError("min_cell_mass must be non-negative")


def build_production_center_grid(points_stride: int) -> np.ndarray:
    """Build the normalized row-major cell-centre grid used by Production AMG."""
    if points_stride <= 0:
        raise ValueError("points_stride must be positive")
    coordinates = (np.arange(points_stride, dtype=np.float64) + 0.5) / points_stride
    grid_x, grid_y = np.meshgrid(coordinates, coordinates)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def fuse_normalized_response_maps(
    normalized_maps: Mapping[int, np.ndarray],
) -> np.ndarray:
    """Average normalized response maps into a single finite [0, 1] map."""
    if not normalized_maps:
        raise ValueError("at least one normalized response map is required")

    levels = sorted(normalized_maps)
    maps = [np.asarray(normalized_maps[level], dtype=np.float32) for level in levels]
    shape = maps[0].shape
    if len(shape) != 2 or any(response.shape != shape for response in maps):
        raise ValueError("all normalized response maps must share one HxW shape")
    if any(not np.isfinite(response).all() for response in maps):
        raise ValueError("normalized response maps must contain only finite values")
    if any(np.any(response < 0.0) or np.any(response > 1.0) for response in maps):
        raise ValueError("normalized response maps must lie in [0, 1]")

    fused = np.mean(np.stack(maps, axis=0), axis=0, dtype=np.float32)
    return np.clip(fused, 0.0, 1.0).astype(np.float32, copy=False)


def build_production_cell_centroid_grid(
    normalized_maps: Mapping[int, np.ndarray],
    *,
    config: CellCentroidShiftConfig = CellCentroidShiftConfig(),
    crop_n_layers: int = 0,
) -> tuple[np.ndarray, dict]:
    """Return a native grid with conditionally shifted per-cell centroids.

    Coordinates are normalized to [0, 1] in the same x/y convention used by
    Ultralytics ``point_grids``.  A cell with negligible response mass, or a
    centroid displacement below the configured fraction of its diagonal,
    retains its original Production coordinate.
    """
    config.validate()
    if crop_n_layers != 0:
        raise ValueError("cell-centroid protocol currently requires crop_n_layers=0")

    fused = fuse_normalized_response_maps(normalized_maps)
    height, width = map(int, fused.shape)
    stride = int(config.points_stride)
    if height < stride or width < stride:
        raise ValueError(
            f"image must be at least {stride}x{stride}, got {(height, width)}"
        )

    master = build_production_center_grid(stride)
    expected = stride**2
    if master.shape != (expected, 2):
        raise RuntimeError(
            f"Production grid shape mismatch: {master.shape} != {(expected, 2)}"
        )

    shifted = master.copy()
    moved_count = 0
    empty_count = 0
    below_threshold_count = 0
    shift_pixels: list[float] = []
    shift_cell_fractions: list[float] = []
    cell_masses: list[float] = []

    x_edges = np.floor(np.linspace(0, width, stride + 1)).astype(np.int64)
    y_edges = np.floor(np.linspace(0, height, stride + 1)).astype(np.int64)

    for row in range(stride):
        y0, y1 = int(y_edges[row]), int(y_edges[row + 1])
        for col in range(stride):
            x0, x1 = int(x_edges[col]), int(x_edges[col + 1])
            index = row * stride + col
            cell = fused[y0:y1, x0:x1]
            weights = np.power(cell, config.score_power).astype(np.float32, copy=False)
            mass = float(weights.sum(dtype=np.float64))
            cell_masses.append(mass)
            if not np.isfinite(mass) or mass <= config.min_cell_mass:
                empty_count += 1
                continue

            # Pixel centres make the centroid compatible with normalized SAM
            # coordinates while keeping it strictly inside the source cell.
            xs = np.arange(x0, x1, dtype=np.float64) + 0.5
            ys = np.arange(y0, y1, dtype=np.float64) + 0.5
            centroid_x = float((weights.sum(axis=0, dtype=np.float64) * xs).sum() / mass)
            centroid_y = float((weights.sum(axis=1, dtype=np.float64) * ys).sum() / mass)

            original_x = float(master[index, 0] * width)
            original_y = float(master[index, 1] * height)
            displacement = float(np.hypot(centroid_x - original_x, centroid_y - original_y))
            cell_diagonal = float(np.hypot(x1 - x0, y1 - y0))
            displacement_fraction = displacement / max(cell_diagonal, 1e-12)
            if displacement_fraction < config.min_shift_cell_fraction:
                below_threshold_count += 1
                continue

            shifted[index] = (centroid_x / width, centroid_y / height)
            moved_count += 1
            shift_pixels.append(displacement)
            shift_cell_fractions.append(displacement_fraction)

    if shifted.shape != (expected, 2) or not np.isfinite(shifted).all():
        raise RuntimeError("final centroid-shift grid violates shape/finite invariant")
    if np.any(shifted <= 0.0) or np.any(shifted >= 1.0):
        raise RuntimeError("final centroid-shift coordinates must remain strictly in bounds")

    quantized = np.rint(shifted * 1_000_000_000).astype(np.int64)
    if np.unique(quantized, axis=0).shape[0] != expected:
        raise RuntimeError("final centroid-shift grid contains duplicate coordinates")

    diagnostic = {
        "protocol": "production_64x64_cell_weighted_centroid_v1",
        "config": asdict(config),
        "image_height": height,
        "image_width": width,
        "master_point_count": expected,
        "moved_point_count": moved_count,
        "retained_master_count": expected - moved_count,
        "empty_or_low_mass_cell_count": empty_count,
        "below_shift_threshold_count": below_threshold_count,
        "moved_fraction": moved_count / expected,
        "mean_shift_pixels": float(np.mean(shift_pixels)) if shift_pixels else 0.0,
        "max_shift_pixels": float(np.max(shift_pixels)) if shift_pixels else 0.0,
        "mean_shift_cell_fraction": (
            float(np.mean(shift_cell_fractions)) if shift_cell_fractions else 0.0
        ),
        "max_shift_cell_fraction": (
            float(np.max(shift_cell_fractions)) if shift_cell_fractions else 0.0
        ),
        "fused_response_min": float(fused.min()),
        "fused_response_max": float(fused.max()),
        "fused_response_mean": float(fused.mean()),
        "mean_cell_mass": float(np.mean(cell_masses)),
    }
    return shifted, diagnostic
