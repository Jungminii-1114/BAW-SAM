"""Deterministic FFT high-frequency-energy prompts for a controlled baseline.

This module intentionally replaces only WGSM's wavelet-guided weighted branch.
The returned candidates are consumed by the existing :class:`BudgetController`,
so the uniform safety net, point budget, global deduplication, SAM inference and
postprocessing remain identical to the WGSM comparison arm.

Coordinates always follow the repository contract ``(x=column, y=row)``.
OpenCV's BGR input is converted with ``COLOR_BGR2GRAY`` to avoid the common
RGB/BGR luminance bug.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from budget_controller import (
    BudgetAllocationDiagnostic,
    BudgetController,
    FinalQuery,
    RegionCandidate,
    RegionCandidatePool,
    StageQualityNormalization,
)
from config import BudgetConfig, QualityDiversityConfig, UniformBranchConfig


@dataclass(frozen=True)
class FFTEnergyConfig:
    """Frozen parameters for the paper baseline (not fitted per image)."""

    low_frequency_radius_ratio: float = 0.10
    nms_radius_px: int = 8
    border_margin_px: int = 8
    log_compress: bool = True

    def validate(self) -> None:
        if not 0.0 <= self.low_frequency_radius_ratio < 0.5:
            raise ValueError("low_frequency_radius_ratio must be in [0, 0.5).")
        if self.nms_radius_px < 0:
            raise ValueError("nms_radius_px must be nonnegative.")
        if self.border_margin_px < 0:
            raise ValueError("border_margin_px must be nonnegative.")


@dataclass(frozen=True)
class FFTEnergyDiagnostic:
    image_h: int
    image_w: int
    requested_candidates: int
    selected_candidates: int
    low_frequency_radius_px: float
    nms_radius_px: int
    border_margin_px: int
    energy_min: float
    energy_max: float
    energy_mean: float
    energy_p95: float
    degenerate_energy: bool
    relaxed_nms_count: int

    def as_dict(self) -> dict:
        return asdict(self)


def _read_grayscale_float(image_path: str | Path) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read image for FFT baseline: {image_path}")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


def fft_high_frequency_energy(
    gray: np.ndarray,
    config: FFTEnergyConfig = FFTEnergyConfig(),
) -> tuple[np.ndarray, float]:
    """Return normalized spatial energy after a radial FFT high-pass filter.

    DC centering and a radial cutoff make the operator rotation agnostic.  The
    transform is mean-centered first; no image-dependent cutoff is selected.
    ``log1p`` limits domination by a few extreme edges.  The final map is
    normalized only for candidate quality bookkeeping; point ranking is
    unchanged by this monotonic rescaling.
    """
    config.validate()
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"gray must be a non-empty HxW array, got {gray.shape}")
    if not np.isfinite(gray).all():
        raise ValueError("gray contains NaN or Inf.")

    h, w = gray.shape
    centered = gray.astype(np.float32, copy=False) - float(np.mean(gray))
    spectrum = np.fft.fftshift(np.fft.fft2(centered))

    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    cutoff_px = float(config.low_frequency_radius_ratio * min(h, w))
    high_pass = radius >= cutoff_px

    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * high_pass))
    energy = np.abs(filtered).astype(np.float64) ** 2
    if config.log_compress:
        energy = np.log1p(energy)

    energy = np.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)
    maximum = float(energy.max(initial=0.0))
    if maximum > 0.0:
        energy = energy / maximum
    return energy.astype(np.float32), cutoff_px


def _suppress_disk(work: np.ndarray, x: int, y: int, radius: int) -> None:
    if radius <= 0:
        work[y, x] = -np.inf
        return
    h, w = work.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    local_y, local_x = np.ogrid[y0:y1, x0:x1]
    disk = (local_x - x) ** 2 + (local_y - y) ** 2 <= radius**2
    patch = work[y0:y1, x0:x1]
    patch[disk] = -np.inf


def select_fft_energy_candidates(
    energy: np.ndarray,
    count: int,
    config: FFTEnergyConfig = FFTEnergyConfig(),
) -> tuple[list[RegionCandidate], dict]:
    """Greedily select exactly ``count`` deterministic energy maxima.

    A circular NMS disk provides spatial diversity.  If an unusually small
    image cannot satisfy the requested count, NMS is relaxed only for the
    remaining slots.  No duplicate pixel is ever emitted, and an impossible
    request (more points than valid pixels) fails loudly.
    """
    config.validate()
    if count < 0:
        raise ValueError("count must be nonnegative.")
    if energy.ndim != 2 or energy.size == 0:
        raise ValueError(f"energy must be a non-empty HxW array, got {energy.shape}")

    h, w = energy.shape
    margin = min(config.border_margin_px, max(0, (min(h, w) - 1) // 2))
    valid = np.ones((h, w), dtype=bool)
    if margin > 0:
        valid[:margin, :] = False
        valid[h - margin :, :] = False
        valid[:, :margin] = False
        valid[:, w - margin :] = False
    valid_count = int(valid.sum())
    if count > valid_count:
        raise ValueError(
            f"Cannot select {count} unique FFT points from {valid_count} valid pixels "
            f"for image shape {(h, w)} and margin={margin}."
        )

    chosen: list[tuple[int, int, float, int]] = []
    occupied = np.zeros((h, w), dtype=bool)
    radius = int(config.nms_radius_px)

    while len(chosen) < count:
        work = np.where(valid & ~occupied, energy, -np.inf).astype(np.float32)
        for x, y, _, _ in chosen:
            _suppress_disk(work, x, y, radius)

        flat_index = int(np.argmax(work))
        value = float(work.flat[flat_index])
        if not np.isfinite(value):
            if radius == 0:
                raise RuntimeError("FFT candidate selection exhausted valid unique pixels.")
            radius //= 2
            continue

        y, x = np.unravel_index(flat_index, work.shape)
        occupied[y, x] = True
        chosen.append((int(x), int(y), float(energy[y, x]), radius))

    candidates = []
    relaxed_count = sum(
        effective_radius < config.nms_radius_px
        for _, _, _, effective_radius in chosen
    )
    config_dict = asdict(config)
    for rank, (x, y, quality, effective_radius) in enumerate(chosen, start=1):
        candidates.append(
            RegionCandidate(
                x=float(x),
                y=float(y),
                quality=float(quality),
                source_stage="FFT",
                group_id="fft_energy_global",
                metadata={
                    "fft_energy": {
                        "rank": int(rank),
                        "normalized_energy": float(quality),
                        "effective_nms_radius_px": int(effective_radius),
                        "config": config_dict,
                    }
                },
            )
        )
    return candidates, {
        "relaxed_nms_count": int(relaxed_count),
        "effective_final_nms_radius_px": int(radius),
    }


def build_fft_candidate_pool(
    image_path: str | Path,
    candidate_count: int,
    config: FFTEnergyConfig = FFTEnergyConfig(),
) -> tuple[list[RegionCandidatePool], FFTEnergyDiagnostic]:
    """Build one global FFT pool containing exactly ``candidate_count`` points."""
    gray = _read_grayscale_float(image_path)
    energy, cutoff_px = fft_high_frequency_energy(gray, config)
    candidates, selection_diag = select_fft_energy_candidates(
        energy,
        candidate_count,
        config,
    )
    h, w = gray.shape
    degenerate = bool(float(energy.max(initial=0.0)) <= 0.0)
    diagnostic = FFTEnergyDiagnostic(
        image_h=int(h),
        image_w=int(w),
        requested_candidates=int(candidate_count),
        selected_candidates=int(len(candidates)),
        low_frequency_radius_px=float(cutoff_px),
        nms_radius_px=int(config.nms_radius_px),
        border_margin_px=int(config.border_margin_px),
        energy_min=float(np.min(energy)),
        energy_max=float(np.max(energy)),
        energy_mean=float(np.mean(energy)),
        energy_p95=float(np.percentile(energy, 95.0)),
        degenerate_energy=degenerate,
        relaxed_nms_count=int(selection_diag["relaxed_nms_count"]),
    )
    pool = RegionCandidatePool(
        region_id="fft_energy_global",
        score=1.0,
        candidates=candidates,
        region_diagonal=float(np.hypot(h, w)),
        metadata={"fft_energy": diagnostic.as_dict()},
    )
    return [pool], diagnostic


def allocate_fft_hybrid_queries(
    image_path: str | Path,
    img_shape: tuple[int, int],
    total_budget: int,
    uniform_fraction: float,
) -> tuple[list[FinalQuery], BudgetAllocationDiagnostic, dict]:
    """Build the FFT branch and allocate it with the shared controller."""
    if total_budget <= 0:
        raise ValueError("total_budget must be positive.")
    if not 0.0 <= uniform_fraction <= 1.0:
        raise ValueError("uniform_fraction must be in [0, 1].")
    weighted_budget = round(total_budget * (1.0 - uniform_fraction))
    pools, fft_diagnostic = build_fft_candidate_pool(
        image_path,
        candidate_count=weighted_budget,
        config=FFTEnergyConfig(),
    )
    controller = BudgetController(
        budget_config=BudgetConfig(
            total_budget=total_budget,
            uniform_fraction=uniform_fraction,
            max_active_regions=None,
        ),
        quality_diversity_config=QualityDiversityConfig(
            stage_quality_normalization=StageQualityNormalization.RAW,
        ),
        uniform_config=UniformBranchConfig(),
    )
    final_queries, diagnostic = controller.allocate(pools, img_shape)
    if len(final_queries) != total_budget:
        raise RuntimeError(
            f"FFT exact-budget invariant failed: expected {total_budget}, "
            f"got {len(final_queries)}"
        )
    return final_queries, diagnostic, fft_diagnostic.as_dict()
