"""
H1 candidate generation for Budget-Aware WGSM.

H1 turns each sampling region's base support into singleton interior point
candidates.  It does not create masks, proposals, or positive/negative prompt
pairs.  Every returned point is intended to be sent to SAM independently as a
positive singleton prompt.

Expected region contract, matching the planned sampling_region.py design:
    region.region_id: str
    region.group_id: str
    region.base_support.support_mask: np.ndarray  # bbox-local bool mask
    region.base_support.bbox: BoxXYXY | tuple[int, int, int, int]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from sampling_region import SamplingRegionRecord, GroupSupport, BoxXYXY

try:
    from config import H1Config
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    @dataclass
    class H1Config:
        enabled: bool = True
        require_closed_support: bool = True
        local_max_min_distance_px: float = 3.0
        local_max_threshold_ratio: float = 0.3
        candidate_cap_per_group: int = 12
        border_touch_penalty: float = 0.3

        min_interior_area_px: int = 4
        min_interior_max_distance_px: float = 2.0


@dataclass(frozen=True)
class H1PointCandidate:
    """One SAM singleton point candidate from the H1 interior hypothesis."""

    x: float
    y: float
    quality: float
    source_stage: str
    region_id: str
    group_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClosedSupportAnalysis:
    """Shape metadata used only to decide whether H1 can run on a region."""

    closed_support_mask: np.ndarray
    support_area: int
    filled_area: int
    interior_area: int
    contour_count: int
    max_distance: float
    is_h1_eligible: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class H1RegionDiagnostic:
    region_id: str
    group_id: str
    support_area: int
    filled_area: int
    interior_area: int
    max_distance: float
    local_max_count: int
    selected_count: int
    skipped: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class H1Result:
    candidates: list[H1PointCandidate]
    diagnostics: list[H1RegionDiagnostic]



def _get_region_ids(region: SamplingRegionRecord) -> tuple[str, str]:
    return region.region_id, region.group_id

def _get_support_and_box(region: SamplingRegionRecord) -> tuple[np.ndarray, BoxXYXY]:
    return region.base_support.support_mask, region.base_support.bbox

class ClosedSupportAnalyzer:
    """
    Builds a conservative filled support for H1.

    This is not a semantic closed-object classifier.  It only checks whether the
    region has enough filled support to run a distance transform.  Open or thin
    structures may still be skipped by H1 and handled later by H2/H3.
    """

    def analyze(self, support_mask: np.ndarray, require_closed_support: bool) -> ClosedSupportAnalysis:
        support = np.asarray(support_mask, dtype=bool)
        support_area = int(support.sum())

        if support.ndim != 2:
            empty = np.zeros((0, 0), dtype=bool)
            return ClosedSupportAnalysis(empty, 0, 0, 0, 0, 0.0, False, "support_must_be_2d")

        if support_area == 0:
            return ClosedSupportAnalysis(
                np.zeros_like(support, dtype=bool), 0, 0, 0, 0, 0.0, False, "empty_support"
            )

        contours, _ = cv2.findContours(
            support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return ClosedSupportAnalysis(
                np.zeros_like(support, dtype=bool), support_area, 0, 0, 0, 0.0, False, "no_contours"
            )

        filled = np.zeros_like(support, dtype=np.uint8)
        cv2.drawContours(filled, contours, contourIdx=-1, color=1, thickness=cv2.FILLED)
        closed_support = filled.astype(bool)

        filled_area = int(closed_support.sum())
        interior_area = max(0, filled_area - support_area)
        distance = cv2.distanceTransform(closed_support.astype(np.uint8), cv2.DIST_L2, 5)
        max_distance = float(distance.max()) if distance.size else 0.0

        if max_distance <= 0.0:
            return ClosedSupportAnalysis(
                closed_support,
                support_area,
                filled_area,
                interior_area,
                len(contours),
                max_distance,
                False,
                "zero_distance_support",
            )

        if require_closed_support and interior_area == 0:
            return ClosedSupportAnalysis(
                closed_support,
                support_area,
                filled_area,
                interior_area,
                len(contours),
                max_distance,
                False,
                "no_filled_interior",
            )

        return ClosedSupportAnalysis(
            closed_support,
            support_area,
            filled_area,
            interior_area,
            len(contours),
            max_distance,
            True,
            None,
        )


class H1InteriorCandidateBuilder:
    def __init__(self, config: H1Config):
        self.config = config
        self.closed_support_analyzer = ClosedSupportAnalyzer()
        self._validate_config()

    def _validate_config(self) -> None:
        if self.config.local_max_min_distance_px < 0:
            raise ValueError("local_max_min_distance_px must be nonnegative.")
        if not 0.0 <= self.config.local_max_threshold_ratio <= 1.0:
            raise ValueError("local_max_threshold_ratio must be in [0, 1].")
        if self.config.candidate_cap_per_group < 0:
            raise ValueError("candidate_cap_per_group must be nonnegative.")

    def build(self, regions: list[SamplingRegionRecord]) -> H1Result:

        if not self.config.enabled:
            return H1Result(candidates=[], diagnostics=[])

        all_candidates: list[H1PointCandidate] = []
        diagnostics: list[H1RegionDiagnostic] = []

        for region in regions:
            candidates, diagnostic = self._build_for_region(region)
            all_candidates.extend(candidates)
            diagnostics.append(diagnostic)

        return H1Result(candidates=all_candidates, diagnostics=diagnostics)

    def _build_for_region(self, region: SamplingRegionRecord) -> tuple[list[H1PointCandidate], H1RegionDiagnostic]:
        region_id, group_id = _get_region_ids(region)
        support_mask, bbox = _get_support_and_box(region)
        x1, y1 = bbox.x1, bbox.y1

        analysis = self.closed_support_analyzer.analyze(
            support_mask=support_mask,
            require_closed_support=self.config.require_closed_support,
        )

        if not analysis.is_h1_eligible or self.config.candidate_cap_per_group == 0:
            diagnostic = H1RegionDiagnostic(
                region_id=region_id,
                group_id=group_id,
                support_area=analysis.support_area,
                filled_area=analysis.filled_area,
                interior_area=analysis.interior_area,
                max_distance=analysis.max_distance,
                local_max_count=0,
                selected_count=0,
                skipped=True,
                reason=analysis.reason,
            )
            return [], diagnostic

        distance = cv2.distanceTransform(analysis.closed_support_mask.astype(np.uint8), cv2.DIST_L2, 5)
        local_max_mask = self._local_maxima_mask(distance)
        threshold = float(analysis.max_distance * self.config.local_max_threshold_ratio)
        local_max_mask &= distance >= threshold
        local_ys, local_xs = np.nonzero(local_max_mask)

        ranked = sorted(
            zip(local_xs.tolist(), local_ys.tolist()),
            key=lambda p: (-float(distance[p[1], p[0]]), p[1], p[0]),
        )
        selected = ranked[: self.config.candidate_cap_per_group]

        candidates: list[H1PointCandidate] = []
        for rank, (local_x, local_y) in enumerate(selected):
            dist_value = float(distance[local_y, local_x])
            quality = dist_value / max(analysis.max_distance, 1e-8)
            candidates.append(
                H1PointCandidate(
                    x=float(x1 + local_x),
                    y=float(y1 + local_y),
                    quality=float(np.clip(quality, 0.0, 1.0)),
                    source_stage="H1",
                    region_id=region_id,
                    group_id=group_id,
                    metadata={
                        "rank": rank,
                        "local_x": int(local_x),
                        "local_y": int(local_y),
                        "distance_value": dist_value,
                        "singleton_positive": True,
                        "hypothesis": "closed_interior",
                    },
                )
            )

        diagnostic = H1RegionDiagnostic(
            region_id=region_id,
            group_id=group_id,
            support_area=analysis.support_area,
            filled_area=analysis.filled_area,
            interior_area=analysis.interior_area,
            max_distance=analysis.max_distance,
            local_max_count=int(local_max_mask.sum()),
            selected_count=len(candidates),
            skipped=False,
            reason=None,
        )
        return candidates, diagnostic

    def _local_maxima_mask(self, distance: np.ndarray) -> np.ndarray:
        radius = int(np.ceil(self.config.local_max_min_distance_px))
        kernel_size = max(1, 2 * radius + 1)
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        dilated = cv2.dilate(distance, kernel)
        return (distance == dilated) & (distance > 0)
