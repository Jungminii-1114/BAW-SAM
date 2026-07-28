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
    hole_component_count: int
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
    border_touch: bool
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
    Builds a conservative filled support for H1 using border-connected background
    flood-fill, not contour tracing.

    findContours(RETR_EXTERNAL) + drawContours(FILLED)은 위상적 폐쇄성을 보장하지 않는다 --
    픽셀 단위 컨투어 근사가 threshold/morphology가 남긴 작은 틈을 다리처럼 이어버려서, 실제로는
    안 닫힌(open/thin) 구조를 닫힌 것처럼 채울 수 있다 (CC.py 문서도 "컨투어를 얻었다고 원래
    구조가 진짜 닫혀 있었다는 뜻은 아니다"라고 경고함). 그래서 여기서는 "background(=~support)
    중에서 canvas 경계와 4-connectivity로 이어지지 않는 부분 = 진짜 갇힌 구멍"이라는 flood-fill
    기반 정의를 쓴다. foreground(=support)가 CC8(8-connectivity) 기준이므로, 배경은
    4-connectivity로 봐야 Jordan curve 의미에서 일관된 hole 판정이 된다.

    Open/thin 구조는 여전히 이 analyzer를 통과하지 못하고(=구멍이 없으니) H1이 skip하며,
    나중에 H2/H3가 대신 커버한다.
    """

    def analyze(
        self,
        support_mask: np.ndarray,
        require_closed_support: bool,
        min_interior_area_px: int = 0,
        min_interior_max_distance_px: float = 0.0,
    ) -> ClosedSupportAnalysis:
        support = np.asarray(support_mask, dtype=bool)
        support_area = int(support.sum())

        if support.ndim != 2:
            empty = np.zeros((0, 0), dtype=bool)
            return ClosedSupportAnalysis(empty, 0, 0, 0, 0, 0.0, False, "support_must_be_2d")

        if support_area == 0:
            return ClosedSupportAnalysis(
                np.zeros_like(support, dtype=bool), 0, 0, 0, 0, 0.0, False, "empty_support"
            )

        holes = self._enclosed_holes_mask(support)
        interior_area = int(holes.sum())
        filled_area = support_area + interior_area
        closed_support = support | holes
        hole_component_count = self._count_components(holes) if interior_area > 0 else 0

        distance = cv2.distanceTransform(closed_support.astype(np.uint8), cv2.DIST_L2, 5)
        max_distance = float(distance.max()) if distance.size else 0.0

        if max_distance <= 0.0:
            return ClosedSupportAnalysis(
                closed_support, support_area, filled_area, interior_area,
                hole_component_count, max_distance, False, "zero_distance_support",
            )

        if require_closed_support and interior_area == 0:
            return ClosedSupportAnalysis(
                closed_support, support_area, filled_area, interior_area,
                hole_component_count, max_distance, False, "no_filled_interior",
            )

        if interior_area < min_interior_area_px:
            return ClosedSupportAnalysis(
                closed_support, support_area, filled_area, interior_area,
                hole_component_count, max_distance, False, "interior_area_below_minimum",
            )

        if max_distance < min_interior_max_distance_px:
            return ClosedSupportAnalysis(
                closed_support, support_area, filled_area, interior_area,
                hole_component_count, max_distance, False, "max_distance_below_minimum",
            )

        return ClosedSupportAnalysis(
            closed_support, support_area, filled_area, interior_area,
            hole_component_count, max_distance, True, None,
        )

    def _enclosed_holes_mask(self, support: np.ndarray) -> np.ndarray:
        background = (~support).astype(np.uint8)
        _, labels = cv2.connectedComponents(background, connectivity=4)

        border_labels = set(labels[0, :].tolist()) | set(labels[-1, :].tolist())
        border_labels |= set(labels[:, 0].tolist()) | set(labels[:, -1].tolist())
        border_labels.discard(0)  # label 0 = support(전경) 자체, 배경 컴포넌트가 아님

        is_background = labels != 0
        if not border_labels:
            return is_background
        is_border_connected = np.isin(labels, list(border_labels))
        return is_background & ~is_border_connected

    def _count_components(self, mask: np.ndarray) -> int:
        num_labels, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
        return num_labels - 1  # label 0 = mask가 아닌 부분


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
        if not 0.0 <= self.config.border_touch_penalty <= 1.0:
            raise ValueError("border_touch_penalty must be in [0, 1].")
        if self.config.min_interior_area_px < 0:
            raise ValueError("min_interior_area_px must be nonnegative.")
        if self.config.min_interior_max_distance_px < 0:
            raise ValueError("min_interior_max_distance_px must be nonnegative.")

    def build(self, regions: list[SamplingRegionRecord], image_shape: tuple[int, int]) -> H1Result:

        if not self.config.enabled:
            return H1Result(candidates=[], diagnostics=[])

        all_candidates: list[H1PointCandidate] = []
        diagnostics: list[H1RegionDiagnostic] = []

        for region in regions:
            candidates, diagnostic = self._build_for_region(region, image_shape)
            all_candidates.extend(candidates)
            diagnostics.append(diagnostic)

        return H1Result(candidates=all_candidates, diagnostics=diagnostics)

    def _is_border_touching(self, bbox: BoxXYXY, image_shape: tuple[int, int]) -> bool:
        # CC.py의 border_touch와 같은 정의(전체 이미지 프레임 기준) -- H1이 쓰는 canvas는
        # group의 tight union bbox라서 그 canvas 경계에 닿는 건 거의 항상 참이라 무의미하다.
        h, w = image_shape
        return bbox.x1 <= 0 or bbox.y1 <= 0 or bbox.x2 >= w or bbox.y2 >= h

    def _build_for_region(
        self, region: SamplingRegionRecord, image_shape: tuple[int, int]
    ) -> tuple[list[H1PointCandidate], H1RegionDiagnostic]:
        region_id, group_id = _get_region_ids(region)
        support_mask, bbox = _get_support_and_box(region)
        x1, y1 = bbox.x1, bbox.y1
        border_touch = self._is_border_touching(bbox, image_shape)

        analysis = self.closed_support_analyzer.analyze(
            support_mask=support_mask,
            require_closed_support=self.config.require_closed_support,
            min_interior_area_px=self.config.min_interior_area_px,
            min_interior_max_distance_px=self.config.min_interior_max_distance_px,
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
                border_touch=border_touch,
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
            if border_touch:
                # 이 group의 bbox가 이미지 경계에 닿아 있으면, 실제로는 이미지 프레임에 잘려서
                # "닫힌 것처럼" 보이는 구조일 수 있다 -- 신뢰도를 깎아서 반영한다.
                quality *= (1.0 - self.config.border_touch_penalty)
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
                        "border_touch": border_touch,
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
            border_touch=border_touch,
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
