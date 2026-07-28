from __future__ import annotations

import numpy as np

from typing import Literal, Any, Optional
from dataclasses import dataclass, field

from sampling_region import SamplingRegionRecord, BoxXYXY


try:
    from config import H3Config
except Exception:
    @dataclass
    class H3Config:
        """Section 14. Region-local/context sparse grid + holistic representatives."""

        enabled: bool = True
        grid_spacing_tight_px: float = 12.0
        grid_spacing_medium_px: float = 24.0
        grid_spacing_context_px: float = 40.0

        candidate_cap_per_region_tier: int = 20
        sampling_mode: Literal["nested_box", "ring"] = "ring"

        include_holistic_representatives: bool = True
        holistic_representative_cap: int = 6
        min_candidate_spacing_px: float = 4.0

@dataclass(frozen=True)
class H3RegionDiagnostic:
    region_id: str
    group_id: str

    tight_grid_count: int
    medium_grid_count: int
    context_grid_count: int

    before_dedup_count: int
    holistic_count: int           # 카테고리별 개수: holistic representative 쪽 후보가 몇 개 만들어졌는가?
    deduped_count: int            # min_candidate_spacing_px(dedup)로 제거된 개수
    selected_count: int           # tier cap까지 적용한 최종 개수
    
    skipped: bool
    reason: Optional[str]


@dataclass(frozen=True)
class H3Result:
    candidates: list[H3PointCandidate]
    diagnostics: list[H3RegionDiagnostic]

@dataclass(frozen=True)
class H3PointCandidate:
    x: float
    y: float
    quality: float
    source_stage: str
    region_id: str
    group_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    """
    metadata = {
    "tier" : "tight" | "medium" | "context" | "representative",
    "sampling_mode": "ring" | "nested_box",
    "singleton_positive" : True,
    "local_x": ...,
    "local_y": ...,}
    """

class H3RegionGridCandidateBuilder:
    def __init__(self, config: H3Config):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if self.config.grid_spacing_tight_px <= 0:
            raise ValueError("grid_spacing_tight_px must be a positive number.")
        
        if self.config.grid_spacing_medium_px <= 0:
            raise ValueError("grid_spacing_medium_px must be a positive number.")
    
        if self.config.grid_spacing_context_px <= 0:
            raise ValueError("grid_spacing_context_px must be a positive number.")
        
        if self.config.candidate_cap_per_region_tier < 0:
            raise ValueError("candidate_cap_per_regoin_tier must be a non-negative number.")
        
        if self.config.holistic_representative_cap < 0:
            raise ValueError("holistic_representative_cap must be a non-negative number.")
        
        if self.config.min_candidate_spacing_px < 0:
            raise ValueError("min_candidate_spacing_px must be a non-negative number")
        
        if self.config.sampling_mode not in ("nested_box", "ring"):
            raise ValueError("sampling mode must be 'nested_box' or a 'ring'.")

    # tier 이름 -> quality 기본값. 실제 신호(distance transform 등) 없이 tier 위치만으로 매기는
    # provisional 값 -- H1/H2처럼 기하학적 근거로 계산하지 않는다. holistic point는 이미 계산된
    # 대표 좌표라 별도로 1.0 고정.
    _QUALITY_BY_TIER: dict[str, float] = {"tight": 0.8, "medium": 0.5, "context": 0.3}

    def _build_for_region(self, region: SamplingRegionRecord) -> tuple[list[H3PointCandidate], H3RegionDiagnostic]:
        # tier 3개 grid 생성 -> tier별 cap -> holistic 추가 -> 전체 dedup(우선순위: holistic>tight>medium>context) -> 반환
        tight_raw = self._tier_grid_points(region.tight.bbox, self.config.grid_spacing_tight_px, inner_bbox=None)
        medium_raw = self._tier_grid_points(region.medium.bbox, self.config.grid_spacing_medium_px, inner_bbox=region.tight.bbox)
        context_raw = self._tier_grid_points(region.context.bbox, self.config.grid_spacing_context_px, inner_bbox=region.medium.bbox)

        cap = self.config.candidate_cap_per_region_tier
        tight_points = self._cap_tier(tight_raw, cap, region)
        medium_points = self._cap_tier(medium_raw, cap, region)
        context_points = self._cap_tier(context_raw, cap, region)

        holistic_points = self._holistic_candidates(region)  # 최대 2개, include_holistic_representatives=False 이면 0개

        # setdefault로 넣어야 우선순위가 지켜진다 -- 그냥 대입(=)하면 같은 좌표가 여러 tier에서
        # 나왔을 때 나중에 쓰인(=낮은 우선순위) tier가 앞서 쓰인 것을 덮어써서, dedup에서
        # 살아남은 holistic representative가 tight/medium/context로 잘못 표시되고
        # quality도 1.0에서 0.8/0.5/0.3으로 깎일 수 있다.
        origin: dict[tuple[float, float], dict] = {}
        for p in holistic_points:
            origin.setdefault(p, {"tier": "representative"})
        for p in tight_points:
            origin.setdefault(p, {"tier": "tight"})
        for p in medium_points:
            origin.setdefault(p, {"tier": "medium"})
        for p in context_points:
            origin.setdefault(p, {"tier": "context"})

        # 우선순위 높은 순서로 결합 -- dedup은 먼저 온 점을 살리므로, holistic(대표점)이
        # 근처 grid 점 때문에 밀려나지 않도록 맨 앞에 둔다.
        combined = holistic_points + tight_points + medium_points + context_points
        before_dedup_count = len(combined)

        if before_dedup_count == 0:
            diagnostic = H3RegionDiagnostic(
                region_id=region.region_id,
                group_id=region.group_id,
                tight_grid_count=len(tight_points),
                medium_grid_count=len(medium_points),
                context_grid_count=len(context_points),
                before_dedup_count=0,
                holistic_count=len(holistic_points),
                deduped_count=0,
                selected_count=0,
                skipped=True,
                reason="no_candidates_generated",
            )
            return [], diagnostic

        final_points = self._dedupe_points(combined, self.config.min_candidate_spacing_px)

        candidates: list[H3PointCandidate] = []
        for x, y in final_points:
            tier = origin[(x, y)]["tier"]
            quality = 1.0 if tier == "representative" else self._QUALITY_BY_TIER[tier]
            candidates.append(
                H3PointCandidate(
                    x=x,
                    y=y,
                    quality=quality,
                    source_stage="H3",
                    region_id=region.region_id,
                    group_id=region.group_id,
                    metadata={
                        "tier": tier,
                        "sampling_mode": self.config.sampling_mode,
                        "singleton_positive": True,
                    },
                )
            )

        diagnostic = H3RegionDiagnostic(
            region_id=region.region_id,
            group_id=region.group_id,
            tight_grid_count=len(tight_points),
            medium_grid_count=len(medium_points),
            context_grid_count=len(context_points),
            before_dedup_count=before_dedup_count,
            holistic_count=len(holistic_points),
            deduped_count=before_dedup_count - len(final_points),
            selected_count=len(candidates),
            skipped=False,
            reason=None,
        )
        return candidates, diagnostic

    def _tier_grid_points(self, bbox: BoxXYXY, spacing_px: float, inner_bbox: Optional[BoxXYXY]) -> list[tuple[float, float]]:
        # mode="nested_box": bbox 전체를 spacing_px 간격 격자로 채움
        # mode="ring": bbox에서 inner_bbox(한 단계 안쪽 tier)를 뺀 "테두리 띠" 영역만 채움
        #   (tight는 inner_bbox=None -> 그냥 통짜 채움)
        if self.config.sampling_mode == "nested_box":
            xmin, ymin, xmax, ymax = bbox.x1, bbox.y1, bbox.x2, bbox.y2

            # x, y 축별 격자 시작점
            x_edges = np.arange(xmin, xmax, spacing_px)
            y_edges = np.arange(ymin, ymax, spacing_px)
            
            grid_x, grid_y = np.meshgrid(x_edges, y_edges)

            points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

            return [(float(x), float(y)) for x, y in points]
        
        elif self.config.sampling_mode == "ring":
            xmin, ymin, xmax, ymax = bbox.x1, bbox.y1, bbox.x2, bbox.y2

            x_edges = np.arange(xmin, xmax, spacing_px)
            y_edges = np.arange(ymin, ymax, spacing_px)

            grid_x, grid_y = np.meshgrid(x_edges, y_edges)
            xs, ys = grid_x.ravel(), grid_y.ravel()

            if inner_bbox is None:
                # 뺄 안쪽 tier가 없으면(tight) nested_box와 동일하게 전체를 채움
                mask = np.ones_like(xs, dtype=bool)
            else:
                ix1, iy1, ix2, iy2 = inner_bbox.x1, inner_bbox.y1, inner_bbox.x2, inner_bbox.y2
                inside_inner = (xs >= ix1) & (xs <= ix2) & (ys >= iy1) & (ys <= iy2)
                mask = ~inside_inner

            return [(float(x), float(y)) for x, y in zip(xs[mask], ys[mask])]

        else:
            raise ValueError(f"Inappropriate sampling mode detected: {self.config.sampling_mode}")
        
    def _dedupe_points(self, points: list[tuple[float,float]], min_spacing_px: float) -> list[tuple[float,float]]: 
        """
        _build_for_region에서 tight/medium/context grid + holistic을 각각 만들고 나면, 이걸 합친 리스트가 생긴다.
        서로 다른 출처의 점들이 우연히 아주 가까이 붙어 나올 수 있기 때문에, `min_candidate_spacing_px`보다 가까운 점들 중 하나만 남기고 나머지는 버리도록 한다.
        
        !! 우선순위는 순서대로 !!
        dedup에 넘기기 전에 우선순위가 높은 것부터 오도록 순서 바꿔주는 로직 점검하기 -> 완료
        """
        # greedy: 이미 뽑힌 점들과 min_spacing_px보다 가까우면 스킵
        selected: list[tuple[float, float]] = []
        for x, y in points:
            too_close = any(((x - sx) ** 2 + (y - sy) ** 2) ** 0.5 < min_spacing_px for sx, sy in selected)
            if not too_close:
                selected.append((x, y))
        return selected

    def _cap_tier(self, points: list[tuple[float, float]], cap: int, region: SamplingRegionRecord) -> list[tuple[float, float]]:
        # cap 초과 시: region의 대표 좌표(representative_point)에 가까운 점부터 남긴다.
        if len(points) <= cap:
            return points
        cx, cy = region.representative_point
        ranked = sorted(points, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        return ranked[:cap]

    def _holistic_candidates(self, region: SamplingRegionRecord) -> list[tuple[float, float]]:
        """
        sampling_regoin.py의 _aggregate_points가 계산해 놓은 두 좌표를 그대로 후보점으로 편입시키는 함수 
        grid처럼 새로 좌표를 계산하는 것이 아닌 이미 있는 값을 재사용하는 것.
        """
        # representative_point / response_weight_point를 H3PointCandidate로 감싸기,
        # include_holistic_representatives=False면 빈 리스트
        
        # enabled Gate: 
        if not self.config.include_holistic_representatives:
            return []
        points = [region.representative_point, region.response_weight_point]
        return points[: self.config.holistic_representative_cap]
    

    def build(self, regions: list[SamplingRegionRecord]) -> H3Result:
        if not self.config.enabled:
            return H3Result(candidates=[], diagnostics=[])

        all_candidates: list[H3PointCandidate] = []
        diagnostics: list[H3RegionDiagnostic] = []

        for region in regions:
            candidates, diagnostic = self._build_for_region(region)
            all_candidates.extend(candidates)
            diagnostics.append(diagnostic)

        return H3Result(candidates=all_candidates, diagnostics=diagnostics)




