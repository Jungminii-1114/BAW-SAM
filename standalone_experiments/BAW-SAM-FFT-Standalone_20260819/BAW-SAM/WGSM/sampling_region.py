"""
파이프라인에서의 위치 (README section 10):
    SWT -> Normalization -> Morphology -> CC + Component Filter -> Cross-scale Association
    -> **Sampling Region** -> H1/H2/H3 candidate 생성 -> Jitter -> Region Score
    -> Budget Controller -> ...

입력:
    - level_results: dict[int, CCLevelResult] (CC.py) -- 레벨별 전체 component (ELIGIBLE/INVALID 모두 포함)
    - association_result: AssociationResult (conservative_crossScale_association.py)
      -- groups(=G_k)와 group_relations(parent/child/ambiguous)
    - img_shape: (H, W)

목적:
    association까지는 "component/group 관계"만 만들고 실제 픽셀 단위 지원 영역은 만들지 않는다
    (association 모듈 docstring 참고). 여기서 그룹마다:
        - Pi_k^base: member component support를 전역 좌표로 합친 실제 pixel-level 지원 영역
        - R_k: tight/medium/context 3단계 candidate sampling region (bbox 확장)
    을 만들어서 H1/H2/H3/Jitter/Region Score가 그 위에서 동작할 수 있게 한다.
    signal/noise 판단은 여전히 이 단계 책임이 아니다 -- association이 이미 만든 group을
    그대로 다 지원 영역으로 만든다 (단, component 참조가 구조적으로 깨진 group만 skip).
"""

from __future__ import annotations

import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Optional

from conservative_crossScale_association import RelationType, AssociationResult, GroupChain, GroupRelation
from CC import CCLevelResult, ComponentRecord, ValidationStatus


try:
    from config import SamplingRegionConfig
except Exception:
    @dataclass
    class SamplingRegionConfig:
        tight_margin_ratio: float =0.05
        medium_margin_ratio: float = 0.15
        context_margin_ratio: float = 0.3

        min_margin_px: float = 2.0
        max_margin_px: float = 400.0

class RegionTier(str, Enum):
    TIGHT = "tight"
    MEDIUM = "medium"
    CONTEXT = "context"


@dataclass(frozen=True)
class BoxXYXY:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class RegionBox:
    tier: RegionTier
    bbox: BoxXYXY
    margin_px: float
    margin_ratio: float
    clipped: bool = False  # 이미지 경계 때문에 margin이 실제로 잘렸는지


@dataclass
class GroupSupport:
    group_id: str
    member_component_ids: tuple[str, ...]

    bbox: BoxXYXY
    support_mask: np.ndarray
    area: int

    response_mean: float
    response_sum: float

    levels: tuple[int, ...]
    source_component_count: int


@dataclass
class SamplingRegionRecord:
    region_id: str
    group_id: str

    base_support: GroupSupport

    tight: RegionBox
    medium: RegionBox
    context: RegionBox

    representative_point: tuple[float, float]
    response_weight_point: tuple[float, float]

    parent_group_ids: tuple[str, ...]
    child_group_ids: tuple[str, ...]
    ambiguous_group_ids: tuple[str, ...]

    metadata: Optional[dict] = None


@dataclass
class ComponentCheckResult:
    component_by_id: dict[str, ComponentRecord]
    usable_component_ids: frozenset

    invalid_component_ids: tuple[str, ...]
    malformed_component_ids: tuple[str, ...]

    skipped_group_ids: tuple[str, ...]
    group_skip_reasons: dict[str, str]
    skip_reasons_count: dict[str, int]


@dataclass
class SamplingRegionDiagnostic:
    input_group_count: int
    output_region_count: int

    skipped_group_ids: tuple[str, ...]
    skip_reasons_count: dict[str, int]

    singleton_region_count: int       # group 안에 component가 딱 하나뿐인 경우
    multilevel_region_count: int

    parent_child_relation_count: int
    ambiguous_relation_count: int

    clipped_region_count: int         # tier box 중 하나라도 이미지 경계에 잘린 region 수
    empty_support_count: int


@dataclass
class SamplingRegionResult:
    regions: list[SamplingRegionRecord]
    group_relations: list[GroupRelation]  # association 결과 그대로 pass-through (재해석은 소비하는 쪽 몫)
    diagnostic: SamplingRegionDiagnostic


class SamplingRegionBuilder:
    def __init__(self, config: SamplingRegionConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config, SamplingRegionConfig):
            raise ValueError(f"config must be a SamplingRegionConfig, got {self.config!r}")

        if self.config.tight_margin_ratio < 0:
            raise ValueError("tight_margin_ratio must be non-negative")
        if self.config.medium_margin_ratio < 0:
            raise ValueError("medium_margin_ratio must be non-negative")
        if self.config.context_margin_ratio < 0:
            raise ValueError("context_margin_ratio must be non-negative")

        if not (
            self.config.tight_margin_ratio <= self.config.medium_margin_ratio <= self.config.context_margin_ratio
        ):
            raise ValueError(
                "margin ratios must satisfy "
                "tight_margin_ratio <= medium_margin_ratio <= context_margin_ratio"
            )

        if self.config.min_margin_px > self.config.max_margin_px:
            raise ValueError("min_margin_px must be <= max_margin_px")

    def _validate_img_shape(self, image_shape: tuple[int, int]) -> None:
        if len(image_shape) != 2:
            raise ValueError(f"image_shape must be (H, W). Got {image_shape!r}")

        H, W = image_shape
        if H <= 0 or W <= 0:
            raise ValueError(f"Wrong image shape passed: {image_shape!r}")

    def _check_components(
        self,
        level_results: dict[int, CCLevelResult],
        association_result: AssociationResult,
    ) -> ComponentCheckResult:
        """association이 참조하는 component_id들을 실제 ComponentRecord로 안전하게
        역참조할 수 있는지 검증하는 게이트. Signal/noise 판단이 아니라, association의
        계약(오직 ELIGIBLE component만 group에 들어감)이 실제로 지켜졌는지와, 이 모듈이
        곧 만들 canvas에 안전하게 붙여넣을 수 있는 shape 정합성만 본다."""
        component_by_id: dict[str, ComponentRecord] = {}
        usable_component_ids: set[str] = set()
        invalid_ids: list[str] = []
        malformed_ids: list[str] = []

        for level_result in level_results.values():
            for component in level_result.components:
                cid = component.component_id
                if cid in component_by_id:
                    raise ValueError(f"Duplicate component_id found: {cid}")
                component_by_id[cid] = component

                if component.validation_status == ValidationStatus.INVALID:
                    invalid_ids.append(cid)
                    continue

                # bbox가 말하는 크기와 support mask의 실제 shape가 어긋나면, 전역 canvas에
                # 붙여넣을 때 조용히 잘못된 위치/크기로 들어간다 -- 여기서 먼저 잡는다.
                x1, y1, x2, y2 = component.bbox
                expected_shape = (y2 - y1, x2 - x1)
                if component.support.shape != expected_shape:
                    malformed_ids.append(cid)
                    continue

                usable_component_ids.add(cid)

        invalid_id_set = set(invalid_ids)
        malformed_id_set = set(malformed_ids)

        skipped_group_ids: list[str] = []
        group_skip_reasons: dict[str, str] = {}
        skip_reasons_count: dict[str, int] = {}

        for group in association_result.groups:
            reason: Optional[str] = None

            if len(group.member_component_ids) == 0:
                reason = "empty_group"
            else:
                missing = any(cid not in component_by_id for cid in group.member_component_ids)
                invalid = any(cid in invalid_id_set for cid in group.member_component_ids)
                malformed = any(cid in malformed_id_set for cid in group.member_component_ids)

                if missing:
                    reason = "missing_component_id"
                elif invalid:
                    reason = "contains_invalid_component"
                elif malformed:
                    reason = "contains_malformed_component"

            if reason is not None:
                skipped_group_ids.append(group.group_id)
                group_skip_reasons[group.group_id] = reason
                skip_reasons_count[reason] = skip_reasons_count.get(reason, 0) + 1

        return ComponentCheckResult(
            component_by_id=component_by_id,
            usable_component_ids=frozenset(usable_component_ids),
            invalid_component_ids=tuple(invalid_ids),
            malformed_component_ids=tuple(malformed_ids),
            skipped_group_ids=tuple(skipped_group_ids),
            group_skip_reasons=group_skip_reasons,
            skip_reasons_count=skip_reasons_count,
        )

    def _make_region_boxes(
        self, base_bbox: BoxXYXY, image_shape: tuple[int, int]
    ) -> tuple[RegionBox, RegionBox, RegionBox]:
        H, W = image_shape
        w = base_bbox.x2 - base_bbox.x1
        h = base_bbox.y2 - base_bbox.y1
        reference_size = max(w, h)

        def make_box(tier: RegionTier, ratio: float) -> RegionBox:
            margin_px = ratio * reference_size
            margin_px = max(self.config.min_margin_px, min(margin_px, self.config.max_margin_px))

            raw_x1 = base_bbox.x1 - margin_px
            raw_y1 = base_bbox.y1 - margin_px
            raw_x2 = base_bbox.x2 + margin_px
            raw_y2 = base_bbox.y2 + margin_px

            x1 = max(0.0, raw_x1)
            y1 = max(0.0, raw_y1)
            x2 = min(float(W), raw_x2)
            y2 = min(float(H), raw_y2)

            clipped = (x1 != raw_x1) or (y1 != raw_y1) or (x2 != raw_x2) or (y2 != raw_y2)

            return RegionBox(
                tier=tier,
                bbox=BoxXYXY(x1=int(round(x1)), y1=int(round(y1)), x2=int(round(x2)), y2=int(round(y2))),
                margin_px=margin_px,
                margin_ratio=ratio,
                clipped=clipped,
            )

        tight = make_box(RegionTier.TIGHT, self.config.tight_margin_ratio)
        medium = make_box(RegionTier.MEDIUM, self.config.medium_margin_ratio)
        context = make_box(RegionTier.CONTEXT, self.config.context_margin_ratio)

        return tight, medium, context

    def _build_group_support(
        self, group: GroupChain, component_by_id: dict[str, ComponentRecord]
    ) -> GroupSupport:
        members = [component_by_id[cid] for cid in group.member_component_ids]

        union_x1 = min(c.bbox[0] for c in members)
        union_y1 = min(c.bbox[1] for c in members)
        union_x2 = max(c.bbox[2] for c in members)
        union_y2 = max(c.bbox[3] for c in members)

        canvas = np.zeros((union_y2 - union_y1, union_x2 - union_x1), dtype=bool)
        for m in members:
            mx1, my1, mx2, my2 = m.bbox
            offset_x = mx1 - union_x1
            offset_y = my1 - union_y1
            canvas[offset_y: offset_y + (my2 - my1), offset_x: offset_x + (mx2 - mx1)] |= m.support

        # area는 member mask의 union(겹치는 픽셀은 1번만 카운트)인데, response_sum을 그냥
        # 다 더하면 겹치는 픽셀이 여러 member(=여러 레벨)에 걸쳐 여러 번 더해진다. 그 상태로
        # response_sum/area를 하면 평균이 1을 넘을 수 있고, "response 강도"와 "cross-scale
        # 지속성"(레벨을 얼마나 많이 가로지르는가)이 뒤섞인 값이 되어버린다 (RegionScoreConfig가
        # weight_response_strength와 weight_cross_scale_support를 별도 가중치로 나눠둔 것과
        # 어긋남). 그래서 response_mean은 "이미 [0,1]로 정규화된 member별 response_mean"을
        # area로 가중평균한 값으로 계산한다 -- 겹침 여부와 무관하게 항상 [0,1] 안에 있다.
        # cross-scale 지속성은 별도 신호(예: len(set(group.levels)))로 다뤄야 하며, 여기서는
        # 만들지 않는다 (Region_score.py 몫).
        area = int(canvas.sum())
        response_sum = float(sum(c.response_sum for c in members))  # 참고용 raw 합계 -- area로
        # 정규화된 값이 아니므로 "response 강도" 특징으로 직접 쓰지 말 것.
        member_area_total = sum(c.area for c in members)
        if member_area_total > 0:
            response_mean = sum(c.response_mean * c.area for c in members) / member_area_total
        else:
            response_mean = 0.0

        return GroupSupport(
            group_id=group.group_id,
            member_component_ids=group.member_component_ids,
            bbox=BoxXYXY(x1=union_x1, y1=union_y1, x2=union_x2, y2=union_y2),
            support_mask=canvas,
            area=area,
            response_mean=response_mean,
            response_sum=response_sum,
            levels=group.levels,
            source_component_count=len(members),
        )

    def _aggregate_points(
        self, group: GroupChain, component_by_id: dict[str, ComponentRecord]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        group은 component가 1개일 수도, 레벨을 가로질러 여러 개일 수도 있다.
        이 group을 대표하는 점 하나가 필요한 곳에 쓰려면 member component들의 위치를 어떻게든 하나로 합쳐야 한다.
        그냥 산술평균을 내면 안되는 이유가 있어 두 가지 다른 방식으로 가중평균한 점 두 개를 만든다.
        """
        members = [component_by_id[cid] for cid in group.member_component_ids]

        total_area = sum(c.area for c in members)
        if total_area > 0:
            rep_x = sum(c.geometric_centroid[0] * c.area for c in members) / total_area
            rep_y = sum(c.geometric_centroid[1] * c.area for c in members) / total_area
        else:
            rep_x, rep_y = members[0].geometric_centroid

        total_response = sum(c.response_sum for c in members)
        if total_response > 0:
            rw_x = sum(c.response_weighted_centroid[0] * c.response_sum for c in members) / total_response
            rw_y = sum(c.response_weighted_centroid[1] * c.response_sum for c in members) / total_response
        else:
            rw_x, rw_y = rep_x, rep_y

        return (float(rep_x), float(rep_y)), (float(rw_x), float(rw_y))
        # representative_point, response_weight_point 

    def _build_group_relation_maps(
        self, association_result: AssociationResult
    ) -> tuple[dict[str, set], dict[str, set], dict[str, set]]:
        parents: dict[str, set] = {}
        children: dict[str, set] = {}
        ambiguous: dict[str, set] = {}

        for relation in association_result.group_relations:
            if relation.relatoin_type == RelationType.PARENT_CHILD:
                parent_id, child_id = relation.source_group_id, relation.target_group_id
                children.setdefault(parent_id, set()).add(child_id)
                parents.setdefault(child_id, set()).add(parent_id)
            elif relation.relatoin_type == RelationType.AMBIGUOUS:
                a, b = relation.source_group_id, relation.target_group_id
                ambiguous.setdefault(a, set()).add(b)
                ambiguous.setdefault(b, set()).add(a)

        return parents, children, ambiguous

    def build(
        self,
        level_results: dict[int, CCLevelResult],
        association_result: AssociationResult,
        img_shape: tuple[int, int],
    ) -> SamplingRegionResult:
        self._validate_img_shape(img_shape)

        check = self._check_components(level_results, association_result)
        parents_by_group, children_by_group, ambiguous_by_group = self._build_group_relation_maps(association_result)

        regions: list[SamplingRegionRecord] = []
        singleton_count = 0
        multilevel_count = 0
        clipped_count = 0
        empty_support_count = 0

        for group in association_result.groups:
            if group.group_id in check.group_skip_reasons:
                continue

            base_support = self._build_group_support(group, check.component_by_id)
            if base_support.area == 0:
                empty_support_count += 1

            tight, medium, context = self._make_region_boxes(base_support.bbox, img_shape)
            if tight.clipped or medium.clipped or context.clipped:
                clipped_count += 1

            representative_point, response_weight_point = self._aggregate_points(group, check.component_by_id)

            if len(group.member_component_ids) == 1:
                singleton_count += 1
            else:
                multilevel_count += 1

            regions.append(SamplingRegionRecord(
                region_id=f"R-{group.group_id}",
                group_id=group.group_id,
                base_support=base_support,
                tight=tight,
                medium=medium,
                context=context,
                representative_point=representative_point,
                response_weight_point=response_weight_point,
                parent_group_ids=tuple(sorted(parents_by_group.get(group.group_id, ()))),
                child_group_ids=tuple(sorted(children_by_group.get(group.group_id, ()))),
                ambiguous_group_ids=tuple(sorted(ambiguous_by_group.get(group.group_id, ()))),
            ))

        diagnostic = SamplingRegionDiagnostic(
            input_group_count=len(association_result.groups),
            output_region_count=len(regions),
            skipped_group_ids=check.skipped_group_ids,
            skip_reasons_count=check.skip_reasons_count,
            singleton_region_count=singleton_count,
            multilevel_region_count=multilevel_count,
            parent_child_relation_count=association_result.diagnostic.parent_child_relation_count,
            ambiguous_relation_count=association_result.diagnostic.ambiguous_relation_count,
            clipped_region_count=clipped_count,
            empty_support_count=empty_support_count,
        )

        return SamplingRegionResult(
            regions=regions,
            group_relations=association_result.group_relations,
            diagnostic=diagnostic,
        )
