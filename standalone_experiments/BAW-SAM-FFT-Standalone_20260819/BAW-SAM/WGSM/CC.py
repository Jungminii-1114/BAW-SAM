"""
Morphology cleanup(B_l^clean) 이후 수행하는 connected component(CC8) 추출 + 기술적 유효성 검사 단계.
budget_controller.py의 파이프라인 표기 기준으로 "CC + Component Filter (8.3)"에 해당한다.

전체 파이프라인에서의 위치 (budget_controller.py 상단 docstring과 동일한 단계 번호):
    SWT(6) -> Normalization(7) -> Morphology(8.1) -> **CC + Component Filter(8.3)**
    -> Cross-scale Association(9) -> Sampling Region(10)
    -> H1/H2/H3 candidate 생성(12/13/14) -> Jitter(16) -> Region Score(17)
    -> Budget Controller(18/19) -> ...

목적:
    레벨별 binary map B_l^clean 위에서 cv2.connectedComponentsWithStats(connectivity=8)를 돌려
    "component 단위" feature record를 만들고, 데이터로서 명백히 잘못된 component만 걸러낸다.
    즉 여기서 하는 일은 "레벨 하나 안에서" component를 뽑고 특징을 계산 + 구조적 유효성 검사까지이고,
    레벨을 가로지르는 비교나 signal/noise 판단은 이 파일의 책임이 아니다.

입력:
    - B_l^clean: light_morphology.MorphologyBuilder.build()의 출력 (bool ndarray, HxW)
    - M_tilde_l: SWT_generator가 만드는 정규화된 wavelet response (HxW, [0,1] 범위)
      -> weighted centroid, response 통계(mean/max/sum) 계산에 필요하므로 같이 받아야 한다.

전제 조건 (모듈 계약 - 특정 실험의 관측값이 아님):
    - 모든 SWT level의 B_l^clean과 M_tilde_l은 동일한 원본 해상도 (H, W)를 공유한다.
      (SWT가 stationary/undecimated wavelet transform이라 DWT와 달리 레벨이 올라가도 downsampling이
      없기 때문에 성립하는 계약이다. 오늘 실험 이미지에서 그 값이 우연히 (480, 640)이었던 것일 뿐,
      480/640이라는 숫자 자체를 이 모듈이 가정해서는 안 된다.)
      -> 이 계약이 깨지면(예: DWT 기반으로 바꾸거나 레벨별로 다른 해상도를 쓰게 되면) bbox/centroid를
         cross-scale 단계에서 그대로 IoU 비교에 쓸 수 없다. 좌표계를 맞추는 리샘플링이 추가로 필요하다.

이 단계에서 만들어야 하는 per-component feature (레벨 하나에 대해):
    - component mask (bbox 기준 ROI-local binary mask, 혹은 label map + label_id 참조 - 구현 시 결정)
    - area, bbox, contour
    - geometric centroid (unweighted), response-weighted centroid (M_tilde_l을 weight로 사용)
    - response 통계: mean / max / sum (+ optional std)
      -> sum/area는 수학적으로 mean과 동일하므로 별도 "response density" 필드는 두지 않는다.
         sum을 따로 남겨두는 이유는 mean과 달리 additive라서, 이후 group 단위로 component를
         합칠 때 sum들은 그냥 더하면 되고 mean은 area-weighted로 다시 계산해야 하기 때문이다.
    - border_touch, compactness

이 단계에서 하는 필터링의 의미 (signal/noise 판단이 아니라 기술적 유효성 검사):
    validation_status는 KEEP/REJECT 같은 semantic 판단이 아니라 "이 component가 구조적으로
    유효한 데이터인가"만 본다.
        INVALID 예시: area == 0, bbox가 이미지 범위를 벗어남, support와 stats 불일치,
                      finite response 값이 하나도 없음
        ELIGIBLE: 정상적으로 추출된 대부분의 component. 작다거나 response가 약하다는 이유로는
                  INVALID로 만들지 않는다 - 그런 판단은 다음 단계들의 몫이다.

    signal/noise 판단은 여기서 끝나지 않는다. 실제 책임 분리는:
        CC + Component Filter (8.3, 이 파일):
            component와 single-level feature 생성, 구조적 유효성 검사만 수행
        Cross-scale Association (9):
            component 사이의 primary/parent-child/ambiguous 관계 생성.
            "이 판단도 최종 signal/noise 확정이 아니다" - 단일 레벨에서만 나타나는 component라도
            cross-scale match가 없다는 이유만으로 제거하지 않는다 (예: 아주 가는 텍스트는 level 1
            에서만 강하게 나타날 수 있음). 관계만 만들고 넘긴다.
        Sampling Region (10) / Region Score (17) / Budget Controller (18-19):
            cross-scale support를 포함한 group 우선순위, budget 배분이 실제로 결정되는 지점.
            여기까지 가야 최종적으로 어떤 component/group이 쓰이는지가 정해진다.

    -> 정리하면: 이 단계에서는 component의 기술적 유효성만 검사한다. Area, compactness,
       response strength만으로 signal/noise를 확정하지 않으며, 정상적으로 추출된 component는
       cross-scale association 및 이후 region scoring 단계로 전달한다.

이 단계에서 만들지 않는 것 (지금은 필수 아님 - 나중에 별도 단계에서):
    - closedness, filled_support / filled_support_valid:
      처음에는 "닫힌 글자 vs 열린 획 분류"용 feature로 생각했으나, 실제 목적은 H1(interior
      hypothesis, distance transform 기반) 후보 생성을 이 component/group support 위에서
      실행해도 되는가를 판단하는 shape metadata에 가깝다. closedness가 낮다고 component를
      reject하는 게 아니라 H1 후보 생성만 skip하고 H2(boundary offset), H3(context grid)에는
      계속 참여시킬 수 있어야 한다.
      또한 cv2.findContours()가 contour를 반환한다고 해서 위상적으로 진짜 닫혀 있다는 뜻이 아니다
      (1px짜리 열린 곡선도 외곽선 표현에서는 닫힌 polygon처럼 반환될 수 있음) - 판단 자체가 무거운
      문제라 여기서 섣불리 계산하지 않는다.
      -> 처리 순서: CC8 -> cross-scale association -> group base support(Omega_k) 구성
         -> 별도의 ClosedSupportAnalyzer -> H1 실행 여부 결정. H1이 실제로 쓰는 게 단일
         component가 아니라 group의 합쳐진 support일 수 있어서, component 단위인 이 파일에
         필드로 두는 것 자체가 맞지 않는다.
    - semantic keep/drop: 위 "이 단계에서 하는 필터링의 의미" 참고.

isolated_only(morphology)와의 관계:
    light_morphology.py의 isolated_only(isolated_min_area=1)를 유지하는 동안에는, CC8의
    area 기반 reject 경로는 비활성화하고 area는 기록만 한다. isolated_min_area를 2 이상으로
    올려서 작은 component를 morphology 단계에서 미리 죽이지 않는다 - 작은/약한 component
    판단은 association과 region score까지 본 뒤에 하는 게 안전하다 (텍스처 노이즈와 실제
    소형 구조의 area 분포가 겹치는 문제가 있었음).
"""

import cv2
import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


class ValidationStatus(str, Enum):
    """signal/noise 판단이 아니라 순수 데이터 유효성 상태. 위 docstring 참고."""
    ELIGIBLE = "eligible"
    INVALID = "invalid"


@dataclass
class ConnectedComponentConfig:
    connectivity: int = 8
    # TODO: 실제 build() 로직을 채울 때 필요해지는 값들 (예: border_touch 판정 margin,
    # INVALID 판정에 쓸 finite-response 최소 개수 등)을 여기에 추가한다.


@dataclass
class ComponentRecord:
    component_id: str                            # 전역 고유 ID, 예: "L01-C00003" (level 01, 5자리 index)
    label_id: int                                 # cv2.connectedComponentsWithStats가 준 레벨-로컬 raw label
    level: int

    support: np.ndarray                           # ROI-local binary mask. bbox 크롭 vs label-map 참조는
                                                    # 구현 시 메모리/재구성 비용 보고 결정.
    area: int
    bbox: tuple[int, int, int, int]                # (x1, y1, x2, y2) - _xywh_to_xyxy로 변환된 값
    contour: np.ndarray                            # 원본 이미지 좌표 (x, y)로 표현한 contour points

    geometric_centroid: tuple[float, float]        # cv2 기본 제공 unweighted centroid
    response_weighted_centroid: tuple[float, float]  # M_tilde_l을 weight로 쓴 centroid

    response_mean: float
    response_max: float
    response_sum: float
    response_std: Optional[float] = None           # optional

    border_touch: bool = False
    compactness: float = 0.0                       # shape descriptor (예: 4*pi*area / perimeter^2)

    validation_status: ValidationStatus = ValidationStatus.ELIGIBLE
    validation_reasons: tuple[str, ...] = ()


@dataclass
class CCLevelResult:
    level: int
    num_components: int
    components: list[ComponentRecord]


class ConnectedComponentBuilder(object):
    def __init__(self, config: ConnectedComponentConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config, ConnectedComponentConfig):
            raise ValueError(f"config must be a ConnectedComponentConfig, got {self.config!r}")

    # component 하나를 실제로 구조적으로 무효화시키는 사유만 여기 모아둔다.
    # (예: unexpected_contour_count, zero_or_invalid_response_weight 같은 건 fallback이 있어서
    #  기록만 하고 ELIGIBLE 유지 - "정보성 경고"와 "구조적 결함"을 구분한다.)
    _HARD_INVALID_REASONS = frozenset(
        {"zero_area", "bbox_out_of_bounds", "support_stats_area_mismatch", "no_finite_response"}
    )
    
    def _xywh_to_xyxy(self, bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y, w, h = bbox
        return (x, y, x+w, y+h)

    def _make_component(
            self, 
            labels: np.ndarray, 
            stats: np.ndarray, 
            centroids: np.ndarray, 
            response_map: np.ndarray, 
            label_id: int,
            level: int,
            H: int,
            W: int,
    ) -> ComponentRecord:
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        bbox = (x, y, w, h)
        bbox = self._xywh_to_xyxy(bbox)
 
        #geometric_centroid = centroids[label_id]            # geometric centroid 읽어오기
        geometric_centroid = (float(centroids[label_id, 0]), float(centroids[label_id, 1]))

        reasons: list[str] = []

        if area == 0:
            reasons.append("zero_area")
        if x < 0 or y < 0 or x + w > W or y + h > H:
            reasons.append("bbox_out_of_bounds")

        ROI_support_mask = labels[y: y+h, x: x+w] == label_id        # label map에서 해당 component의 bbox 만큼 자르기: ROI support mask
        
        if int(ROI_support_mask.sum()) != area:
            reasons.append("support_stats_area_mismatch")

        # np.nonzero(support)와 response_map[...][support]는 둘 다 같은 행 우선(C order)
        # 순회라서 인덱스가 1:1로 대응한다 -> weighted centroid 계산에 그대로 같이 쓸 수 있다.
        local_ys, local_xs = np.nonzero(ROI_support_mask)

        component_response_vals = response_map[y: y+h, x: x+w][ROI_support_mask]

        finite_mask = np.isfinite(component_response_vals)
        if not finite_mask.any():
            reasons.append("no_finite_response")
            response_mean = response_max = response_sum = response_std = 0.0
        else:
            finite_vals = component_response_vals[finite_mask]
            response_mean = float(finite_vals.mean())
            response_max = float(finite_vals.max())
            response_sum = float(finite_vals.sum())
            response_std = float(finite_vals.std()) if finite_vals.size > 1 else 0.0

        if finite_mask.any() and response_sum > 0:
            fx, fy = local_xs[finite_mask], local_ys[finite_mask]
            fw = component_response_vals[finite_mask]
            weighted_local_x = float((fx * fw).sum() / fw.sum())
            weighted_local_y = float((fy * fw).sum() / fw.sum())
            
            response_weighted_centroid = (x + weighted_local_x, y + weighted_local_y)
        else:
            # weigth 합이 0이거나 무효이면, geometric centroid로 fallback. -> reject하지 않고 기록만
            reasons.append("zero_or_invalid_response_weight")
            response_weighted_centroid = geometric_centroid

        border_touch = x == 0 or y == 0 or (x + w) == W or (y + h) == H

        # area가 1이면 contour가 사실상 점 하나여서, perimeter가 0에 가까워져 compactness가 정의되지 않는다.
        #-> 별도 처리 요망

        if area <= 1:
            contour_global = np.array([[x, y]], dtype=np.int32)
            compactness = 0.0
        else:
            found_contours, _ = cv2.findContours(
                ROI_support_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if len(found_contours) != 1:
                reasons.append("unexpected_contour_count")
            
            contour_local = max(found_contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(contour_local, closed=True)
            compactness = float(4.0 * np.pi * area / perimeter**2) if perimeter > 0 else 0.0
            contour_global = contour_local.reshape(-1, 2) + np.array([x, y])
        validation_status = (ValidationStatus.INVALID
                             if any(r in self._HARD_INVALID_REASONS for r in reasons) else ValidationStatus.ELIGIBLE)
        

        return ComponentRecord(
            component_id=f"L{level:02d}-C{label_id:05d}",
            label_id=label_id,
            level=level,
            support=ROI_support_mask,
            area=area,
            bbox=bbox,
            contour=contour_global,
            geometric_centroid=geometric_centroid,
            response_weighted_centroid=response_weighted_centroid,
            response_mean=response_mean,
            response_max=response_max,
            response_sum=response_sum,
            response_std=response_std,
            border_touch=border_touch,
            compactness=compactness,
            validation_status=validation_status,
            validation_reasons=tuple(reasons),
        )


    def build(self, binary_support_map: np.ndarray, response_map: np.ndarray, level: int) -> CCLevelResult:
        H, W = binary_support_map.shape
        if binary_support_map.shape[0] != response_map.shape[0] or binary_support_map.shape[1] != response_map.shape[1]:
            raise ValueError(f"Binary Suuport Map and Response Map's shape should be same. We got 'binary_support_map.shape': {binary_support_map.shape}, 'response_map.shape': {response_map.shape}")
        
        retval, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_support_map.astype(np.uint8), connectivity=self.config.connectivity
        )
        # stats는 N개의 행과 5개의 열 (N x 5)을 가지는 numpy.ndarray로, cv2.CC_STAT_LEFT / TOP / WIDTH / HEIGHT / AREA 가 있음

        components: list[ComponentRecord] = []
        for label_id in range(1, retval):  # label 0 = background, 항상 skip
            component = self._make_component(labels, stats, centroids, response_map, label_id, level, H, W)
            components.append(component)

        return CCLevelResult(level=level, num_components=len(components), components=components)


"""
Component Filter (8.3의 나머지 절반).

CC8이 뽑은 ELIGIBLE component 중에서, "정책적으로" association 입력에서 제외할 것을
고른다. CC8 자체의 validation_status(구조적 유효성)는 절대 건드리지 않는다 --
INVALID component는 이 필터를 그냥 통과해서 다음 단계로 넘어가고 (association의
_check_components가 이미 그걸 걸러내는 책임을 가지고 있으므로 중복 제거하지 않는다),
ELIGIBLE component만 아래 정책 기준으로 추가로 걸러진다.

주의 (CC.py 상단 docstring, "isolated_only와의 관계" 참고):
    light_morphology.py가 isolated_only 모드일 때는 이미 1px 고립 노이즈를 지웠으므로,
    여기서 min_area 문턱을 너무 공격적으로 올리면 노이즈와 실제 소형 구조의 area 분포가
    겹치는 문제 때문에 진짜 신호까지 잘릴 위험이 있다. min_area_by_level은 반드시
    config로만 조정하고, 이 파일에 값을 하드코딩하지 않는다.
"""


try:
    from config import ComponentFilterConfig
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    @dataclass
    class ComponentFilterConfig:
        """Section 8.3 (post-CC8 filtering). Per-level dict + 기본값으로 표현 (tuple이 아닌
        이유: threshold.py의 ThresholdConfig와 같은 패턴 -- 레벨 개수를 스키마에 고정하지 않기 위함)."""

        default_min_area: float = 4.0
        min_area_by_level: dict = field(default_factory=dict)

        default_min_mean_response: float = 0.0
        min_mean_response_by_level: dict = field(default_factory=dict)

        default_min_summed_response: float = 0.0
        min_summed_response_by_level: dict = field(default_factory=dict)

        drop_border_touching: bool = False
        max_components_per_level: int = 400
        # component cap에 걸렸을 때 무엇을 남길지 -- response_sum은 additive라 group으로
        # 합쳐도 의미가 보존되므로(CC.py 상단 docstring 참고) cap 랭킹 기준으로 쓴다.


@dataclass
class ComponentFilterDiagnostic:
    level: int
    input_eligible_count: int
    kept_count: int
    filtered_count: int
    filtered_component_ids: tuple  # tuple[str, ...]
    # 사유별 집계는 배타적이지 않음 (association의 rejection_count_by_reason과 같은 이유 --
    # 한 component가 여러 기준에 동시에 걸릴 수 있음)
    rejection_count_by_reason: dict
    cap_applied: bool
    cap_removed_count: int


class ComponentFilterBuilder(object):
    def __init__(self, config: ComponentFilterConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config, ComponentFilterConfig):
            raise ValueError(f"config must be a ComponentFilterConfig, got {self.config!r}")
        if self.config.default_min_area < 0:
            raise ValueError("default_min_area must be non-negative")
        if self.config.default_min_mean_response < 0:
            raise ValueError("default_min_mean_response must be non-negative")
        if self.config.default_min_summed_response < 0:
            raise ValueError("default_min_summed_response must be non-negative")
        if self.config.max_components_per_level < 0:
            raise ValueError("max_components_per_level must be non-negative")

    def build(self, level_result: CCLevelResult) -> tuple:
        level = level_result.level
        min_area = self.config.min_area_by_level.get(level, self.config.default_min_area)
        min_mean_response = self.config.min_mean_response_by_level.get(level, self.config.default_min_mean_response)
        min_summed_response = self.config.min_summed_response_by_level.get(
            level, self.config.default_min_summed_response
        )

        kept: list = []
        filtered_ids: list = []
        reason_counts: dict = {}
        eligible_count = 0
        survivors: list = []

        for component in level_result.components:
            if component.validation_status == ValidationStatus.INVALID:
                kept.append(component)  # 건드리지 않음 -- association이 구조적 검증 책임을 가짐
                continue

            eligible_count += 1
            reasons: list = []
            if component.area < min_area:
                reasons.append("below_min_area")
            if component.response_mean < min_mean_response:
                reasons.append("below_min_mean_response")
            if component.response_sum < min_summed_response:
                reasons.append("below_min_summed_response")
            if self.config.drop_border_touching and component.border_touch:
                reasons.append("border_touching")

            if reasons:
                filtered_ids.append(component.component_id)
                for r in reasons:
                    reason_counts[r] = reason_counts.get(r, 0) + 1
            else:
                survivors.append(component)

        cap_applied = False
        cap_removed_count = 0
        if len(survivors) > self.config.max_components_per_level:
            cap_applied = True
            survivors_sorted = sorted(survivors, key=lambda c: c.response_sum, reverse=True)
            keep_survivors = survivors_sorted[: self.config.max_components_per_level]
            dropped_survivors = survivors_sorted[self.config.max_components_per_level :]
            cap_removed_count = len(dropped_survivors)
            for c in dropped_survivors:
                filtered_ids.append(c.component_id)
                reason_counts["component_cap_exceeded"] = reason_counts.get("component_cap_exceeded", 0) + 1
            survivors = keep_survivors

        kept.extend(survivors)

        filtered_level_result = CCLevelResult(level=level, num_components=len(kept), components=kept)

        diagnostic = ComponentFilterDiagnostic(
            level=level,
            input_eligible_count=eligible_count,
            kept_count=len(survivors),
            filtered_count=len(filtered_ids),
            filtered_component_ids=tuple(filtered_ids),
            rejection_count_by_reason=reason_counts,
            cap_applied=cap_applied,
            cap_removed_count=cap_removed_count,
        )

        return filtered_level_result, diagnostic