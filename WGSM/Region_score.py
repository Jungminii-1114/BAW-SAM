"""
파이프라인에서의 위치 (README section 17):
    ... -> H1/H2/H3 candidate 생성 -> Jitter -> **Region Score** -> Budget Controller -> ...

Budget Controller가 region별로 weighted budget을 나눌 때 근거로 쓰는 s_k를 계산한다.
    s_k = epsilon + w1*response_strength + w2*cross_scale_support + w3*capped_log_area
            + w4*closedness + w5*compactness
다섯 feature 전부 [0,1]로 정규화한 값을 가중합하므로, 가중치 합이 1이면 s_k는 [epsilon, 1+epsilon]
범위에 들어온다 (RegionScoreConfig의 기본 가중치 합은 0.35+0.30+0.20+0.10+0.05=1.0).

각 feature의 근거:
    - response_strength: `GroupSupport.response_mean` (sampling_region.py에서 이미 member별
      response_mean을 area로 가중평균해서 [0,1]로 만들어둔 값 -- 그대로 재사용).
    - cross_scale_support: 이 group이 몇 개의 서로 다른 레벨에 걸쳐 있는지
      (`len(set(base_support.levels))`)를 [0,1]로 정규화. singleton(레벨 1개)=0.0,
      전체 레벨을 다 가로지르면=1.0.
    - capped_log_area: `log1p(area)`를 `log_area_cap`으로 나눠 [0,1]로 클립 (면적이 크다고
      무한정 유리해지지 않도록 log + cap을 같이 씀).
    - closedness: H1의 `ClosedSupportAnalyzer`가 이미 계산해둔 `interior_area`/`filled_area`
      (H1RegionDiagnostic)를 재사용해서 "닫힌 형태 중 실제로 구멍인 비율"을 계산한다. H1이 닫힌
      구조를 못 찾은 region(interior_area==0, 또는 H1이 비활성화라 diagnostic 자체가 없는
      경우)은 그냥 0이 된다 (증거가 없다는 뜻 -- 공식 자체가 interior_area=0이면 자연히 0을
      반환하므로 별도 분기가 필요 없음). 같은 flood-fill 판정을 H1과 Region Score가 중복으로
      다시 계산하지 않도록, H1이 만든 diagnostic을 그대로 넘겨받는 계약으로 설계했다.
    - compactness: support_mask 자체의 외곽선으로 계산한 4*pi*area/perimeter^2 (CC.py와 같은
      정의). closedness와 달리 모든 region에서 항상 독립적으로 계산한다 -- 서로 다른 두 신호를
      "있으면 A, 없으면 B"로 대체하지 않고 각자 자기 가중치를 갖게 하기 위함 (response_mean이
      cross_scale_support와 뒤섞였던 문제와 같은 함정을 여기서도 피하려는 것).
      compactness는 작은 영역에서 픽셀 양자화 때문에 이론상 불가능한 1.0 초과가 나올 수 있어서
      (CC.py의 경고와 동일한 이유) closedness보다 가중치를 낮게 둔다(`weight_compactness` <
      `weight_closedness`, 둘 다 provisional).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from sampling_region import SamplingRegionRecord
from H1 import H1RegionDiagnostic

try:
    from config import RegionScoreConfig
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    @dataclass
    class RegionScoreConfig:
        """Section 17. s_k = eps + weighted sum of normalized metadata features."""
        epsilon: float = 1e-3
        weight_response_strength: float = 0.35
        weight_cross_scale_support: float = 0.30
        weight_capped_log_area: float = 0.20
        weight_closedness: float = 0.10
        weight_compactness: float = 0.05
        log_area_cap: float = 12.0
        total_levels: int = 3


@dataclass(frozen=True)
class RegionScoreRecord:
    region_id: str
    group_id: str
    score: float  # s_k

    # 원인 추적용 -- 개별 feature의 정규화된 값을 그대로 남겨둔다 (ablation/디버깅 때 s_k가
    # 왜 이렇게 나왔는지 봐야 하므로). closedness/compactness는 서로 대체 관계가 아니라 항상
    # 둘 다 계산되는 독립적인 값이다.
    response_strength: float
    cross_scale_support: float
    capped_log_area: float
    closedness: float
    compactness: float


@dataclass(frozen=True)
class RegionScoreResult:
    scores: list[RegionScoreRecord]

    def as_dict(self) -> dict[str, float]:
        """budget_controller.RegionCandidatePool.score에 바로 넣을 수 있는 형태로 변환."""
        return {r.region_id: r.score for r in self.scores}


class RegionScoreBuilder:
    def __init__(self, config: RegionScoreConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if self.config.epsilon < 0:
            raise ValueError("epsilon must be nonnegative.")
        weights = (
            self.config.weight_response_strength,
            self.config.weight_cross_scale_support,
            self.config.weight_capped_log_area,
            self.config.weight_closedness,
            self.config.weight_compactness,
        )
        if any(w < 0 for w in weights):
            raise ValueError("feature weights must be nonnegative.")
        if self.config.log_area_cap <= 0:
            raise ValueError("log_area_cap must be positive.")
        if self.config.total_levels < 1:
            raise ValueError("total_levels must be at least 1.")

    def build(self, regions: list[SamplingRegionRecord], h1_diagnostics: list[H1RegionDiagnostic]) -> RegionScoreResult:
        # H1Config.enabled=False면 h1_diagnostics가 아예 빈 리스트일 수 있다 -- 그 경우
        # closedness는 전부 0이 되고(증거 없음), compactness는 여전히 독립적으로 계산된다.
        diagnostic_by_region = {d.region_id: d for d in h1_diagnostics}

        scores = [self._score_region(region, diagnostic_by_region.get(region.region_id)) for region in regions]
        return RegionScoreResult(scores=scores)

    def _score_region(self, region: SamplingRegionRecord, diagnostic: Optional[H1RegionDiagnostic]) -> RegionScoreRecord:
        response_strength = float(np.clip(region.base_support.response_mean, 0.0, 1.0))

        distinct_levels = len(set(region.base_support.levels))
        level_span_denom = max(self.config.total_levels - 1, 1)
        cross_scale_support = float(np.clip((distinct_levels - 1) / level_span_denom, 0.0, 1.0))

        capped_log_area = float(
            np.clip(math.log1p(region.base_support.area) / self.config.log_area_cap, 0.0, 1.0)
        )

        closedness = self._closedness(diagnostic)
        compactness = self._compactness(region.base_support.support_mask)

        s_k = (
            self.config.epsilon
            + self.config.weight_response_strength * response_strength
            + self.config.weight_cross_scale_support * cross_scale_support
            + self.config.weight_capped_log_area * capped_log_area
            + self.config.weight_closedness * closedness
            + self.config.weight_compactness * compactness
        )

        return RegionScoreRecord(
            region_id=region.region_id,
            group_id=region.group_id,
            score=float(s_k),
            response_strength=response_strength,
            cross_scale_support=cross_scale_support,
            capped_log_area=capped_log_area,
            closedness=closedness,
            compactness=compactness,
        )

    def _closedness(self, diagnostic: Optional[H1RegionDiagnostic]) -> float:
        # diagnostic이 없거나(H1 비활성화) interior_area==0(닫힌 구조 없음)이면 그냥 0 --
        # 공식 자체가 interior_area=0일 때 자연히 0을 반환하므로 별도 분기가 필요 없다.
        if diagnostic is None:
            return 0.0
        closedness = diagnostic.interior_area / max(diagnostic.filled_area, 1e-8)
        return float(np.clip(closedness, 0.0, 1.0))

    def _compactness(self, support_mask: np.ndarray) -> float:
        support = np.asarray(support_mask, dtype=bool)
        area = float(support.sum())
        if area == 0:
            return 0.0

        contours, _ = cv2.findContours(support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0

        perimeter = sum(cv2.arcLength(c, closed=True) for c in contours)
        if perimeter <= 0:
            return 0.0

        compactness = 4.0 * math.pi * area / (perimeter ** 2)
        # 작은 영역은 픽셀 양자화 때문에 이론상 불가능한 1.0 초과가 나올 수 있음 (CC.py와 동일한
        # 이유) -- 가중합의 다른 feature들과 스케일을 맞추기 위해 [0,1]로 클립.
        return float(np.clip(compactness, 0.0, 1.0))
