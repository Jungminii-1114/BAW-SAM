"""
    파이프라인에서 Budget Controller의 위치:

        SWT(6) -> Normalization(7) -> Morphology(8.1) -> CC + Component Filter(8.3)
        -> Cross-scale Association(9) -> Sampling Region(10)
        -> H1/H2/H3 candidate 생성(12/13/14) -> Jitter(16) -> Region Score(17)
        -> **Budget Controller(18/19)** -> Quality-Diversity 내부 선택(20)
        -> Uniform Branch(22) -> SAM(24/25) -> Postprocess(26/27)

    즉 Budget Controller는 "region(=cross-scale association으로 묶인 group)마다
    H1+H2+H3+Jitter가 만들어낸 후보 점들의 pool"과 "region마다 RegionScoreConfig로 계산된
    점수 s_k"를 입력으로 받아서, config.BudgetConfig.total_budget 개로 정확히 맞춘
    최종 SAM query point 목록을 만들어 내는 module이다.

    왜 필요한가:
        H1/H2/H3/Jitter는 region 단위로 독립적으로 후보를 만들기 때문에, 이미지 전체로 보면
        후보 총 개수가 이미지마다 들쭉날쭉하고 total_budget보다 훨씬 많을 수 있다.
        SAM 추론 비용은 point prompt 개수에 선형으로 붙기 때문에, 이미지별 SAM 비용을 일정하게
        유지하려면 "이미지 전체 예산(total_budget)"을 넘지 않도록 최종 개수를 통제해야 한다.
        Budget-Aware WGSM의 "Budget-Aware"가 가리키는 부분이 바로 이 module.

    입력 계약 (이 모듈이 가정하는 것):
        regions: List[RegionCandidatePool]
            - region_id, score(=s_k, RegionScoreConfig 결과), candidates(H1+H2+H3+Jitter가
              이미 candidate_cap_* 로 1차로 개수를 제한해둔 pool)
            - candidates 각각은 (x, y, quality) 형태. quality는 SAM 실행 전 단계에서 나온
              proxy 점수(예: response strength, closedness, jitter seed 우선순위 등)이며
              SAM의 pred_iou/stability와는 무관하다 (그건 postprocess 단계에서 다룸).
        image_shape: (h, w) - uniform branch가 이미지 전체 격자를 깔 때 필요.

    출력 계약:
        final_queries: List[FinalQuery], len(final_queries) <= total_budget
            (정확히 total_budget과 같아야 한다 -- 부족하면 backfill, 넘치면 dedup/절삭)
        diagnostic: BudgetAllocationDiagnostic
            -- 아래 "반드시 로깅할 것" 항목 참고.

    ------------------------------------------------------------------
    알고리즘 절차 (구현 순서 그대로):

    1) Weighted / Uniform 분리 (config.BudgetConfig)
        weighted_budget = round(total_budget * (1 - uniform_fraction))
        uniform_budget  = total_budget - weighted_budget
        uniform_budget = max(uniform_budget, min_uniform_reserve) 를 만족하도록
        weighted_budget에서 당겨온다 (min_uniform_reserve가 우선).

    2) Region별 quota 배분 (weighted_budget을 region들에게 나눔)
        - s_k에 비례한 실수 quota를 구하고 largest-remainder method로 정수화한다
          (반올림 오차 때문에 합이 weighted_budget과 어긋나면 안 됨).
        - 각 region의 quota는 두 가지로 상한이 걸린다:
            a. max_quota_per_region (config, None이면 상한 없음)
            b. region이 실제로 가진 candidate 개수 (capacity) -- 이 이상 뽑을 수 없다.
        - 상한에 걸려 못 쓴 나머지는 상한에 걸리지 않은 region들에게 s_k 순서로
          재분배한다 (한 번에 안 끝나면 남는 게 없어질 때까지 반복).
        - 재분배까지 끝났는데도 다 못 쓴 예산이 남으면 (모든 region이 capacity 초과)
          uniform_budget으로 넘긴다 -- 버리지 않는다.

    3) Region 내부 선택 (config.QualityDiversityConfig, section 20)
        각 region에 배분된 quota만큼, quality와 spatial diversity를 함께 고려해서
        candidate pool에서 뽑는다.
            score(c) = alpha * quality(c) + (1 - alpha) * diversity(c, selected)
        greedy로 한 번에 하나씩: 매 스텝마다 아직 안 뽑힌 후보 중 score가 최대인 것을 뽑고,
        diversity(선택된 점들과의 최소 거리, region 크기로 정규화)를 갱신한다.
        deterministic_tie_break=True이면 동점일 때 좌표/후보 id로 정렬해 항상 같은 결과가
        나오게 한다 (난수 금지).

    4) Uniform branch 구성 (config.UniformBranchConfig, section 22)
        - border_margin_px만큼 이미지 가장자리를 제외한 영역에 격자를 깐다.
        - 최종 필요한 uniform_budget보다 dense_lattice_oversample배 더 촘촘하게 먼저 만든 뒤
          (weighted branch가 이미 커버한 지점과 가까운 격자점을 우선 제거하고 나서)
          uniform_budget개로 down-sample 한다.
        - down-sample도 deterministic해야 한다 (고정 stride/고정 seed, random_seed 재사용).

    5) 전역 중복 제거 (global_dedup_radius_px)
        weighted + uniform 합친 뒤, global_dedup_radius_px 이내로 겹치는 점은 점수가 높은
        쪽만 남긴다. 이 과정에서 total_budget보다 개수가 줄어들 수 있으므로, 부족분은
        (a) uniform lattice의 다음 순위 격자점으로 backfill,
        (b) 그래도 부족하면 잘려나갔던 region candidate 중 다음 순위로 backfill
        순서로 채운다. 그래도 안 채워지면 (이미지에 후보 자체가 total_budget보다 적음)
        diagnostic에 shortfall로 남기고 그대로 반환한다 -- 억지로 채우지 않는다.

    ------------------------------------------------------------------
    반드시 로깅할 것 (diagnostic, 다른 module들과 동일한 이유: 원인 추적):
        - weighted_budget, uniform_budget (실제 분리된 값)
        - region_id -> quota dict (0을 받은 region도 포함해서 "왜 0인지" 알 수 있게)
        - starved_regions: quota를 요청했지만 capacity=0 이거나 재분배 후에도 0을 받은 region
        - capacity_capped_regions: capacity 때문에 원하는 quota를 다 못 받은 region
        - redistributed_count: 재분배로 옮겨진 총 quota
        - uniform_candidates_generated / uniform_candidates_selected
        - dedup_removed_count, backfill_count, final_shortfall (final_count < total_budget이면)

    피해야 할 것:
        - 비결정적 샘플링 (np.random을 seed 없이 쓰는 것) -- 재현성 깨짐. JitterConfig처럼
          random_seed를 config에 명시적으로 두고 그것만 쓴다.
        - region이 조용히 quota=0을 받고 넘어가는 것 -- 반드시 diagnostic에 남긴다.
        - 정수 반올림으로 총 개수가 total_budget과 어긋나는 것 -- largest remainder method로
          정확히 맞춘다. (그냥 round()로 각자 반올림하면 합이 안 맞을 수 있음)
        - weighted/uniform 두 branch가 서로 몰랐던 채로 같은 좌표 근처에 중복 투자하는 것
          -- 4)에서 uniform branch를 만들 때 weighted 결과를 미리 알고 피해가게 한다.
        - max_quota_per_region cap에 걸렸을 때 남는 예산을 그냥 버리는 것 -- 반드시 재분배.
        - region score s_k가 전부 0이거나 동일할 때 0-division/전부 동일 quota로 특수 처리
          안 하는 것 -- s_k 합이 0이면 균등 분배로 fallback해야 함.

    Ablation 대상 (config.py 주석대로, 아직 fitting되지 않은 provisional 값들):
        total_budget, uniform_fraction(lambda), alpha(quality vs diversity),
        max_quota_per_region, dense_lattice_oversample.
        -> 이 값들은 절대 코드에 하드코딩하지 말고 전부 config를 통해서만 받는다.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import math
import numpy as np

from Region_score import RegionScoreResult, RegionScoreRecord


try:
    from config import BudgetConfig, QualityDiversityConfig, UniformBranchConfig, StageQualityNormalization
except Exception:
    class StageQualityNormalization(str, Enum):
        RAW = "raw"
        RANK_PERCENTILE = "rank_percentile"
        RANK_SHRINKAGE = "rank_shrinkage"

    @dataclass
    class BudgetConfig:
        total_budget: int = 128
        uniform_fraction: float = 0.5
        min_uniform_reserve: int = 0
        max_quota_per_region: int | None = None
        global_dedup_radius_px: float = 3.0
        max_active_regions: int | None = None

    @dataclass
    class QualityDiversityConfig:
        alpha: float = 0.65
        deterministic_tie_break: bool = True
        stage_quality_normalization: StageQualityNormalization = StageQualityNormalization.RAW
        stage_rank_shrinkage_tau: float = 4.0
        global_diversity_across_regions: bool = False

    @dataclass
    class UniformBranchConfig:
        border_margin_px: float = 8.0
        dense_lattice_oversample: float = 4.0

class AllocationOverflowPolicy(str, Enum):
    REDISTRIBUTE_BY_SCORE = "redistribute_by_score"   # 기본값, 절차 2) 참고
    DROP = "drop"                                      # ablation 전용, 권장하지 않음


@dataclass
class RegionCandidate:
    """
    이건 점 하나: SAM한테 넘길 point prompt 후보 딱 하나
    """
    x: float
    y: float
    quality: float          # H1/H2/H3/Jitter 단계에서 나온 proxy 점수
    source_stage: str       # "H1" | "H2" | "H3", 디버깅용
    group_id: str
    metadata: dict          # H1/H2/H3/Jitter가 만든 metadata를 그대로 통째로 들고 온다 (아래 참고).
    # 주의: 이 필드는 진단/추적 전용이다. Budget Controller의 실제 할당 로직(quota 계산,
    # quality-diversity 선택 등)은 절대 metadata의 특정 키로 분기해서는 안 된다 -- 그 순간
    # 숨겨진 계약이 생겨서 H1/H2/H3/Jitter의 metadata 스키마가 바뀌면 조용히 깨진다.
    # 분기가 필요한 값은 전부 quality/source_stage처럼 이름 있는 필드로 승격할 것.


@dataclass
class RegionCandidatePool:
    """
    region 하나 전체 (점 여러 개 + 그 region의 점수)
    region_id 하나당(=cross-scale Association이 묶은 group 하나당) RegoinCandidatePool이 하나 있고,
    그 안의 candidates리스트에 그 region의 RecionCandidate가 여러 개 들어있다.
    """
    region_id: str
    score: float             # s_k, RegionScoreConfig 결과
    candidates: List[RegionCandidate]
    region_diagonal: float
    # Variant-local allocation annotations (for example alternative
    # redundancy-aware region scores).  Core allocation never interprets this
    # field directly; the experiment materializes one explicit policy first.
    metadata: dict = field(default_factory=dict)


@dataclass
class FinalQuery:
    x: float
    y: float
    source: str               # "weighted" | "uniform" | "backfill"
    region_id: Optional[str]  # uniform은 None
    quality: float
    # H1/H2/H3/Jitter provenance -- 이게 없으면 최종 결과를 감사(audit)할 방법이 없다
    # (예: H3 representative가 구조적으로 유리한지, jitter 원본/사본 비율이 어떤지 등을
    # 확인 못 함, 외부 리뷰로 발견). uniform-origin 점은 H1/H2/H3에서 온 게 아니므로 None.
    source_stage: Optional[str] = None   # "H1" | "H2" | "H3" | None(uniform)
    metadata: Optional[dict] = None      # RegionCandidate.metadata를 그대로 물려받음


@dataclass
class BudgetAllocationDiagnostic:
    total_budget: int
    weighted_budget: int
    uniform_budget: int

    region_quota: Dict[str, int]
    starved_regions: List[str]
    capacity_capped_regions: List[str]
    redistributed_count: int

    # max_active_regions(M) 진단: capacity>0인 region 중 실제로 largest-remainder 경쟁에
    # 참여한 개수(active_region_count)와, score가 낮아 M-cut으로 아예 배제된 region들
    # (inactive_due_to_max_active_regions) -- starved_regions와는 원인이 다르다(예산이
    # 부족해서 0을 받은 게 아니라 애초에 경쟁에 넣어주지 않은 것).
    active_region_count: int
    inactive_due_to_max_active_regions: List[str]

    uniform_candidates_generated: int
    uniform_candidates_selected: int

    # dedup_removed_count는 절차 5(weighted+uniform 합친 뒤의 global dedup)만 센다.
    # weighted_internal_dedup_removed_count는 그 전에 weighted 내부에서 자체 dedup으로
    # 제거된 개수 -- 원인(weighted-weighted 충돌 vs weighted-uniform 충돌)을 구분해서
    # 남겨야 나중에 "139번에서 제거된 1개가 사실 weighted끼리의 충돌이었다" 같은 걸
    # diagnostic만 보고도 알 수 있다 (외부 리뷰로 발견).
    weighted_internal_dedup_removed_count: int
    dedup_removed_count: int
    # backfill_count = uniform_backfill_count + region_backfill_count. 어느 leftover pool에서
    # 채워졌는지도 구분해서 남긴다 (절차 5의 backfill 우선순위: uniform 먼저 -> region 다음).
    uniform_backfill_count: int
    region_backfill_count: int
    backfill_count: int
    final_shortfall: int
    # 고밀도 budget에서 global_dedup_radius_px를 끝까지 지키면 고유 point를
    # total_budget만큼 배치할 수 없는 경우에만 사용하는 최후의 exact-budget 보충 수.
    # 일반 uniform/region leftover backfill과 달리 거리 제약을 완화하므로 별도로 기록한다.
    exact_budget_fallback_count: int = 0


class BudgetController(object):
    def __init__(self, budget_config: BudgetConfig, quality_diversity_config: QualityDiversityConfig, uniform_config: UniformBranchConfig):
        # config: config.py의 BudgetConfig / QualityDiversityConfig / UniformBranchConfig
        # 세 개를 묶어서 받거나, 이 파일 안에서 하나의 dataclass로 재정의해도 된다
        # (threshold.py의 ThresholdConfig가 NormalizationConfig를 module 단위로
        #  다시 풀어쓴 것과 같은 패턴).
        self.budget_config = budget_config
        self.quality_diversity_config = quality_diversity_config
        self.uniform_config = uniform_config
        self._validate_config()

    def _validate_config(self) -> None:
        self._validate_budget_config()
        self._validate_quality_diversity_config()
        self._validate_uniform_config()

    def _is_number(self, value) -> bool:
        # bool은 int의 서브클래스라 isinstance(True, int)가 True다 -- 숫자 검사에서 실수로
        # bool을 통과시키지 않도록 명시적으로 제외한다 (외부 리뷰로 발견).
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def _validate_budget_config(self) -> None:
        cfg = self.budget_config

        if not isinstance(cfg.total_budget, int):
            raise ValueError("BudgetConfig.total_budget must be an int.")
        if cfg.total_budget <= 0:
            raise ValueError("BudgetConfig.total_budget must be positive.")

        if not self._is_number(cfg.uniform_fraction):
            raise ValueError("BudgetConfig.uniform_fraction must be a finite number.")
        if not 0.0 <= cfg.uniform_fraction <= 1.0:
            raise ValueError("BudgetConfig.uniform_fraction must be in [0, 1].")

        if not isinstance(cfg.min_uniform_reserve, int):
            raise ValueError("BudgetConfig.min_uniform_reserve must be an int.")
        if cfg.min_uniform_reserve < 0:
            raise ValueError("BudgetConfig.min_uniform_reserve must be nonnegative.")
        if cfg.min_uniform_reserve > cfg.total_budget:
            raise ValueError("BudgetConfig.min_uniform_reserve cannot exceed total_budget.")

        if cfg.max_quota_per_region is not None:
            if not isinstance(cfg.max_quota_per_region, int):
                raise ValueError("BudgetConfig.max_quota_per_region must be None or an int.")
            if cfg.max_quota_per_region <= 0:
                raise ValueError("BudgetConfig.max_quota_per_region must be positive when set.")

        if not self._is_number(cfg.global_dedup_radius_px):
            raise ValueError("BudgetConfig.global_dedup_radius_px must be a finite number.")
        if cfg.global_dedup_radius_px < 0:
            raise ValueError("BudgetConfig.global_dedup_radius_px must be nonnegative.")

        if cfg.max_active_regions is not None:
            if not isinstance(cfg.max_active_regions, int):
                raise ValueError("BudgetConfig.max_active_regions must be None or an int.")
            if cfg.max_active_regions <= 0:
                raise ValueError("BudgetConfig.max_active_regions must be positive when set.")

    def _validate_quality_diversity_config(self) -> None:
        cfg = self.quality_diversity_config

        if not self._is_number(cfg.alpha):
            raise ValueError("QualityDiversityConfig.alpha must be a finite number.")
        if not 0.0 <= cfg.alpha <= 1.0:
            raise ValueError("QualityDiversityConfig.alpha must be in [0, 1].")

        if not isinstance(cfg.deterministic_tie_break, bool):
            raise ValueError("QualityDiversityConfig.deterministic_tie_break must be bool.")

        if cfg.stage_quality_normalization not in (
            StageQualityNormalization.RAW, StageQualityNormalization.RANK_PERCENTILE, StageQualityNormalization.RANK_SHRINKAGE
        ):
            raise ValueError(
                f"QualityDiversityConfig.stage_quality_normalization must be a StageQualityNormalization, "
                f"got {cfg.stage_quality_normalization!r}"
            )

        if cfg.stage_quality_normalization == StageQualityNormalization.RANK_SHRINKAGE:
            if not self._is_number(cfg.stage_rank_shrinkage_tau):
                raise ValueError("QualityDiversityConfig.stage_rank_shrinkage_tau must be a finite number.")
            if cfg.stage_rank_shrinkage_tau <= 0:
                raise ValueError("QualityDiversityConfig.stage_rank_shrinkage_tau must be positive.")

    def _validate_uniform_config(self) -> None:
        cfg = self.uniform_config

        if not self._is_number(cfg.border_margin_px):
            raise ValueError("UniformBranchConfig.border_margin_px must be a finite number.")
        if cfg.border_margin_px < 0:
            raise ValueError("UniformBranchConfig.border_margin_px must be nonnegative.")

        if not self._is_number(cfg.dense_lattice_oversample):
            raise ValueError("UniformBranchConfig.dense_lattice_oversample must be a finite number.")
        if cfg.dense_lattice_oversample < 1.0:
            raise ValueError("UniformBranchConfig.dense_lattice_oversample must be at least 1.0.")

    def _split_weighted_uniform(self, total_budget: int) -> Tuple[int, int]:
        weighted_budget = round(total_budget * (1 - self.budget_config.uniform_fraction))
        uniform_budget = total_budget - weighted_budget

        min_reserve = self.budget_config.min_uniform_reserve
        if uniform_budget < min_reserve:
            shortfall = min_reserve - uniform_budget
            uniform_budget = min_reserve
            weighted_budget -= shortfall  # weighted+uniform == total_budget 불변식 유지

        return weighted_budget, uniform_budget


    def _largest_remainder(self, values, total_target):
        n = len(values)
        if n == 0 or total_target <= 0:
            return [0] * n
        total_sum = sum(values)
        if total_sum <= 0:
            # s_k가 전부 0/음수뿐이면 비율 계산 자체가 안 되니(0-division) 균등 분배로 fallback
            base, extra = divmod(total_target, n)
            return [base + (1 if i < extra else 0) for i in range(n)]
        scaled = [(v / total_sum) * total_target for v in values]

        floored = [math.floor(s) for s in scaled]
        remainder = total_target - sum(floored)

        order = sorted(range(n), key=lambda i: scaled[i] - floored[i], reverse=True)
        for i in order[:remainder]:
            floored[i] += 1
        return floored
    

    def _allocate_region_quotas(self, regions: List[RegionCandidatePool], weighted_budget: int) -> Tuple[Dict[str, int], BudgetAllocationDiagnostic]:
        """    
        2) Region별 quota 배분 (weighted_budget을 region들에게 나눔)
        - s_k에 비례한 실수 quota를 구하고 largest-remainder method로 정수화한다
          (반올림 오차 때문에 합이 weighted_budget과 어긋나면 안 됨).
        - 각 region의 quota는 두 가지로 상한이 걸린다:
            a. max_quota_per_region (config, None이면 상한 없음)
            b. region이 실제로 가진 candidate 개수 (capacity) -- 이 이상 뽑을 수 없다.
        - 상한에 걸려 못 쓴 나머지는 상한에 걸리지 않은 region들에게 s_k 순서로
          재분배한다 (한 번에 안 끝나면 남는 게 없어질 때까지 반복).
        - 재분배까지 끝났는데도 다 못 쓴 예산이 남으면 (모든 region이 capacity 초과)
          uniform_budget으로 넘긴다 -- 버리지 않는다.
        """
        # Tuple[Dict[str, str], BudgetAllocationDiagnostic]
        #capacity_cap = len(RegionCandidatePool.candidates)
        config_cap = self.budget_config.max_quota_per_region if self.budget_config.max_quota_per_region is not None else float ("inf")
        capacity = {r.region_id: len(r.candidates) for r in regions}
        effective_cap = {rid: min(capacity[rid], config_cap) for rid in capacity}
        #effective_cap = min(capacity_cap, config_cap)

        score = {r.region_id: max(r.score, 0.0) for r in regions}

        quota = {}
        for rid in capacity:
            quota[rid] = 0

        capped_ids: set = set()
        redistributed_count = 0
        remaining = weighted_budget
        # capacity가 0인 region은 애초에 candidate가 없으니 M-cut을 적용할 이전 단계에서부터
        # 후보에서 제외한다 -- score가 높아도 뽑을 candidate가 없으면 active slot을 낭비한다.
        active = [rid for rid in capacity if effective_cap[rid] > 0]

        max_active = self.budget_config.max_active_regions
        inactive_due_to_cap: List[str] = []
        if max_active is not None and len(active) > max_active:
            # (-score, region_id) 결정론적 정렬 -- 동점 score여도 매 실행마다 같은 M개가
            # 뽑히도록 region_id를 2차 키로 둔다.
            ranked = sorted(active, key=lambda rid: (-score[rid], rid))
            active = ranked[:max_active]
            inactive_due_to_cap = sorted(ranked[max_active:])
        active_region_count = len(active)

        is_first_round = True

        while remaining > 0 and active:
            # 상한(effective_cap)을 고려하지 않고 순수하게 s_k 비율대로만 했을 때 이 region이 받을 정수 quota
            raw = self._largest_remainder([score[rid] for rid in active], remaining)
            hit_cap = False
            distributed = 0
            for rid, want in zip(active, raw):
                room = effective_cap[rid] - quota[rid]  # 이 region이 지금까지 이미 받은걸 빼고, 앞으로 더 받을 수 있는 여유
                give = min(want, room)                  # want(원하는 양)과 room(줄 수 있는 여유) 중 작은 것                  
                quota[rid] += give                      # 누적 (여러 라운드에 걸쳐 quota가 쌓이므로 =가 아닌 +=)
                distributed += give
                if give < want:
                    capped_ids.add(rid)
                    hit_cap = True
            if not is_first_round:
                redistributed_count += distributed
            remaining -= distributed
            is_first_round = False

            if not hit_cap:
                break               # 아무도 새로 안 막혔으면 이후 라운드는 결과가 같으니 종료
            active = [rid for rid in active if effective_cap[rid] - quota[rid] > 0]

        starved_ids = [rid for rid in capacity if quota[rid] == 0]

        info = {
            "starved_regions": starved_ids,
            "capacity_capped_regions": sorted(capped_ids),
            "redistributed_count": redistributed_count,
            "leftover_for_uniform": remaining,
            "active_region_count": active_region_count,
            "inactive_due_to_max_active_regions": inactive_due_to_cap,
        }

        return quota, info

    def _effective_quality(self, candidates: List[RegionCandidate]) -> Tuple[Dict[int, float], Dict[int, int]]:
        """source_stage별 quality 스케일 불일치를 보정한 "선택용" quality를 계산한다.

        RAW면 raw quality를 그대로 쓴다(기존 동작 -- H3처럼 절대 스케일이 큰 stage가
        구조적으로 유리해짐, 실측 dominance 60~73%).

        RANK_PERCENTILE은 같은 source_stage 안에서만 내림차순 rank를 매겨 [0,1]로
        재매핑한다 -- 1등=1.0, 꼴등=0.0, n==1이면(그 stage의 유일한 후보를 죽이지 않도록)
        1.0. 그런데 이건 실측으로 부작용이 확인됐다: stage 후보 수(n)가 적은 stage(H2)가
        rank 1등을 너무 쉽게 차지해서 1.0을 받아버리는 "sparse-stage 보호" 편향이 생긴다.

        동점(quality가 정확히 같은) 후보는 반드시 같은 percentile을 받아야 한다 -- 그런데
        Jitter의 jitter copy는 원본 seed의 quality를 그대로 물려받으므로(Jitter.py의
        `quality=seed.quality`) 흔하게 같은 stage 안에 동점 그룹이 생긴다. 이걸 그냥
        `enumerate`로 순번 매기면 Python 정렬이 stable이라 원본 리스트 순서(seed가 항상
        자기 jitter copy보다 앞섬, `combined = seed_points + jitter_points`)대로 seed가
        더 높은 rank를 갖고 copy들은 인위적으로 밀려서 effective_quality가 실제로 더
        낮아져버린다 -- "quality가 나빠서"가 아니라 "리스트에서 늦게 나왔다"는 이유만으로.
        실측으로 확인됨: 이 버그 때문에 rank_percentile 계열에서 최종 선택된
        jitter_copy 개수가 raw 대비 1/10 수준으로 급감했었다. 그래서 동점 그룹은
        average rank(그 그룹이 차지하는 위치들의 평균)를 공유하도록 계산한다.

        RANK_SHRINKAGE는 RANK_PERCENTILE의 base rank를 confidence=n/(n+tau)로
        중립값(0.5) 쪽으로 당겨서 그 편향을 완화한다: n이 작으면(=그 stage에 후보가 몇 개
        없어서 rank 1등이라는 사실 자체를 덜 믿어야 함) 0.5에 가깝게, n이 크면
        RANK_PERCENTILE과 거의 같아진다. stage 간 raw quality 절대 스케일은 다시 섞지
        않는다 -- 그러면 H3가 다시 유리해진다(RAW가 원래 문제였던 이유 그대로).

        id(candidate) -> value 매핑을 반환하는 이유는 RegionCandidate가 hashable/eq
        오버라이드가 없어서 객체 동일성으로만 안전하게 조회할 수 있기 때문이다 -- 이
        딕셔너리는 같은 pool.candidates 리스트 내에서만 유효하다. 두 번째 반환값
        (stage_pool_size)은 진단용: "그 stage에 후보가 몇 개나 있었길래 이 점수를
        받았는지"를 FinalQuery.metadata에 남겨서, normalization 전후 비교 시 "quality가
        실제로 좋아서 뽑힘"과 "stage가 희소해서 보호받음"을 구분할 수 있게 한다.
        """
        by_stage: Dict[str, List[RegionCandidate]] = {}
        for c in candidates:
            by_stage.setdefault(c.source_stage, []).append(c)

        stage_pool_size: Dict[int, int] = {}
        for group in by_stage.values():
            for c in group:
                stage_pool_size[id(c)] = len(group)

        mode = self.quality_diversity_config.stage_quality_normalization
        if mode == StageQualityNormalization.RAW:
            effective_quality = {id(c): c.quality for c in candidates}
            return effective_quality, stage_pool_size

        base_percentile: Dict[int, float] = {}
        for group in by_stage.values():
            n = len(group)
            if n == 1:
                base_percentile[id(group[0])] = 1.0
                continue
            ranked = sorted(group, key=lambda c: -c.quality)  # rank 0 = 그 stage 안에서 1등
            i = 0
            while i < n:
                j = i
                while j < n and ranked[j].quality == ranked[i].quality:
                    j += 1
                avg_rank = (i + j - 1) / 2.0  # 동점 그룹[i, j) 전체가 이 평균 rank를 공유
                for k in range(i, j):
                    base_percentile[id(ranked[k])] = 1.0 - avg_rank / (n - 1)
                i = j

        if mode == StageQualityNormalization.RANK_PERCENTILE:
            return base_percentile, stage_pool_size

        # RANK_SHRINKAGE
        tau = self.quality_diversity_config.stage_rank_shrinkage_tau
        effective_quality = {}
        for c in candidates:
            cid = id(c)
            n = stage_pool_size[cid]
            confidence = n / (n + tau)
            effective_quality[cid] = confidence * base_percentile[cid] + (1 - confidence) * 0.5
        return effective_quality, stage_pool_size

    def _select_within_region(
        self,
        pool: RegionCandidatePool,
        quota: int,
        prior_global: Optional[List[FinalQuery]] = None,
        global_distance_scale: Optional[float] = None,
    ) -> Tuple[List[FinalQuery], List[FinalQuery]]:
        """
        _allocate_region_quotas()가 이 region에 분배한 quota만큼 pool.candidates 중에서 quality 높고
        서로 공간적으로 퍼져있는 점들을 뽑는 것이 목적이다.

        반환: (선택된 FinalQuery 리스트, 못 뽑힌 나머지를 quality 내림차순으로 정리한 leftover).
        leftover는 _global_dedup_and_backfill의 region_leftover(절차 5, "다음 순위 region
        candidate")로 그대로 쓰인다 -- quota=0이라 아예 못 뽑은 region도 pool.candidates 전체가
        leftover가 돼야 backfill 재료에서 안 빠진다.
        """
        effective_quality, stage_pool_size = self._effective_quality(pool.candidates)

        def to_leftover_queries(candidates) -> List[FinalQuery]:
            ranked = sorted(candidates, key=lambda c: -effective_quality[id(c)])
            return [
                FinalQuery(x=c.x, y=c.y, source="weighted", region_id=pool.region_id, quality=c.quality,
                           source_stage=c.source_stage,
                           metadata={**c.metadata, "stage_pool_size": stage_pool_size[id(c)]})
                for c in ranked
            ]

        if quota <= 0:
            return [], to_leftover_queries(pool.candidates)

        selected: List[RegionCandidate] = []
        remaining = list(pool.candidates)

        alpha = self.quality_diversity_config.alpha
        tie_break = self.quality_diversity_config.deterministic_tie_break
        region_diagonal = pool.region_diagonal

        prior_global = prior_global or []
        use_global = self.quality_diversity_config.global_diversity_across_regions

        def diversity(candidate_point):
            references = list(selected)
            if use_global:
                references.extend(prior_global)
            if not references:
                return 1.0
            distance = min(
                math.hypot(candidate_point.x - s.x, candidate_point.y - s.y)
                for s in references
            )
            scale = (
                global_distance_scale
                if use_global and global_distance_scale is not None
                else region_diagonal
            )
            return min(distance / max(scale, 1e-8), 1.0)

        def score(candidate_point):
            return alpha * effective_quality[id(candidate_point)] + (1 - alpha) * diversity(candidate_point)

        while len(selected) < quota and remaining:
            if tie_break:
                best = min(remaining, key=lambda candidate_point: (-score(candidate_point), candidate_point.x, candidate_point.y))
            else:
                best = max(remaining, key=lambda candidate_point : score(candidate_point))
            selected.append(best)
            remaining.remove(best)

        selected_queries = []
        running_prior = list(prior_global)
        for c in selected:
            metadata = {**c.metadata, "stage_pool_size": stage_pool_size[id(c)]}
            if use_global:
                nearest = min(
                    (
                        math.hypot(c.x - query.x, c.y - query.y)
                        for query in running_prior
                    ),
                    default=None,
                )
                metadata["global_candidate_diversity"] = {
                    "enabled": True,
                    "nearest_prior_weighted_px": nearest,
                    "distance_scale_px": float(global_distance_scale or 0.0),
                }
            query = FinalQuery(
                x=c.x,
                y=c.y,
                source="weighted",
                region_id=pool.region_id,
                quality=c.quality,
                source_stage=c.source_stage,
                metadata=metadata,
            )
            selected_queries.append(query)
            running_prior.append(query)
        return selected_queries, to_leftover_queries(remaining)

    def _farthest_point_order(self, points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """모든 점을 farthest-point sampling(FPS) 순서로 정렬해서 반환한다 (결정론적).

        매 스텝마다 "지금까지 뽑힌 점들과의 최소 거리가 가장 먼" 점을 greedy로 하나씩 추가한다
        -- 이렇게 하면 앞에서부터 몇 개를 잘라도 그 부분집합 자체가 2차원상 고르게 퍼진다.
        시작점은 좌표로 정렬한 뒤 첫 번째를 고정으로 써서(=난수 없이) 항상 같은 결과가 나오게
        하고, 동점 처리도 매 스텝 좌표 기준으로 고정한다.
        """
        if not points:
            return []
        pts = sorted(points)
        order = [pts[0]]
        remaining = pts[1:]
        min_dist = [math.hypot(p[0] - order[0][0], p[1] - order[0][1]) for p in remaining]

        while remaining:
            idx = max(range(len(remaining)), key=lambda i: (min_dist[i], -remaining[i][1], -remaining[i][0]))
            best = remaining.pop(idx)
            min_dist.pop(idx)
            order.append(best)
            for i, p in enumerate(remaining):
                d = math.hypot(p[0] - best[0], p[1] - best[1])
                if d < min_dist[i]:
                    min_dist[i] = d

        return order

    @staticmethod
    def _cell_center_grid(
        image_shape: Tuple[int, int],
        count: int,
        margin: float,
    ) -> List[Tuple[float, float]]:
        """Build a deterministic near-aspect-ratio grid over the usable image area."""
        if count <= 0:
            return []
        h, w = image_shape
        usable_w = w - 2.0 * margin
        usable_h = h - 2.0 * margin
        if usable_w <= 0 or usable_h <= 0:
            return []
        aspect = usable_w / usable_h
        ny = max(1, int(round(math.sqrt(count / max(aspect, 1e-8)))))
        nx = max(1, int(math.ceil(count / ny)))
        xs = np.linspace(
            margin + 0.5 * usable_w / nx,
            w - margin - 0.5 * usable_w / nx,
            nx,
            dtype=np.float64,
        )
        ys = np.linspace(
            margin + 0.5 * usable_h / ny,
            h - margin - 0.5 * usable_h / ny,
            ny,
            dtype=np.float64,
        )
        grid_x, grid_y = np.meshgrid(xs, ys)
        all_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        if len(all_points) > count:
            keep = np.linspace(0, len(all_points) - 1, count, dtype=np.int64)
            all_points = all_points[keep]
        return [tuple(map(float, point)) for point in all_points]

    def _build_high_budget_uniform_branch(
        self,
        image_shape: Tuple[int, int],
        uniform_budget: int,
        already_selected: List[FinalQuery],
    ) -> Tuple[List[FinalQuery], dict]:
        """Linear-time uniform construction for B4096-scale experiments.

        A target-sized cell-centre grid avoids the near-3px spacing produced by the
        oversampled FPS lattice on small images.  If weighted points occupy some cells,
        progressively denser grids provide deterministic alternatives.  A spatial hash
        enforces the configured dedup radius without quadratic pairwise scans.
        """
        margin = self.uniform_config.border_margin_px
        radius = self.budget_config.global_dedup_radius_px
        cell_size = max(radius, 1e-8)
        buckets: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}

        def bucket_key(x: float, y: float) -> Tuple[int, int]:
            return int(math.floor(x / cell_size)), int(math.floor(y / cell_size))

        def insert(x: float, y: float) -> None:
            buckets.setdefault(bucket_key(x, y), []).append((x, y))

        def too_close(x: float, y: float) -> bool:
            if radius <= 0:
                return False
            bx, by = bucket_key(x, y)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for px, py in buckets.get((bx + dx, by + dy), []):
                        if math.hypot(x - px, y - py) < radius:
                            return True
            return False

        for query in already_selected:
            insert(query.x, query.y)

        sampled: List[Tuple[float, float]] = []
        generated_count = 0
        for multiplier in (1, 2, 4):
            candidates = self._cell_center_grid(
                image_shape,
                uniform_budget * multiplier,
                margin,
            )
            generated_count += len(candidates)
            for x, y in candidates:
                if too_close(x, y):
                    continue
                insert(x, y)
                sampled.append((x, y))
                if len(sampled) >= uniform_budget:
                    queries = [
                        FinalQuery(
                            x=px,
                            y=py,
                            source="uniform",
                            region_id=None,
                            quality=0.0,
                        )
                        for px, py in sampled
                    ]
                    return queries, {
                        "generated_count": generated_count,
                        "leftover": [],
                    }

        queries = [
            FinalQuery(
                x=x,
                y=y,
                source="uniform",
                region_id=None,
                quality=0.0,
            )
            for x, y in sampled
        ]
        return queries, {"generated_count": generated_count, "leftover": []}

    def _build_uniform_branch(self, image_shape: Tuple[int, int], uniform_budget: int, already_selected: List[FinalQuery]) -> Tuple[List[FinalQuery], dict]:
        """
        already_selected: Wavelet Branch로 이미 채운 점들 위에 또다시 중복으로 배치하지 않도록 방지한다.

        반환: (uniform_budget개로 다운샘플된 FinalQuery 리스트, info). info는
        {"generated_count": 다운샘플 전 촘촘한 격자 개수, "leftover": 다운샘플에서 잘려나간
        나머지(다음 순위 격자점)를 FinalQuery로 감싼 것} -- leftover는
        _global_dedup_and_backfill의 uniform_leftover(절차 5, "다음 순위 uniform 격자점")로
        그대로 쓰인다.
        """
        if uniform_budget <= 0:
            return [], {"generated_count": 0, "leftover": []}

        h, w = image_shape
        margin = self.uniform_config.border_margin_px
        xmin, ymin = margin, margin

        ymax = h - margin
        xmax = w - margin

        target_dense_count = max(uniform_budget * self.uniform_config.dense_lattice_oversample, 1)
        area = max(xmax - xmin, 0) * max(ymax - ymin, 0)
        if area <= 0:
            # 이미지가 margin*2보다 작아서 uniform을 깔 영역 자체가 없음 (spacing_px=0이면
            # np.arange(step=0)이 죽는다) -- 이 경우 uniform 후보 없이 그냥 빈 걸로 반환.
            return [], {"generated_count": 0, "leftover": []}

        # Preserve the frozen legacy implementation for B128--B1024, but avoid its
        # quadratic full-FPS ordering and near-3px lattice artefact at B4096 scale.
        if uniform_budget >= 2048:
            return self._build_high_budget_uniform_branch(
                image_shape,
                uniform_budget,
                already_selected,
            )

        spacing_px = math.sqrt(area / target_dense_count) if target_dense_count > 0 else margin

        x_edges = np.arange(xmin, xmax, spacing_px)
        y_edges = np.arange(ymin, ymax, spacing_px)
        grid_x, grid_y = np.meshgrid(x_edges, y_edges)

        dense_points = list(zip(grid_x.ravel().tolist(), grid_y.ravel().tolist()))

        dedup_radius = self.budget_config.global_dedup_radius_px
        filtered = [
            (x, y) for x, y in dense_points
            if all(math.hypot(x - fq.x, y - fq.y) >= dedup_radius for fq in already_selected)
        ]

        # uniform_budget개로 결정론적 다운샘플. row-major로 펼친 뒤 고정 stride로 뽑으면(예전
        # 방식) 거의 모든 행이 살아남고 각 행 안에서만 걸러져서 가로:세로 간격이
        # dense_lattice_oversample배만큼 어긋난다(실측 확인됨, 4:1) -- "uniform"이라는 이름과
        # 다르게 2차원상 비등방적인 격자가 됐었다. farthest-point sampling(FPS)으로 대체해서
        # 2차원상 실제로 고르게 퍼지도록 한다. 다운샘플에서 밀린 나머지는 FPS를 계속 이어간
        # 순서 그대로 leftover_coords로 넘겨서 backfill의 "다음 순위"로 쓴다.
        if len(filtered) <= uniform_budget:
            sampled = filtered
            leftover_coords = []
        else:
            ordered = self._farthest_point_order(filtered)
            sampled = ordered[:uniform_budget]
            leftover_coords = ordered[uniform_budget:]

        uniform_queries = [FinalQuery(x=x, y=y, source="uniform", region_id=None, quality=0.0) for x, y in sampled]
        uniform_leftover = [
            FinalQuery(x=x, y=y, source="uniform", region_id=None, quality=0.0) for x, y in leftover_coords
        ]

        return uniform_queries, {"generated_count": len(dense_points), "leftover": uniform_leftover}


    def _dedup_within(
        self, queries: List[FinalQuery], dedup_px: float
    ) -> Tuple[List[FinalQuery], List[FinalQuery]]:
        """같은 branch 안에서 서로 dedup_px보다 가까운 점은 quality 높은 쪽만 남긴다.

        weighted branch를 uniform branch 생성보다 먼저 이걸로 자체 dedup해야 한다 -- 안 그러면
        uniform이 "곧 global dedup에서 어차피 지워질 weighted loser" 주변까지 미리 피해가서,
        정작 그 자리 근처가 아무 점도 없이 비게 된다. (외부 리뷰로 발견)
        반환: (살아남은 것, 제거된 것 -- 제거된 것도 quality가 나쁘지 않았을 수 있어 backfill
        재료로 재활용한다.)
        """
        ordered = sorted(queries, key=lambda p: (-p.quality, p.y, p.x))
        selected: List[FinalQuery] = []
        removed: List[FinalQuery] = []
        for fq in ordered:
            if any(math.hypot(fq.x - s.x, fq.y - s.y) < dedup_px for s in selected):
                removed.append(fq)
            else:
                selected.append(fq)
        return selected, removed

    def _validate_regions(self, regions: List[RegionCandidatePool]) -> None:
        """중복 region_id, non-finite score/좌표/quality/region_diagonal을 미리 걸러낸다.
        정상 파이프라인이라면 안 나올 값들이지만, 방어 없이 통과시키면 조용히 total_budget
        불변식이 깨지거나(중복 id) diversity 계산에서 0-division이 나므로(외부 리뷰로 발견)
        여기서 명시적으로 막는다."""
        seen_ids = set()
        for r in regions:
            if r.region_id in seen_ids:
                raise ValueError(f"Duplicate region_id in input regions: {r.region_id!r}")
            seen_ids.add(r.region_id)
            if not self._is_number(r.score):
                raise ValueError(f"RegionCandidatePool.score must be a finite number, region_id={r.region_id!r}")
            if not self._is_number(r.region_diagonal) or r.region_diagonal < 0:
                raise ValueError(
                    f"RegionCandidatePool.region_diagonal must be a nonnegative finite number, "
                    f"region_id={r.region_id!r}"
                )
            for c in r.candidates:
                if not (self._is_number(c.x) and self._is_number(c.y) and self._is_number(c.quality)):
                    raise ValueError(f"RegionCandidate has non-finite x/y/quality, region_id={r.region_id!r}")

    def _global_dedup_and_backfill(self,weighted: List[FinalQuery], uniform: List[FinalQuery], total_budget: int, uniform_leftover: Optional[List[FinalQuery]] = None, region_leftover: Optional[List[FinalQuery]] = None) -> Tuple[List[FinalQuery], int, int, int]:
        """
        local dedup은 Jitter.py에서 수행하였으며, 현 단계에서 수행하는 dedup은 global dedup이다.
        weighted branch와 uniform branch, 또는 서로 다른 region 후보가 너무 가까우면 제거한다.

        uniform_leftover / region_leftover: 각각 _build_uniform_branch가 uniform_budget에 못
        들어가고 버린 dense lattice 점, _select_within_region이 quota에 못 들어가고 남긴
        candidate를 "다음 순위"대로 이미 정렬해서 넘겨받는다 (allocate()가 그 두 함수를 호출한
        뒤 leftover를 모아 넘겨주는 역할을 맡는다). 여기서는 그 순서를 그대로 소비만 한다.
        """
        # Dedup 이후 total budget보다 적어졌을 때 (1) Uniform 다음 순위 격자점 ->(2) 잘려나갔던
        # region candidate 다음 순위 순으로 backfill. 그래도 부족하면 final_shortfall로 남기고
        # 억지로 채우지 않음 (final_shortfall 자체는 allocate()가 total_budget과 비교해서 채움).
        dedup_px = self.budget_config.global_dedup_radius_px
        uniform_leftover = uniform_leftover or []
        region_leftover = region_leftover or []

        # weighted가 uniform보다 우선권을 갖고(quality 기반 signal이 안전망보다 신뢰도 높다는
        # 정책), 그 안에서는 quality 내림차순으로 정렬한다 -- dedup이 "먼저 온 것이 이기는"
        # greedy라, 이 정렬 순서 자체가 "겹치면 점수가 높은 쪽만 남긴다"(절차 5)를 구현하는
        # 방법이 된다. deterministic_tie_break와 같은 이유로 y, x를 tie-break로 추가.
        # weighted는 quality 우선순위를 유지한다. uniform은 _build_uniform_branch에서 이미
        # 결정론적 FPS 순서(앞 prefix일수록 더 고르게 분산됨)로 만들어졌으므로 그 순서를
        # 그대로 보존해야 한다. 예전처럼 weighted+uniform 전체를 (y, x)로 다시 정렬하면
        # uniform의 FPS 순서가 사라져 B4096 같은 고밀도 설정에서 인접점이 먼저 몰리고,
        # global dedup 뒤 exact budget을 채우지 못하는 문제가 생긴다.
        ordered = sorted(
            weighted,
            key=lambda p: (-p.quality, p.y, p.x),
        ) + list(uniform)

        def too_close(fq: FinalQuery, pool: List[FinalQuery]) -> bool:
            return any(math.hypot(fq.x - s.x, fq.y - s.y) < dedup_px for s in pool)

        selected: List[FinalQuery] = []
        for fq in ordered:
            if not too_close(fq, selected):
                selected.append(fq)

        dedup_removed_count = len(ordered) - len(selected)

        # Backfill: (a) uniform 다음 순위 -> (b) region 다음 순위. 방금 dedup에서 밀려난 점
        # (ordered엔 있었지만 selected엔 없는 점)은 정의상 이미 selected의 누군가와 dedup_px
        # 보다 가깝다고 판정난 점이라 다시 넣어도 즉시 또 걸린다 -- 그래서 backfill 재료는
        # 애초에 weighted/uniform에 들어있지 않았던 leftover pool에서만 가져온다.
        # uniform_backfill_count/region_backfill_count로 어느 pool에서 채워졌는지 구분해서 남긴다.
        uniform_backfill_count = 0
        region_backfill_count = 0
        for leftover_pool, counter_name in ((uniform_leftover, "uniform"), (region_leftover, "region")):
            if len(selected) >= total_budget:
                break
            for fq in leftover_pool:
                if len(selected) >= total_budget:
                    break
                if too_close(fq, selected):
                    continue
                selected.append(
                    FinalQuery(x=fq.x, y=fq.y, source="backfill", region_id=fq.region_id, quality=fq.quality,
                               source_stage=fq.source_stage, metadata=fq.metadata)
                )
                if counter_name == "uniform":
                    uniform_backfill_count += 1
                else:
                    region_backfill_count += 1

        return selected, dedup_removed_count, uniform_backfill_count, region_backfill_count

    @staticmethod
    def _exact_budget_backfill(
        image_shape: Tuple[int, int],
        selected: List[FinalQuery],
        missing: int,
    ) -> List[FinalQuery]:
        """Return deterministic unique in-bounds points for a final budget shortfall.

        Normal allocation and both leftover pools always run first with the configured
        global dedup radius.  This fallback is used only when those principled paths
        cannot satisfy the hard SAM query-count contract.  It relaxes the distance
        constraint but never emits an exact coordinate duplicate, and records the
        relaxation in FinalQuery metadata and BudgetAllocationDiagnostic.
        """
        if missing <= 0:
            return []

        h, w = image_shape
        if h <= 0 or w <= 0:
            return []

        def key(x: float, y: float) -> Tuple[float, float]:
            return round(float(x), 7), round(float(y), 7)

        occupied = {key(query.x, query.y) for query in selected}
        fallback: List[FinalQuery] = []
        target_total = len(selected) + missing
        aspect = w / max(h, 1)

        # Increasingly dense cell-centre grids keep the fallback deterministic while
        # avoiding exact collisions with coordinates produced by earlier lattices.
        for multiplier in (1, 2, 4, 8):
            candidate_count = max(target_total * multiplier, missing)
            ny = max(1, int(math.ceil(math.sqrt(candidate_count / max(aspect, 1e-8)))))
            nx = max(1, int(math.ceil(candidate_count / ny)))
            xs = np.linspace(0.5 * w / nx, w - 0.5 * w / nx, nx, dtype=np.float64)
            ys = np.linspace(0.5 * h / ny, h - 0.5 * h / ny, ny, dtype=np.float64)
            for y in ys:
                for x in xs:
                    coordinate = key(x, y)
                    if coordinate in occupied:
                        continue
                    occupied.add(coordinate)
                    fallback.append(
                        FinalQuery(
                            x=float(x),
                            y=float(y),
                            source="backfill",
                            region_id=None,
                            quality=0.0,
                            source_stage=None,
                            metadata={
                                "fallback_reason": "exact_budget_contract",
                                "global_dedup_radius_relaxed": True,
                            },
                        )
                    )
                    if len(fallback) >= missing:
                        return fallback

        return fallback


    def allocate(self, regions: List[RegionCandidatePool], image_shape: Tuple[int, int]) -> Tuple[List[FinalQuery], BudgetAllocationDiagnostic]:
        self._validate_regions(regions)

        weighted_budget, uniform_budget = self._split_weighted_uniform(self.budget_config.total_budget)

        quota, info = self._allocate_region_quotas(regions, weighted_budget)
        uniform_budget += info["leftover_for_uniform"]

        weighted_queries: List[FinalQuery] = []
        region_leftover: List[FinalQuery] = []
        use_global = self.quality_diversity_config.global_diversity_across_regions
        selection_regions = (
            sorted(regions, key=lambda pool: (-float(pool.score), str(pool.region_id)))
            if use_global
            else regions
        )
        h, w = image_shape
        global_distance_scale = math.sqrt(
            max(float(h * w), 1.0) / max(int(weighted_budget), 1)
        )
        for pool in selection_regions:
            region_quota = quota.get(pool.region_id, 0)
            selected, leftover = self._select_within_region(
                pool,
                region_quota,
                prior_global=weighted_queries if use_global else None,
                global_distance_scale=global_distance_scale if use_global else None,
            )
            weighted_queries.extend(selected)
            region_leftover.extend(leftover)

        # weighted 내부에서 먼저 dedup -- 안 그러면 uniform branch가 "곧 아래에서 global dedup에
        # 걸려 지워질 weighted loser" 주변까지 미리 피해가서, 정작 그 자리 근처가 아무도 없이
        # 비어버릴 수 있다 (외부 리뷰로 발견). 제거된 점도 quality 자체는 나쁘지 않았을 수
        # 있으니 region_leftover 맨 앞에 넣어서 backfill 재료로 재활용한다.
        dedup_px = self.budget_config.global_dedup_radius_px
        weighted_queries, weighted_internal_removed = self._dedup_within(weighted_queries, dedup_px)
        region_leftover = weighted_internal_removed + region_leftover

        uniform_queries, uniform_info = self._build_uniform_branch(image_shape, uniform_budget, weighted_queries)

        final_queries, dedup_removed_count, uniform_backfill_count, region_backfill_count = self._global_dedup_and_backfill(
            weighted_queries, uniform_queries, self.budget_config.total_budget,
            uniform_leftover=uniform_info["leftover"], region_leftover=region_leftover,
        )
        weighted_internal_dedup_removed_count = len(weighted_internal_removed)

        exact_budget_fallback = self._exact_budget_backfill(
            image_shape,
            final_queries,
            self.budget_config.total_budget - len(final_queries),
        )
        final_queries.extend(exact_budget_fallback)
        exact_budget_fallback_count = len(exact_budget_fallback)

        # 방어: 여기까지 왔는데도(예: 우연히 통과한 중복 region_id 등) total_budget을 넘기면
        # quality 우선순위(이미 정렬된 순서)를 유지한 채로 잘라서 출력 계약을 강제한다.
        if len(final_queries) > self.budget_config.total_budget:
            final_queries = final_queries[: self.budget_config.total_budget]

        final_shortfall = self.budget_config.total_budget - len(final_queries)
        diagnostic = BudgetAllocationDiagnostic(
            total_budget=self.budget_config.total_budget,
            weighted_budget=weighted_budget,
            uniform_budget=uniform_budget,
            region_quota=quota,
            starved_regions=info["starved_regions"],
            capacity_capped_regions=info["capacity_capped_regions"],
            redistributed_count=info["redistributed_count"],
            active_region_count=info["active_region_count"],
            inactive_due_to_max_active_regions=info["inactive_due_to_max_active_regions"],
            uniform_candidates_generated=uniform_info["generated_count"],
            uniform_candidates_selected=len(uniform_queries),
            weighted_internal_dedup_removed_count=weighted_internal_dedup_removed_count,
            dedup_removed_count=dedup_removed_count,
            uniform_backfill_count=uniform_backfill_count,
            region_backfill_count=region_backfill_count,
            backfill_count=uniform_backfill_count + region_backfill_count,
            final_shortfall=final_shortfall,
            exact_budget_fallback_count=exact_budget_fallback_count,
        )

        return final_queries, diagnostic
