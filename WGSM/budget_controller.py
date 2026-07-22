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


class AllocationOverflowPolicy(str, Enum):
    REDISTRIBUTE_BY_SCORE = "redistribute_by_score"   # 기본값, 절차 2) 참고
    DROP = "drop"                                      # ablation 전용, 권장하지 않음


@dataclass
class RegionCandidate:
    x: float
    y: float
    quality: float          # H1/H2/H3/Jitter 단계에서 나온 proxy 점수
    source_stage: str       # "H1" | "H2" | "H3" | "jitter", 디버깅용


@dataclass
class RegionCandidatePool:
    region_id: int
    score: float             # s_k, RegionScoreConfig 결과
    candidates: List[RegionCandidate]


@dataclass
class FinalQuery:
    x: float
    y: float
    source: str               # "weighted" | "uniform" | "backfill"
    region_id: Optional[int]  # uniform은 None
    quality: float


@dataclass
class BudgetAllocationDiagnostic:
    total_budget: int
    weighted_budget: int
    uniform_budget: int

    region_quota: Dict[int, int]
    starved_regions: List[int]
    capacity_capped_regions: List[int]
    redistributed_count: int

    uniform_candidates_generated: int
    uniform_candidates_selected: int

    dedup_removed_count: int
    backfill_count: int
    final_shortfall: int


class BudgetController(object):
    def __init__(self, config):
        # config: config.py의 BudgetConfig / QualityDiversityConfig / UniformBranchConfig
        # 세 개를 묶어서 받거나, 이 파일 안에서 하나의 dataclass로 재정의해도 된다
        # (threshold.py의 ThresholdConfig가 NormalizationConfig를 module 단위로
        #  다시 풀어쓴 것과 같은 패턴).
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        pass

    def allocate(
        self,
        regions: List[RegionCandidatePool],
        image_shape: Tuple[int, int],
    ) -> Tuple[List[FinalQuery], BudgetAllocationDiagnostic]:
        pass

    # --- 절차 1 ---
    def _split_weighted_uniform(self, total_budget: int) -> Tuple[int, int]:
        pass

    # --- 절차 2 ---
    def _allocate_region_quotas(
        self,
        regions: List[RegionCandidatePool],
        weighted_budget: int,
    ) -> Tuple[Dict[int, int], BudgetAllocationDiagnostic]:
        pass

    # --- 절차 3 ---
    def _select_within_region(
        self,
        pool: RegionCandidatePool,
        quota: int,
    ) -> List[FinalQuery]:
        pass

    # --- 절차 4 ---
    def _build_uniform_branch(
        self,
        image_shape: Tuple[int, int],
        uniform_budget: int,
        already_selected: List[FinalQuery],
    ) -> List[FinalQuery]:
        pass

    # --- 절차 5 ---
    def _global_dedup_and_backfill(
        self,
        weighted: List[FinalQuery],
        uniform: List[FinalQuery],
        total_budget: int,
    ) -> Tuple[List[FinalQuery], int, int]:
        pass
