"""Central configuration for the Budget-Aware Wavelet-Guided SAM Prompting (WGSM) pipeline.

Every tunable in the spec (README section 30) is exposed here as a dataclass field with a
provisional baseline value. None of these baselines are validated research constants -- they
are starting points for ablation. Fields whose "correct" value is an open experimental question
are marked as such in the docstring of their dataclass, not hard-coded elsewhere in the code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Literal, Sequence

import cv2


@dataclass
class WaveletCueConfig:
    """Section 6 / 30 (Wavelet). Baselines below are provisional, not fitted."""

    cue_channel_mode: Literal["luminance", "grayscale", "rgb_fusion"] = "luminance"
    levels: int = 3
    wavelet_family: str = "haar"
    padding_mode: Literal["reflect", "symmetric"] = "reflect"
    # "l1" (sum of abs) is the main-pipeline default. l2 / max are ablation-only (section 6.3).
    directional_fusion: Literal["l1", "l2", "max"] = "l1"


@dataclass
class NormalizationConfig:
    """Section 7 / 30 (Normalization -- percentile rescaling into M_tilde_l).

    Binarization/thresholding (B_l) is a separate step -- see ThresholdConfig,
    which mirrors threshold.py's actual per-level dict-based schema instead of
    the tuple-based one that used to live here.
    """

    normalization_mode: Literal["percentile", "minmax"] = "percentile"
    low_percentile: float = 1.0
    high_percentile: float = 99.0
    normalization_epsilon: float = 1e-6
    # If (p_high - p_low) < degenerate_epsilon the level is treated as degenerate: M_tilde=0, B=0.
    degenerate_epsilon: float = 1e-6


class ThresholdMethods(str, Enum):
    ABSOLUTE = "absolute"
    QUANTILE = "quantile"
    OTSU = "otsu"


@dataclass
class ThresholdConfig:
    """Section 7 / 30 (Thresholding / binarization). Mirrors threshold.py's
    ThresholdBuilder input exactly -- per-level dict + default, not a fixed-length
    tuple, since the number of SWT levels isn't hard-coded into this schema."""

    mode: ThresholdMethods = ThresholdMethods.ABSOLUTE

    default_tau: float = 0.35
    tau_by_level: dict = field(default_factory=dict)

    default_quantile: float = 0.90
    quantile_by_level: dict = field(default_factory=dict)

    otsu_num_bins: int = 256

    warn_min_selected_ratio: float = 0.0
    warn_max_selected_ratio: float = 0.9


class MorphologyMethods(str, Enum):
    NONE = "none"                       # ablation baseline
    ISOLATED_ONLY = "isolated_only"
    #OPENING = "opening"                 # Not-recommended: opening은 erosion이 먼저 들어가는데, wavelet detail은 erosion에 의해 신호가 지워질 위험이 큼
    CLOSING = "closing"
    ISOLATED_THEN_CLOSING = "isolated_then_closing"  # Recommended default 1
    OPEN_THEN_CLOSE = "open_then_close"              # Recommended 2


@dataclass
class MorphologyConfig:
    """Section 8.1. Deliberately weak by default -- large kernels can merge distinct objects.
    Mirrors light_morphology.py's real schema: a curated `mode` instead of raw independent
    opening/closing toggles, since raw opening risks erasing wavelet detail (see MorphologyMethods)."""

    mode: MorphologyMethods = MorphologyMethods.NONE
    kernel_shape: int = cv2.MORPH_RECT
    kernel_size: int = 3
    isolated_min_area: int = 1


@dataclass
class ComponentFilterConfig:
    """Section 8.3 (post-CC8 filtering). Mirrors CC.py's real per-level dict + default
    schema instead of a fixed-length tuple. No closedness field here on purpose --
    that judgment moved to H1's ClosedSupportAnalyzer, which runs on group support,
    not per-component (see CC.py's top docstring)."""

    default_min_area: float = 4.0
    min_area_by_level: dict = field(default_factory=dict)

    default_min_mean_response: float = 0.0
    min_mean_response_by_level: dict = field(default_factory=dict)

    default_min_summed_response: float = 0.0
    min_summed_response_by_level: dict = field(default_factory=dict)

    drop_border_touching: bool = False
    max_components_per_level: int = 400


@dataclass
class AssociationConfig:
    """Section 9 / 30 (Conservative cross-scale association). Mirrors
    conservative_crossScale_association.py's real AssociationConfig field names.
    Defaults below are the values already exercised in visualize_association.py /
    visualize_sampling_region.py, not invented baselines."""

    maximum_level_gap: int = 1                      # 인접 레벨만 매칭 (사실상 1로 고정)
    identity_iou_threshold: float = 0.15
    centroids_distance_threshold: float = 40.0       # pixel-space, not normalized

    area_ratio_min: float = 0.2
    area_ratio_max: float = 5.0

    # (iou, symmetric_coverage, centroid, response) 순서, 합=1.0
    score_weights: tuple[float, ...] = (0.4, 0.25, 0.15, 0.2)
    use_mutual_best: bool = True
    parent_containment_threshold: float = 0.8
    maximum_parents: int = 1
    maximum_children: int = 5

    epsilon: float = 1e-6
    strict_validation: bool = False
    min_response_similarity: float = 0.0


@dataclass
class SamplingRegionConfig:
    """Section 10. Provisional margins -- explicitly a tuning target, not a fitted constant."""

    tight_margin_ratio: float = 0.05
    medium_margin_ratio: float = 0.15
    context_margin_ratio: float = 0.30
    min_margin_px: float = 2.0
    max_margin_px: float = 400.0


@dataclass
class H1Config:
    """Section 12. Closed-region interior candidates via distance-transform local maxima."""

    enabled: bool = True
    require_closed_support: bool = True
    local_max_min_distance_px: float = 3.0
    local_max_threshold_ratio: float = 0.3  # fraction of that support's max distance value #그 region 안에서 개별 후보점을 고를 때 쓰는 값
    candidate_cap_per_group: int = 12
    border_touch_penalty: float = 0.3
    min_interior_area_px: int = 4
    min_interior_max_distance_px: float = 2.0  # region 전체가 H1을 시도할 자격이 있는가?



@dataclass
class H2Config:
    """Section 13. Paired boundary-offset candidates (q+ / q-)."""

    enabled: bool = True
    contour_smoothing_sigma_px: float = 1.0
    anchor_min_spacing_px: float = 6.0
    offset_scale_factor: float = 0.08  # gamma_delta applied to region diagonal d_k
    offset_min_px: float = 2.0
    offset_max_px: float = 40.0
    candidate_cap_per_group: int = 24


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


class SeedSelectionMode(str, Enum):
    QUALITY_ONLY = "quality_only"      # 순수 quality 내림차순 top-K (기존 동작)
    QUALITY_SPACED = "quality_spaced"  # quality 순서로 훑되, 이미 뽑힌 seed와 너무 가까우면 스킵


@dataclass
class JitterConfig:
    """Section 16. Bounded provisional seeds + optional deterministic jitter."""

    enabled: bool = True
    provisional_seed_cap_per_group: int = 10
    # H1/H2/H3의 quality 스케일이 서로 다르기 때문에(H1=distance-transform 연속값,
    # H2=centroid 대비 radial ratio, H3=tier별 고정 상수), quality만으로 top-K를 뽑으면 한
    # 가설이 통째로 밀려날 수 있다. 그래서 이 region에 실제로 존재하는 가설(source_stage)마다
    # 최소 min_seeds_per_hypothesis개를 먼저 예약한 뒤, 남은 자리만 quality(+spacing)로 채운다.
    min_seeds_per_hypothesis: int = 2
    # seed 선택 방식과 spacing 값 둘 다 ablation 대상 -- 어느 조합이 Region Score/Budget
    # Controller 단계에 더 유용한 pool을 넘기는지 아직 실측하지 않았다 (WGSM/README.md 참고).
    seed_selection_mode: SeedSelectionMode = SeedSelectionMode.QUALITY_ONLY
    seed_min_spacing_px: float = 6.0  # QUALITY_SPACED 모드에서만 사용
    jitter_count_per_seed: int = 2
    sigma_scale_factor: float = 0.04  # gamma_sigma applied to region diagonal d_k
    sigma_min_px: float = 1.0
    sigma_max_px: float = 12.0
    random_seed: int = 0
    local_dedup_radius_px: float = 3.0
    # region_diagonal이 local_dedup_radius_px의 이 배수 이하면 jitter 증강 자체를 명시적으로
    # 건너뛴다(seed는 그대로 통과). 작은 region은 sigma_min_px만큼만 흔들어도 dedup 반경 안에
    # 들어와 거의 다 제거되는데, 그때 우연히 살아남는 건 seed에서 유난히 멀리 튄(=물체 밖으로
    # 나갔을 위험이 큰) outlier뿐이라 확률적 dedup에 맡기지 않고 아예 생성을 안 하는 쪽을 택함.
    # provisional -- 실측(여러 이미지의 diagonal 분포)으로 재조정할 대상.
    min_diagonal_dedup_multiple: float = 2.0


@dataclass
class RegionScoreConfig:
    """Section 17. s_k = eps + weighted sum of normalized metadata features."""

    epsilon: float = 1e-3
    weight_response_strength: float = 0.35
    weight_cross_scale_support: float = 0.30
    weight_capped_log_area: float = 0.20
    # closedness(H1의 flood-fill 기반 interior_area/filled_area)와 compactness(shape 자체의
    # 4*pi*area/perimeter^2)는 서로 다른 신호라 하나로 합치지 않고 별도 가중치를 둔다.
    # compactness는 CC.py가 이미 경고한 대로 작은 영역에서 픽셀 양자화 노이즈가 있어
    # closedness보다 가중치를 낮게 둠 (둘 다 provisional, ablation 대상).
    weight_closedness: float = 0.10
    weight_compactness: float = 0.05
    log_area_cap: float = 12.0  # log1p(area) is clipped to this before weighting
    total_levels: int = 3  # WaveletCueConfig.levels와 맞춰야 함 -- cross_scale_support 정규화 분모


@dataclass
class BudgetConfig:
    total_budget: int = 128
    uniform_fraction: float = 0.5  # lambda
    min_uniform_reserve: int = 0
    max_quota_per_region: int | None = None  # None = no explicit cap beyond capacity
    global_dedup_radius_px: float = 3.0 # 3px 기준으로 중복 제거
    # None(기본)이면 지금까지의 동작 그대로: capacity>0인 region 전부가 largest-remainder
    # 경쟁에 참여하고, weighted_budget이 region 수보다 훨씬 작으면 그 결과로 상위 region들만
    # quota=1을 받는(="Hybrid-TopKRegion" 정책) 모양이 됨 -- 이건 의도한 top-K 선택이 아니라
    # 반올림의 부산물이다. max_active_regions(M)를 M < weighted_budget으로 명시적으로 주면,
    # score 상위 M개 region으로만 active를 미리 제한해서 각 region이 평균 weighted_budget/M개
    # (M이 작을수록 여러 개)를 받게 되고, 그래야 Quality-Diversity의 diversity 항이
    # quota>=2인 region에서 실제로 작동한다. 기본값은 None(현재 동작 보존)이고, 첫 ablation은
    # M=32로 sanity check 후 M=24로 좁혀본다 (WGSM/README.md 참고).
    max_active_regions: int | None = None


class StageQualityNormalization(str, Enum):
    RAW = "raw"                      # H1/H2/H3 quality를 그대로 비교 (기존 동작)
    RANK_PERCENTILE = "rank_percentile"  # 같은 source_stage 안에서의 percentile rank로 바꿔서 비교
    # RANK_PERCENTILE의 부작용(실측): stage 후보 수(n)가 적은 stage(H2)가 rank 1등을 너무 쉽게
    # 차지해서 1.0을 받아버리는 "sparse-stage 보호" 편향이 생김 -- n==1이면 무조건 1.0인 게
    # 특히 심하다. RANK_SHRINKAGE는 confidence=n/(n+tau)로 그 rank를 0.5(중립) 쪽으로
    # 얼마나 믿을지 조절한다: n이 작으면 rank 1등이어도 0.5에 가깝게 당겨지고, n이 크면
    # rank_percentile과 거의 같아진다. stage 간 raw quality 절대 스케일은 다시 섞지 않는다
    # (그러면 H3가 다시 올라옴) -- 순전히 "그 stage의 rank 1등이라는 사실을 얼마나 신뢰할지"만
    # 조절하는 empirical-Bayes 스타일 보정.
    RANK_SHRINKAGE = "rank_shrinkage"


@dataclass
class QualityDiversityConfig:
    alpha: float = 0.65  # weight on quality vs. (1-alpha) on spatial diversity
    deterministic_tie_break: bool = True
    # H1(distance-transform 연속값)/H2(centroid 대비 radial ratio)/H3(tier별 고정 상수)는
    # quality 스케일이 서로 달라서, region 내부에서 quality를 직접 비교하면 절대값이 큰 stage가
    # 구조적으로 유리해진다 (실측: H3가 weighted 선택의 60~73%를 차지함, max_active_regions만으로는
    # 거의 안 줄어드는 것도 확인됨 -- 이건 quota regime 문제가 아니라 candidate quality 문제라서
    # 별도 레버가 필요하다). RANK_PERCENTILE은 같은 source_stage 안에서 quality를 내림차순
    # rank로 바꿔 [0,1] 선형 percentile로 재매핑한다: n==1이면 1.0(그 stage의 유일한 후보를
    # 죽이지 않음), n>1이면 1등=1.0/꼴등=0.0으로 선형 보간. _select_within_region()에서만
    # 쓰이고(quota 배분은 region score 기준이라 영향 없음) FinalQuery.quality 필드 자체는
    # 항상 raw 값을 보존한다 -- 이건 선택 우선순위에만 쓰이는 임시 계산값이다.
    stage_quality_normalization: StageQualityNormalization = StageQualityNormalization.RAW
    # RANK_SHRINKAGE 전용. tau가 클수록 더 많은 stage 후보(n)가 있어야 rank를 온전히 신뢰한다
    # (confidence=n/(n+tau)). provisional -- ablation 대상.
    stage_rank_shrinkage_tau: float = 4.0
    # Experimental candidate-level diversity. When enabled, region-local QD
    # also sees weighted prompts already selected from higher-score regions.
    global_diversity_across_regions: bool = False


@dataclass
class UniformBranchConfig:
    border_margin_px: float = 8.0
    dense_lattice_oversample: float = 4.0  # how many extra candidate lattice points vs B_u


@dataclass
class SAMConfig:
    checkpoint: str = "sam2.1_l.pt"
    multimask_output: bool = True
    device: str | None = None  # None -> let ultralytics auto-select


@dataclass
class PostprocessConfig:
    pred_iou_thresh: float = 0.5
    stability_thresh: float = 0.75
    min_mask_area_px: int = 16
    max_mask_area_ratio: float = 0.98  # relative to image area
    duplicate_iou_thresh: float = 0.92
    duplicate_area_similarity_thresh: float = 0.92
    containment_preservation_thresh: float = 0.85  # above this + low area-sim -> keep both


@dataclass
class WGSMConfig:
    """Top-level config bundling every sub-config. Pass overrides via dataclasses.replace()."""

    wavelet: WaveletCueConfig = field(default_factory=WaveletCueConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    component_filter: ComponentFilterConfig = field(default_factory=ComponentFilterConfig)
    cross_scale: AssociationConfig = field(default_factory=AssociationConfig)
    regions: SamplingRegionConfig = field(default_factory=SamplingRegionConfig)
    h1: H1Config = field(default_factory=H1Config)
    h2: H2Config = field(default_factory=H2Config)
    h3: H3Config = field(default_factory=H3Config)
    jitter: JitterConfig = field(default_factory=JitterConfig)
    region_score: RegionScoreConfig = field(default_factory=RegionScoreConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    quality_diversity: QualityDiversityConfig = field(default_factory=QualityDiversityConfig)
    uniform: UniformBranchConfig = field(default_factory=UniformBranchConfig)
    sam: SAMConfig = field(default_factory=SAMConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    debug: bool = False

    def clone(self) -> "WGSMConfig":
        return copy.deepcopy(self)
