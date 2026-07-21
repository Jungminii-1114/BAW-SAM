"""Central configuration for the Budget-Aware Wavelet-Guided SAM Prompting (WGSM) pipeline.

Every tunable in the spec (README section 30) is exposed here as a dataclass field with a
provisional baseline value. None of these baselines are validated research constants -- they
are starting points for ablation. Fields whose "correct" value is an open experimental question
are marked as such in the docstring of their dataclass, not hard-coded elsewhere in the code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Literal, Sequence


def _levels_tuple(value: float, levels: int = 3) -> tuple:
    return tuple(value for _ in range(levels))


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
    """Section 7 / 30 (Normalization / binarization)."""

    normalization_mode: Literal["percentile", "minmax"] = "percentile"
    low_percentile: float = 1.0
    high_percentile: float = 99.0
    normalization_epsilon: float = 1e-6
    # If (p_high - p_low) < degenerate_epsilon the level is treated as degenerate: M_tilde=0, B=0.
    degenerate_epsilon: float = 1e-6

    threshold_mode: Literal["absolute", "quantile", "otsu"] = "quantile"
    tau_l: tuple = field(default_factory=lambda: _levels_tuple(0.35))
    threshold_quantile_l: tuple = field(default_factory=lambda: _levels_tuple(0.90))


@dataclass
class MorphologyConfig:
    """Section 8.1. Deliberately weak by default -- large kernels can merge distinct objects."""

    enabled: bool = True
    remove_isolated_pixels: bool = True
    opening_kernel_size: int = 0  # 0 disables opening
    closing_kernel_size: int = 2  # small gap-fill only
    save_debug_before_after: bool = False


@dataclass
class ComponentFilterConfig:
    """Section 8.3 (post-CC8 filtering). Applied per level."""

    min_area_l: tuple = field(default_factory=lambda: _levels_tuple(4.0))
    min_mean_response_l: tuple = field(default_factory=lambda: _levels_tuple(0.0))
    min_summed_response_l: tuple = field(default_factory=lambda: _levels_tuple(0.0))
    drop_border_touching: bool = False
    closedness_threshold: float = 0.90
    max_components_per_level: int = 400


@dataclass
class CrossScaleAssociationConfig:
    """Section 9 / 30 (Conservative cross-scale association)."""

    max_level_gap: int = 1
    iou_threshold: float = 0.15
    containment_threshold: float = 0.5
    centroid_distance_threshold: float = 0.75  # normalized by max(diag_i, diag_j)
    area_ratio_min: float = 0.15
    area_ratio_max: float = 8.0
    weight_iou: float = 0.4
    weight_containment: float = 0.35
    weight_centroid: float = 0.15
    weight_area_ratio: float = 0.10
    mutual_best_matching: bool = True
    max_parents: int = 4
    max_children: int = 8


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
    local_max_threshold_ratio: float = 0.3  # fraction of that support's max distance value
    candidate_cap_per_group: int = 12
    border_touch_penalty: float = 0.3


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


@dataclass
class JitterConfig:
    """Section 16. Bounded provisional seeds + optional deterministic jitter."""

    enabled: bool = True
    provisional_seed_cap_per_group: int = 10
    jitter_count_per_seed: int = 2
    sigma_scale_factor: float = 0.04  # gamma_sigma applied to region diagonal d_k
    sigma_min_px: float = 1.0
    sigma_max_px: float = 12.0
    random_seed: int = 0
    local_dedup_radius_px: float = 3.0


@dataclass
class RegionScoreConfig:
    """Section 17. s_k = eps + weighted sum of normalized metadata features."""

    epsilon: float = 1e-3
    weight_response_strength: float = 0.35
    weight_cross_scale_support: float = 0.30
    weight_capped_log_area: float = 0.20
    weight_closedness_or_compactness: float = 0.15
    log_area_cap: float = 12.0  # log1p(area) is clipped to this before weighting


@dataclass
class BudgetConfig:
    """Section 18 / 19 / 30."""

    total_budget: int = 128
    uniform_fraction: float = 0.5  # lambda
    min_uniform_reserve: int = 0
    max_quota_per_region: int | None = None  # None = no explicit cap beyond capacity
    global_dedup_radius_px: float = 3.0


@dataclass
class QualityDiversityConfig:
    """Section 20."""

    alpha: float = 0.65  # weight on quality vs. (1-alpha) on spatial diversity
    deterministic_tie_break: bool = True


@dataclass
class UniformBranchConfig:
    """Section 22."""

    border_margin_px: float = 8.0
    dense_lattice_oversample: float = 4.0  # how many extra candidate lattice points vs B_u


@dataclass
class SAMConfig:
    """Section 24 / 25 / 30."""

    checkpoint: str = "sam2.1_l.pt"
    multimask_output: bool = True
    device: str | None = None  # None -> let ultralytics auto-select


@dataclass
class PostprocessConfig:
    """Section 26 / 27 / 30."""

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
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    component_filter: ComponentFilterConfig = field(default_factory=ComponentFilterConfig)
    cross_scale: CrossScaleAssociationConfig = field(default_factory=CrossScaleAssociationConfig)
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
