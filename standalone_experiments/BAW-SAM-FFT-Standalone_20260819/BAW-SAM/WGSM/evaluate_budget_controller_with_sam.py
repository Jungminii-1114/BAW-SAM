"""
여기서는 Phase 2 설계 예정
-> 128개의 점을 한 번씩의 predict()호출로 넘겼을 때에도 128개의 독립 mask가 나오는지 확인 필요함
-> 추가로 얼마나 속도가 나는지도 확인 해야함.
"""

"""
이미지 한 장당 SWT-base Pool 생성은 1번만 실행하기 

for image in images:
    pipeline_cache = run_wgsm_prebudget_pipeline(image)
    for vairant in variants:
        allocate only 
        SAM predict


        ###### Ablation Study 용 Variants ######
        


M: max_active_regions (weighted_budget을 나눠 받을 active region 수의 상한)
rank_percentile: Budget Controller 안에서 하는 candidate선택용 stage-local quality normalization
=> _select_within_region()내부에서 H1,2,3의 candidate quality대상으로 수행
"""


import sys
import cv2
import numpy as np
import os
import torch
import time
import argparse
import csv
import json
from datetime import datetime

from dataclasses import dataclass, replace
from typing import Optional

# WGSM 바로 밑에 있는 이 파일 기준 경로 계산 -- sys.path 세팅은 로컬 모듈(SWT 등)을
# import하기 전에 반드시 먼저 끝나 있어야 한다 (visualize_budget_controller.py와 동일한 패턴).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))  # /mnt/nvme1/Jungmin/WGSM
_JUNGMIN_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))  # /mnt/nvme1/Jungmin
_SWT_MODULE_DIR = os.path.join(_JUNGMIN_ROOT, "L-SWT Fusing Module")

for _p in (_SWT_MODULE_DIR, _THIS_DIR, _JUNGMIN_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ultralytics import SAM
from config import BudgetConfig, QualityDiversityConfig, UniformBranchConfig
from budget_controller import FinalQuery, BudgetController, BudgetAllocationDiagnostic, StageQualityNormalization, RegionCandidatePool, RegionCandidate
from H1 import H1InteriorCandidateBuilder, H1Config
from H2 import H2BoundaryOffsetCandidateBuilder, H2Config
from H3 import H3RegionGridCandidateBuilder, H3Config
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods
from CC import ConnectedComponentBuilder, ComponentFilterConfig ,ConnectedComponentConfig, ComponentFilterBuilder
from conservative_crossScale_association import CrossScaleAssociationBuilder, AssociationConfig
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig
from Jitter import JitterBuilder, JitterConfig
from Region_score import RegionScoreBuilder, RegionScoreConfig
from main_execution import build_region_candidate_pools
from multiscale_response import (
    MultiScaleResponseBuilder,
    MultiScaleResponseConfig,
    ResponseOperator,
    response_diagnostics_as_dict,
)
from interiorized_prompt import (
    annotate_interiorization_options,
    enforce_minimum_h2_queries,
    materialize_selected_interiorization,
    summarize_selected_interiorization,
)
from redundancy_aware_allocation import (
    annotate_redundancy_options,
    materialize_redundancy_policy,
    summarize_selected_redundancy,
)
from fft_energy_prompting import allocate_fft_hybrid_queries


IMAGE_DIR = os.path.join(_JUNGMIN_ROOT, "data", "val2017")
CHECKPOINT = os.path.join(_JUNGMIN_ROOT, "sam2.1_l.pt")
DEFAULT_OUTPUT_DIR = os.path.join(_THIS_DIR, "SAM evaluation", "_default_run")

"""
main(): 
    for image in images:
        pools, img_shape = build_pools_once(image)   # 이미지당 1회
        for variant in variants:
            final_queries, diagnostic, allocate_s = run_variant(...)
            points = queries_to_points(final_queries)
            masks, sam_s = run_sam(sam_model, image, points)
            invariants = check_invariants(points, masks, img_shape)
            render_overlays(...)
            save_smoke_report(...)
            append to summary_rows
    write summary.csv

"""

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--img-dir",         default=IMAGE_DIR)
    p.add_argument("--model",           default="sam2.1_l.pt")
    p.add_argument("--output-dir",      default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--total-budget",    type=int, default=128)
    p.add_argument("--variants",        default="all")
    p.add_argument("--checkpoint",      default="")
    p.add_argument("--max-images",      type=int, default=None)
    p.add_argument("--save-masks",      action="store_true", help="Save raw SAM masks and point coordinates to masks.npz for  postprocess experiments.")
    p.add_argument("--run-name",        default=None,
                   help="Optional run folder name under output-dir. Defaults to run_YYYYMMDD_HHMMSS.")
    p.add_argument("--no-run-subdir",   action="store_true",
                   help="Write directly into output-dir. Use only when intentionally overwriting/refreshing a run.")
    p.add_argument(
        "--response-operator",
        default=ResponseOperator.SWT_HAAR_L3.value,
        choices=[operator.value for operator in ResponseOperator],
        help=(
            "Phase 22 response front-end. Only this operator changes; "
            "Threshold through Postprocess remain frozen."
        ),
    )
    
    return p.parse_args()

@dataclass(frozen=True)
class VariantSpec:
    name: str
    total_budget: int = 128
    uniform_fraction: float = 0.5
    max_active_regions: Optional[int] = None
    stage_quality_normalization: str = "raw"
    # Controlled stage-removal ablation. Candidates (including their jitter
    # copies) are removed after the shared H1/H2/H3 pool is built and before
    # quota allocation. The total point budget is still filled by the normal
    # BudgetController redistribution/backfill path.
    disabled_stages: tuple[str, ...] = ()
    # Variant-local coordinate intervention. Alternative coordinates are
    # precomputed from class-agnostic WGSM support without changing the shared
    # pool; only the named variant materializes them before allocation.
    interiorization_policy: Optional[str] = None
    # Controlled H2 exposure.  At B=512/u=0.9375, 8 means one quarter of the
    # 32 weighted slots while leaving all 480 uniform prompts untouched.
    minimum_h2_queries: int = 0
    # Variant-local region-score intervention. Candidate pools and the uniform
    # safety branch remain unchanged; only quota allocation sees this score.
    redundancy_policy: Optional[str] = None
    global_candidate_diversity: bool = False
    # Controlled signal-family baseline. Only the weighted branch is replaced
    # by deterministic FFT high-frequency-energy maxima; BudgetController,
    # uniform prompts, SAM and evaluation stay frozen.
    fft_energy_baseline: bool = False

VARIANTS = [
    VariantSpec(
        name="DenseGrid-128",
        uniform_fraction=1.0,
        max_active_regions=None,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="UniformOnly-128",
        uniform_fraction=1.0,
        max_active_regions=None,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="WeightedOnly-128-raw",
        uniform_fraction=0.0,
        max_active_regions=None,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-MNone-raw",
        uniform_fraction=0.5,
        max_active_regions=None,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-M32-raw",
        uniform_fraction=0.5,
        max_active_regions=32,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.25",
        uniform_fraction=0.25,
        max_active_regions=32,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.75",
        uniform_fraction=0.75,
        max_active_regions=32,
        stage_quality_normalization="raw",
    ),
    # Phase 23F causal intervention: segmentation-boundary audit found that
    # H2 contributes no small-object hits in the B512 50-image pilot, while H1
    # and H3 are more efficient than uniform per query.  Disable only H2 and
    # let the frozen controller redistribute the same 512-point budget.
    VariantSpec(
        name="Hybrid-M32-raw-u0.75-H2Off",
        uniform_fraction=0.75,
        max_active_regions=32,
        stage_quality_normalization="raw",
        disabled_stages=("H2",),
    ),
    # Phase 23G opportunity-cost refinement at B512. The original u0.75
    # replaces 128 of 512 uniform prompts with weighted prompts; the geometry
    # audit showed that weighted prompts recover real unique small GTs, but not
    # enough to offset all lost uniform coverage. These two frozen fractions
    # test whether a smaller 64/32-point weighted supplement has positive net
    # value without changing H1/H2/H3 or M.
    VariantSpec(
        name="Hybrid-M32-raw-u0.875",
        uniform_fraction=0.875,
        max_active_regions=32,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-FFT-Energy-u0.9375",
        uniform_fraction=0.9375,
        max_active_regions=None,
        stage_quality_normalization="raw",
        fft_energy_baseline=True,
    ),
    # Support-proxy interiorization pilot. Phase 23F showed the strongest hit
    # rate just inside the true segmentation boundary. These variants alter
    # only shallow/outside H2 coordinates while freezing response, quotas,
    # uniform fraction, point budget, SAM, and postprocessing. D3 is the
    # conservative primary; D5 is a preregistered depth sensitivity check.
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-H2InteriorD3",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        interiorization_policy="h2_support_d3",
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-H2InteriorD5",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        interiorization_policy="h2_support_d5",
    ),
    # Exact paired diagnostic: both arms force the same eight H2 identities;
    # only the second arm changes their coordinates after selection.
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-H2Min8",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        minimum_h2_queries=8,
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-H2Min8-InteriorD3",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        minimum_h2_queries=8,
        interiorization_policy="h2_support_d3",
    ),
    # Region-overlap allocation experiment. High-score regions remain first;
    # only later regions whose class-agnostic supports have IoU > 0.50 are
    # softly downweighted, with a conservative score floor of 0.25.
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-RedundancyIoU",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        redundancy_policy="support_iou_soft_v1",
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-RedundancyContinuous",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        redundancy_policy="support_iou_continuous_v2",
    ),
    VariantSpec(
        name="Hybrid-M32-raw-u0.9375-GlobalCandidateDiversity",
        uniform_fraction=0.9375,
        max_active_regions=32,
        stage_quality_normalization="raw",
        global_candidate_diversity=True,
    ),
    # Phase 23H: does the H2Off gain (23F) and the u0.875 gain (23G) stack, or
    # do they capture the same opportunity-cost budget and cancel out?
    VariantSpec(
        name="Hybrid-M32-raw-u0.875-H2Off",
        uniform_fraction=0.875,
        max_active_regions=32,
        stage_quality_normalization="raw",
        disabled_stages=("H2",),
    ),
    # Phase 23C mid-budget concentration diagnostics.  These keep the primary
    # M=32 variant frozen and target roughly two weighted queries per active
    # region at B512 (weighted=128) and B1024 (weighted=256), respectively.
    VariantSpec(
        name="Hybrid-M64-raw-u0.75",
        uniform_fraction=0.75,
        max_active_regions=64,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-M128-raw-u0.75",
        uniform_fraction=0.75,
        max_active_regions=128,
        stage_quality_normalization="raw",
    ),
    # Phase 23B diagnostic only: at B4096 the nominal weighted budget is 1024,
    # so M=512 targets roughly two weighted queries per active region.  Keep the
    # frozen M=32 variant above as the primary method; this variant exists to test
    # whether high-budget capacity saturation/concentration explains its curve.
    VariantSpec(
        name="Hybrid-M512-raw-u0.75",
        uniform_fraction=0.75,
        max_active_regions=512,
        stage_quality_normalization="raw",
    ),
    VariantSpec(
        name="Hybrid-M32-rank_percentile",
        uniform_fraction=0.5,
        max_active_regions=32,
        stage_quality_normalization="rank_percentile",
    ),
    VariantSpec(
        name="Hybrid-M32-rank_percentile-u0.75",
        uniform_fraction=0.75,
        max_active_regions=32,
        stage_quality_normalization="rank_percentile",
    ),
]



@dataclass(frozen=True)
class PrebudgetResult:
    regions: list
    pools: list[RegionCandidatePool]
    img_shape: tuple[int, int]
    pipeline_diagnostic: dict

def run_pipeline(
    image_path: str,
    response_operator: ResponseOperator = ResponseOperator.SWT_HAAR_L3,
):
    level_data = MultiScaleResponseBuilder(
        MultiScaleResponseConfig(operator=response_operator)
    ).build(image_path)

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods.QUANTILE))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods.ISOLATED_ONLY))
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())
    filter_builder = ComponentFilterBuilder(ComponentFilterConfig())

    level_results = {}
    threshold_diagnostics = {}
    morphology_diagnostics = {}
    component_filter_diagnostics = {}
    for level in sorted(level_data.keys()):
        m_tilde = level_data[level].normalized_response
        binary_map, threshold_diagnostic = threshold_builder.build(m_tilde, level)
        cleaned_map, morphology_diagnostic = morphology_builder.build(binary_map, level)
        cc_result = cc_builder.build(cleaned_map, m_tilde, level)
        filtered_result, filter_diagnostic = filter_builder.build(cc_result)
        level_results[level] = filtered_result
        threshold_diagnostics[str(level)] = vars(threshold_diagnostic)
        morphology_diagnostics[str(level)] = vars(morphology_diagnostic)
        component_filter_diagnostics[str(level)] = {
            **vars(filter_diagnostic),
            "raw_cc_count": int(cc_result.num_components),
            "filtered_cc_count": int(filtered_result.num_components),
        }

    assoc = CrossScaleAssociationBuilder(AssociationConfig()).build(level_results)
    img_shape = level_data[sorted(level_data.keys())[0]].normalized_response.shape

    sr_result = SamplingRegionBuilder(SamplingRegionConfig()).build(
        level_results,
        assoc,
        img_shape,
    )

    pipeline_diagnostic = {
        "response": response_diagnostics_as_dict(level_data, response_operator),
        "threshold": threshold_diagnostics,
        "morphology": morphology_diagnostics,
        "component_filter": component_filter_diagnostics,
        "association": vars(assoc.diagnostic),
        "sampling_region": vars(sr_result.diagnostic),
    }

    return sr_result.regions, img_shape, pipeline_diagnostic

def build_pools_once(
    image_path: str,
    response_operator: ResponseOperator = ResponseOperator.SWT_HAAR_L3,
) -> PrebudgetResult:
    """As Budget Controller's input is `ReggionCandidatePool`, we need to build pool in this function."""
    regions, img_shape, pipeline_diagnostic = run_pipeline(
        image_path,
        response_operator=response_operator,
    )

    h1 = H1InteriorCandidateBuilder(H1Config()).build(regions, img_shape)
    h2 = H2BoundaryOffsetCandidateBuilder(H2Config()).build(regions, img_shape)
    h3 = H3RegionGridCandidateBuilder(H3Config()).build(regions)

    score_result = RegionScoreBuilder(RegionScoreConfig()).build(
        regions,
        h1.diagnostics,
    )

    jitter_builder = JitterBuilder(JitterConfig())

    pools = build_region_candidate_pools(
        regions,
        h1,
        h2,
        h3,
        jitter_builder,
        score_result.as_dict(),
        img_shape,
    )

    # Precompute alternative H2 coordinates once per image. Original pool
    # coordinates remain untouched, so baseline and intervention variants use
    # an identical candidate universe and differ only at materialization time.
    pools, interiorization_diagnostic = annotate_interiorization_options(
        pools,
        regions,
    )
    pools, redundancy_diagnostic = annotate_redundancy_options(pools, regions)

    pipeline_diagnostic["candidates"] = {
        "H1": int(len(h1.candidates)),
        "H2": int(len(h2.candidates)),
        "H3": int(len(h3.candidates)),
        "jittered_pool_total": int(sum(len(pool.candidates) for pool in pools)),
        "region_pool_count": int(len(pools)),
    }
    pipeline_diagnostic["interiorization_precompute"] = interiorization_diagnostic
    pipeline_diagnostic["redundancy_precompute"] = redundancy_diagnostic

    return PrebudgetResult(
        regions=regions,
        pools=pools,
        img_shape=img_shape,
        pipeline_diagnostic=pipeline_diagnostic,
    )

def get_variants() -> list[VariantSpec]:
    # for variant in VARIANTS:
    #     budget_config = BudgetConfig(
    #         total_budget=variant.total_budget,
    #         uniform_fraction=variant.uniform_fraction,
    #         max_active_regions=variant.max_active_regions,
    #     )

    #     qd_config = QualityDiversityConfig(
    #         stage_quality_normalization=StageQualityNormalization(
    #             variant.stage_quality_normalization
    #         )
    #     )

    #     controller = BudgetController(
    #         budget_config=budget_config,
    #         quality_diversity_config=qd_config,
    #         uniform_config=UniformBranchConfig(),
    #     )
    return VARIANTS

def is_dense_grid_variant(variant: VariantSpec) -> bool:
    return variant.name == "DenseGrid-128"


def is_fft_energy_variant(variant: VariantSpec) -> bool:
    return bool(variant.fft_energy_baseline)


def read_image_shape(image_path: str) -> tuple[int, int]:
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")
    h, w = image.shape[:2]
    return h, w


def build_dense_grid_queries(img_shape: tuple[int, int], total_budget: int) -> list[FinalQuery]:
    """Build a pure image-space dense grid baseline with exactly total_budget points.

    For the default 128 budget this uses a 16×8 grid. For other budgets, it
    chooses a near-aspect-ratio rectangular grid and deterministically truncates
    to total_budget if the rectangle has a few extra cells.

    Coordinates follow the SAM point convention used everywhere in this file:
      x = image width/column axis, y = image height/row axis.
    """
    h, w = img_shape
    if total_budget <= 0:
        return []

    if total_budget == 128:
        nx, ny = 16, 8
    else:
        aspect = w / max(h, 1)
        ny = max(1, int(round(np.sqrt(total_budget / max(aspect, 1e-6)))))
        nx = max(1, int(np.ceil(total_budget / ny)))

    xs = np.linspace(0.5 * w / nx, w - 0.5 * w / nx, nx, dtype=np.float32)
    ys = np.linspace(0.5 * h / ny, h - 0.5 * h / ny, ny, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])[:total_budget]

    metadata = {
        "baseline": "dense_grid",
        "grid_nx": int(nx),
        "grid_ny": int(ny),
        "total_budget": int(total_budget),
        "point_order": "row-major meshgrid over image-space cell centers",
    }
    return [
        FinalQuery(
            x=float(x),
            y=float(y),
            source="dense_grid",
            region_id=None,
            quality=0.0,
            source_stage=None,
            metadata=metadata,
        )
        for x, y in points
    ]


def make_dense_grid_diagnostic(total_budget: int, final_count: int) -> BudgetAllocationDiagnostic:
    """Diagnostic placeholder for a baseline that bypasses BudgetController."""
    return BudgetAllocationDiagnostic(
        total_budget=int(total_budget),
        weighted_budget=0,
        uniform_budget=int(total_budget),
        region_quota={},
        starved_regions=[],
        capacity_capped_regions=[],
        redistributed_count=0,
        active_region_count=0,
        inactive_due_to_max_active_regions=[],
        uniform_candidates_generated=int(final_count),
        uniform_candidates_selected=int(final_count),
        weighted_internal_dedup_removed_count=0,
        dedup_removed_count=0,
        uniform_backfill_count=0,
        region_backfill_count=0,
        backfill_count=0,
        final_shortfall=max(0, int(total_budget) - int(final_count)),
    )


def load_sam_model(checkpoint_path) -> SAM:
    # 전체 실행에서 딱 1번만 호출. 루프 안에서 재생성 금지.
    model = SAM(checkpoint_path)

    return model



def allocate_queries(pools: list[RegionCandidatePool],img_shape: tuple[int, int],variant: VariantSpec,) -> tuple[list[FinalQuery], BudgetAllocationDiagnostic]:
    """
    여기서 points를 만들면 안됨. final_queries, diagnostic을 반환하는 것이 목표.
    point 변환은 그 다음 단계

    실제 BudgetConfig, QualityDiversityConfig, UniformBranchConfig, BudgetController 생성이 필요
    """
    budget_config = BudgetConfig(
        total_budget=variant.total_budget,
        uniform_fraction=variant.uniform_fraction,
        max_active_regions=variant.max_active_regions,
    )

    qd_config = QualityDiversityConfig(
        stage_quality_normalization=StageQualityNormalization(
            variant.stage_quality_normalization
        ),
        global_diversity_across_regions=variant.global_candidate_diversity,
    )

    controller = BudgetController(
        budget_config=budget_config,
        quality_diversity_config=qd_config,
        uniform_config=UniformBranchConfig(),
    )

    # Selection always sees original shared coordinates.  Interiorization is
    # applied only after selection so diversity scoring cannot change candidate
    # identity between paired variants.
    effective_pools = materialize_redundancy_policy(
        pools,
        variant.redundancy_policy,
    )
    if variant.disabled_stages:
        disabled = set(variant.disabled_stages)
        effective_pools = [
            replace(
                pool,
                candidates=[
                    candidate
                    for candidate in pool.candidates
                    if candidate.source_stage not in disabled
                ],
            )
            for pool in effective_pools
        ]

    final_queries, diagnostic = controller.allocate(effective_pools, img_shape)
    final_queries, _ = enforce_minimum_h2_queries(
        final_queries,
        effective_pools,
        minimum_h2=variant.minimum_h2_queries,
        dedup_radius_px=budget_config.global_dedup_radius_px,
    )
    final_queries = materialize_selected_interiorization(
        final_queries,
        variant.interiorization_policy,
    )

    return final_queries, diagnostic


def allocate_fft_energy_queries(
    image_path: str,
    img_shape: tuple[int, int],
    variant: VariantSpec,
) -> tuple[list[FinalQuery], BudgetAllocationDiagnostic, dict]:
    """Allocate an FFT weighted branch under the frozen shared controller.

    For B=512/u=0.9375 this constructs exactly 32 FFT candidates. The existing
    controller then creates the same 480-point uniform safety branch used by
    WGSM and enforces the exact total-budget invariant.
    """
    if not is_fft_energy_variant(variant):
        raise ValueError(f"Not an FFT-energy variant: {variant.name}")

    return allocate_fft_hybrid_queries(
        image_path=image_path,
        img_shape=img_shape,
        total_budget=variant.total_budget,
        uniform_fraction=variant.uniform_fraction,
    )


def final_queries_to_points(final_queries: list[FinalQuery], img_shape: tuple[int, int]) -> np.ndarray:
    h, w = img_shape
    points = np.array([[q.x, q.y] for q in final_queries], dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {points.shape}")

    if not np.all((0 <= points[:, 0]) & (points[:, 0] < w)):
        raise ValueError("Some x coordinates are out of image bounds.")

    if not np.all((0 <= points[:, 1]) & (points[:, 1] < h)):
        raise ValueError("Some y coordinates are out of image bounds.")

    return points

def extract_scores(result, expected_count: int) -> np.ndarray | None:
    if getattr(result, "boxes", None) is not None:
        conf = getattr(result.boxes, "conf", None)
        if conf is not None:
            if hasattr(conf, "detach"):
                scores = conf.detach().cpu().numpy()
            else:
                scores = np.asarray(conf)

            scores = scores.astype(np.float32)
            if scores.shape[0] == expected_count:
                return scores

    return None

def run_sam_predict(model, image_path: str, points: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray], float]:
    # model.predict(source=image_path, points=points.tolist())
    # result.masks.data 추출
    # numpy mask array 변환
    # SAM runtime 측정

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), we got {points.shape}")

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.time()
    results = model.predict(image_path, points=points.tolist(), conf=0.0, verbose=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.time()
    sam_time = end_time - start_time

    if not results:
        raise RuntimeError("SAM returned empty results.")

    # ultralytics predict()는 이미지당 결과 1개를 담은 list를 반환한다 -- 리스트 자체에는
    # .masks 속성이 없으므로 반드시 results[0]을 거쳐야 한다 (Phase 1에서 확인된 API 형태).
    result = results[0]
    if result.masks is None:
        raise RuntimeError("SAM returned result masks=None")

    masks = result.masks.data

    if hasattr(masks, "detach"):
        masks = masks.detach().cpu().numpy()
    else:
        masks = np.asarray(masks)

    scores = extract_scores(result, expected_count = masks.shape[0])

    return masks, scores, sam_time

def count_sources(final_queries: list[FinalQuery]) -> dict[str, int]:
    counts = {
        "weighted": 0,
        "uniform": 0,
        "backfill": 0,
    }

    for q in final_queries:
        source = q.source
        if source not in counts:
            counts[source] = 0
        counts[source] += 1

    return counts

def count_jitter_seed_copy(final_queries: list[FinalQuery]) -> dict[str, int]:
    counts = {
        "jit_seed": 0,
        "jit_copy": 0,
        "jit_unknown": 0,
    }

    for q in final_queries:
        metadata = q.metadata or {}
        jitter_info = metadata.get("jitter")

        if not jitter_info:
            continue

        is_seed = jitter_info.get("is_seed")

        if is_seed is True:
            counts["jit_seed"] += 1
        elif is_seed is False:
            counts["jit_copy"] += 1
        else:
            counts["jit_unknown"] += 1

    return counts

def count_source_stages(final_queries: list[FinalQuery]) -> dict[str, int]:
    counts = {
        "H1": 0,
        "H2": 0,
        "H3": 0,
    }

    for q in final_queries:
        stage = q.source_stage
        if stage is None:
            continue
        if stage not in counts:
            counts[stage] = 0
        counts[stage] += 1

    return counts


def make_json_safe(value):
    """Convert numpy/scalar/container values into JSON-serializable Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    return value


def serialize_final_queries(final_queries: list[FinalQuery]) -> list[dict]:
    """
    Save per-query provenance in the exact same order as points/masks/scores.

    Contract:
      final_queries[i] <-> masks.npz points[i] <-> masks[i] <-> scores[i]

    PostprocessResult.kept_indices and GT-hit pred indices are therefore direct
    indices into this list.
    """
    rows = []
    for i, q in enumerate(final_queries):
        rows.append(
            {
                "query_index": int(i),
                "x": float(q.x),
                "y": float(q.y),
                "source": q.source,
                "source_stage": q.source_stage,
                "region_id": q.region_id,
                "quality": None if q.quality is None else float(q.quality),
                "metadata": make_json_safe(q.metadata or {}),
            }
        )
    return rows


def count_duplicate_mask_pairs(
    masks_bool: np.ndarray,
    iou_thresh: float = 0.98,
) -> int:
    # Reporting-only O(N^2 * H * W) statistic.  The actual masks and all
    # downstream proposal filtering are unchanged when this is skipped.
    if os.environ.get("WGSM_SKIP_DUP_PAIR_DIAGNOSTIC", "0") == "1":
        return -1
    n = masks_bool.shape[0]
    if n <= 1:
        return 0

    flat = masks_bool.reshape(n, -1).astype(bool)
    areas = flat.sum(axis=1)

    duplicate_pairs = 0

    for i in range(n):
        if areas[i] == 0:
            continue
        for j in range(i + 1, n):
            if areas[j] == 0:
                continue

            inter = np.logical_and(flat[i], flat[j]).sum()
            union = areas[i] + areas[j] - inter

            if union == 0:
                continue

            iou = inter / union
            if iou > iou_thresh:
                duplicate_pairs += 1

    return duplicate_pairs


def validate_sam_outputs(
    final_queries: list[FinalQuery],
    points: np.ndarray,
    masks: np.ndarray,
    img_shape: tuple[int, int],
) -> dict:
    h, w = img_shape
    n_queries = len(final_queries)

    report = {
        "ok": True,
        "errors": [],
        "warnings": [],
        "final_query_count": int(n_queries),
        "points_sent": int(points.shape[0]) if points.ndim >= 1 else 0,
        "masks_returned": int(masks.shape[0]) if masks.ndim >= 1 else 0,
        "image_h": int(h),
        "image_w": int(w),
    }

    # 1. points shape
    if points.ndim != 2 or points.shape[1] != 2:
        report["ok"] = False
        report["errors"].append(f"points shape must be (N,2), got {points.shape}")
        return report

    # 2. query count vs point count
    if points.shape[0] != n_queries:
        report["ok"] = False
        report["errors"].append(
            f"points_sent={points.shape[0]} != final_query_count={n_queries}"
        )

    # 3. point in-bounds
    x = points[:, 0]
    y = points[:, 1]

    in_bounds = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    report["in_bounds_count"] = int(in_bounds.sum())
    report["out_of_bounds_count"] = int((~in_bounds).sum())

    if not np.all(in_bounds):
        report["ok"] = False
        report["errors"].append(
            f"{report['out_of_bounds_count']} points are out of image bounds"
        )

    # 4. masks shape
    if masks is None:
        report["ok"] = False
        report["errors"].append("masks is None")
        return report

    if masks.ndim != 3:
        report["ok"] = False
        report["errors"].append(f"masks must have shape (N,H,W), got {masks.shape}")
        return report

    report["mask_h"] = int(masks.shape[-2])
    report["mask_w"] = int(masks.shape[-1])

    if masks.shape[0] != points.shape[0]:
        report["ok"] = False
        report["errors"].append(
            f"masks_returned={masks.shape[0]} != points_sent={points.shape[0]}"
        )

    if masks.shape[-2:] != (h, w):
        report["ok"] = False
        report["errors"].append(
            f"mask shape {masks.shape[-2:]} != image shape {(h, w)}"
        )

    # 5. mask binary/area stats
    masks_bool = masks > 0.5
    areas = masks_bool.reshape(masks_bool.shape[0], -1).sum(axis=1)

    report["empty_mask_count"] = int(np.sum(areas == 0))
    report["min_mask_area"] = int(areas.min()) if len(areas) else 0
    report["max_mask_area"] = int(areas.max()) if len(areas) else 0
    report["mean_mask_area"] = float(areas.mean()) if len(areas) else 0.0

    image_area = h * w
    too_large = areas > image_area * 0.95
    too_small = areas < 4

    report["too_large_mask_count"] = int(too_large.sum())
    report["too_small_mask_count"] = int(too_small.sum())

    if report["empty_mask_count"] > 0:
        report["warnings"].append(
            f"{report['empty_mask_count']} masks are empty"
        )

    if report["too_large_mask_count"] > 0:
        report["warnings"].append(
            f"{report['too_large_mask_count']} masks cover >95% of the image"
        )

    if report["too_small_mask_count"] > 0:
        report["warnings"].append(
            f"{report['too_small_mask_count']} masks have area < 4 px"
        )

    # 6. duplicate rough check
    duplicate_count = count_duplicate_mask_pairs(masks_bool, iou_thresh=0.98)
    report["duplicate_iou_098_count"] = int(duplicate_count)

    return report

def save_outputs(out_dir: str, smoke_report: dict) -> None:
    """smoke_report.json 저장. mask/overlay 파일 저장은 아직 미결정(E번 항목) -- 지금은
    validate_sam_outputs()의 report + 진단 정보만 남긴다."""
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "smoke_report.json"), "w", encoding="utf-8") as f:
        json.dump(smoke_report, f, ensure_ascii=False, indent=2)

def write_summary_csv(summary_rows: list[dict], out_path: str) -> None:
    if not summary_rows:
        return

    # 첫 row 기준으로만 fieldnames를 뽑으면, pipeline_failed(필드 적음) 다음에 ok(필드 많음)
    # row가 오는 경우 DictWriter가 "필드 초과" 에러를 낸다. 전체 row를 훑어서 등장한 모든
    # key의 합집합(첫 등장 순서 유지)을 fieldnames로 쓴다.
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in summary_rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(summary_rows)

def render_points_overlay(image_path: str, final_queries: list[FinalQuery], out_path: str) -> None:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)

    colors = {
        "weighted": (255, 255, 0),   # cyan in BGR
        "uniform": (0, 255, 255),    # yellow in BGR
        "backfill": (255, 0, 255),   # magenta in BGR
    }

    overlay = img_bgr.copy()
    for q in final_queries:
        color = colors.get(q.source, (255, 255, 255))
        cv2.circle(
            overlay,
            (int(round(q.x)), int(round(q.y))),
            3,
            color,
            -1,
            lineType=cv2.LINE_AA,
        )

    cv2.imwrite(out_path, overlay)

def render_mask_union_overlay(
    image_path: str,
    masks: np.ndarray,
    final_queries: list[FinalQuery],
    out_path: str,
    alpha: float = 0.45,
) -> None:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)

    masks_bool = masks > 0.5
    union = np.any(masks_bool, axis=0)

    overlay = img_bgr.copy()
    green = np.array([0, 255, 0], dtype=np.uint8)
    overlay[union] = (
        (1 - alpha) * overlay[union] + alpha * green
    ).astype(np.uint8)

    # point도 같이 표시
    for q in final_queries:
        cv2.circle(
            overlay,
            (int(round(q.x)), int(round(q.y))),
            2,
            (0, 0, 255),
            -1,
            lineType=cv2.LINE_AA,
        )

    cv2.imwrite(out_path, overlay)

def resolve_run_output_dir(base_output_dir: str, run_name: Optional[str], no_run_subdir: bool) -> str:
    """Return a run-scoped output dir so repeated executions do not overwrite summary.csv.

    Existing variant folders can still be refreshed intentionally with --no-run-subdir, but the default
    is a timestamped run directory because summary.csv represents one execution, not the whole archive.
    """
    if no_run_subdir:
        return base_output_dir
    if run_name is None:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    return os.path.join(base_output_dir, run_name)

def save_mask_npz(out_dir: str, masks: np.ndarray, points: np.ndarray, scores: np.ndarray) -> None:
    """
    Save raw SAM masks and point coordinates for postprocess experiment.

    scores가 없거나 masks와 개수가 안 맞으면 조용히 빈 배열로 저장하지 않고 즉시 실패시킨다 --
    그렇게 저장된 masks.npz는 나중에 postprocess.py에서 "masks/scores count mismatch"로
    뒤늦게, 원인 파악이 어렵게 터진다.
    """
    if scores is None or scores.shape[0] != masks.shape[0]:
        got = "None" if scores is None else str(scores.shape[0])
        raise ValueError(
            f"save_mask_npz requires scores aligned with masks "
            f"(masks={masks.shape[0]}, scores={got})"
        )

    os.makedirs(out_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(out_dir, "masks.npz"),
        masks=(masks > 0.5).astype(np.bool_),
        points=points.astype(np.float32),
        scores=scores.astype(np.float32),
    )

def summarize_scores(scores: np.ndarray | None) -> dict:
    if scores is None:
        return {
            "scores_available": False,
            "score_count": 0,
            "score_min": "",
            "score_max": "",
            "score_mean": "",
            "score_median": "",
            "score_below_025_count": "",
        }

    scores = np.asarray(scores, dtype=np.float32)
    return {
        "scores_available": True,
        "score_count": int(scores.shape[0]),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "score_median": float(np.median(scores)),
        "score_below_025_count": int(np.sum(scores <= 0.25)),
    }

def main():
    args = parse_args()
    response_operator = ResponseOperator(args.response_operator)

    checkpoint = args.checkpoint or args.model or CHECKPOINT
    if not os.path.isabs(checkpoint):
        checkpoint = os.path.join(_JUNGMIN_ROOT, checkpoint)

    model = load_sam_model(checkpoint)

    img_dir = args.img_dir
    images = [
        f for f in sorted(os.listdir(img_dir))
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]
    if args.max_images is not None:
        images = images[: args.max_images]

    requested_variants = None
    if args.variants and args.variants.lower() != "all":
        requested_variants = {name.strip() for name in args.variants.split(",")}

        # 오타난 variant 이름이 섞여 있어도 나머지가 매칭되면 조용히 무시되던 문제 -- 요청한
        # 이름 중 실제로 존재하지 않는 게 하나라도 있으면 즉시 에러로 알린다.
        known_names = {v.name for v in get_variants()}
        unknown = requested_variants - known_names
        if unknown:
            raise ValueError(
                f"Unknown variant name(s) in --variants: {sorted(unknown)}. "
                f"Known variants: {sorted(known_names)}"
            )

    variants = [
        v for v in get_variants()
        if requested_variants is None or v.name in requested_variants
    ]

    if not variants:
        raise ValueError(f"No variants selected from args.variants={args.variants!r}")

    bypass_wgsm_pipeline = all(
        is_dense_grid_variant(v)
        or is_fft_energy_variant(v)
        or v.name == "UniformOnly-128"
        for v in variants
    )

    output_dir = resolve_run_output_dir(args.output_dir, args.run_name, args.no_run_subdir)
    os.makedirs(output_dir, exist_ok=True)
    summary_csv_path = os.path.join(output_dir, "summary.csv")

    summary_rows = []

    total_images = len(images)
    for image_idx, image in enumerate(images, start=1):
        image_path = os.path.join(img_dir, image)
        image_stem = os.path.splitext(image)[0]
        image_start = time.time()
        image_sam_sec = 0.0
        image_ok_count = 0
        image_failed_count = 0

        print(f"[{image_idx:03d}/{total_images:03d}] {image}", flush=True)

        pipeline_start = time.time()
        try:
            if bypass_wgsm_pipeline:
                prebudget = PrebudgetResult(
                    regions=[],
                    pools=[],
                    img_shape=read_image_shape(image_path),
                    pipeline_diagnostic={
                        "response": {
                            "operator": "bypassed_non_wgsm_variants",
                            "reason": (
                                "Selected variants use only image-space dense/uniform or "
                                "FFT-energy prompts and do not require the WGSM response pipeline"
                            ),
                        }
                    },
                )
            else:
                prebudget = build_pools_once(
                    image_path,
                    response_operator=response_operator,
                )
            pipeline_sec = time.time() - pipeline_start
        except Exception as e:
            pipeline_sec = time.time() - pipeline_start
            for variant in variants:
                summary_rows.append({
                    "image": image,
                    "variant": variant.name,
                    "response_operator": response_operator.value,
                    "status": "pipeline_failed",
                    "error": repr(e),
                    "pipeline_sec": pipeline_sec,
                })
            image_sec = time.time() - image_start
            print(
                f"[{image_idx:03d}/{total_images:03d}] pipeline_failed | "
                f"total={image_sec:.2f}s | pipeline={pipeline_sec:.2f}s | error={e!r}",
                flush=True,
            )
            continue

        for variant in variants:
            variant = replace(variant, total_budget=args.total_budget)
            variant_out_dir = os.path.join(output_dir, variant.name, image_stem)
            os.makedirs(variant_out_dir, exist_ok=True)

            allocate_sec = 0.0
            sam_time = 0.0
            # try 블록 안 어디서 실패하든(scores 계산 전이라도) except에서 참조 가능하도록
            # variant마다 매번 초기화한다 -- loop 시작 전에 한 번만 두면 이전 variant의
            # score_stats가 이번 variant의 실패 원인과 무관하게 재사용되어 버린다.
            score_stats = summarize_scores(None)
            fft_diagnostic = None

            try:
                allocate_start = time.time()
                if is_dense_grid_variant(variant):
                    final_queries = build_dense_grid_queries(
                        prebudget.img_shape,
                        total_budget=variant.total_budget,
                    )
                    diagnostic = make_dense_grid_diagnostic(
                        total_budget=variant.total_budget,
                        final_count=len(final_queries),
                    )
                elif is_fft_energy_variant(variant):
                    final_queries, diagnostic, fft_diagnostic = allocate_fft_energy_queries(
                        image_path,
                        prebudget.img_shape,
                        variant,
                    )
                else:
                    final_queries, diagnostic = allocate_queries(
                        prebudget.pools,
                        prebudget.img_shape,
                        variant,
                    )
                allocate_sec = time.time() - allocate_start

                points = final_queries_to_points(final_queries, prebudget.img_shape)
                masks, scores, sam_time = run_sam_predict(model, image_path, points)
                image_sam_sec += sam_time

                report = validate_sam_outputs(
                    final_queries=final_queries,
                    points=points,
                    masks=masks,
                    img_shape=prebudget.img_shape,
                )

                render_points_overlay(
                    image_path=image_path,
                    final_queries=final_queries,
                    out_path=os.path.join(variant_out_dir, "points_overlay.png"),
                )

                render_mask_union_overlay(
                    image_path=image_path,
                    masks=masks,
                    final_queries=final_queries,
                    out_path=os.path.join(variant_out_dir, "mask_union_overlay.png"),
                )
                if args.save_masks:
                    save_mask_npz(out_dir=variant_out_dir, masks=masks, points=points, scores=scores)

                source_counts = count_sources(final_queries)
                stage_counts = count_source_stages(final_queries)
                jitter_counts = count_jitter_seed_copy(final_queries)
                interiorization_counts = summarize_selected_interiorization(final_queries)
                redundancy_counts = summarize_selected_redundancy(final_queries)

                smoke_report = {
                    "image": image,
                    "image_path": image_path,
                    "variant": {
                        "name": variant.name,
                        "total_budget": variant.total_budget,
                        "uniform_fraction": variant.uniform_fraction,
                        "max_active_regions": variant.max_active_regions,
                        "stage_quality_normalization": variant.stage_quality_normalization,
                        "disabled_stages": list(variant.disabled_stages),
                        "interiorization_policy": variant.interiorization_policy,
                        "minimum_h2_queries": variant.minimum_h2_queries,
                        "redundancy_policy": variant.redundancy_policy,
                        "global_candidate_diversity": variant.global_candidate_diversity,
                        "fft_energy_baseline": variant.fft_energy_baseline,
                    },
                    "checkpoint": checkpoint,
                    "response_operator": response_operator.value,
                    "img_shape": list(prebudget.img_shape),
                    "pipeline_diagnostic": make_json_safe(prebudget.pipeline_diagnostic),
                    "diagnostic": diagnostic.__dict__,
                    "validation": report,
                    "timings": {
                        "pipeline_sec": pipeline_sec,
                        "allocate_sec": allocate_sec,
                        "sam_sec": sam_time,
                    },
                    "source_counts": source_counts,
                    "stage_counts": stage_counts,
                    "jitter_counts": jitter_counts,
                    "interiorization": interiorization_counts,
                    "redundancy_allocation": redundancy_counts,
                    "fft_energy": fft_diagnostic,
                    "query_order_contract": (
                        "final_queries[i] corresponds to masks.npz points[i], "
                        "masks[i], and scores[i] before postprocess; "
                        "PostprocessResult.kept_indices are indices into this list."
                    ),
                    "final_queries": serialize_final_queries(final_queries),
                    "artifacts": {
                        "points_overlay": "points_overlay.png",
                        "mask_union_overlay": "mask_union_overlay.png",
                        "masks_npz": "masks.npz" if args.save_masks else None
                    },
                }

                save_outputs(variant_out_dir, smoke_report)

                score_stats = summarize_scores(scores)

                summary_row = {
                    "image": image,
                    "variant": variant.name,
                    "response_operator": response_operator.value,
                    "status": "ok" if report["ok"] else "validation_failed",
                    "error": "; ".join(report["errors"]),
                    "final_query_count": len(final_queries),
                    "points_sent": int(points.shape[0]),
                    "masks_returned": int(masks.shape[0]),
                    "mask_shape": str(tuple(masks.shape)),
                    "image_h": report.get("image_h", ""),
                    "image_w": report.get("image_w", ""),
                    "in_bounds_count": report.get("in_bounds_count", 0),
                    "out_of_bounds_count": report.get("out_of_bounds_count", 0),
                    "empty_mask_count": report.get("empty_mask_count", 0),
                    "too_large_mask_count": report.get("too_large_mask_count", 0),
                    "too_small_mask_count": report.get("too_small_mask_count", 0),
                    "duplicate_iou_098_count": report.get("duplicate_iou_098_count", 0),
                    "weighted_count": source_counts.get("weighted", 0),
                    "uniform_count": source_counts.get("uniform", 0),
                    "backfill_count": source_counts.get("backfill", 0),
                    "dense_grid_count": source_counts.get("dense_grid", 0),
                    "H1": stage_counts.get("H1", 0),
                    "H2": stage_counts.get("H2", 0),
                    "H3": stage_counts.get("H3", 0),
                    "FFT": stage_counts.get("FFT", 0),
                    "jit_seed": jitter_counts.get("jit_seed", 0),
                    "jit_copy": jitter_counts.get("jit_copy", 0),
                    "interiorized_selected_count": interiorization_counts.get("selected_candidate_count", 0),
                    "interiorized_moved_count": interiorization_counts.get("selected_moved_count", 0),
                    "interiorized_mean_shift_px": interiorization_counts.get("selected_mean_shift_px", 0.0),
                    "interiorized_mean_depth_before_px": interiorization_counts.get("selected_mean_depth_before_px", 0.0),
                    "interiorized_mean_depth_after_px": interiorization_counts.get("selected_mean_depth_after_px", 0.0),
                    "minimum_h2_target": variant.minimum_h2_queries,
                    "minimum_h2_forced_count": sum(
                        bool((query.metadata or {}).get("h2_min_forced", False))
                        for query in final_queries
                    ),
                    "redundancy_selected_query_count": redundancy_counts.get("selected_query_count", 0),
                    "redundancy_penalized_selected_query_count": redundancy_counts.get("penalized_selected_query_count", 0),
                    "redundancy_selected_region_count": redundancy_counts.get("selected_region_count", 0),
                    "redundancy_mean_selected_score_factor": redundancy_counts.get("mean_selected_score_factor", 1.0),
                    "global_diversity_selected_count": sum(
                        "global_candidate_diversity" in (query.metadata or {})
                        for query in final_queries
                    ),
                    "global_diversity_mean_nearest_prior_px": float(np.mean([
                        query.metadata["global_candidate_diversity"]["nearest_prior_weighted_px"]
                        for query in final_queries
                        if (query.metadata or {}).get("global_candidate_diversity", {}).get("nearest_prior_weighted_px") is not None
                    ])) if any(
                        (query.metadata or {}).get("global_candidate_diversity", {}).get("nearest_prior_weighted_px") is not None
                        for query in final_queries
                    ) else 0.0,
                    "fft_requested_candidates": (
                        fft_diagnostic.get("requested_candidates", 0)
                        if fft_diagnostic else 0
                    ),
                    "fft_selected_candidates": (
                        fft_diagnostic.get("selected_candidates", 0)
                        if fft_diagnostic else 0
                    ),
                    "fft_energy_p95": (
                        fft_diagnostic.get("energy_p95", 0.0)
                        if fft_diagnostic else 0.0
                    ),
                    "pipeline_sec": pipeline_sec,
                    "allocate_sec": allocate_sec,
                    "sam_sec": sam_time,
                }
                candidate_diag = prebudget.pipeline_diagnostic.get("candidates", {})
                sampling_diag = prebudget.pipeline_diagnostic.get("sampling_region", {})
                summary_row.update({
                    "pipeline_region_count": sampling_diag.get("output_region_count", ""),
                    "pipeline_H1_candidate_count": candidate_diag.get("H1", ""),
                    "pipeline_H2_candidate_count": candidate_diag.get("H2", ""),
                    "pipeline_H3_candidate_count": candidate_diag.get("H3", ""),
                    "pipeline_jittered_pool_total": candidate_diag.get("jittered_pool_total", ""),
                })
                summary_row.update(score_stats)

            except Exception as e:
                summary_row = {
                    "image": image,
                    "variant": variant.name,
                    "response_operator": response_operator.value,
                    "status": "failed",
                    "error": repr(e),
                    "pipeline_sec": pipeline_sec,
                    "allocate_sec": allocate_sec,
                    "sam_sec": sam_time,
                }
                summary_row.update(score_stats)

            summary_rows.append(summary_row)
            if summary_row["status"] == "ok":
                image_ok_count += 1
            else:
                image_failed_count += 1
            write_summary_csv(summary_rows, summary_csv_path)

        image_sec = time.time() - image_start
        print(
            f"[{image_idx:03d}/{total_images:03d}] done | "
            f"ok={image_ok_count}/{len(variants)} | failed={image_failed_count} | "
            f"total={image_sec:.2f}s | pipeline={pipeline_sec:.2f}s | sam={image_sam_sec:.2f}s",
            flush=True,
        )

    write_summary_csv(summary_rows, summary_csv_path)
    print(f"\nSaved summary: {summary_csv_path}")

if __name__ == "__main__":
    main()
