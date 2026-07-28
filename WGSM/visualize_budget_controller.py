"""Budget Controller(`allocate()`) 최종 결과 시각화 스크립트.

파이프라인 전체(SWT -> ... -> H1/H2/H3 -> Jitter -> Region Score -> Base Pool 조립
-> Budget Controller)를 끝까지 돌려서, 최종 SAM query point(`FinalQuery`, 정확히
total_budget개)를 source(weighted/uniform/backfill)별로 색칠해서 이미지 위에 흩뿌려 보여준다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_budget_controller.py --image /mnt/nvme1/Jungmin/data/val2017/000000000139.jpg
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨

_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

_ROOT_DIR = _WGSM_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from SWT import SWT_generator
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods
from CC import ConnectedComponentBuilder, ConnectedComponentConfig, ComponentFilterBuilder, ComponentFilterConfig
from conservative_crossScale_association import CrossScaleAssociationBuilder, AssociationConfig
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig
from H1 import H1InteriorCandidateBuilder, H1Config
from H2 import H2BoundaryOffsetCandidateBuilder, H2Config
from H3 import H3RegionGridCandidateBuilder, H3Config
from Jitter import JitterBuilder, JitterConfig
from Region_score import RegionScoreBuilder, RegionScoreConfig
from main_execution import build_region_candidate_pools
from budget_controller import (
    BudgetController, BudgetConfig, QualityDiversityConfig, UniformBranchConfig,
    BudgetAllocationDiagnostic, StageQualityNormalization,
)

SOURCE_COLORS = {"weighted": "cyan", "uniform": "yellow", "backfill": "magenta"}
DATA_DIR = Path("/mnt/nvme1/Jungmin/data/val2017")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", nargs="+", default=[
        "000000000139.jpg", "000000000285.jpg", "000000000632.jpg",
        "000000000724.jpg", "000000000776.jpg",
    ])
    p.add_argument("--total-budget", type=int, default=128)
    p.add_argument("--uniform-fraction", type=float, default=0.5,
                    help="BudgetConfig.uniform_fraction (lambda). 0.0=WeightedOnly, 1.0=UniformOnly.")
    p.add_argument("--max-active-regions", type=int, default=None,
                    help="BudgetConfig.max_active_regions (M). None = 현재 기본 동작(Hybrid-TopKRegion).")
    p.add_argument("--stage-quality-normalization", default="raw",
                    choices=["raw", "rank_percentile", "rank_shrinkage"],
                    help="QualityDiversityConfig.stage_quality_normalization.")
    p.add_argument("--tau", type=float, default=4.0,
                    help="stage_quality_normalization=rank_shrinkage일 때만 쓰이는 stage_rank_shrinkage_tau.")
    p.add_argument("--outdir", default="Budget Controller Visualization")
    return p.parse_args()


def run_pipeline(image_path: str):
    swt = SWT_generator(img_path=image_path)
    level_data = swt.generate()

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods.QUANTILE))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods.ISOLATED_ONLY))
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())
    filter_builder = ComponentFilterBuilder(ComponentFilterConfig())

    level_results = {}
    for level in sorted(level_data.keys()):
        m_tilde = level_data[level].normalized_response
        binary_map, _ = threshold_builder.build(m_tilde, level)
        cleaned_map, _ = morphology_builder.build(binary_map, level)
        cc_result = cc_builder.build(cleaned_map, m_tilde, level)
        filtered_result, _ = filter_builder.build(cc_result)
        level_results[level] = filtered_result

    assoc = CrossScaleAssociationBuilder(AssociationConfig()).build(level_results)
    img_shape = level_data[sorted(level_data.keys())[0]].normalized_response.shape
    sr_result = SamplingRegionBuilder(SamplingRegionConfig()).build(level_results, assoc, img_shape)
    return sr_result.regions, img_shape


def run_budget_controller(image_path: str, total_budget: int, max_active_regions: int | None = None,
                           stage_quality_normalization: str = "raw", tau: float = 4.0,
                           uniform_fraction: float = 0.5):
    regions, img_shape = run_pipeline(image_path)

    h1 = H1InteriorCandidateBuilder(H1Config()).build(regions, img_shape)
    h2 = H2BoundaryOffsetCandidateBuilder(H2Config()).build(regions, img_shape)
    h3 = H3RegionGridCandidateBuilder(H3Config()).build(regions)
    score_result = RegionScoreBuilder(RegionScoreConfig()).build(regions, h1.diagnostics)

    jitter_builder = JitterBuilder(JitterConfig())
    pools = build_region_candidate_pools(
        regions, h1, h2, h3, jitter_builder, score_result.as_dict(), img_shape
    )

    budget_config = BudgetConfig(total_budget=total_budget, max_active_regions=max_active_regions,
                                  uniform_fraction=uniform_fraction)
    quality_diversity_config = QualityDiversityConfig(
        stage_quality_normalization=StageQualityNormalization(stage_quality_normalization),
        stage_rank_shrinkage_tau=tau,
    )
    uniform_config = UniformBranchConfig()
    controller = BudgetController(
        budget_config=budget_config,
        quality_diversity_config=quality_diversity_config,
        uniform_config=uniform_config,
    )
    final_queries, diagnostic = controller.allocate(pools, img_shape)
    configs = (budget_config, quality_diversity_config, uniform_config)
    return regions, pools, final_queries, diagnostic, img_shape, configs


def quota_histogram(diagnostic: BudgetAllocationDiagnostic) -> dict:
    return dict(sorted(Counter(diagnostic.region_quota.values()).items()))


def summarize_origin(final_queries) -> tuple[dict, dict]:
    """source(weighted/uniform/backfill) x source_stage(H1/H2/H3/None) 조합별 개수와,
    Jitter의 seed/jitter_copy 비율을 센다. source_stage/metadata는 budget_controller가
    FinalQuery까지 그대로 물려주도록 최근에 확장한 필드라, 이게 있어야 "H3 representative가
    구조적으로 유리한가" 같은 걸 최종 선택 결과에서 직접 감사(audit)할 수 있다."""
    combo_counts = Counter((q.source, q.source_stage or "-") for q in final_queries)
    jitter_counts = Counter()
    for q in final_queries:
        jitter_info = (q.metadata or {}).get("jitter")
        if jitter_info is not None:
            jitter_counts["is_seed" if jitter_info.get("is_seed") else "is_jitter_copy"] += 1
    return dict(sorted(combo_counts.items())), dict(jitter_counts)


def compute_nn_stats(final_queries) -> dict:
    """최종 점들 사이의 최근접 이웃 거리 분포 -- 서로 너무 몰려있진 않은지 보는 용도."""
    pts = [(q.x, q.y) for q in final_queries]
    if len(pts) < 2:
        return {"mean": None, "min": None, "max": None}
    dists = []
    for i, (x1, y1) in enumerate(pts):
        d = min(math.hypot(x1 - x2, y1 - y2) for j, (x2, y2) in enumerate(pts) if i != j)
        dists.append(d)
    return {"mean": sum(dists) / len(dists), "min": min(dists), "max": max(dists)}


def compute_covering_radius(final_queries, img_shape: tuple[int, int], grid_res: int = 40) -> float | None:
    """이미지 전체를 grid_res x grid_res 격자로 대충 훑어서, 그 어떤 격자점에서도 가장 가까운
    final query까지의 거리 중 최댓값을 구한다 -- "이미지에서 제일 안 커버된 지점이 최종 query들과
    얼마나 멀리 떨어져 있는가"를 재는 covering radius의 근사치."""
    h, w = img_shape
    pts = np.array([[q.x, q.y] for q in final_queries], dtype=np.float64)
    if len(pts) == 0:
        return None
    xs = np.linspace(0, w - 1, grid_res)
    ys = np.linspace(0, h - 1, grid_res)
    max_dist = 0.0
    for gy in ys:
        d = np.hypot(pts[:, 0] - xs[:, None], pts[:, 1] - gy)  # (grid_res, n_pts)
        row_min = d.min(axis=1)
        max_dist = max(max_dist, float(row_min.max()))
    return max_dist


def save_snapshot(image_name: str, diagnostic: BudgetAllocationDiagnostic, final_queries,
                   budget_config: BudgetConfig, quality_diversity_config: QualityDiversityConfig,
                   uniform_config: UniformBranchConfig, outdir: Path) -> Path:
    """config + diagnostic + 최종 query 전체를 JSON으로 남겨서, 이 실행을 나중에 재현하거나
    다른 실행과 비교할 수 있게 한다 (PNG/stdout만으로는 재현 불가능하다는 지적, 외부 리뷰로 발견)."""
    snapshot = {
        "image": image_name,
        "config": {
            "budget": asdict(budget_config),
            "quality_diversity": asdict(quality_diversity_config),
            "uniform": asdict(uniform_config),
        },
        "diagnostic": asdict(diagnostic),
        "final_queries": [asdict(q) for q in final_queries],
    }
    out_path = outdir / f"{Path(image_name).stem}_snapshot.json"
    with open(out_path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    return out_path


def render_score_quota_scatter(pools, diagnostic: BudgetAllocationDiagnostic,
                                image_name: str, outdir: Path) -> Path:
    """region의 s_k(Region Score) 대 실제 배분받은 quota를 산점도로 그려서, quota가 score에
    비례해서 매끄럽게 배분되는지, 아니면 지금처럼 사실상 {0,1}로만 갈리는지를 눈으로 확인한다."""
    scores = [p.score for p in pools]
    quotas = [diagnostic.region_quota.get(p.region_id, 0) for p in pools]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(scores, quotas, s=25, alpha=0.25, color="#4C72B0", edgecolors="none")

    # quota>=1을 받은 region들의 최소 score -- 사실상의 "채택 문턱값"을 눈으로 보여줌
    nonzero_scores = [s for s, q in zip(scores, quotas) if q >= 1]
    if nonzero_scores:
        threshold = min(nonzero_scores)
        ax.axvline(threshold, color="red", linestyle="--", linewidth=1,
                    label=f"quota>=1 최소 score={threshold:.3f}")
        ax.legend(fontsize=8)

    ax.set_xlabel("s_k (Region Score)")
    ax.set_ylabel("quota (실제 배분된 weighted 후보 개수)")
    max_quota = max(quotas) if quotas else 0
    ax.set_yticks(range(0, max_quota + 2))
    ax.set_title(f"{image_name}  |  region s_k vs quota (region {len(pools)}개)")
    fig.tight_layout()

    out_path = outdir / f"{Path(image_name).stem}_score_quota_scatter.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def render_final_queries(image_rgb: np.ndarray, final_queries, diagnostic: BudgetAllocationDiagnostic,
                          image_name: str, outdir: Path) -> Path:
    h, w = image_rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(11, 11 * h / w))
    ax.imshow(image_rgb)

    for source, color in SOURCE_COLORS.items():
        xs = [q.x for q in final_queries if q.source == source]
        ys = [q.y for q in final_queries if q.source == source]
        ax.scatter(xs, ys, s=30, color=color, edgecolors="black", linewidths=0.4,
                   label=f"{source} ({len(xs)})")

    ax.legend(loc="upper right", fontsize=9, markerscale=1.3)
    ax.set_title(
        f"{image_name}  |  최종 SAM query {len(final_queries)}개 "
        f"(weighted_budget={diagnostic.weighted_budget}, uniform_budget={diagnostic.uniform_budget})\n"
        f"starved_regions={len(diagnostic.starved_regions)}  dedup_removed={diagnostic.dedup_removed_count}  "
        f"backfill={diagnostic.backfill_count}  shortfall={diagnostic.final_shortfall}"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out_path = outdir / f"{Path(image_name).stem}_final_queries.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    m_tag = "M-none" if args.max_active_regions is None else f"M-{args.max_active_regions}"
    norm_tag = f"norm-{args.stage_quality_normalization}"
    if args.stage_quality_normalization == "rank_shrinkage":
        norm_tag += f"_tau{args.tau}"
    tag = f"{m_tag}_{norm_tag}"
    # uniform_fraction=0.5(기본값)일 때는 기존 폴더 이름과의 하위 호환을 위해 u-tag를 안 붙인다
    # -- 0.0(WeightedOnly)/1.0(UniformOnly) 같은 비-기본값일 때만 폴더 이름에 명시한다.
    if args.uniform_fraction != 0.5:
        tag += f"_u-{args.uniform_fraction}"
    outdir = Path(args.outdir) / tag
    outdir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for image_name in args.images:
        image_path = str(DATA_DIR / image_name)
        print(f"\n[{image_name}]")
        regions, pools, final_queries, diagnostic, img_shape, configs = run_budget_controller(
            image_path, args.total_budget, args.max_active_regions,
            args.stage_quality_normalization, args.tau, args.uniform_fraction
        )

        # 합법적인 shortfall(이미지에 후보 자체가 total_budget보다 적은 경우)도 있을 수 있으니
        # hard assert로 죽이지 않고 경고만 남긴다 -- 그래야 실패 케이스도 시각화/snapshot이 남는다.
        if len(final_queries) != args.total_budget:
            print(f"  [경고] len(final_queries)={len(final_queries)} != total_budget={args.total_budget} "
                  f"(final_shortfall={diagnostic.final_shortfall})")

        source_counts = {"weighted": 0, "uniform": 0, "backfill": 0}
        for q in final_queries:
            source_counts[q.source] = source_counts.get(q.source, 0) + 1

        total_candidates = sum(len(p.candidates) for p in pools)
        print(f"  regions={len(regions)}  total_base_pool_candidates={total_candidates}")
        print(f"  source 분포: {source_counts}")
        print(f"  weighted_budget={diagnostic.weighted_budget}  uniform_budget={diagnostic.uniform_budget}")
        print(f"  starved_regions={len(diagnostic.starved_regions)}/{len(regions)}  "
              f"capacity_capped_regions={len(diagnostic.capacity_capped_regions)}  "
              f"redistributed_count={diagnostic.redistributed_count}")
        print(f"  active_region_count={diagnostic.active_region_count}  "
              f"inactive_due_to_max_active_regions={len(diagnostic.inactive_due_to_max_active_regions)}")
        print(f"  uniform_candidates_generated={diagnostic.uniform_candidates_generated}  "
              f"uniform_candidates_selected={diagnostic.uniform_candidates_selected}")
        print(f"  weighted_internal_dedup_removed={diagnostic.weighted_internal_dedup_removed_count}  "
              f"global_dedup_removed={diagnostic.dedup_removed_count}")
        print(f"  backfill: uniform={diagnostic.uniform_backfill_count}  region={diagnostic.region_backfill_count}  "
              f"total={diagnostic.backfill_count}  final_shortfall={diagnostic.final_shortfall}")

        print(f"  quota histogram(quota:region개수)={quota_histogram(diagnostic)}")
        combo_counts, jitter_counts = summarize_origin(final_queries)
        print(f"  (source, source_stage) 분포={combo_counts}")
        print(f"  jitter seed/copy 분포={jitter_counts}")
        nn = compute_nn_stats(final_queries)
        covering_radius = compute_covering_radius(final_queries, img_shape)
        print(f"  nearest-neighbor 거리: mean={nn['mean']:.1f}px  min={nn['min']:.1f}px  max={nn['max']:.1f}px")
        print(f"  covering radius(근사, {40}x{40} grid 기준)={covering_radius:.1f}px")

        img_bgr = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        out_path = render_final_queries(img_rgb, final_queries, diagnostic, image_name, outdir)
        print(f"  saved: {out_path.resolve()}")

        scatter_path = render_score_quota_scatter(pools, diagnostic, image_name, outdir)
        print(f"  score-quota scatter saved: {scatter_path.resolve()}")

        budget_config, quality_diversity_config, uniform_config = configs
        snapshot_path = save_snapshot(image_name, diagnostic, final_queries,
                                       budget_config, quality_diversity_config, uniform_config, outdir)
        print(f"  snapshot saved: {snapshot_path.resolve()}")

        summary_rows.append({
            "image": image_name,
            "regions": len(regions),
            "total_candidates": total_candidates,
            **source_counts,
            "starved_regions": len(diagnostic.starved_regions),
            "capacity_capped_regions": len(diagnostic.capacity_capped_regions),
            "redistributed_count": diagnostic.redistributed_count,
            "active_region_count": diagnostic.active_region_count,
            "inactive_due_to_M": len(diagnostic.inactive_due_to_max_active_regions),
            "quota_histogram": quota_histogram(diagnostic),
            "uniform_generated": diagnostic.uniform_candidates_generated,
            "uniform_selected": diagnostic.uniform_candidates_selected,
            "weighted_internal_dedup_removed": diagnostic.weighted_internal_dedup_removed_count,
            "dedup_removed": diagnostic.dedup_removed_count,
            "backfill": diagnostic.backfill_count,
            "mean_nn_px": round(nn["mean"], 1) if nn["mean"] is not None else None,
            "covering_radius_px": round(covering_radius, 1) if covering_radius is not None else None,
            "shortfall": diagnostic.final_shortfall,
        })

    print("\n=== 전체 요약 ===")
    header = list(summary_rows[0].keys())
    print("  ".join(header))
    for row in summary_rows:
        print("  ".join(str(row[k]) for k in header))


if __name__ == "__main__":
    main()
