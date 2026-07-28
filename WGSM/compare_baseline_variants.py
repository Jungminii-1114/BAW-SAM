"""Budget Controller baseline 비교 matrix (SAM 연동 전, snapshot 단계 진단).

7개 named variant를 5개 캐노니컬 이미지에 대해 돌려서 평균 지표를 표로 뽑는다.
SAM 붙이기 전까지는 "정답에 가까운가"를 못 재니, 대신 query 생성기 자체의 특성
(source_stage 분포, jitter seed/copy 비율, NN distance, covering radius)을 비교한다.

variant는 전부 BudgetConfig/QualityDiversityConfig 조합일 뿐, 코드/파일 분기가 아니다
-- run_budget_controller() 하나에 config만 바꿔서 넣는다.

사용 예:
    python compare_baseline_variants.py
"""
from __future__ import annotations

from collections import Counter

from visualize_budget_controller import (
    run_budget_controller, summarize_origin, compute_nn_stats, compute_covering_radius, DATA_DIR,
)

IMAGES = [
    "000000000139.jpg", "000000000285.jpg", "000000000632.jpg",
    "000000000724.jpg", "000000000776.jpg",
]

# (label, uniform_fraction, max_active_regions, stage_quality_normalization)
VARIANTS = [
    ("UniformOnly-128", 1.0, None, "raw"),
    ("WeightedOnly-128-raw", 0.0, None, "raw"),
    ("Hybrid-64W64U-MNone-raw", 0.5, None, "raw"),
    ("Hybrid-64W64U-M32-raw", 0.5, 32, "raw"),
    ("Hybrid-64W64U-M32-rank_percentile", 0.5, 32, "rank_percentile"),
    ("Hybrid-64W64U-M24-rank_percentile", 0.5, 24, "rank_percentile"),
    ("Hybrid-64W64U-MNone-rank_percentile", 0.5, None, "rank_percentile"),
]


def main() -> None:
    print(f"{'variant':<38} {'weighted':>8} {'uniform':>8} {'backfill':>8} "
          f"{'H1':>5} {'H2':>5} {'H3':>5} {'jit_seed':>9} {'jit_copy':>9} "
          f"{'nn_mean':>8} {'cov_rad':>8} {'shortfall':>9}")

    for label, uniform_fraction, max_active_regions, norm in VARIANTS:
        agg = Counter()
        n_images = len(IMAGES)
        nn_means = []
        cov_radii = []
        for image_name in IMAGES:
            image_path = str(DATA_DIR / image_name)
            _, _, final_queries, diagnostic, img_shape, _ = run_budget_controller(
                image_path, total_budget=128, max_active_regions=max_active_regions,
                stage_quality_normalization=norm, uniform_fraction=uniform_fraction,
            )
            source_counts = Counter(q.source for q in final_queries)
            agg["weighted"] += source_counts.get("weighted", 0)
            agg["uniform"] += source_counts.get("uniform", 0)
            agg["backfill"] += source_counts.get("backfill", 0)
            agg["shortfall"] += diagnostic.final_shortfall

            combo_counts, jitter_counts = summarize_origin(final_queries)
            for (_source, stage), n in combo_counts.items():
                if stage in ("H1", "H2", "H3"):
                    agg[stage] += n
            agg["jit_seed"] += jitter_counts.get("is_seed", 0)
            agg["jit_copy"] += jitter_counts.get("is_jitter_copy", 0)

            nn = compute_nn_stats(final_queries)
            if nn["mean"] is not None:
                nn_means.append(nn["mean"])
            cov = compute_covering_radius(final_queries, img_shape)
            if cov is not None:
                cov_radii.append(cov)

        nn_mean_avg = sum(nn_means) / len(nn_means) if nn_means else float("nan")
        cov_avg = sum(cov_radii) / len(cov_radii) if cov_radii else float("nan")

        print(f"{label:<38} {agg['weighted']/n_images:>8.1f} {agg['uniform']/n_images:>8.1f} "
              f"{agg['backfill']/n_images:>8.1f} {agg['H1']/n_images:>5.1f} {agg['H2']/n_images:>5.1f} "
              f"{agg['H3']/n_images:>5.1f} {agg['jit_seed']/n_images:>9.1f} {agg['jit_copy']/n_images:>9.1f} "
              f"{nn_mean_avg:>8.1f} {cov_avg:>8.1f} {agg['shortfall']/n_images:>9.1f}")


if __name__ == "__main__":
    main()
