"""raw / rank_percentile / rank_shrinkage (stage_quality_normalization) 3-way 비교 스크립트.

같은 max_active_regions(M)이면 region_quota는 세 설정에서 완전히 동일하다(quota 배분은
region score 기준이라 quality_calibration과 무관) -- 그래서 region별로 "quota칸을 누가
채웠는지(source_stage)"만 비교하면 normalization이 실제로 무엇을 바꿨는지 볼 수 있다.

stage_flip_count: raw에서는 그 region의 weighted 선택에 H3가 있었는데, 비교 대상 설정에서는
없어진(=H1/H2로 대체된) region 수. "H3 비중이 줄었다"보다 훨씬 직접적인 증거다.

stage_pool_size 분포: 선택된 H2/H3 후보들이 (그 stage 안에서) 얼마나 작은 pool에서 나왔는지 -- 이게
작은 값에 몰려 있으면 "quality가 좋아서"가 아니라 "그 stage 후보가 희소해서 rank가 쉽게 올라간"
sparse-stage 편향일 가능성이 크다 (RANK_PERCENTILE에서 실측된 H2 편향).

사용 예:
    python compare_stage_normalization.py --max-active-regions 32 --tau 4.0
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from visualize_budget_controller import run_budget_controller, DATA_DIR
from budget_controller import BudgetController, BudgetConfig, QualityDiversityConfig, UniformBranchConfig, StageQualityNormalization


def weighted_stage_sets_by_region(final_queries) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for q in final_queries:
        if q.source != "weighted":
            continue
        out.setdefault(q.region_id, set()).add(q.source_stage)
    return out


def stage_pool_size_dist(final_queries, stage: str) -> Counter:
    return Counter(
        q.metadata["stage_pool_size"]
        for q in final_queries
        if q.source == "weighted" and q.source_stage == stage
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", nargs="+", default=[
        "000000000139.jpg", "000000000285.jpg", "000000000632.jpg",
        "000000000724.jpg", "000000000776.jpg",
    ])
    p.add_argument("--total-budget", type=int, default=128)
    p.add_argument("--max-active-regions", type=int, default=None)
    p.add_argument("--tau", type=float, default=4.0)
    args = p.parse_args()

    variants = {
        "raw": QualityDiversityConfig(stage_quality_normalization=StageQualityNormalization.RAW),
        "rank_percentile": QualityDiversityConfig(stage_quality_normalization=StageQualityNormalization.RANK_PERCENTILE),
        "rank_shrinkage": QualityDiversityConfig(
            stage_quality_normalization=StageQualityNormalization.RANK_SHRINKAGE,
            stage_rank_shrinkage_tau=args.tau,
        ),
    }

    for image_name in args.images:
        image_path = str(DATA_DIR / image_name)
        # SWT부터 매번 다시 돌리면 region score/후보 자체가 미세하게라도 달라질 위험이 있어
        # 안 된다 -- 반드시 같은 pools에 대해 config만 바꿔서 비교해야 공정한 비교다.
        regions, pools, _, _, img_shape, _ = run_budget_controller(image_path, args.total_budget, args.max_active_regions)
        budget_config = BudgetConfig(total_budget=args.total_budget, max_active_regions=args.max_active_regions)

        results = {}
        for name, qd_config in variants.items():
            controller = BudgetController(budget_config, qd_config, UniformBranchConfig())
            fq, diag = controller.allocate(pools, img_shape)
            results[name] = (fq, diag)

        region_quotas = [diag.region_quota for _, diag in results.values()]
        assert all(rq == region_quotas[0] for rq in region_quotas), (
            "region_quota가 variant마다 다르면 비교가 무의미함 -- max_active_regions만 같으면 항상 같아야 한다"
        )

        print(f"\n[{image_name}] M={args.max_active_regions}  tau={args.tau}")
        stage_sets = {name: weighted_stage_sets_by_region(fq) for name, (fq, _) in results.items()}
        raw_by_region = stage_sets["raw"]

        for name, (fq, diag) in results.items():
            dist = Counter(q.source_stage for q in fq if q.source == "weighted")
            print(f"  [{name}] weighted stage dist={dict(dist)}")
            if name != "raw":
                flips = sum(
                    1 for rid, raw_stages in raw_by_region.items()
                    if "H3" in raw_stages and "H3" not in stage_sets[name].get(rid, set())
                )
                print(f"    stage_flip_count(H3->non-H3)={flips}/{len(raw_by_region)}  "
                      f"H2_pool_size_dist={dict(sorted(stage_pool_size_dist(fq, 'H2').items()))}  "
                      f"H3_pool_size_dist={dict(sorted(stage_pool_size_dist(fq, 'H3').items()))}")


if __name__ == "__main__":
    main()
