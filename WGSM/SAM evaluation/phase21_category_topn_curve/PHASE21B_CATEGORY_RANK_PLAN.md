# Phase 21B — Category-Rank Attribution Plan

## 목적

Phase 21에서 Category Top-N을 1에서 4로 늘릴 때 모든 variant의 AP/AR가 계속 증가했다.
이 분석의 목적은 새 inference 없이 다음 질문에 답하는 것이다.

> 추가 성능은 실제로 category rank 2, 3, 4가 새로운 GT를 회복해서 발생하는가?
> 그렇다면 어떤 크기와 proposal source에서 발생하는가?

## 동결 입력

- Phase 14 postprocess masks 및 query provenance
- Phase 17 Qwen red-box labels
- Phase 21 Top-N=4 ordered CLIP→LVIS mappings
- Phase 17 subset LVIS GT 389장
- variants: DenseGrid, Uniform, Hybrid-Raw, Hybrid-Rank
- IoU thresholds: 0.50, 0.75

새 SAM, Qwen, CLIP inference는 수행하지 않는다.

## GT별 attribution 정의

각 GT annotation과 postprocess mask의 IoU를 계산한다.

1. IoU threshold를 만족하는 postprocess mask가 없으면 `mask_unreachable`.
2. mask는 있지만 Top-4 어느 후보에도 GT category가 없으면 `mapping_miss_top4`.
3. 정답 category가 존재하면, 모든 valid masks 중 정답을 처음 포함하는 최소 rank를
   `first_recovery_rank ∈ {1,2,3,4}`로 기록한다.
4. 같은 최소 rank에서 여러 mask가 가능하면 fused detection score가 가장 높은 mask를
   representative로 선택한다.
5. representative query의 source, source_stage, region_id, jitter seed/copy를 보존한다.

누적 Top-N hit는 다음처럼 정의한다.

```text
hit@N = first_recovery_rank <= N
```

## 주요 출력 지표

- GT count 및 `mask_unreachable` 비율
- `mapping_miss_top4` 비율
- first recovery rank 1/2/3/4 분포
- cumulative hit@1/2/3/4
- rank별 incremental recovered GT 수
- size(small/medium/large)별 rank 분포
- source(uniform/dense_grid/H1/H2/H3)별 rank 분포
- Raw vs Uniform, Raw vs Rank의 추가 회복 GT paired comparison
- IoU 0.50/0.75 비교

## 해석 규칙

- rank 2–4 회복이 medium/large에 집중되면 category mapping이 해당 크기의 주요 병목이다.
- small에서 `mask_unreachable`이 지배적이면 N 확장보다 point/mask proposal 개선을 우선한다.
- Top-4 mapping miss가 크면 N>4 또는 mapper 개선 후보가 된다.
- N>4는 일부 이미지에서 LVIS maxDets=300 truncation을 일으킬 수 있으므로,
  먼저 rank attribution으로 필요성을 입증해야 한다.

## 예정 산출물

```text
phase21b_gt_rank_details.csv
phase21b_rank_summary.csv
phase21b_rank_by_size.csv
phase21b_rank_by_source_stage.csv
phase21b_rank_attribution.json
phase21b_cumulative_recovery.png
phase21b_rank_by_size.png
```

## 의사결정 기준

- Top-4 miss가 작고 rank 4 증가가 유지되면 N=4를 expanded-budget 상한으로 유지한다.
- Top-4 miss가 크고 mask는 충분하면 mapper 개선을 Phase 22보다 앞당길 수 있다.
- small miss가 대부분 mask-unreachable이면 예정대로 wavelet necessity와 small-object proposal 개선으로 이동한다.
