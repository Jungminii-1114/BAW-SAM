# Experiment Log

이 파일의 목적: 어떤 git tag(코드 상태)에서 어떤 config로 돌렸을 때 어떤 결과가 나왔는지
한 줄씩 남긴다. 코드 복사본(`budget_controller_v2.py` 같은)을 만드는 대신, 항상
**하나의 코드 + config만 바꿔서 재현**하는 걸 원칙으로 한다 (재현 방법은 각 행의 명령어 참고).

결과물(PNG + JSON snapshot)은 `WGSM/Budget Controller Visualization/<변형 태그>/`에
이미지별로 저장된다. JSON snapshot 안에 그 실행에 쓰인 `BudgetConfig`/
`QualityDiversityConfig`/`UniformBranchConfig` 전체가 들어있으므로, 나중에 코드가
바뀌어도 그 시점 config를 그대로 복원해서 비교할 수 있다.

## Tag: `budget-controller-checkpoint-2`

Budget Controller의 `max_active_regions`(M)와 `stage_quality_normalization`
(raw/rank_percentile/rank_shrinkage) 두 축을 추가하고, 5개 캐노니컬 COCO val2017
이미지(000000000139/285/632/724/776.jpg)에 대해 3x3 = 9개 조합을 전부 실행/기록한 시점.

| 결과 폴더 | max_active_regions | stage_quality_normalization | 명령어 | 핵심 관찰 |
|---|---|---|---|---|
| `M-none_norm-raw` | None | raw | `python visualize_budget_controller.py` | 기존 기본 동작("Hybrid-TopKRegion"). quota histogram이 항상 `{0,1}`뿐 -- 어떤 region도 quota>1을 못 받음. weighted 선택의 H3 비중 63~73%. |
| `M-32_norm-raw` | 32 | raw | `python visualize_budget_controller.py --max-active-regions 32` | quota histogram이 `{0,1,2,3}`으로 분산(평균 quota≈2), QD diversity 항이 30개 안팎 region에서 처음 작동. H3 비중은 raw 대비 거의 안 줄어듦(42~50/64). |
| `M-24_norm-raw` | 24 | raw | `python visualize_budget_controller.py --max-active-regions 24` | 5개 이미지 전부 quota histogram이 동일하게 `{2:8, 3:16}` -- 매우 결정론적. H3 비중 여전히 큰 변화 없음. **결론: M-cap은 quota regime만 바꾸고, stage quality 편향은 별개 문제.** |
| `M-none_norm-rank_percentile` | None | rank_percentile | `python visualize_budget_controller.py --stage-quality-normalization rank_percentile` | H3 비중 63~73% -> 약 45~47%로 감소. 그런데 **H2가 새로운 최다수 stage**가 됨(raw 대비 H2 5~10배 증가). H2 선택들의 `stage_pool_size`가 거의 2~6에 몰려있어 "H2가 원래 후보가 적은 region에서 rank 1등을 너무 쉽게 차지하는" sparse-stage 보호 편향으로 추정. |
| `M-32_norm-rank_percentile` | 32 | rank_percentile | `python visualize_budget_controller.py --max-active-regions 32 --stage-quality-normalization rank_percentile` | M=None과 같은 방향(H3 감소, H2 급증)이지만 `stage_flip_count`(H3->non-H3, region 단위)는 5~10/32로 M=None(20~23/64)보다 비율상 낮음 -- quota>=2 region은 H3/H2가 공존할 수 있어서 "완전 대체"가 덜 일어남. |
| `M-24_norm-rank_percentile` | 24 | rank_percentile | `python visualize_budget_controller.py --max-active-regions 24 --stage-quality-normalization rank_percentile` | 같은 경향, `stage_flip_count` 0~3/24로 더 낮음(quota 3인 region이 많아 H3 유지 여지가 큼). |
| `M-none_norm-rank_shrinkage_tau4.0` | None | rank_shrinkage(tau=4.0) | `python visualize_budget_controller.py --stage-quality-normalization rank_shrinkage --tau 4.0` | **기대(H3/H2 중간값)와 다른 결과.** H3 개수가 이미지마다 들쭉날쭉: raw~rank_percentile 사이(139: 32, 724: 29)에 오기도 하지만, raw와 거의 같거나(632: 46≈raw45, 776: 45>raw40) **raw보다 더 심해지는 경우(285: 54 > raw45)** 도 있음. 원인: `confidence=n/(n+tau)`가 region-local stage 후보 개수(n)에만 반응하는데, H3의 per-region 후보 개수 분포가 매우 넓어서(1~22) 우연히 H3 후보가 많은 region에서는 confidence가 커져 rank 1등 H3가 raw보다 더 강하게 이김. **sparse-stage 보호라는 원래 의도와 달리 stage 정체성이 아니라 region-local n과 우연히 상관된 부작용.** |
| `M-32_norm-rank_shrinkage_tau4.0` | 32 | rank_shrinkage(tau=4.0) | `python visualize_budget_controller.py --max-active-regions 32 --stage-quality-normalization rank_shrinkage --tau 4.0` | 같은 불안정성 재현(H3: 29~45, 이미지별 편차 큼). |
| `M-24_norm-rank_shrinkage_tau4.0` | 24 | rank_shrinkage(tau=4.0) | `python visualize_budget_controller.py --max-active-regions 24 --stage-quality-normalization rank_shrinkage --tau 4.0` | 같은 불안정성 재현. **현재 결론: `rank_shrinkage`(tau=4.0)는 raw/rank_percentile 사이의 "안전한 중간값"이 아니라 예측 불가능한 변형이므로, 이 형태로는 채택 보류.** |

### 다음에 볼 것 (아직 이 tag에는 반영 안 됨)
- `rank_shrinkage`를 채택하려면 confidence를 region-local n이 아니라 stage별 global 통계(예: 그 이미지 전체에서 그 stage의 중앙값 pool size)로 정규화하는 재설계가 필요해 보임 -- 아직 미검증.
- `M=32`/`M=24` x `raw`/`rank_percentile` 조합의 snapshot-level baseline 비교(covering radius, nn_dist, jitter seed/copy 비율 등)는 아직 안 함.
- "Hybrid-TopKRegion" 이름은 config.py 주석에는 반영됐지만 WGSM/README.md에는 아직 없음.
