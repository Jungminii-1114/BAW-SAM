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

### `rank_shrinkage`에 대한 결정
tau 추가 튜닝은 하지 않기로 함 (5개 이미지에 맞춘 손튜닝으로 흐를 위험). `RANK_SHRINKAGE`는
코드에는 남겨두되(`StageQualityNormalization.RANK_SHRINKAGE`), **주요 baseline 비교에서는
제외**하고 이 tag의 실패 사례로만 문서화한다. 재설계하려면 confidence를 region-local
stage pool size(n)가 아니라 이미지 전체 기준 stage별 global 통계로 계산해야 할 것 -- 아직
미검증, 우선순위 낮음.

## Baseline 비교 (SAM 연동 전, snapshot 단계 진단)

`compare_baseline_variants.py`로 5개 캐노니컬 이미지에 대해 7개 named variant를 실행한
평균값 (이미지당). 전부 `budget-controller-checkpoint-2` 코드 기준, `total_budget=128`.

**주의**: 아래 표는 rank_percentile tie-break 버그 수정(이 파일 뒷부분 "`rank_percentile`
tie-break 버그 수정" 절 참고) 이후의 최신 수치로 갱신됨. 최초 기록 당시의 원본 수치와
그 차이는 그 절의 "tie fix 전/후 비교" 표에 남겨뒀다.

| variant | weighted | uniform | backfill | H1 | H2 | H3 | jit_seed | jit_copy | nn_mean(px) | cov_radius(px) | shortfall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 0.0 | 128.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 41.1 | 46.2 | 0.0 |
| WeightedOnly-128-raw | 126.8 | 0.0 | 1.2 | 23.4 | 12.2 | 92.4 | 102.6 | 25.4 | 21.5 | 124.3 | 0.0 |
| Hybrid-64W64U-MNone-raw | 63.8 | 64.0 | 0.2 | 17.0 | 2.6 | 44.2 | 48.8 | 15.0 | 29.9 | 67.5 | 0.0 |
| Hybrid-64W64U-M32-raw | 63.6 | 64.0 | 0.4 | 15.0 | 3.2 | 45.4 | 41.8 | 21.8 | 28.3 | 66.8 | 0.0 |
| Hybrid-64W64U-M32-rank_percentile | 63.8 | 64.0 | 0.2 | 11.4 | 16.6 | 35.8 | 44.4 | 19.4 | 27.2 | 66.2 | 0.0 |
| Hybrid-64W64U-M24-rank_percentile | 63.8 | 64.0 | 0.2 | 11.6 | 19.0 | 33.2 | 42.2 | 21.6 | 27.3 | 67.7 | 0.0 |
| Hybrid-64W64U-MNone-rank_percentile | 63.8 | 64.0 | 0.2 | 10.0 | 6.2 | 47.6 | 50.8 | 13.0 | 29.6 | 67.5 | 0.0 |

관찰:
- `shortfall`은 전 variant 0 -- budget invariant(정확히 128개)는 항상 유지됨.
- `WeightedOnly-128-raw`는 H3 비중이 92.4/128(72%)로 raw quality mismatch가 uniform 없이는
  더 노골적으로 드러남. `cov_radius`도 124.3px로 가장 나쁨(공간적으로 덜 퍼짐) -- uniform
  branch가 없으니 당연하지만, "weighted만으로는 커버리지가 나쁘다"는 걸 수치로 확인.
- `UniformOnly-128`는 `nn_mean`/`cov_radius`가 제일 균등(41.1/46.2) -- FPS가 의도대로 작동.
- `rank_percentile` 계열의 `jit_copy`(13.0~21.6)는 tie fix 이후 raw 계열(15.0~21.8)과
  비슷한 수준으로 정상 범위에 들어옴.
- H3 dominance 감소는 tie fix 이후 처음 측정보다 약해짐 -- `MNone`은 47.6/64(raw
  44.2와 거의 같음), `M32`/`M24`만 확실히 낮음(35.8/33.2). H2는 여전히 raw 대비
  크게 높음(6.2~19.0 vs raw 2.6~3.2) -- "H2 sparse-stage bonus" 가설은 fix 이후에도
  유효.

## `rank_percentile` tie-break 버그 수정 (checkpoint-2 이후)

**원인 확인됨**: `_effective_quality()`의 rank_percentile 계산이 `enumerate(sorted(...))`로
순번을 매겨서, quality가 정확히 같은 후보들도 리스트 순서에 따라 서로 다른(순차적으로
낮아지는) percentile을 받고 있었다. 이게 실제로 문제가 되는 경우 두 가지:

1. **Jitter copy**: `Jitter.py`가 jitter copy에 원본 seed의 quality를 그대로 물려주므로
   (`quality=seed.quality`) 같은 stage 안에서 seed와 그 copy들이 항상 동점이다. 그런데
   `combined = seed_points + jitter_points`라 seed가 항상 리스트에서 먼저 나오고, stable
   sort가 그 순서를 그대로 tie-break로 써버려서 seed는 높은 rank, copy들은 인위적으로
   낮은 rank를 받았다 -- quality가 나빠서가 아니라 "리스트에서 늦게 나와서".
2. **H3의 tier 상수**: H3 quality는 `0.3/0.5/0.8/1.0` 같은 고정 tier 값이라, 한 region
   안에 같은 tier의 후보가 여러 개 있는 게 흔하다. 이것도 같은 이유로 순차적으로
   깎여나가고 있었다 -- 진짜 동점인데 순서 때문에 손해를 본 것.

**수정**: `_effective_quality()`에서 동점 그룹은 그 그룹이 차지하는 위치들의 평균(average
rank)을 공유하도록 변경 (`base_percentile` 계산 부분, `budget_controller.py`의
`_effective_quality`). 단위 테스트로 검증: quality가 같은 후보 3개 + 다른 값 1개를
넣었을 때 동점 3개가 정확히 같은 effective_quality를 받는 것 확인.

### tie fix 전/후 비교 (5개 이미지 평균, rank_percentile 계열만)

| variant | 시점 | H1 | H2 | H3 | jit_seed | jit_copy |
|---|---|---:|---:|---:|---:|---:|
| Hybrid-64W64U-M32-rank_percentile | 전 | 9.0 | 31.4 | 23.6 | 62.8 | 1.2 |
| Hybrid-64W64U-M32-rank_percentile | 후 | 11.4 | 16.6 | 35.8 | 44.4 | 19.4 |
| Hybrid-64W64U-M24-rank_percentile | 전 | 10.4 | 25.4 | 28.0 | 60.6 | 3.2 |
| Hybrid-64W64U-M24-rank_percentile | 후 | 11.6 | 19.0 | 33.2 | 42.2 | 21.6 |
| Hybrid-64W64U-MNone-rank_percentile | 전 | 4.8 | 30.0 | 28.4 | 61.6 | 1.6 |
| Hybrid-64W64U-MNone-rank_percentile | 후 | 10.0 | 6.2 | 47.6 | 50.8 | 13.0 |

**`jit_copy`는 가설대로 회복됨** (1.2~3.2 -> 13.0~21.6, raw 계열의 15.0~21.8과 비슷한
수준). 버그가 실재했고 고쳐졌다는 게 확인됨.

**그런데 이걸로 "rank_percentile이 H3 dominance를 줄인다"는 이전 결론이 약해졌다.**
tie fix는 H3의 tier-상수 동점 그룹에도 똑같이 적용되는데, 이 경우엔 반대 방향으로
작동한다: 이전에는 같은 tier(예: 최고 tier=1.0)에 묶인 H3 후보 여러 개 중 리스트
순서상 하나만 높은 percentile을 받고 나머지는 인위적으로 깎였는데, tie fix 후에는
그 그룹 전체가 똑같이 높은 percentile을 공유한다. 그 결과 H3 비중이 다시 올라갔다
(M32: 23.6->35.8, MNone: 28.4->47.6 -- MNone은 사실상 raw의 44.2와 거의 같아짐).
즉 이전 측정치가 보여준 "H3 dominance 감소분"의 상당 부분은 이 버그의 부산물이었고,
진짜 rank_percentile의 효과는 그보다 작다. H1이 완화된 것(특히 MNone: 4.8->10.0)은
이 fix의 순수한 긍정적 효과로 보인다 -- 같은 이유(동점 억울한 순번 밀림)가 H1의
작은 후보군에서도 발생했었기 때문.

**갱신된 결론**: `rank_percentile`은 여전히 H1/H2에 어느 정도 기회를 주지만(특히 H2는
여전히 raw 대비 5~10배 높음), H3 dominance 감소 효과는 처음 측정했던 것보다 약하다.
"H2 sparse-stage bonus" 가설은 fix 이후에도 유효(H2가 raw 대비 압도적으로 높음).

### 다음에 볼 것
- "Hybrid-TopKRegion" 이름은 config.py 주석에는 반영됐지만 WGSM/README.md에는 아직 없음.
- SAM 연동 후: GT hit recall, small/medium/large recall, IoU@0.5/0.75 recall, unique GT hit
  count, redundancy, runtime -- 이 표의 7개 variant를 그대로 재사용해서 비교.
