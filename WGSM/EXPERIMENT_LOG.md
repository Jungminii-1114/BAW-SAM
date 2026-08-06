# Experiment Log

[한국어](EXPERIMENT_LOG.md) | [English](EXPERIMENT_LOG_EN.md)

> 문서 정책: 이 파일은 한국어를 기준 언어로 유지한다. 공개/공유용 영어 요약은
> `EXPERIMENT_LOG_EN.md`에 별도로 정리한다. 기존 실험 중 일부 영어 문장은 과거 기록을
> 보존하기 위해 남아 있을 수 있으며, 이후 문서 정리 단계에서 순차적으로 한국어로 통일한다.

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

## Phase 5 — Postprocess Smoke Test

### Goal

Phase 5의 목적은 SAM point-prompt 결과에 대해 실제 postprocess 로직이 정상적으로 작동하는지 확인하고, postprocess 이후에도 각 prompt selection variant가 어떤 차이를 보이는지 분석하는 것이다.

특히 이번 단계에서는 다음 질문을 확인했다.

1. SAM이 반환한 mask 128개를 postprocess에 넣었을 때 중복 mask가 실제로 줄어드는가?
2. `UniformOnly-128`과 Hybrid 계열 사이에 postprocess 이후에도 차이가 남는가?
3. postprocess 이후 살아남은 mask/point가 실제 객체 쪽에 더 의미 있게 배치되는가?
4. Phase 6 GT metric으로 넘어갈 만한 대표 variant가 무엇인가?

---

### Input Setting

사용한 입력은 Phase 5용으로 저장한 SAM 결과이다.

```text
WGSM/SAM evaluation/phase5_postprocess/
```

비교한 variant는 다음 3개이다.

| Variant | Description |
|---|---|
| `UniformOnly-128` | 전체 budget 128개를 uniform point로만 사용 |
| `Hybrid-M32-raw` | uniform 64 + weighted 64, max_active_regions=32, raw quality 사용 |
| `Hybrid-M32-rank_percentile` | uniform 64 + weighted 64, max_active_regions=32, stage-local rank percentile quality 사용 |

사용한 이미지는 기존 canonical 5장이다.

```text
000000000139.jpg
000000000285.jpg
000000000632.jpg
000000000724.jpg
000000000776.jpg
```

각 조합에서 SAM output은 다음 조건을 만족했다.

- `points_sent = 128`
- `masks_returned = 128`
- `masks.npz` 저장 완료
- `masks`, `points`, `scores`가 모두 저장됨
- `scores.shape == (128,)`
- `masks.shape == (128, H, W)`

---

### Postprocess Pipeline

현재 구현한 postprocess는 다음 3단계로 구성된다.

#### 1. Quality Filter

SAM이 반환한 `pred_score`를 사용하여 낮은 confidence mask를 제거한다.

```text
score < pred_iou_thresh
```

현재 기본값:

```text
pred_iou_thresh = 0.5
```

주의할 점은 `stability_thresh`는 현재 사용하지 않는다.
Ultralytics SAM의 high-level point-prompt `predict()` API에서는 stability score가 직접 노출되지 않기 때문이다. Stability score는 segment-everything 경로에서는 계산되지만, 현재 우리가 사용하는 point-prompt path에서는 `result.boxes.conf` 형태의 단일 predicted score만 사용할 수 있다.

따라서 현재 Phase 5에서는 다음과 같이 처리한다.

```text
stability_filter_applied = False
stability_filter_reason = "ultralytics point-prompt Results API does not expose stability scores"
```

#### 2. Size Filter

너무 작거나 너무 큰 mask를 제거한다.

```text
area < min_mask_area_px
area > image_area * max_mask_area_ratio
```

현재 기본값:

```text
min_mask_area_px = 16
max_mask_area_ratio = 0.98
```

#### 3. Duplicate / Containment Filter

남은 mask들을 score 내림차순으로 정렬한 뒤 greedy NMS 방식으로 중복 mask를 제거한다.

두 mask 사이에서 계산하는 값은 다음과 같다.

```text
IoU(A, B) = |A ∩ B| / |A ∪ B|
AreaSimilarity(A, B) = min(|A|, |B|) / max(|A|, |B|)
Containment(A, B) = |A ∩ B| / min(|A|, |B|)
```

중복 제거 조건은 다음과 같다.

```text
IoU > duplicate_iou_thresh
AND
AreaSimilarity > duplicate_area_similarity_thresh
```

현재 기본값:

```text
duplicate_iou_thresh = 0.92
duplicate_area_similarity_thresh = 0.92
containment_preservation_thresh = 0.85
```

Containment rule은 "큰 물체 안의 작은 물체"를 duplicate로 잘못 제거하지 않기 위한 예외 규칙이다.
예를 들어 큰 곰 mask와 곰의 일부 부위 mask는 많이 겹칠 수 있지만, 두 mask의 면적 차이가 충분히 크다면 서로 다른 의미 있는 mask일 가능성이 있다.

---

### Unit Smoke Test

간단한 synthetic mask 4개로 postprocess 동작을 검증했다.

입력:

- mask 0: 정상 mask, score 0.90
- mask 1: mask 0과 동일한 duplicate, score 0.80
- mask 2: 낮은 score, score 0.40
- mask 3: 이미지 전체를 덮는 huge mask, score 0.95

결과:

```text
kept_indices: [0]
removed_by_quality: [2]
removed_by_size: [3]
removed_by_duplicate: [1]
kept_via_containment: []
```

해석:

- score가 낮은 mask 2는 quality filter에서 제거됨
- 전체 이미지를 덮는 mask 3은 size filter에서 제거됨
- mask 0과 동일한 mask 1은 duplicate filter에서 제거됨
- 최종적으로 mask 0만 유지됨

따라서 `quality → size → duplicate` 순서와 `kept_indices` 기반 provenance 추적이 정상적으로 작동함을 확인했다.

---

### Phase 5 Result — 5 Images × 3 Variants

Postprocess 후 variant별 평균 결과는 다음과 같다.

| Variant | Masks After Mean | Retention Ratio | Duplicate IoU>0.98 Before | Duplicate IoU>0.98 After | Removed by Duplicate Mean |
|---|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 32.6 | 25.5% | 1073.8 | 0.0 | 89.4 |
| `Hybrid-M32-raw` | 39.2 | 30.6% | 877.8 | 0.0 | 80.8 |
| `Hybrid-M32-rank_percentile` | 37.0 | 28.9% | 905.0 | 0.0 | 83.6 |

주요 관찰:

1. 모든 variant에서 postprocess 후 `duplicate_iou_098_count_after = 0`이 되었다.
2. 즉 현재 duplicate filter는 near-duplicate mask 제거에는 매우 강하게 작동한다.
3. `Hybrid-M32-raw`가 postprocess 이후 평균적으로 가장 많은 mask를 유지했다.
4. `UniformOnly-128`은 평균적으로 가장 적은 mask를 유지했다.
5. `Hybrid-M32-rank_percentile`은 두 variant 사이의 중간 정도 결과를 보였다.

---

### Per-Image Result

| Image | UniformOnly-128 | Hybrid-M32-raw | Hybrid-M32-rank_percentile |
|---|---:|---:|---:|
| `000000000139` | 57 | 74 | 73 |
| `000000000285` | 9 | 12 | 10 |
| `000000000632` | 44 | 51 | 47 |
| `000000000724` | 33 | 40 | 36 |
| `000000000776` | 20 | 19 | 19 |

해석:

- 5장 중 4장에서 `Hybrid-M32-raw`가 `UniformOnly-128`보다 더 많은 postprocessed mask를 유지했다.
- `000000000776`에서는 거의 동률이다.
- 특히 `000000000285`는 duplicate가 매우 심한 extreme case였는데, 이 경우에도 `Hybrid-M32-raw`가 `UniformOnly-128`보다 더 많은 mask를 유지했다.

---

### Qualitative Observation — 000000000285

`000000000285.jpg`는 곰이 크게 등장하는 이미지이며, Uniform sampling에서 duplicate mask가 매우 많이 발생한 extreme case이다.

Postprocess 전 duplicate 수:

| Variant | Duplicate IoU>0.98 Before |
|---|---:|
| `UniformOnly-128` | 3733 |
| `Hybrid-M32-raw` | 2571 |
| `Hybrid-M32-rank_percentile` | 2875 |

Postprocess 후 결과:

| Variant | Kept Masks | Removed by Quality | Removed by Size | Removed by Duplicate | Duplicate After |
|---|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 9 | 2 | 0 | 117 | 0 |
| `Hybrid-M32-raw` | 12 | 3 | 0 | 113 | 0 |
| `Hybrid-M32-rank_percentile` | 10 | 1 | 0 | 117 | 0 |

육안 확인 결과, `Hybrid-M32-raw`와 `Hybrid-M32-rank_percentile`은 `UniformOnly-128`이 놓친 오른쪽 눈 위치에 점을 정확히 유지했다(3-variant overlay 비교 `phase5_postprocess_285_overlay_comparison/000000000285_postprocess_after_overlay_3variants.png` 참고). `UniformOnly-128`의 kept point 9개는 배경(4개), 양쪽 귀(2개), 코 근처(2개, 서로 인접), 배경(1개)로 구성되어 눈 위치를 전혀 포함하지 못한 반면, Hybrid 두 variant는 배경/귀에 쓰는 점 수는 비슷하면서도 얼굴 쪽 점을 눈-뺨-코-입 네 곳으로 분산시켜 작고 고대비인 눈 구조를 놓치지 않았다.

이는 WGSM-guided prompt가 단순히 공간적으로 균일한 point를 뿌리는 것보다, 객체의 작고 뚜렷한 하위 구조(눈처럼 wavelet 응답이 강한 위치) 근처에 더 유효한 prompt를 배치할 가능성을 시사한다.

다만 이 관찰은 아직 qualitative evidence이며, 실제 성능 향상으로 주장하려면 GT 기반 recall metric이 필요하다.

---

### Current Interpretation

현재 Phase 5 결과는 다음과 같이 해석할 수 있다.

```text
Hybrid-M32-raw는 UniformOnly-128보다 postprocess 이후 더 많은 non-duplicate mask를 유지한다.
또한 000000000285.jpg의 qualitative overlay에서는 Uniform이 놓친 눈 위치를 Hybrid 두 variant가
정확히 포착하는 경향이 관찰되었다.
```

이는 다음 주장으로 이어질 수 있다.

```text
WGSM-guided hybrid prompt selection may allocate the fixed SAM prompt budget more object-awarely than uniform prompt selection.
```

하지만 아직 확정 결론은 아니다.

현재 postprocess는 mask score, size, duplicate 여부만 판단한다.
즉 postprocess 자체는 이 mask가 실제 GT object와 맞는지 알지 못한다.
따라서 retained mask 수가 곧 object recall 향상을 의미하지는 않는다.

---

### Limitations

현재 Phase 5 결과의 한계는 다음과 같다.

1. GT annotation을 사용하지 않았다.
2. retained mask count는 실제 object recall과 다르다.
3. `duplicate_iou_098_count_after = 0`은 좋은 신호지만, 너무 공격적인 duplicate 제거일 가능성도 있다.
4. `stability_thresh`는 현재 API 한계로 사용하지 못한다.
5. `000000000285`의 qualitative observation은 의미 있지만, 단일 이미지 사례이므로 일반화할 수 없다.
6. `Hybrid-M32-rank_percentile`은 H2 sparse-stage bonus 문제를 아직 가지고 있다.

---

### Decision After Phase 5

Phase 6 GT metric의 대표 비교군은 다음 3개로 시작하는 것이 적절해 보인다.

| Role | Variant |
|---|---|
| Baseline | `UniformOnly-128` |
| Main Hybrid Candidate | `Hybrid-M32-raw` |
| Normalization Variant | `Hybrid-M32-rank_percentile` |

현재까지의 evidence 기준으로는 `Hybrid-M32-raw`가 가장 안정적인 대표 hybrid 후보이다.

---

### Next Step — Phase 6 GT Metric

다음 단계는 GT annotation 기반 metric이다.

우선 COCO val2017 이미지들을 사용하고 있으므로, COCO annotation 파일을 확인해야 한다.

필요한 파일:

```text
data/annotations/instances_val2017.json
```

현재 확인 결과 해당 파일은 존재하지 않았다.

```bash
ls -lh data/annotations/instances_val2017.json
# No such file or directory
```

따라서 Phase 6을 위해 먼저 COCO annotation 파일을 확보해야 한다.

Phase 6 최소 metric은 다음과 같이 시작한다.

1. COCO GT annotation 로딩
2. GT segmentation mask 생성
3. postprocess 후 SAM mask와 GT mask 간 IoU matrix 계산
4. greedy matching
5. class-agnostic recall 계산

최소 지표:

```text
Recall@0.50
Recall@0.75
Recall@[0.50:0.95]
unique_gt_hit_count
predicted_mask_count_after
duplicate/redundancy
```

이후 확장 지표:

```text
small / medium / large object recall
runtime
variant별 recall-redundancy tradeoff
```

---

### Summary

Phase 5는 성공적으로 통과했다.

- SAM output score 저장 정상
- `masks.npz` 저장 정상
- Postprocessor unit smoke test 통과
- 5 images × 3 variants postprocess summary 생성
- 모든 variant에서 duplicate IoU>0.98 after = 0
- `Hybrid-M32-raw`가 평균 retained mask 수에서 가장 우수
- 285.jpg qualitative overlay에서 Uniform이 놓친 눈 위치를 Hybrid 두 variant가 정확히 포착하는 경향 확인

다음 핵심 과제는 COCO annotation을 확보하고, Phase 6 GT metric으로 실제 recall 개선 여부를 검증하는 것이다.

---

## Phase 6 — LVIS GT Metric Smoke Test

> Update: COCO `instances_val2017.json`은 없었지만, 프로젝트에 이미 LVIS annotation이 존재했다.
> 따라서 Phase 6 smoke test는 COCO가 아니라 LVIS val annotation으로 먼저 진행했다.

확인된 LVIS annotation 파일:

```text
data/annotations/lvis_v1_val.json
data/annotations/lvis_v1_train.json
```

초기 5개 canonical image가 모두 `lvis_v1_val.json`에 포함되어 있음을 확인했다.

| Image ID | LVIS val 포함 | GT instance count |
|---:|---:|---:|
| 139 | yes | 18 |
| 285 | yes | 1 |
| 632 | yes | 80 |
| 724 | yes | 4 |
| 776 | yes | 4 |

`pycocotools` 설치 후, LVIS segmentation decode smoke test도 통과했다.

대표 확인 이미지:

```text
image_id = 285
image_shape = (640, 586)
GT annotation count = 1
decoded mask shape = (640, 586)
decoded mask area = 280198
```

즉 SAM mask shape와 LVIS GT mask shape가 일치하여 별도 resize/coordinate transform 없이 IoU 계산이 가능하다.

---

### Phase 6 Metric Definition

이번 smoke test에서는 class-agnostic recall만 계산했다.

각 이미지/variant에 대해:

1. `masks.npz`에서 SAM masks/scores 로딩
2. `Postprocessor(PostprocessConfig()).apply(...)` 적용
3. LVIS GT segmentation을 binary mask로 decode
4. 각 GT instance마다 postprocess 후 pred mask들과 IoU 계산
5. 각 GT에 대해 `max IoU`를 취함
6. threshold별 recall 계산

사용 지표:

```text
Recall@0.50
Recall@0.75
mean Recall@[0.50:0.95]
max_iou_mean
max_iou_max
pred_after
duplicate_iou_098_count before/after
```

주의: 현재 구현은 class-agnostic hit 여부를 보는 smoke metric이다. LVIS official AP/AR는 아니며, mask proposal quality를 빠르게 비교하기 위한 내부 진단 지표다.

결과 저장 위치:

```text
WGSM/SAM evaluation/phase6_lvis_gt_metric_smoke/
```

생성 파일:

```text
000000000285_lvis_gt_metric_3variants.json
lvis_gt_metric_5img_3variant.csv
lvis_gt_metric_5img_3variant_by_variant.csv
lvis_gt_metric_5img_3variant_details.json
```

---

### Phase 6 Result — 285 Single-Image GT Smoke

`000000000285.jpg`는 GT instance가 1개뿐이라 metric pipeline smoke test에 적합하다.

| Variant | pred_after | max IoU | R@0.50 | R@0.75 | mean R@[.50:.95] |
|---|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 9 | 0.9891 | 1.0 | 1.0 | 1.0 |
| `Hybrid-M32-raw` | 12 | 0.9894 | 1.0 | 1.0 | 1.0 |
| `Hybrid-M32-rank_percentile` | 10 | 0.9895 | 1.0 | 1.0 | 1.0 |

해석:

- 세 variant 모두 곰 GT를 거의 완벽하게 hit했다.
- 따라서 285 단일 이미지는 metric 변별력이 없다.
- 다만 LVIS decode, postprocess 후 pred mask, IoU 계산, recall 계산 경로가 정상 작동함을 확인했다.
- 285에서의 qualitative 차이(`Hybrid-M32-raw`가 곰 얼굴/눈 주변에 더 의미 있게 point를 유지)는 여전히 의미 있지만, GT가 큰 곰 1개뿐이라 recall metric에서는 모두 saturation된다.

---

### Phase 6 Result — 5 Images × 3 Variants

비교 variant:

```text
UniformOnly-128
Hybrid-M32-raw
Hybrid-M32-rank_percentile
```

평균 결과:

| Variant | pred_after mean | R@0.50 | R@0.75 | mean R@[.50:.95] | duplicate before→after |
|---|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 32.6 | 0.5775 | 0.5164 | 0.5108 | 1073.8 → 0 |
| `Hybrid-M32-raw` | 39.2 | 0.5836 | 0.5614 | 0.5237 | 877.8 → 0 |
| `Hybrid-M32-rank_percentile` | 37.0 | 0.5811 | 0.5589 | 0.5184 | 905.0 → 0 |

초기 5-image LVIS smoke 기준으로는 `Hybrid-M32-raw`가 가장 좋은 평균 성능을 보였다.

주요 관찰:

1. `Hybrid-M32-raw`는 `UniformOnly-128`보다 postprocess 후 더 많은 mask를 유지했다.
2. `Hybrid-M32-raw`는 평균 `R@0.75`와 `mean R@[.50:.95]`에서 가장 높았다.
3. `Hybrid-M32-rank_percentile`은 `Hybrid-M32-raw`보다 약간 낮지만, `UniformOnly-128`보다는 평균적으로 높았다.
4. 모든 variant에서 postprocess 후 `duplicate_iou_098_count_after = 0`이었다.
5. 다만 이미지별 우위는 일관적이지 않았다.

이미지별 mean recall:

| Image | GT count | Uniform | Hybrid-M32-raw | Hybrid-M32-rank |
|---:|---:|---:|---:|---:|
| 139 | 18 | 0.3889 | 0.4000 | 0.3833 |
| 285 | 1 | 1.0000 | 1.0000 | 1.0000 |
| 632 | 80 | 0.1150 | 0.0938 | 0.0838 |
| 724 | 4 | 0.3250 | 0.4000 | 0.4000 |
| 776 | 4 | 0.7250 | 0.7250 | 0.7250 |

해석:

```text
Hybrid-M32-raw는 평균적으로 UniformOnly보다 소폭 우수하지만,
dense scene인 000000000632에서는 UniformOnly가 더 높은 recall을 보였다.
```

이는 WGSM-guided prompt가 salient/object-like region으로 prompt를 더 잘 유도하는 대신, GT instance가 이미지 전체에 넓고 조밀하게 분포한 장면에서는 uniform coverage가 더 유리할 수 있음을 시사한다.

---

### Failure/Boundary Case Analysis — 000000000632

`000000000632.jpg`는 GT instance가 80개인 dense indoor scene이다.

결과:

| Variant | pred_after | R@0.50 | R@0.75 | mean R@[.50:.95] | below-0.5 GT count |
|---|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 44 | 0.1375 | 0.1375 | 0.1150 | 69 |
| `Hybrid-M32-raw` | 51 | 0.1125 | 0.1125 | 0.0938 | 71 |
| `Hybrid-M32-rank_percentile` | 47 | 0.1000 | 0.1000 | 0.0838 | 72 |

Overlay diagnosis 저장 위치:

```text
WGSM/SAM evaluation/phase6_lvis_gt_metric_smoke/phase6_632_overlay_diagnosis/
```

대표 이미지:

```text
000000000632_gt_and_3variant_postprocess_overlay.png
```

육안 분석 결과:

- 632는 큰 객체 하나를 맞히는 문제가 아니라, 방 안의 많은 작은/중간 물체를 얼마나 넓게 건드리느냐의 문제다.
- `UniformOnly-128`은 object-aware하지 않지만, 포인트가 넓게 흩어져 medium object를 더 많이 hit했다.
- `Hybrid-M32-raw`는 postprocess 후 mask 수가 더 많았지만, GT instance 다양성 측면에서는 coverage가 더 낮았다.
- `Hybrid-M32-rank_percentile`은 이 dense scene에서 가장 낮은 recall을 보였다.

따라서 632는 `Hybrid-M32-raw`의 실패라기보다 다음 trade-off를 보여주는 boundary case로 해석한다.

```text
WGSM-guided prompts improve object-centric placement in some scenes,
but can lose coverage on dense multi-instance scenes where uniform spatial coverage is valuable.
```

---

### Size-Stratified Analysis — 000000000632

632에서 Uniform이 이긴 이유를 확인하기 위해 LVIS GT area를 COCO 기준 size bucket으로 나누었다.

Size bucket:

```text
small:  area < 32^2
medium: 32^2 <= area < 96^2
large:  area >= 96^2
```

GT 분포:

| Size | GT count |
|---|---:|
| small | 68 |
| medium | 10 |
| large | 2 |

결과:

| Variant | small R50 | medium R50 | large R50 | small mR | medium mR | large mR |
|---|---:|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 0.0 | 0.9 | 1.0 | 0.0 | 0.72 | 1.0 |
| `Hybrid-M32-raw` | 0.0 | 0.7 | 1.0 | 0.0 | 0.55 | 1.0 |
| `Hybrid-M32-rank_percentile` | 0.0 | 0.6 | 1.0 | 0.0 | 0.47 | 1.0 |

중요한 결론:

```text
632에서 UniformOnly가 이긴 이유는 small-object recall 때문이 아니라 medium-object coverage 때문이다.
```

세 variant 모두 small object는 전혀 hit하지 못했다.

```text
small GT = 68
small R50 = 0.0 for all variants
```

large object도 모두 잘 잡았다.

```text
large GT = 2
large R50 = 1.0 for all variants
```

따라서 변별력은 medium object에서 발생했다.

```text
UniformOnly medium R50 = 0.9
Hybrid-M32-raw medium R50 = 0.7
Hybrid-M32-rank_percentile medium R50 = 0.6
```

이 결과는 다음을 의미한다.

1. 현재 pipeline의 small-object recall은 매우 약하다.
2. 632에서 Uniform의 우위는 medium object가 이미지 전역에 퍼져 있고, uniform coverage가 이를 더 잘 건드렸기 때문이다.
3. Hybrid는 salient region에 더 집중되지만, dense indoor scene의 medium object 다양성은 일부 놓칠 수 있다.

---

## Phase 6.5 — `uniform_fraction` Ablation

### Motivation

이전에는 `uniform_fraction=0.5`, 즉 weighted branch와 uniform branch를 1:1로 섞는 설정을 기본으로 사용했다.

하지만 632 분석에서 다음 trade-off가 드러났다.

```text
WGSM-guided weighted prompts can be more object-aware,
but uniform prompts preserve spatial coverage in dense multi-instance scenes.
```

따라서 다음 질문을 실험으로 확인했다.

```text
Uniform과 Wavelet/WGSM 비율을 꼭 1:1로 해야 하는가?
```

---

### Variants

M과 stage quality는 고정하고, `uniform_fraction`만 바꾸었다.

```text
max_active_regions = 32
stage_quality_normalization = raw
total_budget = 128
```

비교 variant:

| Variant | uniform_fraction | weighted budget | uniform budget |
|---|---:|---:|---:|
| `UniformOnly-128` | 1.00 | 0 | 128 |
| `Hybrid-M32-raw-u0.25` | 0.25 | 96 | 32 |
| `Hybrid-M32-raw-u0.50` | 0.50 | 64 | 64 |
| `Hybrid-M32-raw-u0.75` | 0.75 | 32 | 96 |

`Hybrid-M32-raw-u0.25`와 `Hybrid-M32-raw-u0.75`는 `evaluate_budget_controller_with_sam.py`의 `VARIANTS`에 추가했다.

실행 결과 저장 위치:

```text
WGSM/SAM evaluation/phase6_uniform_fraction_ablation/m32_raw_u025_u075_5img/
```

LVIS metric 결과 저장 위치:

```text
WGSM/SAM evaluation/phase6_uniform_fraction_ablation/
```

생성 파일:

```text
lvis_gt_metric_5img_uniform_fraction_ablation.csv
lvis_gt_metric_5img_uniform_fraction_ablation_by_variant.csv
lvis_gt_metric_5img_uniform_fraction_ablation_details.json
```

---

### SAM Run Diagnostics

`u0.25`와 `u0.75` 모두 5개 이미지에서 `points_sent=128`, `masks_returned=128`, `status=ok`를 만족했다.

다만 `u0.25`는 weighted budget이 96으로 커지면서 일부 이미지에서 backfill이 발생했다.

| Image | `u0.25` weighted/uniform/backfill | `u0.75` weighted/uniform/backfill |
|---:|---:|---:|
| 139 | 96 / 32 / 0 | 32 / 96 / 0 |
| 285 | 96 / 32 / 0 | 32 / 96 / 0 |
| 632 | 93 / 32 / 3 | 32 / 96 / 0 |
| 724 | 95 / 32 / 1 | 32 / 96 / 0 |
| 776 | 96 / 32 / 0 | 32 / 96 / 0 |

해석:

```text
uniform_fraction=0.25, 즉 weighted budget=96까지 늘리면 일부 이미지에서는 WGSM weighted branch가 예산을 완전히 채우지 못한다.
```

이는 weighted branch를 과도하게 키울 경우 후보/dedup/quota 구조상 안정성이 낮아질 수 있음을 보여준다.

---

### LVIS Metric Result — 5 Images

평균 결과:

| Variant | pred_after mean | R@0.50 | R@0.75 | mean R@[.50:.95] | duplicate before |
|---|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 32.6 | 0.5775 | 0.5164 | 0.5108 | 1073.8 |
| `Hybrid-M32-raw-u0.25` | 36.0 | 0.5861 | 0.5639 | 0.5065 | 1069.4 |
| `Hybrid-M32-raw-u0.50` | 39.2 | 0.5836 | 0.5614 | 0.5237 | 877.8 |
| `Hybrid-M32-raw-u0.75` | 39.4 | 0.5861 | 0.5639 | 0.5221 | 986.6 |

이미지별 mean recall:

| Image | GT count | Uniform | u0.25 | u0.50 | u0.75 |
|---:|---:|---:|---:|---:|---:|
| 139 | 18 | 0.3889 | 0.4000 | 0.4000 | 0.4056 |
| 285 | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 632 | 80 | 0.1150 | 0.1075 | 0.0938 | 0.1050 |
| 724 | 4 | 0.3250 | 0.3000 | 0.4000 | 0.3750 |
| 776 | 4 | 0.7250 | 0.7250 | 0.7250 | 0.7250 |

---

### Interpretation

현재 5-image LVIS smoke 기준에서는 `uniform_fraction=0.50`이 가장 안정적인 균형점으로 보인다.

`u0.50`의 장점:

1. `mean R@[.50:.95]`가 가장 높다.
2. duplicate before count가 가장 낮다.
3. postprocess 후 mask 수가 높다.
4. weighted branch와 uniform branch 사이의 coverage/objectness trade-off가 가장 안정적이다.

`u0.25`의 특징:

- R@0.50/R@0.75는 최고 또는 공동 최고다.
- 하지만 `mean R@[.50:.95]`는 hybrid 중 가장 낮다.
- weighted budget이 96으로 커지면서 632/724에서 backfill이 발생했다.
- 낮은 IoU threshold hit는 늘 수 있지만, 높은 IoU까지 평균 내면 품질이 떨어지는 경향이 있다.

`u0.75`의 특징:

- R@0.50/R@0.75는 최고 또는 공동 최고다.
- `mean R@[.50:.95]`도 `u0.50`과 거의 비슷하다.
- 하지만 duplicate before count가 `u0.50`보다 높다.
- uniform coverage를 늘리면 dense scene에는 도움이 될 수 있지만, UniformOnly의 중복/배경 mask 경향이 일부 다시 증가한다.

`UniformOnly-128`의 위치:

- 632 dense scene에서는 여전히 강하다.
- 그러나 평균적으로는 `Hybrid-M32-raw-u0.50`보다 낮다.
- 따라서 현재 smoke 기준에서는 "그냥 UniformOnly가 제일 낫다"는 결론은 아니다.

---

### Decision

현재 대표 hybrid variant는 계속 `Hybrid-M32-raw-u0.50`으로 유지한다.

```text
Hybrid-M32-raw-u0.50 is the current main candidate.
```

이유:

1. 5-image LVIS smoke에서 가장 높은 `mean R@[.50:.95]`를 보였다.
2. duplicate before count가 가장 낮았다.
3. weighted/uniform 예산이 모두 안정적으로 채워졌다.
4. `u0.25`처럼 weighted shortfall/backfill이 발생하지 않았다.
5. `u0.75`와 성능은 비슷하지만 더 적은 duplicate를 보였다.

따라서 예전 질문:

```text
Uniform과 Wavelet/WGSM 비율을 꼭 1:1로 해야 하는가?
```

에 대한 현재 답은 다음과 같다.

```text
아직 최종 결론은 아니지만, 5-image LVIS smoke에서는 1:1이 꽤 합리적인 sweet spot으로 보인다.
```

---

### Remaining Questions

아직 결론 내릴 수 없는 부분:

1. 5개 이미지는 너무 작다. 50장 이상에서 재확인이 필요하다.
2. small-object recall은 모든 variant에서 매우 낮다.
3. 632 같은 dense indoor scene에서 Uniform coverage가 강한 조건을 더 분석해야 한다.
4. `u0.75`가 더 큰 subset에서 `u0.50`을 이길 가능성은 아직 남아 있다.
5. postprocess duplicate threshold가 small/medium object recall에 미치는 영향은 별도 ablation이 필요하다.

---

### Next Step

다음 실험은 50-image LVIS subset으로 확장하는 것이다.

추천 비교군:

```text
UniformOnly-128
Hybrid-M32-raw-u0.50
Hybrid-M32-raw-u0.75
Hybrid-M32-rank_percentile
```

`Hybrid-M32-raw-u0.25`는 현재 smoke 기준으로는 주요 후보에서 제외하고, weighted-heavy diagnostic variant로만 유지한다.

---

## Phase 7 — 50-Image LVIS Smoke Test

### Purpose

5-image smoke test는 빠른 설계 검증에는 유용하지만, 표본 수가 너무 작다.

Phase 7의 목적은 다음을 확인하는 것이다.

1. 5-image에서 관찰한 Hybrid 우위가 더 큰 subset에서도 유지되는가?
2. `Hybrid-M32-raw-u0.50`이 여전히 가장 안정적인 대표 후보인가?
3. `Hybrid-M32-rank_percentile`의 stage quality normalization이 실제 GT recall에도 도움이 되는가?
4. dense scene에서 Uniform coverage가 강한 현상이 더 큰 subset에서도 관찰되는가?

---

### Experimental Setup

입력 이미지는 `data/val2017`의 파일명 정렬 기준 앞 50장을 사용했다.

실행 command:

```bash
python3 evaluate_budget_controller_with_sam.py \
  --variants UniformOnly-128,Hybrid-M32-raw,Hybrid-M32-raw-u0.75,Hybrid-M32-rank_percentile \
  --max-images 50 \
  --save-masks \
  --output-dir "SAM evaluation/phase7_lvis_50img" \
  --run-name "run_50img_4variant_v1"
```

SAM run 결과:

```text
50 images × 4 variants = 200 rows
all rows status = ok
points_sent = 128
masks_returned = 128
```

LVIS metric 계산 command:

```bash
python3 evaluate_lvis_metrics_for_run.py \
  --run-dir "SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1"
```

결과 저장 위치:

```text
WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/lvis_metrics/
```

생성 파일:

```text
lvis_gt_metric_by_case.csv
lvis_gt_metric_by_variant.csv
lvis_gt_metric_details.json
lvis_gt_metric_skipped.json
```

---

### LVIS Coverage

50개 이미지 중 2개는 LVIS val annotation에 존재하지 않아 metric 단계에서 skip되었다.

Skipped image IDs:

```text
000000002261
000000003255
```

따라서 실제 LVIS metric은 48개 이미지 기준이다.

```text
evaluated images = 48
evaluated rows = 192
skipped rows = 8  # 2 images × 4 variants
GT instance sum = 693
```

GT 분포:

```text
mean GT count per image = 13.86
max GT count = 162
top GT counts = 162, 80, 67, 63, 27
```

---

### Main Result — By Variant

| Variant | n images | pred_after mean | R@0.50 | R@0.75 | mean R@[.50:.95] | duplicate before | duplicate after |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UniformOnly-128` | 48 | 32.15 | 0.5052 | 0.4023 | 0.3880 | 1008.6 | 0.0 |
| `Hybrid-M32-raw` | 48 | 35.56 | 0.5113 | 0.4477 | 0.4076 | 760.9 | 0.0 |
| `Hybrid-M32-raw-u0.75` | 48 | 36.02 | 0.5440 | 0.4275 | 0.4044 | 813.4 | 0.0 |
| `Hybrid-M32-rank_percentile` | 48 | 35.19 | 0.5283 | 0.4709 | 0.4251 | 738.1 | 0.0 |

Key result:

```text
Hybrid-M32-rank_percentile is the best variant in the 50-image LVIS smoke test.
```

Compared with `UniformOnly-128`:

| Metric | Uniform | Best Hybrid (`rank_percentile`) | Difference |
|---|---:|---:|---:|
| R@0.50 | 0.5052 | 0.5283 | +0.0231 |
| R@0.75 | 0.4023 | 0.4709 | +0.0686 |
| mean R@[.50:.95] | 0.3880 | 0.4251 | +0.0371 |
| duplicate before | 1008.6 | 738.1 | -270.5 |

This is the first larger-subset evidence that WGSM-guided hybrid prompt selection improves class-agnostic LVIS recall over uniform-only prompting.

---

### Interpretation

#### 1. UniformOnly is no longer competitive as the main candidate

In the 5-image smoke test, `UniformOnly-128` was still competitive because of the dense image `000000000632`.
However, over 48 LVIS-evaluable images, it becomes the weakest variant among the four.

```text
UniformOnly mean R@[.50:.95] = 0.3880
Best Hybrid mean R@[.50:.95] = 0.4251
```

Uniform remains useful as a baseline and as a coverage diagnostic, but not as the current main candidate.

#### 2. `Hybrid-M32-rank_percentile` becomes the best variant

Earlier 5-image results suggested that `Hybrid-M32-raw-u0.50` was the safest main candidate.
The 50-image result changes that interpretation.

`Hybrid-M32-rank_percentile` achieves:

```text
best R@0.75
best mean R@[.50:.95]
lowest duplicate before count
```

This suggests that stage quality normalization may provide a real benefit once evaluated on a larger subset.

This is important because previous budget-controller diagnostics showed that `rank_percentile` has a known issue:

```text
H2 sparse-stage bonus
```

Despite this concern, the 50-image LVIS smoke result indicates that the normalization is not merely a diagnostic artifact; it may improve post-SAM proposal recall in practice.

#### 3. `Hybrid-M32-raw-u0.75` improves R@0.50 but not high-IoU averaged recall

`Hybrid-M32-raw-u0.75` has the best R@0.50:

```text
R@0.50 = 0.5440
```

But its `mean R@[.50:.95]` is lower than `Hybrid-M32-rank_percentile` and slightly lower than `Hybrid-M32-raw`.

Interpretation:

```text
More uniform coverage helps low-threshold object hitting,
but does not necessarily improve high-quality mask alignment.
```

This matches the earlier intuition that increasing uniform fraction improves coverage but can reintroduce background/duplicate behavior.

#### 4. `Hybrid-M32-raw` remains a stable improvement over UniformOnly

`Hybrid-M32-raw` is not the best 50-image variant, but it remains useful.

Compared with `UniformOnly-128`:

```text
mean R@[.50:.95]: 0.3880 → 0.4076
R@0.75:            0.4023 → 0.4477
duplicate before:  1008.6 → 760.9
```

It is still the most interpretable hybrid baseline because it avoids stage quality normalization.

---

### Pairwise Image-Level Comparison

#### `Hybrid-M32-raw` vs `UniformOnly-128`

```text
wins / ties / losses = 21 / 14 / 13
mean mR difference = +0.01965
```

Largest wins for `Hybrid-M32-raw`:

| Image | GT count | Hybrid raw mR | Uniform mR | Difference |
|---:|---:|---:|---:|---:|
| 885 | 10 | 0.4400 | 0.1700 | +0.2700 |
| 3156 | 4 | 0.5750 | 0.3500 | +0.2250 |
| 2006 | 13 | 0.3846 | 0.1769 | +0.2077 |
| 1353 | 6 | 0.5500 | 0.3833 | +0.1667 |
| 1675 | 3 | 0.9333 | 0.7667 | +0.1667 |

Largest losses for `Hybrid-M32-raw`:

| Image | GT count | Hybrid raw mR | Uniform mR | Difference |
|---:|---:|---:|---:|---:|
| 1490 | 1 | 0.0000 | 0.3000 | -0.3000 |
| 5060 | 4 | 0.1750 | 0.4500 | -0.2750 |
| 1268 | 3 | 0.3333 | 0.5667 | -0.2333 |
| 785 | 8 | 0.0750 | 0.2000 | -0.1250 |
| 2149 | 9 | 0.7111 | 0.7889 | -0.0778 |

Interpretation:

```text
Hybrid-M32-raw improves more images than it hurts, but the effect is not uniform across all scenes.
```

#### `Hybrid-M32-rank_percentile` vs `Hybrid-M32-raw`

```text
wins / ties / losses = 10 / 30 / 8
mean mR difference = +0.01742
```

This is a subtle but meaningful result:

- many images are tied,
- but the wins of `rank_percentile` are large enough to improve the average,
- and the losses are comparatively small.

Largest wins for `rank_percentile` over raw:

| Image | GT count | rank mR | raw mR | Difference |
|---:|---:|---:|---:|---:|
| 5037 | 4 | 0.7750 | 0.4500 | +0.3250 |
| 1268 | 3 | 0.6000 | 0.3333 | +0.2667 |
| 3553 | 5 | 0.4800 | 0.3200 | +0.1600 |
| 4795 | 5 | 0.6200 | 0.4800 | +0.1400 |
| 5001 | 6 | 0.4667 | 0.4333 | +0.0333 |

Largest losses:

| Image | GT count | rank mR | raw mR | Difference |
|---:|---:|---:|---:|---:|
| 1584 | 9 | 0.2778 | 0.3333 | -0.0556 |
| 2157 | 162 | 0.1062 | 0.1315 | -0.0253 |
| 2006 | 13 | 0.3615 | 0.3846 | -0.0231 |
| 139 | 18 | 0.3833 | 0.4000 | -0.0167 |
| 872 | 9 | 0.2667 | 0.2778 | -0.0111 |

Interpretation:

```text
rank_percentile does not improve every image, but its positive cases are larger than its negative cases.
```

This makes `Hybrid-M32-rank_percentile` the current best empirical candidate, while `Hybrid-M32-raw` remains the cleaner diagnostic baseline.

---

### GT Count Bin Analysis

To check whether dense scenes behave differently, images were grouped by GT instance count.

Comparison: `Hybrid-M32-raw - UniformOnly-128` in mean recall.

| GT count bin | n images | mean mR diff | wins | losses | ties |
|---|---:|---:|---:|---:|---:|
| 1 | 4 | -0.0750 | 0 | 1 | 3 |
| 2–5 | 18 | +0.0174 | 8 | 4 | 7 |
| 6–20 | 20 | +0.0520 | 12 | 5 | 3 |
| 21+ | 5 | -0.0218 | 1 | 4 | 0 |

Key observation:

```text
Hybrid-M32-raw is strongest on medium-complexity images with 6–20 GT instances,
but dense scenes with 21+ GT instances still tend to favor UniformOnly.
```

This confirms the trend first observed in `000000000632`.

Interpretation:

- WGSM-guided prompts help when there are several meaningful objects/regions to guide toward.
- When the image is extremely dense, uniform spatial coverage can still be valuable.
- The method’s current weakness is dense multi-instance coverage, not large-object segmentation.

---

### Updated Decision After 50-Image Test

The main empirical candidate should be updated.

Previous 5-image decision:

```text
Main candidate = Hybrid-M32-raw-u0.50
```

Updated 50-image decision:

```text
Main empirical candidate = Hybrid-M32-rank_percentile
Main diagnostic/interpretable candidate = Hybrid-M32-raw
```

Current ranking:

| Rank | Variant | Role |
|---:|---|---|
| 1 | `Hybrid-M32-rank_percentile` | best empirical candidate |
| 2 | `Hybrid-M32-raw` | interpretable hybrid baseline |
| 3 | `Hybrid-M32-raw-u0.75` | coverage-heavy hybrid diagnostic |
| 4 | `UniformOnly-128` | baseline |

Important nuance:

`Hybrid-M32-rank_percentile` should not be treated as fully solved.
It still has the known `H2 sparse-stage bonus` issue from Budget Controller analysis.
However, the 50-image result suggests that this normalization can improve actual LVIS recall despite that concern.

Therefore, the next analysis should inspect:

```text
stage/source distribution of successful rank_percentile cases
whether H2-driven gains correspond to real GT hits or incidental bias
failure cases where rank_percentile loses to raw
```

---

### Current Research Interpretation

The 50-image LVIS smoke result supports the central direction of the project.

Concise interpretation:

```text
WGSM-guided hybrid prompt selection outperforms UniformOnly on class-agnostic LVIS recall over a 48-image evaluable subset. The best current variant is Hybrid-M32-rank_percentile, which improves both R@0.75 and mean Recall@[.50:.95] while reducing pre-postprocess duplicate masks. However, dense multi-instance scenes remain challenging, and uniform spatial coverage can still outperform hybrid selection in those cases.
```

This is a stronger result than the 5-image smoke test because:

1. the sample size is larger,
2. UniformOnly is clearly below the best hybrid,
3. the best variant changed from raw to rank_percentile, revealing a real design axis,
4. the dense-scene failure mode is reproducible rather than anecdotal.

---

### Next Steps After Phase 7

Recommended next steps:

1. Add this Phase 7 result to README/summary tables.
2. Analyze `Hybrid-M32-rank_percentile` gains by source stage and query provenance.
3. Inspect top win/loss images visually:

```text
rank wins: 5037, 1268, 3553, 4795
rank losses: 1584, 2157, 2006, 139
raw losses to Uniform: 1490, 5060, 1268, 785
```

4. Add size-stratified recall for the 48-image subset.
5. Consider a 100-image LVIS subset after the stage/provenance analysis.

---

## Phase 8 — Rank Percentile vs Raw Provenance Analysis

### Purpose

Phase 7에서 `Hybrid-M32-rank_percentile`이 50-image LVIS evaluation의 best variant로 올라왔다.

하지만 이전 Budget Controller 분석에서 `rank_percentile`에는 다음과 같은 우려가 있었다.

```text
H2 sparse-stage bonus
```

즉 후보 수가 적은 stage가 rank normalization에서 과도하게 보호받아, 실제로 좋은 후보라서가 아니라 stage-local rank 구조 때문에 선택될 수 있다는 문제다.

따라서 Phase 8은 단순 smoke-test 원인 분석이 아니라, 50-image LVIS evaluation에서 관찰된 rank_percentile 우위가 어떤 query provenance에서 발생했는지 검증하기 위한 분석이다.

Phase 8의 목적은 다음 질문에 답하는 것이다.

```text
rank_percentile이 raw보다 더 많이 맞힌 GT는 어떤 source/source_stage에서 온 query 때문인가?
```

특히 확인할 것:

1. rank-only GT hit가 uniform branch에서 온 우연한 hit인가?
2. 아니면 WGSM weighted branch 내부의 H1/H2/H3 재분배에서 온 진짜 효과인가?
3. 높은 IoU threshold에서도 같은 경향이 유지되는가?
4. rank가 지는 경우 raw-only hit는 어떤 stage에서 나오는가?

---

### Experimental Setup

Phase 7의 50-image 결과에서 rank와 raw의 win/loss가 큰 대표 이미지 8개를 선택했다.

Rank wins over raw:

```text
000000005037
000000001268
000000003553
000000004795
```

Rank losses against raw:

```text
000000001584
000000002157
000000002006
000000000139
```

비교 variant:

```text
Hybrid-M32-raw
Hybrid-M32-rank_percentile
```

Phase 8을 위해 `evaluate_budget_controller_with_sam.py`의 `smoke_report.json`에 per-query provenance를 추가했다.

추가된 필드:

```json
{
  "query_order_contract": "final_queries[i] corresponds to masks.npz points[i], masks[i], and scores[i] before postprocess; PostprocessResult.kept_indices are indices into this list.",
  "final_queries": [
    {
      "query_index": 0,
      "x": 0.0,
      "y": 0.0,
      "source": "weighted | uniform | backfill",
      "source_stage": "H1 | H2 | H3 | null",
      "region_id": "...",
      "quality": 0.0,
      "metadata": {}
    }
  ]
}
```

중요한 index contract:

```text
final_queries[i]
== masks.npz["points"][i]
== masks.npz["masks"][i]
== masks.npz["scores"][i]
```

따라서 postprocess의 `kept_indices`와 GT-hit pred index를 `final_queries[index]`로 직접 연결할 수 있다.

Phase 8 run:

```text
WGSM/SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_with_query_provenance_v2/
```

분석 script:

```text
WGSM/evaluate_rank_vs_raw_provenance.py
```

결과 저장 위치:

```text
WGSM/SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_analysis/
```

생성 파일:

```text
rank_vs_raw_gt_hit_summary.csv
rank_vs_raw_hit_provenance.csv
rank_vs_raw_hit_provenance_summary_by_stage.csv
rank_vs_raw_hit_details.json
```

---

### Method

각 image/GT instance에 대해 raw와 rank 각각에서 postprocess 후 pred mask 중 best IoU mask를 찾았다.

그 후 threshold별로 다음 네 그룹을 정의했다.

```text
rank_only:    rank는 hit, raw는 miss
raw_only:     raw는 hit, rank는 miss
shared:       둘 다 hit
both_missed:  둘 다 miss
```

분석 threshold:

```text
IoU >= 0.50
IoU >= 0.75
```

각 hit mask에 대해 다음 provenance를 기록했다.

```text
source
source_stage
stage_or_source
region_id
quality
jitter_role
stage_pool_size
GT size bucket
```

---

### GT Hit Summary

IoU ≥ 0.50 기준:

| Image | GT count | raw hits | rank hits | rank-only | raw-only | shared | missed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5037 | 4 | 2 | 4 | 2 | 0 | 2 | 0 |
| 1268 | 3 | 1 | 2 | 1 | 0 | 1 | 1 |
| 3553 | 5 | 2 | 3 | 1 | 0 | 2 | 2 |
| 4795 | 5 | 4 | 4 | 0 | 0 | 4 | 1 |
| 1584 | 9 | 4 | 3 | 0 | 1 | 3 | 5 |
| 2157 | 162 | 28 | 24 | 0 | 4 | 24 | 134 |
| 2006 | 13 | 7 | 6 | 0 | 1 | 6 | 6 |
| 139 | 18 | 10 | 10 | 0 | 0 | 10 | 8 |

IoU ≥ 0.75 기준:

| Image | GT count | raw hits | rank hits | rank-only | raw-only | shared | missed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5037 | 4 | 2 | 3 | 1 | 0 | 2 | 1 |
| 1268 | 3 | 1 | 2 | 1 | 0 | 1 | 1 |
| 3553 | 5 | 2 | 3 | 1 | 0 | 2 | 2 |
| 4795 | 5 | 2 | 3 | 1 | 0 | 2 | 2 |
| 1584 | 9 | 3 | 3 | 0 | 0 | 3 | 6 |
| 2157 | 162 | 25 | 19 | 0 | 6 | 19 | 137 |
| 2006 | 13 | 5 | 5 | 0 | 0 | 5 | 8 |
| 139 | 18 | 8 | 8 | 0 | 0 | 8 | 10 |

요약:

| Threshold | rank-only | raw-only | shared |
|---:|---:|---:|---:|
| IoU ≥ 0.50 | 4 | 6 | 52 |
| IoU ≥ 0.75 | 4 | 6 | 42 |

이 8개 이미지는 rank win/loss를 의도적으로 섞은 subset이므로, raw-only가 더 많다고 해서 Phase 7 평균 결과와 모순되는 것은 아니다.
여기서 중요한 것은 rank-only hit가 어떤 provenance에서 나왔는지다.

---

### Provenance of Rank-Only Hits

IoU ≥ 0.50 기준 rank-only hit:

| source | count |
|---|---:|
| weighted | 4 |
| uniform | 0 |

Stage distribution:

| source_stage | count |
|---|---:|
| H1 | 2 |
| H2 | 1 |
| H3 | 1 |

GT size:

| GT size | count |
|---|---:|
| small | 3 |
| medium | 1 |
| large | 0 |

Jitter role:

| jitter_role | count |
|---|---:|
| jit_seed | 3 |
| jit_copy | 1 |

IoU ≥ 0.75 기준 rank-only hit:

| source | count |
|---|---:|
| weighted | 4 |
| uniform | 0 |

Stage distribution:

| source_stage | count |
|---|---:|
| H1 | 3 |
| H2 | 1 |
| H3 | 0 |

GT size:

| GT size | count |
|---|---:|
| small | 2 |
| medium | 1 |
| large | 1 |

중요한 결론:

```text
rank-only hit는 uniform branch에서 온 것이 아니라 전부 WGSM weighted branch에서 나왔다.
```

그리고 높은 IoU 기준에서는 rank-only hit가 H3가 아니라 H1/H2에 집중되었다.

```text
IoU ≥ 0.75 rank-only:
H1 = 3
H2 = 1
H3 = 0
```

이는 rank_percentile이 단순히 uniform safety net 덕분에 이긴 것이 아니라, weighted branch 내부에서 H1/H2 후보를 실제 GT-hit query로 살려낸다는 증거다.

---

### Provenance of Raw-Only Hits

IoU ≥ 0.50 기준 raw-only hit:

| source_stage/source | count |
|---|---:|
| H1 | 2 |
| H3 | 3 |
| uniform | 1 |

GT size:

| GT size | count |
|---|---:|
| small | 5 |
| medium | 1 |

IoU ≥ 0.75 기준 raw-only hit:

| source_stage/source | count |
|---|---:|
| H1 | 1 |
| H2 | 2 |
| H3 | 2 |
| uniform | 1 |

GT size:

| GT size | count |
|---|---:|
| small | 4 |
| medium | 2 |

해석:

- raw-only hit도 완전히 H3만으로 구성되지는 않는다.
- 하지만 IoU ≥ 0.50 기준에서는 H3가 가장 큰 비중을 차지한다.
- dense scene인 `000000002157`에서 raw-only가 많이 발생했다.

이는 raw의 H3-biased selection이 일부 dense/complex scene에서는 여전히 유리할 수 있음을 보여준다.

---

### Shared Hit Provenance

IoU ≥ 0.50 shared hits:

| Query view | uniform | weighted |
|---|---:|---:|
| rank query | 24 | 28 |
| raw query | 26 | 26 |

Shared hit에서 uniform branch의 기여가 매우 크다.

이는 다음을 의미한다.

```text
Hybrid 구조에서 uniform branch는 여전히 중요한 safety net이다.
```

Weighted shared hit의 stage 분포:

| Query view | H1 | H2 | H3 |
|---|---:|---:|---:|
| rank query | 4 | 8 | 16 |
| raw query | 3 | 5 | 18 |

rank_percentile은 shared hit에서도 H2 비중을 늘리고 H3 비중을 줄이는 경향을 보인다.

---

### Representative Rank-Only Examples

#### `000000005037`

Rank-only hit 1:

```text
GT size: medium
IoU: 0.9489
source: weighted
source_stage: H2
jitter_role: jit_seed
stage_pool_size: 4
```

Rank-only hit 2:

```text
GT size: small
IoU: 0.6818
source: weighted
source_stage: H3
jitter_role: jit_seed
stage_pool_size: 5
```

특히 H2 seed가 medium GT를 IoU 0.9489로 맞힌 사례는 rank_percentile의 긍정적 메커니즘을 잘 보여준다.

#### `000000001268`

Rank-only hit:

```text
GT size: small
IoU: 0.8584
source: weighted
source_stage: H1
jitter_role: jit_seed
stage_pool_size: 6
```

#### `000000003553`

Rank-only hit:

```text
GT size: small
IoU: 0.8856
source: weighted
source_stage: H1
jitter_role: jit_copy
stage_pool_size: 14
```

이 사례는 jitter copy가 단순한 중복이 아니라 실제 small GT hit에 기여할 수 있음을 보여준다.

---

### Interpretation

Phase 8 provenance 결과는 Phase 7의 rank_percentile 우위를 메커니즘 측면에서 일부 설명한다.

핵심 결론:

```text
rank_percentile의 추가 GT hit는 uniform branch의 우연한 hit가 아니라, WGSM weighted branch 내부의 stage 재분배에서 발생했다.
```

더 구체적으로:

1. rank-only hit는 모두 weighted branch에서 나왔다.
2. IoU ≥ 0.75 기준 rank-only hit는 H1/H2에서만 나왔다.
3. rank_percentile은 H3 dominance를 줄이고, raw quality scale에서 눌릴 수 있던 H1/H2 후보를 실제 GT-hit query로 살려낸다.
4. shared hit에서도 rank는 raw보다 H2 비중이 높고 H3 비중이 낮다.
5. raw-only hit도 존재하며, 특히 dense scene에서는 raw/H3-biased selection이 여전히 유리할 수 있다.

따라서 현재 해석은 다음과 같다.

```text
Stage-wise rank percentile normalization is not merely a score calibration artifact.
It changes the provenance of successful GT hits by allowing useful H1/H2 candidates to survive selection.
```

하지만 다음 caveat도 유지해야 한다.

```text
H2 sparse-stage bonus is still unresolved.
```

즉 rank_percentile이 경험적으로 좋은 결과를 내고, 실제 H1/H2 hit를 늘리는 증거도 있지만, 이게 완전히 잘 정규화된 stage calibration이라는 뜻은 아니다.
더 큰 subset에서 source-stage별 GT hit 통계를 다시 확인해야 한다.

---

### Updated Decision After Phase 8

Phase 7 이후 결정:

```text
Main empirical candidate = Hybrid-M32-rank_percentile
Main diagnostic candidate = Hybrid-M32-raw
```

Phase 8 결과는 이 결정을 강화한다.

이유:

1. rank-only hit가 모두 weighted branch에서 나왔다.
2. 높은 IoU 기준 rank-only hit는 H1/H2 중심이었다.
3. rank가 이긴 대표 이미지에서 추가 GT hit가 실제로 존재했다.
4. rank의 이득이 단순히 uniform branch나 postprocess 우연으로 설명되지 않는다.

따라서 현재 main empirical candidate는 계속:

```text
Hybrid-M32-rank_percentile
```

로 둔다.

다만 최종 후보 확정 전에는 다음 분석이 필요하다.

```text
48-image 전체 provenance 분석
size-stratified recall over 48 images
rank win/loss overlay visualization
```

---

### Next Step

다음 우선순위:

1. Phase 8 대표 win/loss overlay 생성

```text
GT / raw / rank
hit point 표시
rank-only와 raw-only를 색으로 구분
```

2. 48-image 전체 size-stratified recall 계산
3. 48-image 전체 provenance 재실행 여부 결정

현재는 8-image 대표 subset만으로도 rank_percentile의 메커니즘을 설명할 수 있는 초기 근거가 확보되었다.

---

### Additional Phase 8 Interpretation — Macro vs Micro Aggregation Caveat

Phase 8의 8-image 대표 subset을 해석하면서 중요한 방법론적 이슈가 발견되었다.

IoU ≥ 0.50 기준 이미지별 recall은 다음과 같다.

| Image | GT count | raw recall | rank recall | Winner |
|---:|---:|---:|---:|---|
| 5037 | 4 | 0.500 | 1.000 | rank |
| 1268 | 3 | 0.333 | 0.667 | rank |
| 3553 | 5 | 0.400 | 0.600 | rank |
| 4795 | 5 | 0.800 | 0.800 | tie |
| 1584 | 9 | 0.444 | 0.333 | raw |
| 2157 | 162 | 0.173 | 0.148 | raw |
| 2006 | 13 | 0.538 | 0.462 | raw |
| 139 | 18 | 0.556 | 0.556 | tie |

이 subset을 단순히 모든 GT instance로 풀링해서 micro-average를 내면 다음과 같다.

```text
raw_hit  = 58
rank_hit = 56
```

즉 micro-average 기준에서는 raw가 더 좋아 보인다.

하지만 이는 `000000002157.jpg` 하나가 GT 162개를 갖고 있기 때문이다.
나머지 7장 GT 합계가 57개인데, 2157 한 장이 그보다 훨씬 많은 GT를 가진다.
따라서 이 이미지 하나가 전체 micro-average를 지배한다.

이미지 단위 macro-average를 내면 결론은 반대로 바뀐다.

```text
raw recall macro-average  = 0.468
rank recall macro-average = 0.571
difference = +0.103
```

중요한 방법론적 결론:

```text
LVIS-style dense annotation에서는 GT-pooled micro-average와 image-level macro-average를 반드시 함께 보고해야 한다.
```

그렇지 않으면 GT가 극단적으로 많은 이미지 한 장이 전체 결론을 좌우할 수 있다.

앞으로 LVIS recall을 보고할 때는 다음을 함께 기록한다.

1. micro-average: 모든 GT instance를 동일 가중치로 풀링
2. macro-average: 이미지별 recall을 먼저 계산한 뒤 이미지 평균
3. image-level GT count distribution
4. dense-scene subset 성능

이 caveat는 특히 LVIS에서 중요하다.
LVIS는 COCO보다 더 촘촘한 part-level/long-tail annotation을 포함하기 때문에, 이미지 하나에 GT instance가 매우 많이 들어갈 수 있다.

---

### Additional Phase 8 Interpretation — Cost of Stage Rebalancing

Phase 8 provenance 분석은 `rank_percentile`의 장점뿐 아니라 비용도 보여준다.

IoU ≥ 0.50 기준:

| Hit type | Count | Stage/source distribution |
|---|---:|---|
| rank-only | 4 | H1×2, H2×1, H3×1 |
| raw-only | 6 | uniform×1, H1×2, H3×3 |

rank-only hit는 모두 weighted branch에서 왔고, H1/H2/H3로 분산되어 있다.
이는 rank_percentile이 raw quality scale에서 눌릴 수 있던 H1/H2 후보를 실제 GT-hit query로 살려낸다는 긍정적 증거다.

하지만 raw-only hit 중 절반은 H3에서 나왔다.

```text
raw-only @0.50:
H3 = 3 / 6
```

즉 rank_percentile이 raw보다 놓치는 GT 중 상당수는 H3의 dense/grid-style 후보가 필요한 경우였다.
이는 이전 Budget Controller 분석에서 제기했던 다음 가설과 연결된다.

```text
H2 sparse-stage bonus:
rank_percentile이 후보 수가 적은 H1/H2를 보호하는 대신,
일부 H3 후보를 밀어내는 trade-off를 만든다.
```

이번 Phase 8은 이 trade-off가 실제 SAM/LVIS recall에서도 나타난다는 첫 직접 증거다.

---

### Shared GT Hit Stage Reassignment

같은 52개 shared GT hit에 대해서도 raw와 rank가 사용하는 query provenance가 다르다.

IoU ≥ 0.50 shared hits:

| Stage/source | raw query | rank query |
|---|---:|---:|
| uniform | 26 | 24 |
| H1 | 3 | 4 |
| H2 | 5 | 8 |
| H3 | 18 | 16 |

즉 같은 GT를 맞힌 경우에도 rank_percentile은 contribution을 H3/uniform에서 H1/H2 쪽으로 옮긴다.

이 패턴은 다음을 의미한다.

```text
rank_percentile은 단순히 몇 개 query만 우연히 바꾸는 것이 아니라,
성공한 GT hit의 stage provenance 자체를 구조적으로 재분배한다.
```

이는 50-image 결과에서 rank_percentile이 `R@0.75`와 `mean R@[.50:.95]`에서 가장 좋았던 이유를 설명하는 한 가지 메커니즘일 수 있다.

---

### Representative Extreme Case — `000000005037`

`000000005037.jpg`는 Phase 8에서 rank_percentile의 장점이 가장 극적으로 드러난 사례다.

IoU ≥ 0.50 기준:

```text
raw recall  = 0.50
rank recall = 1.00
```

두 rank-only GT를 자세히 보면 다음과 같다.

| GT | GT size | raw best IoU | raw best stage | rank best IoU | rank best stage |
|---:|---|---:|---|---:|---|
| #0 | medium | 0.008 | uniform | 0.949 | H2 |
| #1 | small | 0.001 | uniform | 0.682 | H3 |

raw는 이 두 GT 근처에 유효한 weighted 후보를 배치하지 못했다.
그 결과 raw의 best query는 우연히 근처를 지나던 uniform point였고, IoU는 사실상 miss에 가까웠다.

반면 rank_percentile은:

```text
GT #0: H2 seed로 IoU 0.949
GT #1: H3 seed로 IoU 0.682
```

를 달성했다.

이 사례는 rank_percentile이 단순히 score scale을 보기 좋게 바꾼 것이 아니라, 실제 missed GT를 weighted query로 회복할 수 있음을 보여준다.

---

### Refined Phase 8 Conclusion

Phase 8의 refined conclusion은 다음과 같다.

```text
Macro-average 기준으로는 rank_percentile이 raw보다 뚜렷하게 우세하다.
하지만 micro-average 기준에서는 GT가 극단적으로 많은 dense image가 결과를 뒤집을 수 있다.
```

또한:

```text
rank_percentile은 H1/H2 후보를 살려 rank-only GT hit를 만들지만,
그 대가로 H3 후보가 필요한 일부 GT를 놓칠 수 있다.
```

따라서 `rank_percentile`은 “무조건 우월한 설정”이라기보다 다음 trade-off를 가진다.

| Benefit | Cost |
|---|---|
| H1/H2 후보를 살려 small/medium GT hit를 추가 | 일부 H3 dense/grid 후보를 희생 |
| 높은 IoU 기준에서 H1/H2 rank-only hit 발생 | dense scene에서 raw/H3가 더 유리할 수 있음 |
| 50-image macro-like 평균에서 best variant | GT-pooled micro 집계에서는 dense image 영향이 큼 |

현재 결론:

```text
Hybrid-M32-rank_percentile remains the main empirical candidate,
but future reporting must include macro/micro distinction and dense-scene analysis.
```

---

### Phase 8 Overlay Visualization

Rank-vs-raw provenance를 수치뿐 아니라 실제 이미지로 확인하기 위해 8개 대표 이미지에 대해 overlay를 생성했다.

생성 script:

```text
WGSM/visualize_rank_vs_raw_provenance_overlay.py
```

실행:

```bash
python3 visualize_rank_vs_raw_provenance_overlay.py --threshold 0.50
python3 visualize_rank_vs_raw_provenance_overlay.py --threshold 0.75
```

결과 저장 위치:

```text
WGSM/SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/
```

생성 결과:

```text
8 images × 2 thresholds = 16 PNG files
overlay_manifest_thr0.50.json
overlay_manifest_thr0.75.json
```

Overlay 구성:

```text
left:   LVIS GT union
middle: Hybrid-M32-raw postprocessed SAM mask union
right:  Hybrid-M32-rank_percentile postprocessed SAM mask union
```

색상:

```text
red overlay:    LVIS GT union
green overlay:  postprocessed SAM mask union
cyan point:     rank-only GT hit
magenta point:  raw-only GT hit
yellow point:   shared GT hit
```

아래 4개 이미지는 Phase 8 해석에 가장 유용한 대표 사례다.

대표 사례를 4개로 고른 이유는 서로 다른 실패/성공 모드를 한 번에 보여주기 때문이다.

| image | GT count | raw hits @0.50 | rank hits @0.50 | 대표 의미 | 핵심 해석 |
|---:|---:|---:|---:|---|---|
| `000000005037` | 4 | 2 | 4 | rank_percentile의 가장 강한 positive example | raw가 놓친 small/medium GT를 rank가 weighted H2/H3 query로 회복 |
| `000000001268` | 3 | 1 | 2 | H1 small-object recovery | rank가 H1 seed를 살려 small GT를 추가 hit |
| `000000003553` | 5 | 2 | 3 | H1 jitter-copy의 실제 기여 | jitter copy가 단순 중복이 아니라 recall-relevant prompt로 작동 |
| `000000002157` | 162 | 28 | 24 | dense-scene counterexample | GT가 극단적으로 많은 장면에서는 raw/H3/coverage 성향이 더 유리할 수 있음 |

따라서 이 4장은 단순히 “잘 나온 그림”이 아니라, 현재 방법의 장점과 한계를 동시에 보여주는 diagnostic set으로 볼 수 있다.

---

#### Representative Overlay 1 — `000000005037` Rank Win

![000000005037 rank-vs-raw overlay](<SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000005037_raw_vs_rank_provenance_thr0.50.png>)

IoU ≥ 0.50:

```text
GT count = 4
raw hits = 2
rank hits = 4
rank-only = 2
raw-only = 0
```

해석:

- 이 이미지는 rank_percentile의 장점이 가장 선명하게 드러나는 positive example이다.
- raw는 버스 본체/큰 구조는 잘 잡지만, 작은/중간 GT 두 개를 놓쳤다.
- rank_percentile은 cyan point 2개로 raw가 놓친 GT를 추가로 hit했다.
- provenance상 rank-only hit는 다음과 같다.

```text
GT #0 medium: rank IoU 0.949, source_stage = H2, jitter_seed
GT #1 small:  rank IoU 0.682, source_stage = H3, jitter_seed
```

특히 GT #0은 raw best IoU가 0.008에 불과했는데, rank에서는 H2 seed가 IoU 0.949로 거의 정확히 잡았다.

이 사례는 다음 주장을 뒷받침한다.

```text
rank_percentile can recover missed GT instances through weighted WGSM candidates,
not through accidental uniform coverage.
```

IoU ≥ 0.75 overlay:

```text
SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000005037_raw_vs_rank_provenance_thr0.75.png
```

---

#### Representative Overlay 2 — `000000001268` H1 Small-Object Recovery

![000000001268 rank-vs-raw overlay](<SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000001268_raw_vs_rank_provenance_thr0.50.png>)

IoU ≥ 0.50:

```text
GT count = 3
raw hits = 1
rank hits = 2
rank-only = 1
raw-only = 0
```

해석:

- 이 이미지는 강한 역광/수면/다리 구조 때문에 SAM mask union이 넓게 퍼지는 장면이다.
- raw와 rank가 공유하는 hit는 큰/중간 구조에서 발생한다.
- rank_percentile은 추가로 작은 GT 하나를 cyan point로 hit했다.
- provenance:

```text
GT size = small
rank IoU = 0.8584
source = weighted
source_stage = H1
jitter_role = jit_seed
stage_pool_size = 6
```

즉 rank가 H1 seed를 살려 small GT를 회복한 사례다.

이 사례는 `rank_percentile`이 H2뿐 아니라 H1 후보도 실제 GT hit로 살릴 수 있음을 보여준다.

IoU ≥ 0.75 overlay:

```text
SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000001268_raw_vs_rank_provenance_thr0.75.png
```

---

#### Representative Overlay 3 — `000000003553` H1 Jitter-Copy Small GT Hit

![000000003553 rank-vs-raw overlay](<SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000003553_raw_vs_rank_provenance_thr0.50.png>)

IoU ≥ 0.50:

```text
GT count = 5
raw hits = 2
rank hits = 3
rank-only = 1
raw-only = 0
```

해석:

- 이 이미지는 skateboard/발/데크 주변의 작은 GT가 중요하다.
- raw와 rank가 공유하는 hit는 주로 큰 신발/데크 구조에 해당한다.
- rank_percentile은 cyan point로 raw가 놓친 small GT 하나를 추가로 hit했다.
- provenance:

```text
GT size = small
rank IoU = 0.8856
source = weighted
source_stage = H1
jitter_role = jit_copy
stage_pool_size = 14
```

이 사례는 두 가지 점에서 중요하다.

1. rank-only gain이 H1에서 발생했다.
2. jitter copy가 단순 중복이 아니라 실제 small GT hit에 기여했다.

즉 앞서 Jitter 단계에서 우려했던 “jitter copy가 dedup/postprocess에서 의미 없이 사라지는가?”라는 문제와 달리, 일부 사례에서는 jitter copy가 실제 recall에 기여한다.

IoU ≥ 0.75 overlay:

```text
SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000003553_raw_vs_rank_provenance_thr0.75.png
```

---

#### Representative Overlay 4 — `000000002157` Dense Scene Raw Win

![000000002157 rank-vs-raw overlay](<SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000002157_raw_vs_rank_provenance_thr0.50.png>)

IoU ≥ 0.50:

```text
GT count = 162
raw hits = 28
rank hits = 24
rank-only = 0
raw-only = 4
shared = 24
missed = 134
```

해석:

- 이 이미지는 Phase 8의 가장 좋은 dense-scene counterexample이다.
- LVIS GT union을 보면 케이크, 포도알, 접시, 잔, 음식 조각 등 매우 많은 작은/부분 객체가 라벨링되어 있다.
- GT count가 162개로 극단적으로 많다.
- rank_percentile은 rank-only hit를 만들지 못했고, raw는 magenta point 4개로 raw-only GT를 추가로 맞혔다.
- 이 장면에서는 H1/H2 재분배보다 raw/H3 또는 broader coverage 성향이 더 유리하게 작동한 것으로 보인다.

이 사례는 다음 caveat를 시각적으로 보여준다.

```text
rank_percentile improves many object-centric cases,
but dense multi-instance scenes can still favor raw/H3-biased or more coverage-preserving selection.
```

또한 이 이미지는 macro/micro aggregation caveat의 대표 예시다.

```text
2157 alone has 162 GT instances.
This single image can dominate GT-pooled micro-average.
```

따라서 LVIS metric 보고 시 이미지별 macro-average와 GT-pooled micro-average를 반드시 함께 보고해야 한다.

IoU ≥ 0.75 overlay:

```text
SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay/000000002157_raw_vs_rank_provenance_thr0.75.png
```

---

### Overlay-Based Interpretation

Overlay 시각화는 Phase 8의 수치적 provenance 분석을 다음과 같이 보강한다.

1. `000000005037`, `000000001268`, `000000003553`에서는 rank-only cyan point가 실제 GT 물체 위에 놓여 있으며, 수치상 provenance도 H1/H2/H3 weighted 후보로 확인된다.
2. rank-only gain은 uniform branch의 우연한 hit가 아니라, weighted branch 내부 stage selection 변화에서 나온다.
3. `000000003553`은 H1 jitter-copy가 실제 small GT hit에 기여하는 사례로, Jitter가 단순 augmentation이 아니라 recall-relevant prompt를 만들 수 있음을 보여준다.
4. `000000002157`은 dense scene에서 raw가 여전히 유리할 수 있음을 보여주는 좋은 counterexample이다.
5. 따라서 rank_percentile은 현재 main empirical candidate로 유지하되, dense-scene coverage와 H3 후보 희생 문제는 limitation으로 남겨야 한다.

최종적으로 Phase 8 overlay는 다음 결론을 시각적으로 뒷받침한다.

```text
rank_percentile의 이득은 실제 객체 위치에 놓인 weighted H1/H2/H3 query에서 나오지만,
dense multi-instance scene에서는 raw/H3/coverage 쪽이 더 유리할 수 있다.
```

---

## Phase 9 — Size-Stratified LVIS Recall Analysis

### Purpose

Phase 7에서는 50-image LVIS evaluation 기준으로 `Hybrid-M32-rank_percentile`이 전체 평균에서 가장 좋은 empirical candidate로 올라왔다.
Phase 8에서는 그 우위가 단순한 uniform branch의 우연한 hit가 아니라, weighted H1/H2/H3 query provenance와 실제로 연결되어 있음을 확인했다.

하지만 Phase 8에서 동시에 중요한 caveat도 드러났다.

```text
LVIS has highly uneven per-image GT counts.
Dense multi-instance images can dominate GT-pooled micro averages.
```

특히 `000000002157`은 GT가 162개나 있어서, 전체 GT-pooled 결과를 강하게 흔들 수 있었다.
따라서 Phase 9의 목적은 Phase 7의 50-image 결과를 object size별로 다시 분해하여, rank_percentile의 이득과 한계가 small/medium/large 중 어디서 발생하는지 확인하는 것이다.

핵심 질문:

1. `rank_percentile`의 이득은 small object에서 주로 발생하는가?
2. dense scene에서 raw/H3가 유리했던 현상은 small GT가 많아서 생기는가?
3. `Hybrid-M32-raw-u0.75`의 R50 이득은 특정 size bucket에서만 나타나는가?
4. large object에서는 모든 variant가 비슷한가, 아니면 rank_percentile이 여전히 우세한가?

---

### Experimental Setup

분석 script:

```text
WGSM/evaluate_lvis_size_stratified_for_run.py
```

입력 run:

```text
WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/
```

실행:

```bash
python3 evaluate_lvis_size_stratified_for_run.py \
  --run-dir "SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1"
```

출력:

```text
WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/lvis_metrics/lvis_gt_metric_by_case_size.csv
WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/lvis_metrics/lvis_gt_metric_by_variant_size.csv
WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/lvis_metrics/lvis_gt_metric_size_details.json
WGSM/SAM evaluation/phase7_lvis_50img/run_50img_4variant_v1/lvis_metrics/lvis_gt_metric_size_skipped.json
```

Size bucket은 decoded LVIS GT mask area 기준으로 나눴다.

```text
small:  area < 32^2
medium: 32^2 <= area < 96^2
large:  area >= 96^2
```

Postprocess는 저장된 raw SAM masks/scores에 대해 다시 적용했다.
즉 Phase 9는 Phase 7의 `masks.npz`를 재사용하지만, metric 계산 시점의 `Postprocessor(PostprocessConfig())`를 일관되게 통과시킨다.

---

### Results — Variant × Size Summary

#### Small GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 464 | 0.2472 | 0.1872 | 0.1597 | 0.1099 | 0.0711 | 0.0657 |
| Hybrid-M32-raw | 464 | 0.2197 | 0.1604 | 0.1403 | 0.1142 | 0.0754 | 0.0694 |
| Hybrid-M32-raw-u0.75 | 464 | 0.2800 | 0.1464 | 0.1551 | 0.1121 | 0.0625 | 0.0634 |
| UniformOnly-128 | 464 | 0.2046 | 0.1101 | 0.1143 | 0.0905 | 0.0496 | 0.0509 |

Small object 결과는 가장 복잡하다.

Macro 기준에서는:

```text
R50 macro best: Hybrid-M32-raw-u0.75
R75/mR macro best: Hybrid-M32-rank_percentile
```

반면 micro 기준에서는:

```text
R50/R75/mR micro best: Hybrid-M32-raw
```

이는 Phase 8에서 발견한 LVIS aggregation caveat와 일치한다.
small GT가 특정 dense image에 매우 많이 몰려 있기 때문에, micro 평균은 dense-small-heavy image의 영향을 강하게 받는다.

Small GT가 많은 대표 이미지:

```text
000000002157 small GT = 139
000000000632 small GT = 68
000000001000 small GT = 47
000000002299 small GT = 41
```

따라서 small micro 성능은 일반적인 small-object robustness라기보다, dense-small-instance scene에서 얼마나 버티는지에 가깝다.

---

#### Medium GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 163 | 0.6554 | 0.5662 | 0.4997 | 0.6319 | 0.4785 | 0.4393 |
| Hybrid-M32-raw | 163 | 0.6344 | 0.5311 | 0.4714 | 0.6258 | 0.4785 | 0.4374 |
| Hybrid-M32-raw-u0.75 | 163 | 0.6533 | 0.5313 | 0.4714 | 0.6503 | 0.4724 | 0.4350 |
| UniformOnly-128 | 163 | 0.6530 | 0.5239 | 0.4739 | 0.6687 | 0.4724 | 0.4528 |

Medium object에서는 `Hybrid-M32-rank_percentile`이 macro 기준으로 가장 안정적이다.

```text
R50 macro best: Hybrid-M32-rank_percentile
R75 macro best: Hybrid-M32-rank_percentile
mR macro best:  Hybrid-M32-rank_percentile
```

다만 micro 기준에서는 `UniformOnly-128`이 R50과 mR에서 높게 나온다.
이는 uniform query가 medium-sized 객체에 대해 넓은 coverage를 제공하는 효과로 해석할 수 있다.
하지만 R75 micro에서는 rank와 raw가 uniform보다 높거나 비슷하므로, high-IoU 관점에서는 rank_percentile의 장점이 유지된다.

---

#### Large GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 66 | 0.9208 | 0.8521 | 0.7865 | 0.9091 | 0.8333 | 0.7712 |
| Hybrid-M32-raw | 66 | 0.9208 | 0.8458 | 0.7837 | 0.9091 | 0.8182 | 0.7621 |
| Hybrid-M32-raw-u0.75 | 66 | 0.9130 | 0.8432 | 0.7707 | 0.8939 | 0.8030 | 0.7424 |
| UniformOnly-128 | 66 | 0.8661 | 0.7807 | 0.7508 | 0.8636 | 0.7576 | 0.7273 |

Large object에서는 `Hybrid-M32-rank_percentile`이 가장 깔끔하게 우세하다.

```text
R50/R75/mR macro best: Hybrid-M32-rank_percentile
R50/R75/mR micro best: Hybrid-M32-rank_percentile
```

이는 중요한 positive signal이다.
`rank_percentile`이 small object를 챙기는 대신 large object를 희생하는 방식은 아니라는 뜻이다.
오히려 medium/large에서는 전체적으로 가장 안정적인 후보로 보인다.

---

### Interpretation

Phase 9는 Phase 7/8 결론을 더 정교하게 만든다.

기존 Phase 7 결론:

```text
Hybrid-M32-rank_percentile is the main empirical candidate.
```

Phase 8 이후 결론:

```text
rank_percentile's gains are linked to actual weighted H1/H2/H3 query provenance,
but dense scenes can still favor raw/H3/coverage-preserving behavior.
```

Phase 9 이후 refined conclusion:

```text
Hybrid-M32-rank_percentile remains the strongest high-IoU and medium/large-scale candidate.
However, small-object performance is aggregation-sensitive:
macro favors rank/u0.75, while micro can favor raw due to dense LVIS images.
```

따라서 rank_percentile을 대표 variant로 유지하는 것은 타당하다.
다만 small object에 대해 “무조건 좋다”고 주장하면 안 된다.

더 정확한 표현은 다음과 같다.

```text
rank_percentile improves high-quality recall on many object scales, especially medium/large,
but dense small-instance scenes remain a limitation.
```

---

### Phase 9 Decision

현재 main empirical candidate는 유지한다.

```text
Main candidate: Hybrid-M32-rank_percentile
Main baseline:  UniformOnly-128
Diagnostic baseline: Hybrid-M32-raw
Coverage-heavy comparison: Hybrid-M32-raw-u0.75
```

다음 scale-up 또는 논문식 표에서는 다음을 반드시 함께 보고해야 한다.

1. 전체 macro average
2. 전체 micro average
3. size-stratified macro/micro
4. dense-scene subset 또는 high-GT-count subset 분석
5. 대표 overlay/provenance examples

Phase 9는 `Hybrid-M32-rank_percentile`을 폐기할 이유를 만들지는 않았다.
오히려 이 variant의 장점이 medium/large와 high-IoU 쪽에서 안정적이라는 점을 확인했다.
하지만 small dense-instance regime은 명확한 limitation으로 남는다.

---

## Phase 10 — 100-Image LVIS Evaluation

### Purpose

Phase 7의 50-image LVIS evaluation에서는 `Hybrid-M32-rank_percentile`이 가장 좋은 empirical candidate로 올라왔다.
Phase 8/9에서는 이 결과를 provenance와 size-stratified 관점에서 해석했다.

Phase 10의 목적은 다음과 같다.

1. 50-image subset에서 관찰된 경향이 100-image subset에서도 유지되는지 확인한다.
2. `Hybrid-M32-rank_percentile`이 계속 단독 best인지, 아니면 다른 variant와 trade-off 관계를 형성하는지 확인한다.
3. 100-image 기준에서도 size-stratified 결과가 Phase 9와 일관적인지 확인한다.

---

### Experimental Setup

실행 대상 variant:

```text
UniformOnly-128
Hybrid-M32-raw
Hybrid-M32-rank_percentile
Hybrid-M32-raw-u0.75
```

Run directory:

```text
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/
```

전체 LVIS metric:

```bash
python3 evaluate_lvis_metrics_for_run.py \
  --run-dir "SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1"
```

Size-stratified metric:

```bash
python3 evaluate_lvis_size_stratified_for_run.py \
  --run-dir "SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1"
```

LVIS-evaluable rows:

```text
evaluated rows = 388
skipped rows   = 12

97 images × 4 variants = 388 evaluated rows
```

즉 100개 이미지 중 97개가 LVIS val annotation에 존재했고, 3개 이미지는 variant별로 skip되었다.

---

### Overall 100-Image Results

| variant | n images | pred_after mean | R50 | R75 | mR | dup_before mean |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 97 | 37.35 | 0.5330 | 0.4579 | 0.4191 | 693.38 |
| Hybrid-M32-raw | 97 | 37.06 | 0.5234 | 0.4443 | 0.4083 | 713.55 |
| Hybrid-M32-raw-u0.75 | 97 | 37.35 | 0.5757 | 0.4490 | 0.4197 | 775.13 |
| UniformOnly-128 | 97 | 33.72 | 0.5396 | 0.4208 | 0.4008 | 931.92 |

Metric별 best:

| metric | best variant | value |
|---|---|---:|
| R50 | Hybrid-M32-raw-u0.75 | 0.5757 |
| R75 | Hybrid-M32-rank_percentile | 0.4579 |
| mR | Hybrid-M32-raw-u0.75 | 0.4197 |
| lowest duplicate before postprocess | Hybrid-M32-rank_percentile | 693.38 |

중요한 점은 `mR` 차이가 매우 작다는 것이다.

```text
Hybrid-M32-raw-u0.75 mR       = 0.4197
Hybrid-M32-rank_percentile mR = 0.4191
difference                   = 0.0006
```

반면 R50에서는 `Hybrid-M32-raw-u0.75`가 더 뚜렷하게 앞선다.

```text
Hybrid-M32-raw-u0.75 R50       = 0.5757
Hybrid-M32-rank_percentile R50 = 0.5330
difference                    = 0.0427
```

R75에서는 `Hybrid-M32-rank_percentile`이 앞선다.

```text
Hybrid-M32-rank_percentile R75 = 0.4579
Hybrid-M32-raw-u0.75 R75       = 0.4490
difference                    = 0.0089
```

따라서 100-image 결과는 `rank_percentile`의 단독 우위라기보다 다음 trade-off를 보여준다.

```text
Hybrid-M32-raw-u0.75        -> coverage-heavy / R50-oriented candidate
Hybrid-M32-rank_percentile  -> high-IoU / cleaner-selection candidate
```

---

### Size-Stratified Results — Small GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 673 | 0.2047 | 0.1486 | 0.1286 | 0.1486 | 0.0951 | 0.0905 |
| Hybrid-M32-raw | 673 | 0.1901 | 0.1359 | 0.1195 | 0.1545 | 0.0981 | 0.0935 |
| Hybrid-M32-raw-u0.75 | 673 | 0.2601 | 0.1613 | 0.1567 | 0.1590 | 0.0951 | 0.0949 |
| UniformOnly-128 | 673 | 0.2213 | 0.1439 | 0.1361 | 0.1174 | 0.0728 | 0.0710 |

Small GT에서는 `Hybrid-M32-raw-u0.75`가 가장 강하다.

```text
small mR macro:
u0.75   = 0.1567
uniform = 0.1361
rank    = 0.1286
raw     = 0.1195
```

이는 uniform 비율을 높인 coverage-heavy 설정이 small object recall을 끌어올린다는 신호다.
다만 small micro에서는 raw/u0.75/rank의 차이가 매우 작고, dense-small-heavy 이미지의 영향을 계속 받는다.

---

### Size-Stratified Results — Medium GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 364 | 0.6486 | 0.5356 | 0.4801 | 0.5687 | 0.4505 | 0.4129 |
| Hybrid-M32-raw | 364 | 0.6299 | 0.5087 | 0.4577 | 0.5632 | 0.4423 | 0.4063 |
| Hybrid-M32-raw-u0.75 | 364 | 0.6596 | 0.5292 | 0.4718 | 0.5962 | 0.4643 | 0.4236 |
| UniformOnly-128 | 364 | 0.6354 | 0.5215 | 0.4674 | 0.6099 | 0.4588 | 0.4313 |

Medium GT는 혼전이다.

```text
macro R50 best: Hybrid-M32-raw-u0.75
macro R75 best: Hybrid-M32-rank_percentile
macro mR best:  Hybrid-M32-rank_percentile
micro R50 best: UniformOnly-128
micro R75 best: Hybrid-M32-raw-u0.75
micro mR best:  UniformOnly-128
```

해석:

- `u0.75`는 medium R50 coverage를 올린다.
- `rank_percentile`은 macro high-IoU/mR에서 안정적이다.
- `UniformOnly-128`은 medium micro coverage에서 의외로 강하다.

Uniform baseline이 medium object에서 약하지 않다는 점은 중요하다.
즉 WGSM 계열의 장점을 주장하려면 단순 R50 coverage가 아니라 high-IoU, duplicate reduction, provenance, dense-scene behavior까지 같이 보여줘야 한다.

---

### Size-Stratified Results — Large GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 138 | 0.9238 | 0.8310 | 0.7715 | 0.9130 | 0.7971 | 0.7551 |
| Hybrid-M32-raw | 138 | 0.9238 | 0.8279 | 0.7687 | 0.9130 | 0.7899 | 0.7486 |
| Hybrid-M32-raw-u0.75 | 138 | 0.9208 | 0.8082 | 0.7482 | 0.9058 | 0.7681 | 0.7261 |
| UniformOnly-128 | 138 | 0.8969 | 0.7697 | 0.7363 | 0.8913 | 0.7391 | 0.7152 |

Large GT에서는 `Hybrid-M32-rank_percentile`이 가장 안정적으로 우세하다.

```text
large macro/micro high-IoU best: Hybrid-M32-rank_percentile
```

이는 `rank_percentile`이 small object만 챙기고 large object를 희생하는 방식이 아니라는 점을 보여준다.
오히려 large object에서는 high-IoU와 mR 모두에서 가장 좋은 후보로 남는다.

---

### Phase 10 Interpretation

Phase 10은 Phase 7/8/9의 결론을 업데이트한다.

50-image 기준에서는 `Hybrid-M32-rank_percentile`을 main empirical candidate로 둘 수 있었다.
하지만 100-image 기준에서는 단일 winner보다는 다음의 trade-off가 더 정확하다.

```text
Coverage vs Precision
```

Variant별 역할:

```text
Hybrid-M32-raw-u0.75:
  stronger R50 and small/medium coverage

Hybrid-M32-rank_percentile:
  stronger R75, large-object recall, and lower pre-postprocess duplicate count

Hybrid-M32-raw:
  diagnostic raw WGSM baseline

UniformOnly-128:
  strong medium-object micro baseline, but higher duplicate count and weaker high-IoU behavior
```

따라서 현재 가장 정확한 결론은 다음과 같다.

```text
There is no single universally dominant variant.
Hybrid-M32-raw-u0.75 is stronger for R50/coverage and small-object macro recall,
while Hybrid-M32-rank_percentile is stronger for high-IoU, large objects, and cleaner selection.
```

---

### Phase 10 Decision

대표 후보를 하나로 줄이기보다는, 당분간 두 개의 primary variants를 유지한다.

```text
Primary high-IoU / cleaner-selection candidate:
  Hybrid-M32-rank_percentile

Primary coverage-heavy candidate:
  Hybrid-M32-raw-u0.75
```

이 결정이 좋은 이유:

1. `rank_percentile`은 stage-quality-normalization이라는 현재 연구 아이디어를 가장 잘 대표한다.
2. `u0.75`는 uniform/WGSM 비율 조정이 실제 coverage와 R50에 큰 영향을 준다는 실용적 ablation 결과를 보여준다.
3. 두 variant는 서로 대체 관계라기보다, 서로 다른 operating point를 가진다.

향후 큰 규모 평가 또는 논문식 결과표에서는 다음 4개 variant를 유지한다.

```text
UniformOnly-128
Hybrid-M32-raw
Hybrid-M32-rank_percentile
Hybrid-M32-raw-u0.75
```

다음 단계에서는 이 trade-off가 더 큰 subset에서도 유지되는지 보거나, dense-small-instance subset을 별도로 정의해 `raw/u0.75/rank`의 차이를 더 정밀하게 분석할 수 있다.

---

## Phase 11 — Dense-Small-Instance Subset Analysis

### Purpose

Phase 10에서 다음 trade-off가 확인되었다.

```text
Hybrid-M32-raw-u0.75        -> coverage-heavy / R50-oriented candidate
Hybrid-M32-rank_percentile  -> high-IoU / cleaner-selection candidate
```

하지만 Phase 8부터 반복적으로 드러난 중요한 caveat가 있다.

```text
Dense LVIS images with many small GT instances can dominate micro averages.
```

따라서 Phase 11의 목적은 100-image Phase 10 결과에서 dense-small-heavy image만 따로 뽑아, 이 regime에서는 어떤 variant가 실제로 강한지 확인하는 것이다.

핵심 질문:

1. small GT가 많이 몰린 이미지에서는 `rank_percentile`이 여전히 유리한가?
2. 아니면 `u0.75`/`UniformOnly`처럼 coverage-heavy variant가 더 유리한가?
3. dense-small scene은 현재 WGSM/rank 설계의 limitation으로 기록해야 하는가?

---

### Experimental Setup

분석 script:

```text
WGSM/analyze_dense_small_subset.py
```

입력:

```text
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/lvis_gt_metric_by_case.csv
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/lvis_gt_metric_by_case_size.csv
```

SAM은 다시 실행하지 않았다.
Phase 10에서 이미 계산된 overall/size-stratified metric CSV를 재사용했다.

Dense-small subset 기준:

```text
small_gt_count >= 20
```

여기서 `small_gt_count`는 `UniformOnly-128`의 `size == small` row에서 가져온다.
GT count는 variant와 무관하므로 reference variant는 subset 정의용으로만 사용된다.

실행:

```bash
python3 analyze_dense_small_subset.py \
  --run-dir "SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1" \
  --small-gt-threshold 20
```

출력:

```text
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/dense_small_subset_images_smallgte20.json
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/dense_small_subset_by_case_smallgte20.csv
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/dense_small_subset_by_case_size_smallgte20.csv
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/dense_small_subset_by_variant_smallgte20.csv
WGSM/SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1/lvis_metrics/dense_small_subset_by_variant_size_smallgte20.csv
```

---

### Dense-Small Subset

`small_gt_count >= 20` 기준으로 7개 이미지가 선택되었다.

| image | small GT count |
|---:|---:|
| `000000002157` | 139 |
| `000000000632` | 68 |
| `000000001000` | 47 |
| `000000002299` | 41 |
| `000000007991` | 35 |
| `000000009772` | 25 |
| `000000002685` | 21 |

이 subset은 총 GT 491개를 포함한다.
그중 small GT만 376개다.
즉 이 subset은 일반적인 LVIS image subset이라기보다, small/dense-instance stress test에 가깝다.

---

### Overall Results on Dense-Small Subset

| variant | n images | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 7 | 491 | 0.2324 | 0.1415 | 0.1449 | 0.2037 | 0.1324 |
| Hybrid-M32-raw | 7 | 491 | 0.2450 | 0.1490 | 0.1539 | 0.2179 | 0.1466 |
| Hybrid-M32-raw-u0.75 | 7 | 491 | 0.2413 | 0.1532 | 0.1559 | 0.2200 | 0.1487 |
| UniformOnly-128 | 7 | 491 | 0.2512 | 0.1580 | 0.1633 | 0.2200 | 0.1446 |

Dense-small-heavy 전체 subset에서는 `Hybrid-M32-rank_percentile`이 best가 아니다.

Metric별 best:

```text
R50 macro best: UniformOnly-128
R75 macro best: UniformOnly-128
mR macro best:  UniformOnly-128

R50 micro best: UniformOnly-128 / Hybrid-M32-raw-u0.75 tie
R75 micro best: Hybrid-M32-raw-u0.75
```

이는 dense-small-heavy regime에서는 object-aware precision보다 coverage가 더 중요해질 수 있음을 보여준다.

---

### Small-GT-Only Results inside Dense-Small Subset

| variant | small GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 376 | 0.1144 | 0.0563 | 0.0627 | 0.0771 | 0.0452 |
| Hybrid-M32-raw | 376 | 0.1232 | 0.0587 | 0.0667 | 0.0904 | 0.0559 |
| Hybrid-M32-raw-u0.75 | 376 | 0.1086 | 0.0526 | 0.0617 | 0.0798 | 0.0452 |
| UniformOnly-128 | 376 | 0.1077 | 0.0652 | 0.0639 | 0.0771 | 0.0479 |

Small GT만 따로 봐도 `rank_percentile`의 우위는 나타나지 않는다.
오히려 raw가 micro 기준에서 가장 높고, UniformOnly가 R75 macro에서 가장 높다.

이 결과는 다음 해석을 강화한다.

```text
Dense-small-heavy scenes are not where rank_percentile shines.
They are closer to a coverage stress test.
```

---

### Phase 11 Interpretation

Phase 11은 Phase 10의 `Coverage vs Precision` 결론을 더 날카롭게 만든다.

정리하면:

```text
Hybrid-M32-rank_percentile:
  strong in high-IoU / large-object / cleaner-selection regimes
  weak or non-dominant in dense-small-heavy regimes

Hybrid-M32-raw-u0.75:
  useful coverage-heavy operating point
  competitive on dense-small subset, especially micro R50/R75

UniformOnly-128:
  surprisingly strong in dense-small-heavy subset
  indicates that broad spatial coverage remains valuable

Hybrid-M32-raw:
  useful diagnostic baseline
  sometimes better than rank when H3/raw coverage matters
```

따라서 dense-small-heavy subset은 `rank_percentile`을 폐기할 이유라기보다, 이 variant의 operating regime을 명확히 구분해주는 limitation analysis로 해석하는 것이 맞다.

현재 가장 정확한 표현:

```text
rank_percentile is a precision-oriented candidate,
while u0.75/uniform-like coverage is more robust in dense-small-heavy scenes.
```

---

### Phase 11 Decision

이 결과를 바탕으로 다음 단계에서는 `rank_percentile`과 `u0.75`를 둘 다 유지한다.

```text
Primary precision-oriented variant:
  Hybrid-M32-rank_percentile

Primary coverage-oriented variant:
  Hybrid-M32-raw-u0.75
```

Dense-small-heavy subset은 향후 논문/보고서에서 limitation 또는 failure-mode analysis로 포함할 가치가 있다.
특히 `000000002157`과 `000000000632`는 dense-small failure/counterexample visualization으로 계속 추적할 만하다.

---

## Phase 12A — Rank Percentile × u0.75 Ablation

### Purpose

Phase 10/11에서 다음 trade-off가 확인되었다.

```text
Hybrid-M32-rank_percentile:
  high-IoU / large-object / cleaner-selection에 강함

Hybrid-M32-raw-u0.75:
  R50 / coverage / small-object macro recall에 강함
```

따라서 자연스러운 다음 질문은 다음과 같다.

```text
rank_percentile의 stage-quality normalization과 u0.75의 coverage를 결합하면,
두 장점이 동시에 살아나는가?
```

이를 확인하기 위해 새 variant를 추가했다.

```text
Hybrid-M32-rank_percentile-u0.75
```

설정:

```text
max_active_regions = 32
uniform_fraction = 0.75
stage_quality_normalization = rank_percentile
```

---

### Experimental Setup

수정 파일:

```text
WGSM/evaluate_budget_controller_with_sam.py
```

추가 variant:

```python
VariantSpec(
    name="Hybrid-M32-rank_percentile-u0.75",
    uniform_fraction=0.75,
    max_active_regions=32,
    stage_quality_normalization="rank_percentile",
)
```

실행:

```bash
python3 evaluate_budget_controller_with_sam.py \
  --variants Hybrid-M32-rank_percentile-u0.75 \
  --max-images 100 \
  --save-masks \
  --output-dir "SAM evaluation/phase12_rank_u075_ablation" \
  --run-name "run_100img_rank_percentile_u075_v1"
```

전체 LVIS metric:

```bash
python3 evaluate_lvis_metrics_for_run.py \
  --run-dir "SAM evaluation/phase12_rank_u075_ablation/run_100img_rank_percentile_u075_v1"
```

Size-stratified metric:

```bash
python3 evaluate_lvis_size_stratified_for_run.py \
  --run-dir "SAM evaluation/phase12_rank_u075_ablation/run_100img_rank_percentile_u075_v1"
```

Dense-small subset:

```bash
python3 analyze_dense_small_subset.py \
  --run-dir "SAM evaluation/phase12_rank_u075_ablation/run_100img_rank_percentile_u075_v1" \
  --small-gt-threshold 20 \
  --reference-variant Hybrid-M32-rank_percentile-u0.75
```

---

### Overall 100-Image Result

| variant | R50 | R75 | mR | dup_before mean |
|---|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 0.5330 | 0.4579 | 0.4191 | 693.38 |
| Hybrid-M32-raw | 0.5234 | 0.4443 | 0.4083 | 713.55 |
| Hybrid-M32-raw-u0.75 | 0.5757 | 0.4490 | 0.4197 | 775.13 |
| UniformOnly-128 | 0.5396 | 0.4208 | 0.4008 | 931.92 |
| Hybrid-M32-rank_percentile-u0.75 | 0.5775 | 0.4545 | 0.4228 | 775.98 |

`Hybrid-M32-rank_percentile-u0.75`가 전체 R50와 mR에서 가장 높다.

```text
R50 best: Hybrid-M32-rank_percentile-u0.75 = 0.5775
mR best:  Hybrid-M32-rank_percentile-u0.75 = 0.4228
```

하지만 R75는 기존 `Hybrid-M32-rank_percentile`이 여전히 가장 높다.

```text
R75 best: Hybrid-M32-rank_percentile = 0.4579
rank_percentile-u0.75 R75 = 0.4545
```

따라서 결합 variant는 coverage와 평균 recall을 끌어올렸지만, high-IoU 정밀도에서는 기존 rank variant를 완전히 넘지는 못했다.

---

### Size-Stratified Result

#### Small GT

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 0.2047 | 0.1486 | 0.1286 | 0.1486 | 0.0951 | 0.0905 |
| Hybrid-M32-raw-u0.75 | 0.2601 | 0.1613 | 0.1567 | 0.1590 | 0.0951 | 0.0949 |
| Hybrid-M32-rank_percentile-u0.75 | 0.2597 | 0.1658 | 0.1569 | 0.1575 | 0.0936 | 0.0933 |

Small GT에서는 새 조합이 매우 좋다.

```text
small R75 macro best: Hybrid-M32-rank_percentile-u0.75 = 0.1658
small mR macro best:  Hybrid-M32-rank_percentile-u0.75 = 0.1569
```

이는 `u0.75` coverage의 장점과 `rank_percentile` normalization의 장점이 small macro 기준에서는 어느 정도 결합되었음을 보여준다.

---

#### Medium GT

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 0.6486 | 0.5356 | 0.4801 | 0.5687 | 0.4505 | 0.4129 |
| Hybrid-M32-raw-u0.75 | 0.6596 | 0.5292 | 0.4718 | 0.5962 | 0.4643 | 0.4236 |
| Hybrid-M32-rank_percentile-u0.75 | 0.6641 | 0.5324 | 0.4751 | 0.6016 | 0.4643 | 0.4261 |

Medium GT에서는 새 조합이 R50와 micro mR에서 강하다.

```text
medium R50 macro best: Hybrid-M32-rank_percentile-u0.75 = 0.6641
medium R50 micro best: Hybrid-M32-rank_percentile-u0.75 = 0.6016
medium mR micro best:  Hybrid-M32-rank_percentile-u0.75 = 0.4261
```

하지만 macro R75/mR에서는 기존 `Hybrid-M32-rank_percentile`이 여전히 우세하다.

```text
rank medium mR macro = 0.4801
rank-u0.75 medium mR macro = 0.4751
```

즉 medium에서도 coverage는 개선되지만, high-IoU 정밀도는 약간 trade-off가 있다.

---

#### Large GT

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 0.9238 | 0.8310 | 0.7715 | 0.9130 | 0.7971 | 0.7551 |
| Hybrid-M32-raw-u0.75 | 0.9208 | 0.8082 | 0.7482 | 0.9058 | 0.7681 | 0.7261 |
| Hybrid-M32-rank_percentile-u0.75 | 0.9208 | 0.8113 | 0.7503 | 0.9058 | 0.7754 | 0.7312 |

Large GT에서는 기존 `Hybrid-M32-rank_percentile`이 확실히 더 좋다.

```text
large mR macro:
rank = 0.7715
rank-u0.75 = 0.7503
```

이는 uniform_fraction을 0.75로 올리면서 weighted budget이 줄어들고, 그 결과 large/high-IoU 쪽에서 rank의 장점 일부를 잃는 것으로 해석할 수 있다.

---

### Dense-Small Subset Result

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|
| Hybrid-M32-rank_percentile | 0.2324 | 0.1415 | 0.1449 | 0.2037 | 0.1324 |
| Hybrid-M32-raw-u0.75 | 0.2413 | 0.1532 | 0.1559 | 0.2200 | 0.1487 |
| UniformOnly-128 | 0.2512 | 0.1580 | 0.1633 | 0.2200 | 0.1446 |
| Hybrid-M32-rank_percentile-u0.75 | 0.2475 | 0.1523 | 0.1585 | 0.2240 | 0.1466 |

Dense-small subset에서는 새 조합이 기존 rank보다 좋아졌다.

```text
rank mR macro = 0.1449
rank-u0.75 mR macro = 0.1585
```

하지만 dense-small macro 기준으로는 UniformOnly가 여전히 가장 높다.

```text
UniformOnly mR macro = 0.1633
rank-u0.75 mR macro = 0.1585
```

따라서 dense-small limitation은 완화되었지만 완전히 해결되지는 않았다.

---

### Phase 12A Interpretation

Phase 12A는 성공적인 ablation이다.

핵심 결론:

```text
rank_percentile-u0.75 improves overall R50/mR and small/medium coverage,
but does not preserve the full high-IoU / large-object advantage of rank_percentile.
```

즉 `rank_percentile`과 `u0.75`의 장점은 어느 정도 결합되지만, 완전히 공짜로 합쳐지지는 않는다.
여전히 coverage와 precision 사이의 trade-off가 존재한다.

현재 variant 역할은 다음과 같이 업데이트한다.

```text
Primary balanced candidate:
  Hybrid-M32-rank_percentile-u0.75

Primary high-IoU / large-object candidate:
  Hybrid-M32-rank_percentile

Coverage-heavy candidate:
  Hybrid-M32-raw-u0.75

Core baselines:
  UniformOnly-128
  Hybrid-M32-raw
```

Phase 12A의 결론은 open-ended/object-proposal 단계로 넘어가기 전에 중요한 의미가 있다.
이제 단일 최종 variant를 하나로 고르기보다, operating point가 다른 2~3개 variant를 유지한 채 외부 baseline과 비교하는 것이 더 타당하다.

---

## Phase 12B — DenseGrid-128 External Baseline

### Purpose

이 실험은 WGSM 계열이 “우리 내부 variant끼리만 좋아 보이는 것”이 아니라, 순수 image-space dense grid point-prompt baseline보다 실제로 우수한지 확인하기 위해 설계했다.

지금까지 비교한 `UniformOnly-128`은 Budget Controller 내부 uniform branch를 사용한다.
따라서 완전히 단순한 외부-ish baseline으로 다음 variant를 추가했다.

```text
DenseGrid-128
```

확인하고자 한 질문:

1. `DenseGrid-128`이 `UniformOnly-128`보다 강한가?
2. WGSM 계열이 DenseGrid 대비 high-IoU 또는 mR에서 이기는가?
3. dense-small-heavy subset에서는 dense grid가 더 강한가?
4. DenseGrid의 duplicate/postprocess 특성은 UniformOnly와 비슷한가?

---

### Experimental Setup

수정 파일:

```text
WGSM/evaluate_budget_controller_with_sam.py
```

추가 variant:

```text
DenseGrid-128
```

DenseGrid point layout:

```text
16 × 8 = 128 image-space grid points
points are placed at cell centers
x = width/column axis
y = height/row axis
```

DenseGrid는 Budget Controller와 WGSM prebudget pipeline을 우회한다.
즉 SWT/H1/H2/H3/RegionScore 없이 이미지 shape만 읽어서 128개 point를 만든다.

실행:

```bash
python3 evaluate_budget_controller_with_sam.py \
  --variants DenseGrid-128 \
  --max-images 100 \
  --save-masks \
  --output-dir "SAM evaluation/phase12_densegrid_baseline" \
  --run-name "run_100img_densegrid128_v1"
```

전체 LVIS metric:

```bash
python3 evaluate_lvis_metrics_for_run.py \
  --run-dir "SAM evaluation/phase12_densegrid_baseline/run_100img_densegrid128_v1"
```

Size-stratified metric:

```bash
python3 evaluate_lvis_size_stratified_for_run.py \
  --run-dir "SAM evaluation/phase12_densegrid_baseline/run_100img_densegrid128_v1"
```

Dense-small subset:

```bash
python3 analyze_dense_small_subset.py \
  --run-dir "SAM evaluation/phase12_densegrid_baseline/run_100img_densegrid128_v1" \
  --small-gt-threshold 20 \
  --reference-variant DenseGrid-128
```

---

### Overall 100-Image Result

| variant | R50 | R75 | mR | pred_after mean | dup_before mean |
|---|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.5370 | 0.4402 | 0.4022 | 32.67 | 954.73 |
| UniformOnly-128 | 0.5396 | 0.4208 | 0.4008 | 33.72 | 931.92 |
| Hybrid-M32-rank_percentile | 0.5330 | 0.4579 | 0.4191 | 37.35 | 693.38 |
| Hybrid-M32-raw-u0.75 | 0.5757 | 0.4490 | 0.4197 | 37.35 | 775.13 |
| Hybrid-M32-rank_percentile-u0.75 | 0.5775 | 0.4545 | 0.4228 | 37.38 | 775.98 |

해석:

- DenseGrid는 UniformOnly와 전체 성능이 매우 비슷하다.
- DenseGrid는 Uniform보다 R75/mR이 약간 높지만, duplicate는 더 많다.
- WGSM 계열의 best variant인 `Hybrid-M32-rank_percentile-u0.75`는 DenseGrid보다 R50/R75/mR 모두 높다.
- 기존 `Hybrid-M32-rank_percentile`은 R50에서는 DenseGrid보다 낮지만, R75/mR에서는 DenseGrid보다 높다.

즉 전체 100-image 기준에서는 DenseGrid가 강한 baseline이긴 하지만, WGSM 계열의 주요 candidate를 넘지는 못했다.

---

### Size-Stratified Result

#### Small GT

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.2035 | 0.1525 | 0.1345 | 0.1114 | 0.0817 | 0.0744 |
| UniformOnly-128 | 0.2213 | 0.1439 | 0.1361 | 0.1174 | 0.0728 | 0.0710 |
| Hybrid-M32-rank_percentile | 0.2047 | 0.1486 | 0.1286 | 0.1486 | 0.0951 | 0.0905 |
| Hybrid-M32-raw-u0.75 | 0.2601 | 0.1613 | 0.1567 | 0.1590 | 0.0951 | 0.0949 |
| Hybrid-M32-rank_percentile-u0.75 | 0.2597 | 0.1658 | 0.1569 | 0.1575 | 0.0936 | 0.0933 |

Small GT에서는 DenseGrid가 나쁘지는 않지만 best는 아니다.
`Hybrid-M32-rank_percentile-u0.75`와 `Hybrid-M32-raw-u0.75`가 small macro mR에서 더 좋다.

```text
small mR macro:
rank-u0.75 = 0.1569
raw-u0.75  = 0.1567
DenseGrid  = 0.1345
```

즉 u0.75 계열의 coverage는 단순 dense grid와 같지 않다.
WGSM/Budget Controller와 결합된 coverage-heavy selection이 small macro 성능에서 더 좋은 operating point를 만든다.

---

#### Medium GT

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.6878 | 0.5680 | 0.5049 | 0.6264 | 0.4945 | 0.4505 |
| UniformOnly-128 | 0.6354 | 0.5215 | 0.4674 | 0.6099 | 0.4588 | 0.4313 |
| Hybrid-M32-rank_percentile | 0.6486 | 0.5356 | 0.4801 | 0.5687 | 0.4505 | 0.4129 |
| Hybrid-M32-raw-u0.75 | 0.6596 | 0.5292 | 0.4718 | 0.5962 | 0.4643 | 0.4236 |
| Hybrid-M32-rank_percentile-u0.75 | 0.6641 | 0.5324 | 0.4751 | 0.6016 | 0.4643 | 0.4261 |

Medium GT에서는 DenseGrid가 매우 강하다.
macro/micro 대부분에서 DenseGrid가 가장 좋다.

```text
medium mR macro:
DenseGrid = 0.5049
rank      = 0.4801
rank-u0.75 = 0.4751
```

이 결과는 중요한 경고다.
중간 크기 객체에 대해서는 단순하고 규칙적인 grid coverage가 WGSM 계열보다 더 안정적으로 작동할 수 있다.

---

#### Large GT

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.9008 | 0.7792 | 0.7276 | 0.8986 | 0.7609 | 0.7167 |
| UniformOnly-128 | 0.8969 | 0.7697 | 0.7363 | 0.8913 | 0.7391 | 0.7152 |
| Hybrid-M32-rank_percentile | 0.9238 | 0.8310 | 0.7715 | 0.9130 | 0.7971 | 0.7551 |
| Hybrid-M32-raw-u0.75 | 0.9208 | 0.8082 | 0.7482 | 0.9058 | 0.7681 | 0.7261 |
| Hybrid-M32-rank_percentile-u0.75 | 0.9208 | 0.8113 | 0.7503 | 0.9058 | 0.7754 | 0.7312 |

Large GT에서는 WGSM rank 계열이 DenseGrid보다 명확히 좋다.

```text
large mR macro:
rank = 0.7715
rank-u0.75 = 0.7503
DenseGrid = 0.7276
```

이는 WGSM object-aware candidate가 large/high-IoU object proposal에서 실제 이득을 준다는 증거다.

---

### Dense-Small Subset Result

| variant | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.2333 | 0.1575 | 0.1569 | 0.2098 | 0.1548 |
| UniformOnly-128 | 0.2512 | 0.1580 | 0.1633 | 0.2200 | 0.1446 |
| Hybrid-M32-raw-u0.75 | 0.2413 | 0.1532 | 0.1559 | 0.2200 | 0.1487 |
| Hybrid-M32-rank_percentile-u0.75 | 0.2475 | 0.1523 | 0.1585 | 0.2240 | 0.1466 |
| Hybrid-M32-rank_percentile | 0.2324 | 0.1415 | 0.1449 | 0.2037 | 0.1324 |

Dense-small overall subset에서 DenseGrid는 강하지만 압도적이지는 않다.

```text
dense-small mR macro:
UniformOnly = 0.1633
rank-u0.75  = 0.1585
DenseGrid   = 0.1569
```

하지만 small-only row만 보면 DenseGrid는 약하다.

```text
DenseGrid small-only mR macro = 0.0452
DenseGrid small-only R50 macro = 0.0718
```

즉 DenseGrid의 dense-small overall 성능은 small GT 자체를 잘 맞춰서라기보다, 같은 이미지 안의 medium/large GT contribution까지 포함된 결과일 가능성이 크다.

---

### Phase 12B Interpretation

Phase 12B의 결론은 미묘하지만 매우 중요하다.

1. DenseGrid는 약한 baseline이 아니다.
   - 특히 medium GT에서는 매우 강하다.
2. 하지만 WGSM best candidate인 `Hybrid-M32-rank_percentile-u0.75`는 전체 R50/R75/mR에서 DenseGrid보다 좋다.
3. Large/high-IoU에서는 `Hybrid-M32-rank_percentile`이 DenseGrid보다 명확히 좋다.
4. Dense-small-heavy subset에서는 uniform/dense coverage가 여전히 강하므로, 이 regime은 WGSM rank 계열의 limitation으로 유지된다.

따라서 Phase 12B는 다음 질문에 어느 정도 긍정적으로 답한다.

```text
WGSM 계열은 단순 dense grid보다 전체/large/high-IoU 측면에서 유리하다.
그러나 medium object와 dense coverage regime에서는 dense grid가 매우 강한 baseline이다.
```

---

### Phase 12B Decision

이 결과를 바탕으로 다음 비교표에서는 반드시 DenseGrid를 포함한다.

```text
Core comparison set:
  DenseGrid-128
  UniformOnly-128
  Hybrid-M32-raw
  Hybrid-M32-rank_percentile
  Hybrid-M32-raw-u0.75
  Hybrid-M32-rank_percentile-u0.75
```

현재 가장 좋은 candidate 역할:

```text
Balanced best candidate:
  Hybrid-M32-rank_percentile-u0.75

High-IoU / large-object candidate:
  Hybrid-M32-rank_percentile

Coverage baseline/candidate:
  DenseGrid-128
  UniformOnly-128
  Hybrid-M32-raw-u0.75
```

다음 단계에서는 SAM automatic mask generator 또는 SAM-OED/Seher proposal baseline과의 비교로 넘어갈 수 있다.
다만 DenseGrid가 이미 상당히 강한 baseline으로 확인되었으므로, 다음부터는 단순히 WGSM 내부 variant끼리만 비교해서는 안 된다.

---

## Phase 12C — Seher-Style Proposal Export Adapter

### Purpose

이 단계는 open-ended/object-proposal 평가로 넘어가기 위한 bridge를 만들기 위해 수행했다.

지금까지의 WGSM/SAM 결과는 다음 형태로 저장되어 있었다.

```text
<run-dir>/<variant>/<image_stem>/masks.npz
<run-dir>/<variant>/<image_stem>/smoke_report.json
```

하지만 Seher/SAM-OED 계열 코드는 COCO-style proposal JSON을 중심으로 proposal filtering/evaluation/VLM labeling을 진행한다.
따라서 이 단계의 목적은 SAM을 다시 실행하지 않고, 이미 저장된 WGSM/SAM 결과를 Seher-style proposal JSON으로 변환하는 것이다.

확인하고자 한 것:

1. Phase 10/12의 saved masks를 재사용해 proposal JSON을 만들 수 있는가?
2. postprocess 후 살아남은 mask proposal을 bbox proposal로 변환할 수 있는가?
3. `smoke_report.json`의 `final_queries` provenance를 proposal annotation에 유지할 수 있는가?
4. 이후 Seher/filter/eval/VLM labeling 단계와 연결 가능한 format을 만들 수 있는가?

---

### Implementation

추가 파일:

```text
WGSM/export_wgsm_sam_proposals_to_seher.py
```

이 script는 다음을 수행한다.

```text
1. run-dir에서 masks.npz + smoke_report.json 수집
2. Postprocessor(PostprocessConfig()) 재적용
3. kept mask마다 bbox_xywh 추출
4. score/fill_ratio/rel_area 계산
5. kept_indices를 사용해 original query provenance 복원
6. category_id=1/object인 class-agnostic COCO-like proposal JSON 저장
```

추가 metadata:

```text
variant
run_dir
proposal_index
original_mask_index
query_index
query_x / query_y
source
source_stage
region_id
query_quality
query_metadata
```

중요한 점:

```text
This is still class-agnostic object proposal generation.
No class label or open-vocabulary classification is predicted at this stage.
```

---

### Sanity Check

빠른 sanity check로 `DenseGrid-128`의 2개 case만 export했다.

실행:

```bash
python3 export_wgsm_sam_proposals_to_seher.py \
  --run-dir "SAM evaluation/phase12_densegrid_baseline/run_100img_densegrid128_v1" \
  --variants DenseGrid-128 \
  --max-cases 2 \
  --output-dir "SAM evaluation/phase12_seher_proposal_export" \
  --output-name "densegrid128_test_proposals.json"
```

결과:

```text
images = 2
annotations = 70
cases = 2
```

저장:

```text
WGSM/SAM evaluation/phase12_seher_proposal_export/densegrid128_test_proposals.json
WGSM/SAM evaluation/phase12_seher_proposal_export/densegrid128_test_proposals.summary.json
```

Sanity check는 통과했다.
다만 전체 100-image × multi-variant export는 postprocess를 다시 적용하므로 시간이 걸릴 수 있다.
따라서 필요한 variant만 골라서 export하는 것을 권장한다.

---

### Recommended Full Export

현재 core comparison set 중 object-proposal 단계로 넘길 최소 variant:

```text
DenseGrid-128
Hybrid-M32-rank_percentile
Hybrid-M32-raw-u0.75
Hybrid-M32-rank_percentile-u0.75
```

각 variant가 서로 다른 run directory에 있으므로 `--run-dir`를 여러 번 넘긴다.

```bash
python3 export_wgsm_sam_proposals_to_seher.py \
  --run-dir "SAM evaluation/phase10_lvis_100img/run_100img_4variant_v1" \
  --run-dir "SAM evaluation/phase12_rank_u075_ablation/run_100img_rank_percentile_u075_v1" \
  --run-dir "SAM evaluation/phase12_densegrid_baseline/run_100img_densegrid128_v1" \
  --variants DenseGrid-128,Hybrid-M32-rank_percentile,Hybrid-M32-raw-u0.75,Hybrid-M32-rank_percentile-u0.75 \
  --output-dir "SAM evaluation/phase12_seher_proposal_export" \
  --output-name "wgsm_sam_100img_core4_proposals_seher_style.json"
```

이 export 결과는 Seher/SAM-OED proposal filtering 또는 VLM labeling으로 넘기는 첫 입력으로 사용할 수 있다.

---

## Phase 12D — Seher Filter Compatibility Check

### Purpose

이 단계는 Phase 12C에서 export한 WGSM/SAM proposal JSON이 실제 Seher/SAM-OED utility와 호환되는지 확인하기 위해 수행했다.

확인하고자 한 것:

1. `filter_proposals.py`가 WGSM-export JSON을 바로 읽을 수 있는가?
2. 필수 field인 `bbox`, `score`, `image_id`, `images.file_name`이 Seher 코드와 호환되는가?
3. confidence threshold filtering 이후에도 모든 이미지에 proposal이 남는가?
4. 특정 variant만 과도하게 제거되는 score-distribution 문제가 있는가?

---

### Input

Exported proposal JSON:

```text
WGSM/SAM evaluation/phase12_seher_proposal_export/wgsm_sam_100img_core4_proposals_seher_style.json
```

Export summary:

```text
images = 100
cases = 400
annotations = 14310
```

Variant별 raw proposal count:

| variant | proposals |
|---|---:|
| DenseGrid-128 | 3234 |
| Hybrid-M32-rank_percentile | 3682 |
| Hybrid-M32-rank_percentile-u0.75 | 3699 |
| Hybrid-M32-raw-u0.75 | 3695 |

---

### Seher Filter Command

Seher script:

```text
Seher_code/SAM_OED-main/filter_proposals.py
```

실행:

```bash
python3 filter_proposals.py \
  --input "WGSM/SAM evaluation/phase12_seher_proposal_export/wgsm_sam_100img_core4_proposals_seher_style.json" \
  --img-dir "data/val2017" \
  --conf 0.90 \
  --output-root "WGSM/SAM evaluation/phase12_seher_proposal_export/seher_filter_conf090"
```

결과:

```text
Annotations : 14310 → 4111 kept
Images with hits : 100 / 100
```

저장:

```text
WGSM/SAM evaluation/phase12_seher_proposal_export/seher_filter_conf090/filtered_20260731_conf090.json
WGSM/SAM evaluation/phase12_seher_proposal_export/seher_filter_conf090/vis_20260731_conf090/
```

---

### Filtered Proposal Count by Variant

| variant | before conf filter | after conf >= 0.90 |
|---|---:|---:|
| DenseGrid-128 | 3234 | 972 |
| Hybrid-M32-rank_percentile | 3682 | 1020 |
| Hybrid-M32-rank_percentile-u0.75 | 3699 | 1060 |
| Hybrid-M32-raw-u0.75 | 3695 | 1059 |

해석:

- Seher `filter_proposals.py`는 WGSM-export JSON을 수정 없이 읽고 처리했다.
- confidence filtering 후에도 100개 이미지 모두 proposal을 유지했다.
- variant별 proposal count도 크게 한쪽으로 붕괴하지 않았다.
- `rank_percentile-u0.75`와 `raw-u0.75`가 conf≥0.90 proposal을 가장 많이 유지했다.

---

### Phase 12D Decision

Seher compatibility check는 통과했다.

```text
WGSM/SAM saved masks
→ Seher-style proposal JSON export
→ Seher confidence filtering/visualization
```

위 연결은 정상 작동한다.

따라서 다음 단계는 VLM/open-vocabulary labeling으로 바로 넘어가기보다, 먼저 proposal JSON 기준의 detection-style metric을 계산하는 것이다.

다음 metric:

```text
AR@K / Recall@K using score-sorted proposals
K ∈ {10, 25, 50, 100}
```

이유:

지금까지의 LVIS metric은 postprocess 후 남은 proposal 전체를 사용했다.
하지만 object proposal/detection pipeline에서는 score 상위 K개 proposal의 품질이 중요하다.
따라서 다음 단계에서는 proposal JSON을 기준으로 “좋은 proposal이 score 상위권에 올라오는가?”를 확인해야 한다.

---

## Phase 12E — Seher-Style BBox Proposal Recall@K

### Purpose

이 단계는 Phase 12C/12D에서 만든 Seher-style proposal JSON을 실제 object-proposal 평가 관점으로 해석하기 위해 수행했다.

이전 LVIS metric은 postprocess 후 남은 proposal 전체를 모두 사용했다.
하지만 detection/object-proposal pipeline에서는 score 상위 K개 proposal의 품질이 중요하다.

따라서 이 실험은 다음 질문을 확인하기 위해 설계했다.

1. 좋은 proposal이 score 상위권에 올라오는가?
2. DenseGrid와 WGSM 계열의 차이가 top-K 제한에서도 유지되는가?
3. K가 작을 때와 클 때 winner가 달라지는가?
4. small/medium/large size별로 top-K proposal quality의 winner가 다른가?

---

### Implementation

추가 파일:

```text
WGSM/evaluate_seher_proposal_recall_at_k.py
```

평가 방식:

```text
input: Seher-style proposal JSON
GT: LVIS bbox
metric: class-agnostic bbox proposal recall
proposal ranking: score descending
K: 10, 25, 50, 100
IoU thresholds: 0.50:0.95
```

주의:

```text
This is bbox proposal recall, not mask-IoU recall.
```

Seher-style export JSON은 segmentation mask를 포함하지 않고 bbox proposal을 중심으로 downstream tooling과 연결되므로, 이 단계에서는 detection-style bbox IoU를 사용했다.
따라서 Phase 7–12B의 mask-IoU LVIS metric과 직접 같은 수치로 비교하면 안 되고, proposal ranking quality를 보는 보완 지표로 해석해야 한다.

실행:

```bash
python3 evaluate_seher_proposal_recall_at_k.py \
  --proposals "SAM evaluation/phase12_seher_proposal_export/wgsm_sam_100img_core4_proposals_seher_style.json" \
  --output-dir "SAM evaluation/phase12_seher_proposal_export/proposal_recall_at_k_core4"
```

출력:

```text
WGSM/SAM evaluation/phase12_seher_proposal_export/proposal_recall_at_k_core4/proposal_recall_by_case_k.csv
WGSM/SAM evaluation/phase12_seher_proposal_export/proposal_recall_at_k_core4/proposal_recall_by_variant_k.csv
WGSM/SAM evaluation/phase12_seher_proposal_export/proposal_recall_at_k_core4/proposal_recall_by_case_k_size.csv
WGSM/SAM evaluation/phase12_seher_proposal_export/proposal_recall_at_k_core4/proposal_recall_by_variant_k_size.csv
WGSM/SAM evaluation/phase12_seher_proposal_export/proposal_recall_at_k_core4/proposal_recall_details.json
```

Evaluated:

```text
images = 96
variants = DenseGrid-128, Hybrid-M32-rank_percentile,
           Hybrid-M32-rank_percentile-u0.75, Hybrid-M32-raw-u0.75
```

---

### Overall Recall@K / AR@K

#### K = 10

| variant | R50 macro | R75 macro | AR macro | R50 micro | AR micro |
|---|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.3533 | 0.2663 | 0.2742 | 0.1770 | 0.1346 |
| Hybrid-M32-rank_percentile | 0.3311 | 0.2507 | 0.2631 | 0.1770 | 0.1333 |
| Hybrid-M32-rank_percentile-u0.75 | 0.3427 | 0.2612 | 0.2699 | 0.1702 | 0.1291 |
| Hybrid-M32-raw-u0.75 | 0.3408 | 0.2596 | 0.2677 | 0.1685 | 0.1268 |

K=10에서는 DenseGrid가 가장 강하다.
이는 SAM score 상위 극소수 proposal만 보면, 단순 dense grid가 매우 경쟁력 있음을 의미한다.

---

#### K = 25

| variant | R50 macro | R75 macro | AR macro | R50 micro | AR micro |
|---|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.5030 | 0.3921 | 0.3849 | 0.3013 | 0.2272 |
| Hybrid-M32-rank_percentile | 0.5009 | 0.4001 | 0.3996 | 0.3004 | 0.2238 |
| Hybrid-M32-rank_percentile-u0.75 | 0.4993 | 0.3847 | 0.3861 | 0.2860 | 0.2129 |
| Hybrid-M32-raw-u0.75 | 0.5002 | 0.3816 | 0.3842 | 0.2936 | 0.2176 |

K=25에서는 혼전이다.
DenseGrid는 R50와 micro AR에서 강하고, `Hybrid-M32-rank_percentile`은 macro R75/AR에서 가장 좋다.

---

#### K = 50

| variant | R50 macro | R75 macro | AR macro | R50 micro | AR micro |
|---|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.5416 | 0.4150 | 0.4106 | 0.3668 | 0.2649 |
| Hybrid-M32-rank_percentile | 0.5539 | 0.4365 | 0.4304 | 0.3728 | 0.2668 |
| Hybrid-M32-rank_percentile-u0.75 | 0.5872 | 0.4548 | 0.4484 | 0.3762 | 0.2691 |
| Hybrid-M32-raw-u0.75 | 0.5878 | 0.4549 | 0.4473 | 0.3762 | 0.2684 |

K=50부터 WGSM-u0.75 계열이 DenseGrid를 명확히 앞선다.
macro AR best는 `Hybrid-M32-rank_percentile-u0.75`다.

---

#### K = 100

| variant | R50 macro | R75 macro | AR macro | R50 micro | R75 micro | AR micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.5449 | 0.4158 | 0.4124 | 0.3719 | 0.2715 | 0.2679 |
| Hybrid-M32-rank_percentile | 0.5592 | 0.4398 | 0.4336 | 0.3864 | 0.2800 | 0.2729 |
| Hybrid-M32-rank_percentile-u0.75 | 0.5927 | 0.4610 | 0.4536 | 0.3855 | 0.2834 | 0.2766 |
| Hybrid-M32-raw-u0.75 | 0.5915 | 0.4595 | 0.4509 | 0.3847 | 0.2826 | 0.2757 |

K=100에서는 `Hybrid-M32-rank_percentile-u0.75`가 macro R50/R75/AR와 micro AR에서 가장 좋다.

---

### Size-Stratified AR@K Highlights

AR macro 기준 winner:

| K | small winner | medium winner | large winner |
|---:|---|---|---|
| 25 | Hybrid-M32-rank_percentile | DenseGrid-128 | Hybrid-M32-rank_percentile |
| 50 | Hybrid-M32-rank_percentile-u0.75 | DenseGrid-128 | Hybrid-M32-rank_percentile |
| 100 | Hybrid-M32-rank_percentile-u0.75 | DenseGrid-128 | Hybrid-M32-rank_percentile |

핵심:

```text
small:  K가 커지면 rank-u0.75가 best
medium: DenseGrid가 일관되게 best
large:  rank_percentile이 일관되게 best
```

이는 Phase 12B의 size-stratified mask-IoU 결과와도 방향이 잘 맞는다.
DenseGrid는 medium object에서 매우 강하고, WGSM rank 계열은 large/high-IoU regime에서 강하다.
u0.75 결합 variant는 small과 overall AR@K에서 좋은 balanced candidate가 된다.

---

### Phase 12E Interpretation

Phase 12E는 object-proposal 관점에서 중요한 결론을 준다.

```text
Top-10 proposals:
  DenseGrid is strongest.

Top-50 / Top-100 proposals:
  WGSM-u0.75 variants become stronger than DenseGrid.
```

즉 score 최상위 극소수만 볼 때는 dense grid proposal의 SAM score ranking이 매우 경쟁력 있다.
하지만 proposal budget을 50개 이상으로 보면 WGSM 계열, 특히 `Hybrid-M32-rank_percentile-u0.75`가 더 좋은 class-agnostic proposal set을 만든다.

현재 가장 정확한 object-proposal 해석:

```text
DenseGrid is a strong top-ranked and medium-object baseline,
but WGSM rank/u0.75 variants provide better broader proposal recall,
especially at K=50/100 and for large or small-balanced regimes.
```

---

### Phase 12E Decision

Seher-style proposal export 이후의 core candidate는 다음과 같이 유지한다.

```text
Balanced proposal candidate:
  Hybrid-M32-rank_percentile-u0.75

Large/high-IoU proposal candidate:
  Hybrid-M32-rank_percentile

Dense/medium baseline:
  DenseGrid-128
```

다음 단계에서는 두 방향이 가능하다.

1. Seher/SAM-OED VLM labeling pipeline에 proposal JSON을 연결한다.
2. 먼저 score calibration 또는 top-K ranking 개선을 시도한다.

Phase 12E 결과만 보면, 특히 K=10에서 DenseGrid가 강하므로 WGSM proposal의 score ranking/calibration은 향후 개선 대상이다.

---

## Phase 13A — VLM Labeling Smoke Input Preparation

### Purpose

이 단계는 Seher/SAM-OED의 Qwen VLM labeling pipeline으로 넘어가기 전, WGSM/SAM proposal JSON에서 작고 균형 잡힌 smoke-test 입력을 만들기 위해 수행했다.

확인하고자 한 것:

1. Seher `qwen_label_crops.py`가 WGSM-export COCO-style proposal JSON을 받을 수 있는가?
2. VLM labeling을 바로 full 4111/14310 proposals에 돌리기 전에, 작은 balanced subset으로 안전하게 smoke test할 수 있는가?
3. DenseGrid와 WGSM variants가 동일한 이미지/동일한 proposal count로 들어가도록 sampling할 수 있는가?
4. annotation id를 유지해 VLM output을 원본 proposal/provenance와 다시 join할 수 있는가?

---

### Seher Qwen Script Compatibility

확인한 Seher script:

```text
Seher_code/SAM_OED-main/qwen_label_crops.py
```

이 script는 COCO-style proposal JSON을 직접 지원한다.
내부에서 다음 변환을 수행한다.

```text
COCO annotations
→ flat predictions
score → sam_score
image file_name/height/width embedding
```

따라서 큰 format adapter는 필요하지 않다.
다만 VLM smoke test를 위해 작은 balanced subset을 준비하는 별도 script를 추가했다.

---

### Implementation

추가 파일:

```text
WGSM/prepare_vlm_labeling_subset.py
```

기능:

```text
input:  Seher-style full proposal JSON
output: variant-balanced small COCO-style proposal JSON
```

기본 설정:

```text
images: first 5 shared images
variants:
  DenseGrid-128
  Hybrid-M32-rank_percentile
  Hybrid-M32-rank_percentile-u0.75
  Hybrid-M32-raw-u0.75

top proposals per variant per image: 5
total proposals: 5 images × 4 variants × 5 = 100
```

중요:

```text
annotation ids are preserved
```

따라서 Qwen output의 prediction id를 원본 proposal JSON의 annotation id와 다시 join할 수 있다.

---

### Generated Smoke Input

실행:

```bash
python3 prepare_vlm_labeling_subset.py
```

출력:

```text
WGSM/SAM evaluation/phase13_vlm_labeling_smoke/core4_5img_top5_vlm_input.json
WGSM/SAM evaluation/phase13_vlm_labeling_smoke/core4_5img_top5_vlm_input.summary.json
```

결과:

```text
images = 5
annotations = 100
```

선택된 image ids:

```text
139, 285, 632, 724, 776
```

Variant distribution:

| variant | proposals |
|---|---:|
| DenseGrid-128 | 25 |
| Hybrid-M32-rank_percentile | 25 |
| Hybrid-M32-rank_percentile-u0.75 | 25 |
| Hybrid-M32-raw-u0.75 | 25 |

---

### Recommended Qwen Smoke Command

Qwen labeling은 GPU/model-cache 환경에 의존하므로 cvml06 terminal에서 실행한다.

권장 smoke command:

```bash
cd /mnt/nvme1/Jungmin/Seher_code/SAM_OED-main

python3 qwen_label_crops.py \
  --input "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/phase13_vlm_labeling_smoke/core4_5img_top5_vlm_input.json" \
  --img-dir "/mnt/nvme1/Jungmin/data/val2017" \
  --output "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/phase13_vlm_labeling_smoke/core4_5img_top5_qwen_redbox_smoke.json" \
  --model-id "Qwen/Qwen3-VL-4B-Instruct" \
  --batch-size 8 \
  --max-images 5 \
  --red-box \
  --red-box-expand 0.03 \
  --run-name "wgsm_core4_5img_top5_redbox_smoke"
```

이 smoke test에서 확인할 것:

1. Qwen model이 정상 load되는가?
2. 100 proposals가 끝까지 labeling되는가?
3. output JSON의 `predictions`에 `vlm_label`, `vlm_score`가 들어가는가?
4. variant별 unknown rate가 크게 다른가?
5. DenseGrid vs WGSM proposal의 label 품질 차이가 육안으로 보이는가?

---

### Phase 13A Decision

이 단계에서는 VLM labeling을 full scale로 돌리지 않는다.
먼저 100-proposal balanced smoke로 pipeline/schema/model/runtime을 확인한다.

Smoke가 통과하면 다음 단계는 다음과 같다.

```text
Phase 13B:
  Analyze Qwen smoke output by variant
  - labeled / unknown counts
  - label distribution
  - vlm_score distribution
  - example visualization

Phase 13C:
  Expand to filtered conf>=0.90 proposals or top-K per image
```

---

## Phase 14 — 400-Image Proposal-Stage Stability Evaluation

### Purpose

이 실험은 100-image subset에서 관찰된 proposal-stage 결론이 더 큰 scale에서도 안정적인지 확인하기 위해 설계했다.

100-image 결과에서는 다음과 같은 불안정성이 있었다.

```text
1. small/medium object ranking이 subset 크기에 따라 흔들림
2. DenseGrid/Uniform이 medium object에서 매우 강함
3. rank_percentile-u0.75와 raw-u0.75의 차이가 작음
4. K=10 proposal ranking에서는 DenseGrid가 강함
```

따라서 Phase 14의 목표는 다음 질문에 답하는 것이다.

1. 400장에서도 WGSM-u0.75 계열이 DenseGrid/Uniform보다 우세한가?
2. small/medium/large size별 winner가 안정화되는가?
3. DenseGrid의 medium-object 강세가 유지되는가?
4. AR@K에서 K=10 DenseGrid 우위와 K=50/100 WGSM 우위가 유지되는가?
5. open-ended/VLM 단계로 넘어가기 전에 proposal generator 결론이 충분히 안정적인가?

---

### Experimental Setup

Run directory:

```text
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/
```

Variants:

```text
DenseGrid-128
UniformOnly-128
Hybrid-M32-rank_percentile
Hybrid-M32-raw-u0.75
Hybrid-M32-rank_percentile-u0.75
```

SAM run completeness:

```text
400 images × 5 variants = 2000 masks.npz
actual masks.npz count = 2000
```

LVIS evaluable:

```text
evaluated rows = 1945
skipped rows   = 55
389 LVIS-evaluable images × 5 variants = 1945 rows
```

---

### Overall Mask-IoU Results

| variant | n | pred_after mean | R50 | R75 | mR | dup_before mean |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 389 | 34.19 | 0.5620 | 0.4807 | 0.4460 | 846.19 |
| UniformOnly-128 | 389 | 35.33 | 0.5598 | 0.4781 | 0.4441 | 830.20 |
| Hybrid-M32-rank_percentile | 389 | 39.38 | 0.5796 | 0.4935 | 0.4589 | 624.41 |
| Hybrid-M32-rank_percentile-u0.75 | 389 | 39.10 | 0.6001 | 0.5111 | 0.4716 | 707.59 |
| Hybrid-M32-raw-u0.75 | 389 | 39.11 | 0.6021 | 0.5128 | 0.4734 | 707.59 |

Metric별 winner:

| metric | best variant | value |
|---|---|---:|
| R50 | Hybrid-M32-raw-u0.75 | 0.6021 |
| R75 | Hybrid-M32-raw-u0.75 | 0.5128 |
| mR | Hybrid-M32-raw-u0.75 | 0.4734 |
| lowest duplicate before postprocess | Hybrid-M32-rank_percentile | 624.41 |

400-image overall mask-IoU 기준에서는 `Hybrid-M32-raw-u0.75`가 가장 높다.
`Hybrid-M32-rank_percentile-u0.75`는 매우 근소한 2등이다.

```text
raw-u0.75 mR  = 0.4734
rank-u0.75 mR = 0.4716
difference    = 0.0018
```

즉 두 u0.75 variant는 거의 같은 operating region에 있으며, 400장 기준으로는 u0.75 계열의 우위가 안정적으로 확인된다.

---

### Size-Stratified Mask-IoU Results

> **Major Finding — Scale-dependent behavior is now much clearer at 400 images.**
>
> 100-image 결과에서는 small/medium object ranking이 흔들렸고, DenseGrid/Uniform baseline이 얼마나 강한지 명확히 설명하기 어려웠다.
> 400-image size-stratified 결과에서는 이 불확실성이 크게 줄었다.
>
> 핵심 발견은 다음과 같다.
>
> ```text
> Small objects:
>   WGSM variants clearly outperform DenseGrid/Uniform.
>
> Medium objects:
>   dense/grid coverage remains extremely competitive.
>   u0.75 variants only slightly exceed DenseGrid/Uniform in macro metrics.
>
> Large objects:
>   rank-based variants are the most stable and strongest.
> ```
>
> 따라서 WGSM의 장점은 모든 scale에서 동일하게 나타나는 것이 아니라, object scale에 따라 다르게 나타난다.
> 이 발견은 이후 논문/발표에서 반드시 강조해야 할 핵심 결과다.

#### Small GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 2421 | 0.1767 | 0.1134 | 0.1071 | 0.1136 | 0.0777 | 0.0721 |
| UniformOnly-128 | 2421 | 0.1592 | 0.1016 | 0.0938 | 0.1053 | 0.0644 | 0.0622 |
| Hybrid-M32-rank_percentile | 2421 | 0.2457 | 0.1571 | 0.1456 | 0.1619 | 0.1016 | 0.0981 |
| Hybrid-M32-rank_percentile-u0.75 | 2421 | 0.2433 | 0.1617 | 0.1454 | 0.1594 | 0.1020 | 0.0961 |
| Hybrid-M32-raw-u0.75 | 2421 | 0.2448 | 0.1610 | 0.1483 | 0.1599 | 0.1033 | 0.0972 |

Small object에서는 WGSM 계열이 DenseGrid/Uniform보다 명확히 강하다.

```text
small mR macro:
raw-u0.75 = 0.1483
rank      = 0.1456
rank-u0.75 = 0.1454
DenseGrid = 0.1071
Uniform   = 0.0938
```

이는 100-image subset에서 흔들리던 small-object 결론이 400장에서는 안정화되었음을 보여준다.

---

#### Medium GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 1235 | 0.7089 | 0.6046 | 0.5456 | 0.6761 | 0.5538 | 0.5085 |
| UniformOnly-128 | 1235 | 0.7037 | 0.6082 | 0.5447 | 0.6729 | 0.5571 | 0.5068 |
| Hybrid-M32-rank_percentile | 1235 | 0.6803 | 0.5757 | 0.5275 | 0.6324 | 0.5206 | 0.4789 |
| Hybrid-M32-rank_percentile-u0.75 | 1235 | 0.7078 | 0.6052 | 0.5470 | 0.6680 | 0.5490 | 0.5037 |
| Hybrid-M32-raw-u0.75 | 1235 | 0.7110 | 0.6087 | 0.5485 | 0.6721 | 0.5538 | 0.5060 |

Medium object는 여전히 가장 혼전이다.
`Hybrid-M32-raw-u0.75`가 macro mR에서 가장 높지만, DenseGrid/Uniform과의 차이는 매우 작다.

```text
medium mR macro:
raw-u0.75 = 0.5485
rank-u0.75 = 0.5470
DenseGrid = 0.5456
Uniform = 0.5447
```

따라서 medium에서는 WGSM가 압도적으로 이긴다고 말하면 안 된다.
정확한 해석은 다음과 같다.

```text
Medium objects are already well covered by dense/grid sampling.
u0.75 variants match or slightly exceed this strong coverage baseline.
```

---

#### Large GT

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | mR micro |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 499 | 0.9338 | 0.8322 | 0.7818 | 0.9279 | 0.8136 | 0.7611 |
| UniformOnly-128 | 499 | 0.9283 | 0.8171 | 0.7752 | 0.9259 | 0.7976 | 0.7559 |
| Hybrid-M32-rank_percentile | 499 | 0.9406 | 0.8420 | 0.7918 | 0.9339 | 0.8156 | 0.7675 |
| Hybrid-M32-rank_percentile-u0.75 | 499 | 0.9370 | 0.8447 | 0.7887 | 0.9279 | 0.8196 | 0.7679 |
| Hybrid-M32-raw-u0.75 | 499 | 0.9370 | 0.8438 | 0.7886 | 0.9279 | 0.8176 | 0.7669 |

Large object에서는 rank 계열이 가장 안정적으로 강하다.

```text
large mR macro:
rank = 0.7918
rank-u0.75 = 0.7887
raw-u0.75 = 0.7886
DenseGrid = 0.7818
Uniform = 0.7752
```

이는 `rank_percentile`이 cleaner/high-IoU/large-object selection에서 여전히 의미 있는 역할을 한다는 증거다.

---

### Dense-Small Subset on 400-Image Run

Phase 14에서 size-stratified 결과가 나온 뒤, 추가로 dense-small-heavy image만 따로 잘라 분석했다.

이 실험의 목적은 다음 질문을 확인하는 것이다.

```text
Question:
  small GT가 많이 몰린 crowded/dense scene에서도
  WGSM-u0.75 계열의 우위가 유지되는가?

Why:
  Phase 11의 100-image dense-small subset에서는 UniformOnly가 의외로 강했고,
  dense-small-heavy regime이 WGSM/rank 계열의 limitation일 수 있다는 의심이 있었다.

Check:
  400-image run에서 small_gt >= 20인 image만 다시 모아
  overall / size-stratified recall을 재계산한다.
```

Output files:

```text
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/lvis_metrics/dense_small_subset_images_smallgte20.json
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/lvis_metrics/dense_small_subset_by_case_smallgte20.csv
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/lvis_metrics/dense_small_subset_by_case_size_smallgte20.csv
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/lvis_metrics/dense_small_subset_by_variant_smallgte20.csv
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/lvis_metrics/dense_small_subset_by_variant_size_smallgte20.csv
```

Dense-small subset:

```text
definition: small_gt >= 20
images: 27
total GT: 1568
```

#### Dense-Small Overall Results

| variant | n images | GT sum | pred_after mean | R50 macro | R75 macro | mR macro | R50 micro | R75 micro | dup_before mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 27 | 1568 | 54.52 | 0.1907 | 0.1424 | 0.1336 | 0.1926 | 0.1524 | 266.37 |
| UniformOnly-128 | 27 | 1568 | 57.04 | 0.1919 | 0.1313 | 0.1283 | 0.1907 | 0.1397 | 266.22 |
| Hybrid-M32-rank_percentile | 27 | 1568 | 59.93 | 0.2044 | 0.1439 | 0.1380 | 0.1971 | 0.1429 | 156.59 |
| Hybrid-M32-rank_percentile-u0.75 | 27 | 1568 | 60.56 | 0.2126 | 0.1454 | 0.1413 | 0.2066 | 0.1486 | 192.78 |
| Hybrid-M32-raw-u0.75 | 27 | 1568 | 60.59 | 0.2134 | 0.1494 | 0.1429 | 0.2085 | 0.1531 | 193.52 |

> **Important Finding — the 100-image dense-small conclusion changed at 400 images.**
>
> Phase 11의 100-image dense-small subset에서는 UniformOnly가 가장 강하게 보였지만,
> 400-image dense-small subset에서는 `Hybrid-M32-raw-u0.75`가 overall macro/micro 지표에서 가장 높다.
>
> 즉 dense-small-heavy regime을 단순히 “uniform coverage가 이기는 영역”으로 결론내리면 안 된다.
> 더 큰 scale에서는 WGSM-u0.75가 dense scene에서도 회복되는 패턴이 보인다.

Dense-small overall winner:

```text
R50 macro: raw-u0.75 = 0.2134
R75 macro: raw-u0.75 = 0.1494
mR macro : raw-u0.75 = 0.1429
R50 micro: raw-u0.75 = 0.2085
R75 micro: raw-u0.75 = 0.1531
```

다만 차이는 매우 크지는 않다.
특히 R75 micro에서는 `raw-u0.75`와 `DenseGrid`가 거의 붙어 있다.

```text
raw-u0.75 R75 micro = 0.1531
DenseGrid R75 micro = 0.1524
difference           = 0.0007
```

따라서 dense-small overall에서는 `raw-u0.75`가 가장 안정적인 후보지만,
dense/grid coverage baseline이 여전히 강한 counter-pressure로 남아 있다.

#### Dense-Small Subset by GT Size

##### Small GT within dense-small subset

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 1259 | 0.0805 | 0.0592 | 0.0530 | 0.0675 | 0.0516 |
| UniformOnly-128 | 1259 | 0.0843 | 0.0477 | 0.0475 | 0.0691 | 0.0437 |
| Hybrid-M32-rank_percentile | 1259 | 0.1173 | 0.0709 | 0.0709 | 0.0945 | 0.0580 |
| Hybrid-M32-rank_percentile-u0.75 | 1259 | 0.1156 | 0.0686 | 0.0687 | 0.0937 | 0.0580 |
| Hybrid-M32-raw-u0.75 | 1259 | 0.1164 | 0.0729 | 0.0705 | 0.0961 | 0.0620 |

Small-only dense subset에서는 WGSM 계열이 DenseGrid/Uniform보다 명확히 강하다.

```text
small mR macro:
rank      = 0.0709
raw-u0.75 = 0.0705
rank-u0.75 = 0.0687
DenseGrid = 0.0530
Uniform   = 0.0475
```

이는 매우 중요한 보정이다.
Phase 11에서 “dense-small은 coverage baseline이 강하다”고 보였던 이유는,
small GT 자체만이 아니라 같은 dense image 안에 있는 medium/large GT contribution까지 섞여 있었기 때문이다.

400-image에서 small GT만 분리하면 결론은 오히려 더 명확하다.

```text
For actual small objects in dense scenes,
WGSM variants are stronger than DenseGrid/Uniform.
```

##### Medium GT within dense-small subset

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 280 | 0.7225 | 0.5694 | 0.5383 | 0.6857 | 0.5429 |
| UniformOnly-128 | 280 | 0.6722 | 0.5378 | 0.5104 | 0.6643 | 0.5214 |
| Hybrid-M32-rank_percentile | 280 | 0.6362 | 0.5234 | 0.4791 | 0.5893 | 0.4714 |
| Hybrid-M32-rank_percentile-u0.75 | 280 | 0.6789 | 0.5393 | 0.5022 | 0.6464 | 0.5036 |
| Hybrid-M32-raw-u0.75 | 280 | 0.6839 | 0.5480 | 0.5070 | 0.6464 | 0.5107 |

Medium GT에서는 DenseGrid가 압도적으로 강하다.
이건 Phase 14 전체 medium 결과에서 봤던 “medium-object anomaly”가 dense-small subset에서도 유지된다는 뜻이다.

```text
medium mR macro:
DenseGrid = 0.5383
Uniform   = 0.5104
raw-u0.75 = 0.5070
rank-u0.75 = 0.5022
rank      = 0.4791
```

즉 dense-small image 안에서는,
작은 물체는 WGSM이 더 잘 잡지만,
동일 이미지 안의 medium-size 물체는 DenseGrid가 더 안정적으로 덮는다.

이 패턴은 다음 단계에서 반드시 원인을 봐야 한다.
가능한 가설은 다음과 같다.

```text
1. DenseGrid가 image-wide coverage를 유지해서 medium GT 중심부를 더 자주 찍는다.
2. WGSM-u0.75는 small/region-aware 후보에 budget을 더 쓰면서 medium object 내부 coverage가 줄어든다.
3. Postprocess duplicate removal 이후 medium object에 남는 representative mask 수가 DenseGrid 쪽에서 더 안정적이다.
```

##### Large GT within dense-small subset

| variant | GT sum | R50 macro | R75 macro | mR macro | R50 micro | R75 micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 29 | 0.8692 | 0.7385 | 0.6681 | 0.8621 | 0.7586 |
| UniformOnly-128 | 29 | 0.9077 | 0.6038 | 0.6108 | 0.8966 | 0.6207 |
| Hybrid-M32-rank_percentile | 29 | 0.8885 | 0.6423 | 0.6242 | 0.8621 | 0.6552 |
| Hybrid-M32-rank_percentile-u0.75 | 29 | 0.8308 | 0.6423 | 0.5819 | 0.8621 | 0.6552 |
| Hybrid-M32-raw-u0.75 | 29 | 0.8308 | 0.6423 | 0.5838 | 0.8621 | 0.6552 |

Large GT는 표본이 29개뿐이라 강한 결론을 내리기 어렵다.
이 subset 안에서는 DenseGrid가 mR/R75에서 높고 Uniform이 R50에서 높지만,
Phase 14 전체 large result에서는 rank 계열이 가장 안정적이었다.

따라서 large result는 dense-small subset만으로 재해석하지 않는다.

#### Dense-Small Interpretation

400-image dense-small 분석은 Phase 11의 해석을 다음처럼 수정한다.

```text
Old interpretation from 100-image dense-small:
  Dense-small-heavy scenes may favor uniform/dense coverage overall.

Updated interpretation from 400-image dense-small:
  Actual small GT in dense scenes favors WGSM.
  Medium GT inside dense scenes still strongly favors DenseGrid.
  Overall dense-small winner becomes raw-u0.75,
  but the medium-object DenseGrid anomaly remains unresolved.
```

따라서 dense-small-heavy regime은 WGSM의 단순 실패 사례라기보다,
scale별로 서로 다른 sampling behavior가 충돌하는 중요한 diagnostic regime이다.

이 발견은 중요하다.
왜냐하면 논문/발표에서 WGSM의 장점을 다음처럼 더 정교하게 말할 수 있게 되었기 때문이다.

```text
WGSM is not merely better because it samples more object-aware points.
It improves small-object recall even in crowded scenes,
while dense/grid coverage remains very competitive for medium objects.
```

Next analysis target:

```text
medium-object anomaly:
  why does DenseGrid remain strongest for medium GT,
  especially inside dense-small-heavy images?
```

---

### Seher-Style BBox Proposal Recall@K

400-image proposal export 이후 bbox proposal Recall@K도 계산했다.

Output:

```text
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/seher_proposal_export/proposal_recall_at_k_core5/
```

Generated files:

```text
proposal_recall_by_case_k.csv
proposal_recall_by_case_k_size.csv
proposal_recall_by_variant_k.csv
proposal_recall_by_variant_k_size.csv
proposal_recall_details.json
```

#### Overall AR@K

| K | best macro AR | value | note |
|---:|---|---:|---|
| 10 | Hybrid-M32-rank_percentile-u0.75 | 0.3137 | DenseGrid still has best R50 macro, but rank-u0.75 wins AR/R75 macro |
| 25 | Hybrid-M32-raw-u0.75 | 0.4273 | u0.75 starts to dominate |
| 50 | Hybrid-M32-raw-u0.75 | 0.4716 | clear WGSM-u0.75 advantage |
| 100 | Hybrid-M32-raw-u0.75 | 0.4782 | strongest overall proposal set |

K=10에서는 100-image 결과와 달리 DenseGrid 완승은 아니다.
DenseGrid는 R50 macro에서 가장 높지만, macro R75/AR는 `rank-u0.75`가 가장 높다.

K=25/50/100에서는 `Hybrid-M32-raw-u0.75`가 대부분의 overall metric에서 가장 강하다.

K=100:

| variant | R50 macro | R75 macro | AR macro | R50 micro | R75 micro | AR micro |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 0.5654 | 0.4541 | 0.4424 | 0.3803 | 0.2958 | 0.2847 |
| UniformOnly-128 | 0.5652 | 0.4640 | 0.4498 | 0.3776 | 0.2922 | 0.2831 |
| Hybrid-M32-rank_percentile | 0.5875 | 0.4780 | 0.4675 | 0.3998 | 0.3083 | 0.2982 |
| Hybrid-M32-rank_percentile-u0.75 | 0.6065 | 0.4923 | 0.4763 | 0.4024 | 0.3122 | 0.2996 |
| Hybrid-M32-raw-u0.75 | 0.6082 | 0.4955 | 0.4782 | 0.4031 | 0.3141 | 0.3010 |

---

### Size-Stratified AR@K Highlights

AR macro 기준 winner:

| K | small winner | medium winner | large winner |
|---:|---|---|---|
| 10 | Hybrid-M32-rank_percentile | Hybrid-M32-rank_percentile-u0.75 | Hybrid-M32-rank_percentile |
| 25 | Hybrid-M32-rank_percentile | Hybrid-M32-raw-u0.75 | Hybrid-M32-rank_percentile |
| 50 | Hybrid-M32-rank_percentile | Hybrid-M32-raw-u0.75 | Hybrid-M32-rank_percentile |
| 100 | Hybrid-M32-raw-u0.75 | Hybrid-M32-raw-u0.75 | Hybrid-M32-rank_percentile |

Size별 해석:

```text
small:
  rank_percentile is strongest at K=10/25/50,
  raw-u0.75 catches up at K=100.

medium:
  raw-u0.75 is strongest in macro AR@K for K>=25,
  but UniformOnly remains strong in micro AR.

large:
  rank_percentile is consistently strongest.
```

---

### Phase 14 Interpretation

Phase 14는 100-image에서 흔들리던 결론을 상당히 안정화했다.

이 결과는 단순히 “어떤 variant가 1등인가”를 넘어서, WGSM이 어떤 object regime에서 강한지 처음으로 비교적 안정적으로 보여준다.
특히 400-image scale에서 `small = WGSM advantage`, `medium = dense/grid coverage competitive`, `large = rank advantage`라는 구조가 분리되어 나타난 점이 중요하다.

핵심:

```text
400-image mask-IoU:
  raw-u0.75 is the best overall variant.

400-image AR@K:
  raw-u0.75 is also strongest for K=25/50/100 overall.

Small objects:
  WGSM variants clearly outperform DenseGrid/Uniform.

Medium objects:
  dense/grid coverage remains very strong;
  u0.75 variants are only slightly better in macro metrics.

Large objects:
  rank_percentile remains the strongest candidate.
```

따라서 현재 가장 안정적인 operating-point 해석은 다음과 같다.

```text
Hybrid-M32-raw-u0.75:
  best overall mask recall and AR@K at 400-image scale.

Hybrid-M32-rank_percentile:
  best large-object and low-duplicate/cleaner-selection candidate.

Hybrid-M32-rank_percentile-u0.75:
  strong balanced candidate, but no longer clearly better than raw-u0.75 at 400 images.

DenseGrid-128 / UniformOnly-128:
  strong medium-object and coverage baselines,
  but weaker than WGSM on small and large object regimes.
```

---

### Phase 14 Decision

400-image 결과 기준으로는 `Hybrid-M32-raw-u0.75`를 main overall proposal candidate로 올리는 것이 타당하다.

다만 `rank_percentile`을 폐기해서는 안 된다.
rank는 다음 역할에서 여전히 중요하다.

```text
1. large-object proposal quality
2. cleaner / lower-duplicate selection
3. high-IoU oriented operating point
```

다음 단계:

1. dense-small subset on 400-image run
2. medium-object anomaly analysis
3. optional VLM smoke only after proposal-stage conclusions are documented

Open-ended/VLM full evaluation은 아직 본 실험으로 확장하지 않는다.
먼저 proposal-stage 결론을 Phase 14 기준으로 문서화하고, medium/dense-small behavior를 더 명확히 설명한다.

---

## Phase 15A — Open-Ended/VLM Bridge Smoke Test

### Purpose

이 단계의 목적은 open-ended object detection 성능을 평가하는 것이 아니다.
목표는 훨씬 더 좁다.

```text
Question:
  WGSM/SAM proposal을 Seher/SAM-OED의 Qwen VLM labeling pipeline에 연결했을 때,
  proposal -> red-box VLM prompt -> label JSON -> provenance analysis까지
  end-to-end로 정상 동작하는가?

Non-goal:
  이 단계에서는 AP/AR-style open-ended detection metric을 계산하지 않는다.
  label 품질을 최종 결론으로 삼지도 않는다.
```

이 smoke test가 필요한 이유는, proposal-stage 결과가 좋아도 VLM labeling 단계에서 다음 문제가 생길 수 있기 때문이다.

```text
1. Seher-style proposal JSON을 qwen_label_crops.py가 제대로 읽지 못함
2. Qwen output에서 annotation id / image id / bbox / score가 깨짐
3. WGSM provenance(variant, source_stage, query_index 등)가 사라짐
4. red-box visualization은 만들어지지만 label 분석과 join이 불가능함
5. VLM이 object가 아니라 background/part/generic label을 많이 냄
```

따라서 Phase 15A에서는 “연결이 살아 있는지”와 “다음 단계에서 무엇을 고쳐야 하는지”만 확인한다.

---

### Input

Phase 14 400-image core5 proposal export에서 현재 main overall proposal candidate인 `Hybrid-M32-raw-u0.75`만 선택했다.

Source proposal JSON:

```text
WGSM/SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/seher_proposal_export/phase14_400img_core5_proposals_seher_style.json
```

VLM smoke input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_5img_top5_vlm_input.json
```

Subset:

```text
variant: Hybrid-M32-raw-u0.75
images: 5
top proposals per image: 5
total proposals: 25
image ids: 139, 285, 632, 724, 776
```

이 구성은 intentionally small이다.
목적은 Qwen full-scale labeling이 아니라, 5-image 수준에서 bridge contract를 검증하는 것이다.

---

### Qwen Red-Box Labeling

Command style:

```text
qwen_label_crops.py
  --red-box
  --red-box-expand 0.03
  --model-id Qwen/Qwen3-VL-4B-Instruct
  --batch-size 4
```

1-image first pass:

```text
5 annotations labeled in 1.2s
throughput: 4.2 ann/s
```

5-image output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_5img_top5_qwen_redbox_smoke_5img_provenancefix.json
```

Analysis output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/vlm_smoke_analysis/phase15_raw_u075_5img_top5_qwen_redbox_smoke_5img_provenancefix/
```

WGSM provenance visualization output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/wgsm_vlm_visualizations/phase15_raw_u075_5img_top5_qwen_redbox_smoke_5img_provenancefix/
```

---

### Bridge Result

The VLM bridge succeeded.

```text
records_total: 25
labeled_count: 25
unknown_count: 2
non_unknown_count: 23
unknown_rate: 0.08
image_count_labeled: 5
```

All required provenance fields are preserved after the patch:

```text
id
image_id
bbox
score
sam_score
variant
proposal_index
original_mask_index
query_index
query_x
query_y
source
source_stage
region_id
vlm_label
```

Source distribution:

| source | count |
|---|---:|
| uniform | 20 |
| weighted | 5 |

Source-stage distribution:

| source_stage | count |
|---|---:|
| H1 | 4 |
| H2 | 1 |
| None | 20 |

`None` mostly corresponds to uniform-source proposals, which do not have H1/H2/H3 stage provenance.

This source distribution is itself useful: in the top-5 high-score proposals per image for `Hybrid-M32-raw-u0.75`, most selected proposals came from the uniform portion, not the weighted H-branches.
This should be remembered when interpreting VLM label quality from this tiny smoke subset.

---

### Labels Observed

Top raw VLM labels:

| label | count |
|---|---:|
| stop | 4 |
| teddy | 4 |
| unknown | 2 |
| bear | 2 |
| bed | 2 |
| television | 1 |
| radiator | 1 |
| ceiling | 1 |
| cabinet | 1 |
| nose | 1 |
| ear | 1 |
| window | 1 |
| carpet | 1 |
| basket | 1 |
| tree | 1 |
| clothing | 1 |

Some labels are qualitatively plausible:

```text
bear
bed
cabinet
radiator
television
window
basket
tree
```

But this smoke test immediately exposes the next open-ended detection problem:

```text
background-ish labels:
  ceiling, carpet

part labels:
  nose, ear

generic / synonym-normalization issues:
  stop -> likely stop_sign
  teddy -> likely teddy_bear
  clothing -> too generic

high-confidence unknown:
  unknown can have very high vlm_score,
  so VLM score alone cannot be interpreted as semantic correctness.
```

Therefore the next required module is not a larger VLM run yet.
The next required module is label normalization/status assignment.

---

### Implementation Notes

Two small utilities were added for this phase:

```text
WGSM/analyze_vlm_smoke_results.py
WGSM/visualize_vlm_smoke_results.py
```

`analyze_vlm_smoke_results.py` summarizes Qwen output and checks that WGSM provenance is preserved.

`visualize_vlm_smoke_results.py` creates research-oriented overlays that include:

```text
VLM label / VLM score
SAM score
source_stage/source
query_index / proposal_index
optional query point
```

Seher-side patch:

```text
Seher_code/SAM_OED-main/qwen_label_crops.py
```

Patch reason:

```text
_coco_to_predictions() originally kept only a small fixed subset of COCO fields.
This removed WGSM provenance such as variant/source_stage/query_index.
The function now preserves extra annotation fields before adding file_name,
image size, sam_score, and vlm output fields.
```

This patch is important because open-ended detection analysis requires tracing each VLM label back to the original proposal source.

---

### Phase 15A Decision

Phase 15A passes as an end-to-end bridge smoke test.

```text
WGSM proposal
  -> Seher-style proposal JSON
  -> Qwen red-box labeling
  -> provenance-preserved prediction JSON
  -> label/provenance summary
  -> WGSM visualization
```

The next step is:

```text
Phase 15B:
  VLM label normalization and status assignment
```

Before any 50-image or larger open-ended run, raw VLM labels must be mapped into an evaluable label space.
At minimum, each raw label should receive:

```text
raw_vlm_label
normalized_label
label_status:
  valid_lvis
  synonym_mapped
  background
  part
  generic
  unknown
  invalid
```

---

## Phase 15B — VLM Label Normalization and Status Assignment

### Purpose

Phase 15A에서 VLM bridge는 성공했지만, raw VLM label을 그대로 open-ended detection metric에 넣을 수 없다는 문제가 드러났다.

이 단계의 목적은 다음 질문을 확인하는 것이다.

```text
Question:
  Qwen이 낸 raw label을 LVIS category space에 맞춰
  평가 가능한 label과 평가하면 안 되는 label로 분리할 수 있는가?

Why:
  raw VLM output에는 LVIS category name뿐 아니라
  background, object part, generic label, unknown, synonym/abbreviation이 섞여 있다.

Check:
  25-proposal smoke output에 대해
  normalized_label과 label_status를 붙인다.
```

---

### Added Script

```text
WGSM/normalize_vlm_labels.py
```

The script loads LVIS categories from:

```text
data/annotations/lvis_v1_val.json
```

and assigns:

```text
raw_vlm_label
normalized_label
label_status
normalization_reason
lvis_category_id
```

Status definitions:

| status | meaning |
|---|---|
| valid_lvis | raw label directly matches an LVIS category name or synonym |
| synonym_mapped | project/local alias maps to an LVIS category |
| background | stuff/background label, not a countable object proposal |
| part | object part label |
| generic | too broad for LVIS evaluation |
| unknown | VLM explicitly returned unknown |
| invalid | non-empty label with no LVIS match or known status |

Local aliases used in this first version:

| raw label | normalized LVIS label |
|---|---|
| stop | stop_sign |
| stop sign | stop_sign |
| teddy | teddy_bear |
| teddy bear | teddy_bear |
| tv | television_set |
| television | television_set |

The alias table is intentionally conservative.
It should grow only when the mapping is obvious or backed by LVIS synonyms/category inspection.

---

### 25-Proposal Smoke Normalization Result

Input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_5img_top5_qwen_redbox_smoke_5img_provenancefix.json
```

Output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/label_normalization/phase15_raw_u075_5img_top5_qwen_redbox_smoke_5img_provenancefix/
```

Generated files:

```text
phase15_raw_u075_5img_top5_qwen_redbox_smoke_5img_provenancefix_normalized.json
label_normalization_summary.json
label_normalization_by_status.csv
label_normalization_by_label.csv
label_normalization_predictions.csv
```

Summary:

```text
records_total: 25
evaluable_lvis_label_count: 16
evaluable_lvis_label_rate: 0.64
```

Status counts:

| label_status | count |
|---|---:|
| valid_lvis | 7 |
| synonym_mapped | 9 |
| background | 3 |
| part | 2 |
| unknown | 2 |
| generic | 1 |
| invalid | 1 |

Normalized LVIS labels:

| normalized_label | count |
|---|---:|
| stop_sign | 4 |
| teddy_bear | 4 |
| bear | 2 |
| bed | 2 |
| television_set | 1 |
| radiator | 1 |
| cabinet | 1 |
| basket | 1 |

Detailed raw-label status:

| status | raw label | normalized label | reason | count |
|---|---|---|---|---:|
| background | carpet | - | background_or_stuff_label | 1 |
| background | ceiling | - | background_or_stuff_label | 1 |
| background | window | - | background_or_stuff_label | 1 |
| generic | clothing | - | too_generic_for_lvis_category | 1 |
| invalid | tree | - | no_lvis_match_or_known_status | 1 |
| part | ear | - | object_part_label | 1 |
| part | nose | - | object_part_label | 1 |
| synonym_mapped | stop | stop_sign | project_local_alias | 4 |
| synonym_mapped | teddy | teddy_bear | project_local_alias | 4 |
| synonym_mapped | television | television_set | project_local_alias | 1 |
| unknown | unknown | - | vlm_returned_unknown | 2 |
| valid_lvis | basket | basket | direct_lvis_name | 1 |
| valid_lvis | bear | bear | direct_lvis_name | 2 |
| valid_lvis | bed | bed | direct_lvis_name | 2 |
| valid_lvis | cabinet | cabinet | direct_lvis_name | 1 |
| valid_lvis | radiator | radiator | direct_lvis_name | 1 |

`tree` was intentionally left as invalid.
In LVIS v1 categories, there is no generic `tree` category; only related categories such as `Christmas_tree`, `street_sign`, and `streetlight` appear.
Mapping raw `tree` to one of those would be unsafe.

---

### Interpretation

The bridge can now produce evaluable LVIS labels, but only part of the raw VLM output is directly useful.

```text
25 raw VLM labels
  -> 16 evaluable LVIS labels
  -> 9 non-evaluable labels
```

The 9 non-evaluable labels are not all the same kind of failure.
This distinction matters:

```text
background:
  proposal likely covers stuff/background rather than a countable object.

part:
  proposal may cover a meaningful part, but not the intended object-level category.

generic:
  VLM sees an object but names it too broadly.

unknown:
  VLM refuses or fails to identify.

invalid:
  label may be semantically plausible, but not in LVIS category space.
```

This means future open-ended evaluation should not simply count every non-matching label as the same error.
At minimum, errors should be separated into proposal/background errors, part-level errors, label-space normalization errors, and true classification errors.

---

### 50-Image Open-Ended Smoke Input Prepared

After Phase 15B normalization succeeded on 25 proposals, a larger 50-image smoke input was prepared.

Purpose:

```text
Question:
  Does the label-status distribution observed in the 5-image smoke persist
  when the same main proposal variant is expanded to 50 images?

Why:
  25 proposals are enough to test bridge correctness,
  but too small to estimate background/part/generic rates.
```

Input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_vlm_input.json
```

Summary:

```text
variant: Hybrid-M32-raw-u0.75
images: 50
top proposals per image: 5
annotations: 250
```

This is still a smoke-scale open-ended run, not a full evaluation.
It is large enough to estimate raw-label/status failure modes, but small enough to inspect manually if something breaks.

Recommended next command:

```bash
cd /mnt/nvme1/Jungmin/Seher_code/SAM_OED-main

export QWEN_MAX_PIXELS=786432

python3 qwen_label_crops.py \
  --input "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_vlm_input.json" \
  --img-dir "/mnt/nvme1/Jungmin/data/val2017" \
  --output "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix.json" \
  --model-id "Qwen/Qwen3-VL-4B-Instruct" \
  --batch-size 4 \
  --max-images 50 \
  --red-box \
  --red-box-expand 0.03 \
  --run-name "phase15_raw_u075_50img_top5_redbox_smoke_provenancefix"
```

Post-run analysis:

```bash
cd /mnt/nvme1/Jungmin/WGSM

python3 analyze_vlm_smoke_results.py \
  --input "SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix.json"

python3 normalize_vlm_labels.py \
  --input "SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix.json" \
  --write-normalized-json

python3 visualize_vlm_smoke_results.py \
  --input "SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix.json" \
  --image-dir "/mnt/nvme1/Jungmin/data/val2017" \
  --draw-query-point
```

---

## Phase 15C — Source/Stage-Balanced VLM Smoke Test

### Motivation: Top-Score Selection Bias

Phase 15A/B used image-level top SAM-score proposals for the VLM smoke test.
That was useful for testing whether the technical bridge works, but it introduced a serious experimental bias.

The 25-proposal top-score smoke subset had the following source distribution:

```text
uniform: 20
weighted: 5
  H1: 4
  H2: 1
  H3: 0
```

This matters because WGSM's main research motivation is not simply to label easy, high-score proposals.
The point of WGSM is to add region-aware weighted branches that can propose objects uniform sampling may miss.

Therefore, top-score selection mostly answers:

```text
Can Qwen label easy/high-confidence SAM proposals?
```

It does not answer:

```text
Can Qwen label the objects found by WGSM weighted branches?
```

This is a crucial distinction.
If we scale top-score VLM labeling directly to 50/100 images, we may simply accumulate biased evidence about easy uniform-dominated proposals.

---

### Stage-Balanced Input

To correct this sampling bias, `prepare_vlm_labeling_subset.py` was extended with:

```text
--selection-mode stage_balanced
--stage-targets "uniform:2,H1:1,H2:1,H3:2"
--require-stage-targets
```

New input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_5img_stagebalanced_vlm_input.json
```

Selected images:

```text
139
885
1268
1353
1425
```

The images were selected because each could satisfy all requested stage targets.

Final source/stage distribution:

| bucket | count |
|---|---:|
| uniform | 10 |
| H1 | 5 |
| H2 | 5 |
| H3 | 10 |

Each image contributes:

```text
uniform: 2
H1: 1
H2: 1
H3: 2
```

This input is much better aligned with the real question:

```text
Are WGSM weighted-branch proposals labelable by the VLM?
```

---

### Stage-Balanced Qwen Result

Qwen red-box output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_5img_stagebalanced_qwen_redbox_smoke.json
```

Analysis output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/vlm_smoke_analysis/phase15_raw_u075_5img_stagebalanced_qwen_redbox_smoke/
```

Normalization output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/label_normalization/phase15_raw_u075_5img_stagebalanced_qwen_redbox_smoke/
```

WGSM visualization output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/wgsm_vlm_visualizations/phase15_raw_u075_5img_stagebalanced_qwen_redbox_smoke/
```

Overall result:

```text
records_total: 30
labeled: 30
unknown: 10
evaluable_lvis_label_count: 5
evaluable_lvis_label_rate: 0.1667
```

This is dramatically different from the top-score smoke:

| smoke subset | proposals | source distribution | LVIS-evaluable | rate | unknown |
|---|---:|---|---:|---:|---:|
| top-score | 25 | uniform 20 / weighted 5 | 16 | 0.6400 | 2 |
| stage-balanced | 30 | uniform 10 / weighted 20 | 5 | 0.1667 | 10 |

This confirms that the original top-score smoke was indeed biased toward easier proposals.

---

### Status by Source/Stage

| bucket | total | evaluable | evaluable rate | status summary |
|---|---:|---:|---:|---|
| uniform | 10 | 1 | 0.100 | background 1, unknown 3, invalid 5, valid_lvis 1 |
| H1 | 5 | 1 | 0.200 | valid_lvis 1, invalid 1, background 1, unknown 2 |
| H2 | 5 | 3 | 0.600 | synonym_mapped 1, valid_lvis 2, part 1, unknown 1 |
| H3 | 10 | 0 | 0.000 | unknown 4, invalid 4, background 1, generic 1 |

The most important observation is that H2 is surprisingly labelable:

```text
H2 evaluable rate = 3 / 5 = 60%
```

Meanwhile H3 is very difficult under the current red-box-only prompt:

```text
H3 evaluable rate = 0 / 10 = 0%
```

This does not immediately mean H3 is useless.
It means the current VLM labeling setup cannot convert these H3 proposals into LVIS-evaluable labels.

Possible explanations:

```text
1. H3 proposals are genuinely lower quality or too fragmentary.
2. H3 proposals often cover parts/background/context rather than a complete object.
3. Red-box-only prompting is insufficient for small/ambiguous H3 proposals.
4. Qwen emits semantically plausible but non-LVIS labels for H3 proposals.
5. Current label normalization is still too conservative for some H3 outputs.
```

Therefore the next step is not to discard H3.
The next step is to diagnose H3 failure mode directly.

---

### Phase 15C Decision

The stage-balanced smoke test should replace the top-score smoke as the main qualitative VLM bridge test.

Current conclusion:

```text
Top-score VLM smoke:
  good for checking bridge mechanics,
  biased toward easy/uniform proposals.

Stage-balanced VLM smoke:
  better for testing WGSM branch labelability,
  reveals that H2 is labelable but H3 is label-hard.
```

Next diagnostic:

```text
Phase 15D:
  H3-only prompt diagnosis
```

Phase 15D should compare:

```text
H3 red-box-only
vs
H3 two-image CoT
```

The goal is to separate proposal quality failure from VLM prompt/context failure.

---

## Phase 15D — 50-Image Top-Score Stream and H3 Paired CoT Diagnosis

### Purpose

Phase 15C originally suggested that H3 might need a special VLM policy, because the 5-image stage-balanced subset showed:

```text
H3 red-box evaluable: 0 / 10
H3 two-image-cot evaluable: 3 / 10
```

However, this was a very small and intentionally stage-balanced diagnostic subset.
Before designing a selective H3-only CoT policy, the result needed to be rechecked on the actual top-score proposal stream.

Phase 15D therefore uses the 50-image top-score stream as the main reference.

Questions:

```text
1. In the realistic top-score stream, how labelable are H3 proposals with red-box prompting?
2. If we re-label the same H3 proposals with two-image CoT, does evaluable LVIS rate improve?
3. Is there enough evidence to justify a special H3-only selective CoT policy?
```

---

### Track A — 50-Image Top-Score Red-Box Stream

Input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_vlm_input.json
```

Output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix.json
```

Configuration:

```text
variant: Hybrid-M32-raw-u0.75
images: 50
top proposals per image: 5
total proposals: 250
prompt: red-box
```

Source/stage distribution:

| bucket | count |
|---|---:|
| uniform | 201 |
| H1 | 9 |
| H2 | 4 |
| H3 | 36 |

Overall VLM/normalization result:

```text
records_total: 250
labeled: 250
unknown: 60
evaluable_lvis_label_count: 99
evaluable_lvis_label_rate: 0.3960
```

Status counts:

| status | count |
|---|---:|
| valid_lvis | 73 |
| synonym_mapped | 26 |
| invalid | 60 |
| unknown | 60 |
| background | 16 |
| generic | 12 |
| part | 3 |

This 50-image top-score stream is the current main open-ended smoke result.
It is much more representative than the 25-proposal initial smoke.

---

### H3 Red-Box Baseline from Track A

From the 250 Track A proposals, H3 contributes 36 proposals.

H3 red-box baseline:

```text
H3 n = 36
evaluable = 14
evaluable rate = 0.3889
```

Status counts:

| status | count |
|---|---:|
| valid_lvis | 11 |
| synonym_mapped | 3 |
| invalid | 9 |
| unknown | 7 |
| generic | 3 |
| background | 2 |
| part | 1 |

This revises the earlier Phase 15C interpretation.
H3 is not inherently near-zero labelable under red-box prompting.
The earlier 0/10 result was a small-sample diagnostic artifact.

Revised interpretation:

```text
Old:
  H3 red-box is essentially unusable.

New:
  In the 50-image top-score stream,
  H3 red-box already reaches 14/36 = 38.9% LVIS-evaluable labels.
```

Therefore, the premise for an automatic H3-only CoT policy became weaker.

---

### H3 Subset Extraction

Added script:

```text
WGSM/extract_vlm_subset.py
```

Purpose:

```text
Extract H3 proposals from an existing VLM/proposal JSON while preserving
annotation ids and proposal provenance, and remove existing VLM labels so the
same proposals can be re-labeled with another prompt.
```

Extracted H3 input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_h3only_from_trackA_vlm_input.json
```

Summary:

```text
records_input: 250
records_selected: 36
images_selected: 28
source_counts: weighted 36
stage_counts: H3 36
existing VLM labels removed: yes
```

---

### H3 Two-Image CoT Candidate

The same 36 H3 proposal ids were re-labeled with two-image CoT.

Output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_h3only_from_trackA_qwen_two_image_cot.json
```

Result:

```text
records_total: 36
labeled: 36
unknown: 6
evaluable_lvis_label_count: 12
evaluable_lvis_label_rate: 0.3333
```

Status counts:

| status | count |
|---|---:|
| valid_lvis | 9 |
| synonym_mapped | 3 |
| invalid | 16 |
| unknown | 6 |
| generic | 1 |
| part | 1 |

Two-image CoT reduced unknowns slightly:

```text
red-box unknown: 7
CoT unknown: 6
```

But it did not improve LVIS-evaluable rate:

```text
red-box evaluable: 14 / 36 = 0.3889
CoT evaluable:     12 / 36 = 0.3333
```

---

### Pairwise Prompt Comparison

Added script:

```text
WGSM/compare_vlm_prompt_runs.py
```

Comparison output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/prompt_comparison/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix__vs__phase15_raw_u075_50img_top5_h3only_from_trackA_qwen_two_image_cot/
```

Pairwise result:

```text
paired_count: 36
baseline red-box evaluable: 14 / 36 = 0.3889
candidate CoT evaluable:    12 / 36 = 0.3333
improved_count: 3
degraded_count: 5
```

Transition counts:

| transition | count |
|---|---:|
| invalid -> invalid | 8 |
| valid_lvis -> valid_lvis | 7 |
| unknown -> unknown | 4 |
| valid_lvis -> invalid | 3 |
| generic -> invalid | 2 |
| synonym_mapped -> synonym_mapped | 2 |
| generic -> synonym_mapped | 1 |
| unknown -> invalid | 1 |
| unknown -> valid_lvis | 1 |
| valid_lvis -> unknown | 1 |
| background -> invalid | 1 |
| background -> unknown | 1 |
| synonym_mapped -> invalid | 1 |
| invalid -> valid_lvis | 1 |
| part -> part | 1 |
| unknown -> generic | 1 |

Improved cases:

| ann id | image id | red-box | red-box status | CoT | CoT status | normalized |
|---:|---:|---|---|---|---|---|
| 45397 | 1353 | person | generic | child | synonym_mapped | person |
| 45659 | 1761 | unknown | unknown | airplane | valid_lvis | airplane |
| 46457 | 4395 | tie | invalid | necktie | valid_lvis | necktie |

Degraded cases:

| ann id | image id | red-box | red-box status | normalized | CoT | CoT status |
|---:|---:|---|---|---|---|---|
| 45677 | 1818 | zebra | valid_lvis | zebra | unknown | unknown |
| 45724 | 2006 | headlight | valid_lvis | headlight | bus | invalid |
| 46061 | 2587 | banana | valid_lvis | banana | plastic_bag_corner | invalid |
| 46349 | 3934 | girl | synonym_mapped | person | video_game_controller | invalid |
| 46664 | 5060 | grill | valid_lvis | grill | grate | invalid |

This is the decisive result for the current selective-CoT idea.
CoT helped some individual H3 cases, but it also damaged more previously evaluable cases.

---

### Phase 15D Decision

The planned Phase 15E policy:

```text
Use two-image CoT selectively for H3 proposals.
```

is not supported by the 50-image paired comparison.

Reason:

```text
H3 red-box baseline is already 38.9% evaluable.
H3 two-image CoT drops to 33.3% evaluable.
Pairwise improved_count = 3, degraded_count = 5.
```

Therefore:

```text
Do not adopt H3-only selective CoT as the next policy.
```

Revised conclusion:

```text
H3 can be label-hard in some samples,
but H3 is not uniquely broken under red-box prompting in the top-score stream.

Two-image CoT is not a safe default intervention for H3:
it sometimes recovers unknown/invalid labels,
but also converts valid LVIS labels into invalid or unknown outputs.
```

Next direction should be more conservative:

```text
1. Keep red-box as the default VLM prompt for the current top-score stream.
2. Improve label normalization / alias mapping before adding expensive prompt policies.
3. If CoT is revisited, trigger it by uncertainty/status signals
   rather than by source_stage alone.
```

Possible future selective policy:

```text
Apply CoT only when red-box output is:
  unknown
  invalid
  generic

Do not apply CoT to already valid_lvis/synonym_mapped labels.
```

This would avoid the main failure observed here:

```text
valid_lvis -> invalid/unknown degradation
```

---

## Phase 15E — Label Normalization Audit

### Purpose

Phase 15D showed that prompt engineering is not the next bottleneck.
The H3 two-image CoT intervention did not improve the paired evaluable rate.

Therefore Phase 15E focuses on the more immediate issue:

```text
Can we make raw VLM labels more faithfully evaluable in LVIS label space
without running any additional VLM inference?
```

This phase audits the 50-image top-score red-box stream from Phase 15D.

Input:

```text
WGSM/SAM evaluation/phase15_openended_smoke/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix.json
```

The original normalization result was:

```text
records_total: 250
evaluable_lvis_label_count: 99
evaluable_lvis_label_rate: 0.3960

valid_lvis: 73
synonym_mapped: 26
invalid: 60
unknown: 60
background: 16
generic: 12
part: 3
```

The audit asks whether some `invalid` or `generic` labels are actually recoverable through conservative LVIS alias/status rules.

---

### Important Bug Found

`person` is an LVIS category:

```text
LVIS category:
  person

LVIS synonyms:
  person, baby, child, boy, girl, man, woman, human
```

However, the first version of `normalize_vlm_labels.py` included `person` in `GENERIC_LABELS`.
Because generic/background/part checks were applied before LVIS category lookup, raw `person` labels were incorrectly classified as:

```text
person -> generic
```

This was wrong.

Fix:

```text
Remove person from GENERIC_LABELS.
Allow raw person to match LVIS person directly.
```

This is a real evaluation bugfix, not a tuning trick.

---

### Conservative Alias/Status Updates

Added conservative project-local aliases:

| raw label | normalized LVIS label | reason |
|---|---|---|
| bus | bus_(vehicle) | common abbreviation, exact semantic match |
| laptop | laptop_computer | common abbreviation, exact semantic match |
| monitor | monitor_(computer_equipment) computer_monitor | common abbreviation, exact semantic match |
| computer_monitor | monitor_(computer_equipment) computer_monitor | exact semantic match |
| tie | necktie | common abbreviation |
| skier | person | role-specific person label |
| baseball_player | person | role-specific person label |
| paddleboarder | person | role-specific person label |

Added background/stuff labels:

```text
mountain
cloud
dirt
pavement
stone
tile
brick
tree
baseball_field
```

`tree` deserves a note.
LVIS v1 does not contain a generic `tree` category.
It only has related categories such as `Christmas_tree`, `street_sign`, and `streetlight`.
Therefore generic raw `tree` should not be mapped to an LVIS object category.
For this open-ended proposal-label audit, it is treated as background/stuff rather than as evaluable LVIS.

Ambiguous labels intentionally left invalid:

```text
tennis
glass
pitcher
paper
light
computer
polo
bar
bridge
carousel
whiteboard
```

These may sometimes refer to real objects, but the raw label is too underspecified to map safely to one LVIS category.
For example:

```text
tennis -> tennis_ball or tennis_racket?
glass -> drinking_glass, shot_glass, spectacles, window/glass material?
pitcher -> vessel or baseball role?
light -> traffic_light, streetlight, headlight, lightbulb, spotlight?
computer -> laptop, monitor, keyboard, mouse, full desktop?
```

Mapping these automatically would inflate the evaluable count but contaminate label correctness.

---

### Audited 50-Image Normalization Result

Output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/label_normalization/phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix_phase15e_audit/
```

Audited result:

```text
records_total: 250
evaluable_lvis_label_count: 125
evaluable_lvis_label_rate: 0.5000
```

Status counts:

| status | before | after | delta |
|---|---:|---:|---:|
| valid_lvis | 73 | 81 | +8 |
| synonym_mapped | 26 | 44 | +18 |
| invalid | 60 | 23 | -37 |
| background | 16 | 35 | +19 |
| generic | 12 | 4 | -8 |
| part | 3 | 3 | 0 |
| unknown | 60 | 60 | 0 |

Main improvement:

```text
evaluable labels: 99 -> 125
evaluable rate:   39.6% -> 50.0%
```

This is a substantial improvement without any additional VLM inference.

Normalized label highlights after audit:

| normalized label | count |
|---|---:|
| person | 26 |
| bus_(vehicle) | 7 |
| banana | 6 |
| apple | 5 |
| zebra | 5 |
| toilet | 5 |
| stop_sign | 4 |
| teddy_bear | 4 |
| plate | 4 |
| bed | 3 |
| telephone | 3 |
| monitor_(computer_equipment) computer_monitor | 3 |
| cat | 3 |
| chair | 3 |
| skateboard | 3 |
| sofa | 3 |

Remaining non-evaluable labels after audit:

```text
unknown: 60
invalid: 23
background: 35
generic: 4
part: 3
```

Remaining invalid labels:

```text
bar, bone, bridge, carousel, column, computer, glass, house, light,
paddleboard, paper, pitcher, polo, rice, tennis, whiteboard
```

At this point, most remaining invalid labels are better treated as label-space ambiguity rather than simple alias misses.

---

### Effect on H3 Red-Box vs CoT Comparison

Because the normalization rules changed, the H3 paired prompt comparison from Phase 15D was recomputed under the audited rules.

Output:

```text
WGSM/SAM evaluation/phase15_openended_smoke/prompt_comparison/phase15e_audited_h3_redbox_vs_two_image_cot/
```

Audited H3 red-box baseline:

```text
paired_count: 36
red-box evaluable: 17 / 36 = 0.4722
```

Audited H3 two-image CoT:

```text
CoT evaluable: 15 / 36 = 0.4167
```

Pairwise:

```text
improved_count: 2
degraded_count: 4
```

Thus, the Phase 15D decision remains unchanged.
Even after better normalization, H3-specific CoT is still not supported.

```text
Do not adopt H3-only selective CoT.
```

The more important intervention was label normalization, not prompt escalation.

---

### Phase 15E Decision

The immediate open-ended bottleneck is not more VLM inference.
It is label-space normalization and error typing.

Current best state:

```text
50-image top-score red-box stream
  250 proposals
  125 LVIS-evaluable labels
  50.0% evaluable rate
```

Recommended next steps:

```text
1. Keep red-box as the default prompt.
2. Do not apply H3-only CoT by default.
3. Use the audited normalization rules for future VLM analysis.
4. If prompt escalation is revisited, trigger it only for red-box outputs with
   unknown / invalid / generic status, not by source_stage alone.
5. Next phase should move from labelability to open-ended correctness:
   compare normalized labels against LVIS GT categories for matched proposals.
```

Phase 15E therefore converts the open-ended track from:

```text
Can we get labels?
```

to:

```text
Are the normalized labels correct for the objects covered by the proposals?
```

---

## Phase 16 — Open-Ended Label Correctness Smoke Test

### 목적

Phase 15E까지는 VLM이 낸 raw label을 LVIS category로 정규화할 수 있는지, 즉 “라벨을 평가 가능한 형태로 만들 수 있는가”를 확인했다.

Phase 16의 질문은 한 단계 더 직접적이다.

```text
SAM proposal이 실제 LVIS GT object를 충분히 덮었을 때,
Qwen이 붙인 open-ended label은 그 GT category와 맞는가?
```

따라서 Phase 16은 단순 labelability가 아니라, open-ended object detection으로 넘어가기 전의 첫 correctness smoke test이다.

사용한 입력은 Phase 15E에서 감사한 50-image top-score red-box stream이다.

```text
VLM input:
  SAM evaluation/phase15_openended_smoke/label_normalization/
  phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix_phase15e_audit/
  phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix_normalized.json

Mask source:
  SAM evaluation/phase14_lvis_400img/run_400img_core5_v1/

Output:
  SAM evaluation/phase16_openended_correctness_smoke/
  trackA_50img_top5_redbox_phase15e_norm_v2/
```

평가는 각 proposal mask를 LVIS GT mask와 class-agnostic IoU로 먼저 매칭한 뒤, 매칭된 GT category와 normalized VLM label의 LVIS category가 같은지 확인하는 방식으로 수행했다.

두 threshold를 사용했다.

```text
IoU >= 0.50
IoU >= 0.75
```

---

### 데이터 유효성 확인

입력 proposal은 총 250개였지만, 실제 평가는 240개에 대해 수행되었다.

```text
records_input:     250
records_evaluated: 240
records_skipped:    10
```

skip된 10개는 런타임 오류가 아니라, image id `2261`, `3255`가 현재 사용하는 `lvis_v1_val.json`의 image table에 없어서 제외된 것이다.

따라서 Phase 16 결과는 다음 기준으로 해석한다.

```text
proposal_count:         240
evaluable_label_count:  124
evaluable_label_rate:   51.7%
```

여기서 evaluable label은 `valid_lvis` 또는 `synonym_mapped` 상태이면서 LVIS category id가 확정된 label을 의미한다.

---

### Overall Correctness 결과

| 기준 | matched proposal | matched evaluable | correct label | 전체 proposal 대비 correct | matched 중 accuracy | matched + evaluable 중 accuracy |
|---|---:|---:|---:|---:|---:|---:|
| IoU ≥ 0.50 | 57 / 240 = 23.8% | 50 | 39 | 16.3% | 68.4% | 78.0% |
| IoU ≥ 0.75 | 46 / 240 = 19.2% | 41 | 36 | 15.0% | 78.3% | 87.8% |

가장 중요한 해석은 다음이다.

```text
VLM label 자체는 matched + evaluable proposal에 대해서 꽤 신뢰할 수 있다.
하지만 전체 open-ended pipeline의 병목은 아직 두 곳에 있다.

1. proposal이 GT와 충분히 맞는 비율
2. VLM raw label을 LVIS category로 평가 가능하게 만드는 비율
```

즉 현재 실패의 주된 원인은 “좋은 mask에 대해 Qwen이 무조건 틀린 label을 붙인다”가 아니다.

오히려 IoU ≥ 0.75로 더 엄격하게 맞은 proposal만 보면, matched + evaluable label accuracy는 87.8%까지 올라간다.

이것은 open-ended 확장 가능성 측면에서 긍정적인 신호다.

---

### Label Status별 분석

| label status | proposal 수 | IoU≥0.50 matched | IoU≥0.50 correct | 해석 |
|---|---:|---:|---:|---|
| valid_lvis | 80 | 28 | 26 | 가장 신뢰도 높음 |
| synonym_mapped | 44 | 22 | 13 | 유용하지만 alias mapping 품질 영향 큼 |
| unknown | 55 | 3 | 0 | 일부는 실제 object인데 VLM이 이름을 포기함 |
| background | 31 | 0 | 0 | 평가 대상 object가 아니므로 자연스러운 결과 |
| invalid | 23 | 3 | 0 | 모호하거나 LVIS object category로 매핑하기 어려움 |
| generic | 4 | 1 | 0 | 너무 일반적인 label |
| part | 3 | 0 | 0 | object-level GT와 직접 대응되지 않음 |

특히 `valid_lvis` label은 매우 강하다.

```text
valid_lvis @ IoU >= 0.50:
  matched: 28
  correct: 26
  accuracy: 92.9%

valid_lvis @ IoU >= 0.75:
  matched: 26
  correct: 24
  accuracy: 92.3%
```

반대로 `unknown`은 55개 중 3개가 IoU≥0.50으로 실제 GT와 매칭되었다.
즉 unknown 중 일부는 진짜 object proposal이며, 이 경우는 VLM이 object를 보지 못한 것이 아니라 label을 포기한 사례로 볼 수 있다.

이 결과는 향후 prompt escalation을 적용한다면 source_stage가 아니라 `unknown`, `invalid`, `generic` 같은 label status를 trigger로 삼는 편이 더 타당하다는 Phase 15E 결론을 지지한다.

---

### Source/Stage별 분석

| source/stage | proposal 수 | evaluable | IoU≥0.50 matched | IoU≥0.50 correct | matched+evaluable accuracy |
|---|---:|---:|---:|---:|---:|
| H1 | 9 | 5 | 2 | 1 | 50.0% |
| H2 | 4 | 3 | 1 | 1 | 100.0% |
| H3 | 36 | 17 | 9 | 7 | 87.5% |
| uniform | 191 | 99 | 45 | 30 | 76.9% |

중요한 발견은 H3이다.

Phase 15C의 작은 표본에서는 H3가 VLM에서 유독 어렵다는 의심이 있었지만, Phase 16의 36개 H3 proposal 기준으로 보면 그 전제는 유지되지 않는다.

```text
H3 @ IoU >= 0.50:
  matched: 9
  correct: 7
  matched+evaluable accuracy: 87.5%
```

따라서 현재 근거로는 H3만 별도로 비싼 CoT prompt를 적용할 이유가 약하다.
H3-specific prompt escalation은 채택하지 않는 것이 맞다.

---

### Phase 16 결론

Phase 16은 open-ended object detection 연결 가능성에 대해 긍정적인 결과를 준다.

핵심 결론:

```text
1. Qwen red-box label은 좋은 mask + evaluable label 조건에서는 꽤 정확하다.
2. valid_lvis label의 correctness는 90% 이상으로 높다.
3. H3 proposal은 VLM 단계에서 특별히 망가지지 않는다.
4. 현재 병목은 classification correctness 자체보다
   proposal-GT match rate와 label normalization/evaluable rate에 더 가깝다.
5. prompt escalation은 source_stage 기준이 아니라
   unknown/invalid/generic label status 기준으로 재시도하는 편이 더 타당하다.
```

즉 Phase 16 이후의 open-ended track은 다음 질문으로 넘어갈 수 있다.

```text
How much of the end-to-end failure comes from masks,
and how much comes from labels?
```

이를 위해 다음 단계에서는 proposal-level error taxonomy를 분리하는 것이 필요하다.

```text
1. good mask + correct label
2. good mask + wrong label
3. good mask + non-evaluable label
4. bad mask + plausible label
5. bad mask + wrong/non-evaluable label
```

이 taxonomy가 있어야 open-ended detector로 확장할 때, mask proposal branch를 고쳐야 하는지 VLM labeling/prompt를 고쳐야 하는지 명확히 분리할 수 있다.

---

## Phase 17A — Open-Ended Error Taxonomy 설계

### 목적

Phase 16에서 확인한 가장 중요한 사실은 다음이다.

```text
좋은 mask + 평가 가능한 label 조건에서는 Qwen label correctness가 높다.
하지만 전체 proposal 중 GT와 충분히 맞는 proposal 비율과 evaluable label 비율은 아직 제한적이다.
```

따라서 Phase 17의 목적은 end-to-end open-ended 실패를 하나의 숫자로 뭉개지 않고, 원인을 분리하는 것이다.

Phase 17에서 확인하고자 하는 질문은 다음과 같다.

```text
실패는 mask proposal 문제인가?
아니면 VLM label 문제인가?
아니면 label normalization/evaluable-space 문제인가?
```

이 질문에 답해야 이후에 WGSM 쪽을 고칠지, postprocess를 고칠지, VLM prompt/normalization을 고칠지 결정할 수 있다.

---

### 제안하는 Error Taxonomy

Phase 16의 proposal-level row를 기준으로 각 proposal을 다음 bucket으로 나눈다.

| bucket | 조건 | 의미 |
|---|---|---|
| `good_mask_correct_label` | `best_iou >= T` and evaluable and category correct | open-ended detection 성공 사례 |
| `good_mask_wrong_label` | `best_iou >= T` and evaluable and category wrong | mask는 맞았지만 VLM/normalization label이 틀린 사례 |
| `good_mask_nonevaluable_label` | `best_iou >= T` and not evaluable | object는 잡았지만 label이 unknown/invalid/generic/part/background 등으로 평가 불가 |
| `bad_mask_evaluable_label` | `best_iou < T` and evaluable | label은 그럴듯하지만 proposal mask가 GT와 충분히 맞지 않음 |
| `bad_mask_nonevaluable_label` | `best_iou < T` and not evaluable | mask와 label 모두 open-ended 평가에 기여하지 못한 사례 |

기본 threshold는 Phase 16과 동일하게 두 개를 사용한다.

```text
T = 0.50
T = 0.75
```

---

### 이 실험에서 보고할 지표

Phase 17은 단순 accuracy가 아니라 원인 분해용 지표를 저장한다.

```text
1. bucket별 proposal count / ratio
2. source_stage별 bucket 분포
3. label_status별 bucket 분포
4. image별 bucket 분포
5. best_iou 구간별 label correctness
6. correct / wrong / non-evaluable 예시 목록
```

특히 source_stage별로 다음을 확인한다.

```text
H1/H2/H3/uniform 중 어떤 branch가
  - 좋은 mask를 많이 만드는지
  - 좋은 mask를 만들었는데 label이 실패하는지
  - 애초에 GT와 맞지 않는 proposal을 많이 내는지
```

이 분석은 H3-specific CoT처럼 source_stage 기준 prompt escalation이 정말 필요한지 다시 판단하는 근거가 된다.

---

### 예상되는 해석 포인트

Phase 16 결과를 보면, 현재 가장 가능성 높은 병목 구조는 다음이다.

```text
1. valid_lvis label은 매우 정확하다.
2. H3는 matched + evaluable 조건에서 나쁘지 않다.
3. unknown/invalid/generic 중 일부는 실제 GT를 덮고 있으므로,
   prompt escalation은 source_stage가 아니라 label_status 기반이 더 타당하다.
4. 전체 correct rate가 낮아 보이는 주된 이유는
   label correctness 자체보다 proposal-GT match rate와 evaluable rate가 섞여 있기 때문이다.
```

따라서 Phase 17이 성공하면 다음 결론을 더 명확히 말할 수 있다.

```text
WGSM-SAM의 open-ended 실패는 classification 문제인가,
proposal 문제인가,
혹은 label-space normalization 문제인가?
```

---

### 다음 구현 단위

Phase 17 구현은 새 스크립트 하나로 충분하다.

```text
WGSM/analyze_openended_error_taxonomy.py
```

입력:

```text
Phase 16 by_proposal CSV
```

출력:

```text
openended_error_taxonomy_summary.json
openended_error_taxonomy_by_bucket.csv
openended_error_taxonomy_by_source_stage.csv
openended_error_taxonomy_by_label_status.csv
openended_error_taxonomy_by_image.csv
openended_error_taxonomy_examples.json
```

권장 입력 파일:

```text
SAM evaluation/phase16_openended_correctness_smoke/
trackA_50img_top5_redbox_phase15e_norm_v2/
openended_label_correctness_by_proposal.csv
```

권장 출력 폴더:

```text
SAM evaluation/phase17_openended_error_taxonomy/
trackA_50img_top5_redbox_phase15e_norm_v2/
```

---

### Phase 17 실행 결과

스크립트:

```text
WGSM/analyze_openended_error_taxonomy.py
```

실행 입력:

```text
SAM evaluation/phase16_openended_correctness_smoke/
trackA_50img_top5_redbox_phase15e_norm_v2/
openended_label_correctness_by_proposal.csv
```

실행 출력:

```text
SAM evaluation/phase17_openended_error_taxonomy/
trackA_50img_top5_redbox_phase15e_norm_v2/
```

생성 파일:

```text
openended_error_taxonomy_summary.json
openended_error_taxonomy_by_bucket.csv
openended_error_taxonomy_by_source_stage.csv
openended_error_taxonomy_by_label_status.csv
openended_error_taxonomy_by_image.csv
openended_error_taxonomy_examples.json
```

---

### Bucket 분해 결과

| IoU 기준 | good mask + correct label | good mask + wrong label | good mask + non-evaluable label | bad mask + evaluable label | bad mask + non-evaluable label |
|---|---:|---:|---:|---:|---:|
| IoU ≥ 0.50 | 39 / 240 = 16.3% | 11 / 240 = 4.6% | 7 / 240 = 2.9% | 74 / 240 = 30.8% | 109 / 240 = 45.4% |
| IoU ≥ 0.75 | 36 / 240 = 15.0% | 5 / 240 = 2.1% | 5 / 240 = 2.1% | 83 / 240 = 34.6% | 111 / 240 = 46.3% |

대표 시각화:

![Phase 17 overall error taxonomy](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/visualizations/phase17_error_taxonomy_bucket_overview.png>)

이 결과는 Phase 16의 해석을 더 명확하게 만든다.

```text
좋은 mask를 만들었는데 label이 틀린 경우는 전체의 4.6%(IoU≥0.50)뿐이다.
좋은 mask를 만들었는데 label이 평가 불가능한 경우도 2.9%뿐이다.

반면 bad_mask 계열은 76.3%(IoU≥0.50)를 차지한다.
```

따라서 현재 open-ended pipeline의 가장 큰 병목은 VLM label correctness 자체보다 mask/proposal coverage 쪽에 더 가깝다.

다만 `bad_mask_evaluable_label`이 30.8%나 된다는 점도 중요하다.
이는 VLM이 그럴듯한 LVIS label을 붙였지만 proposal mask가 GT와 충분히 맞지 않은 경우다.
즉 open-ended label만 보면 좋아 보이지만, detection으로 평가하면 실패하는 사례가 많다.

---

### Source/Stage별 taxonomy

| source/stage | proposal 수 | good mask + correct label @0.50 | good mask + wrong label @0.50 | good mask + non-evaluable @0.50 | bad mask 계열 @0.50 |
|---|---:|---:|---:|---:|---:|
| H1 | 9 | 1 = 11.1% | 1 = 11.1% | 0 = 0.0% | 7 = 77.8% |
| H2 | 4 | 1 = 25.0% | 0 = 0.0% | 0 = 0.0% | 3 = 75.0% |
| H3 | 36 | 7 = 19.4% | 1 = 2.8% | 1 = 2.8% | 27 = 75.0% |
| uniform | 191 | 30 = 15.7% | 9 = 4.7% | 6 = 3.1% | 146 = 76.4% |

대표 시각화:

![Phase 17 source-stage error taxonomy](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/visualizations/phase17_error_taxonomy_by_source_stage_iou050.png>)

H3는 다시 한 번 특별히 나쁘지 않다.

```text
H3 good_mask_correct_label @0.50:
  7 / 36 = 19.4%

uniform good_mask_correct_label @0.50:
  30 / 191 = 15.7%
```

표본 수가 다르므로 과도한 결론은 피해야 하지만, 적어도 H3가 VLM/open-ended 단계에서 구조적으로 망가진다는 증거는 없다.

이 결과는 Phase 15D/15E의 결론을 강화한다.

```text
H3-only selective CoT는 채택하지 않는다.
```

---

### Label Status별 taxonomy

| label status | proposal 수 | good mask + correct label @0.50 | good mask + wrong label @0.50 | good mask + non-evaluable @0.50 | 핵심 해석 |
|---|---:|---:|---:|---:|---|
| valid_lvis | 80 | 26 | 2 | 0 | LVIS label로 직접 나온 경우는 매우 신뢰 가능 |
| synonym_mapped | 44 | 13 | 9 | 0 | alias mapping은 유용하지만 noise가 더 큼 |
| unknown | 55 | 0 | 0 | 3 | 일부 unknown은 실제 GT를 덮고 있음 |
| invalid | 23 | 0 | 0 | 3 | 모호한 label 중에도 실제 object proposal이 있음 |
| generic | 4 | 0 | 0 | 1 | 너무 일반적인 label은 detection 평가에 부적합 |
| background | 31 | 0 | 0 | 0 | 대부분 실제 object proposal이 아님 |
| part | 3 | 0 | 0 | 0 | object-level LVIS GT와 대응되지 않음 |

대표 시각화:

![Phase 17 label-status error taxonomy](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/visualizations/phase17_error_taxonomy_by_label_status_iou050.png>)

`valid_lvis`는 매우 좋은 상태다.

```text
valid_lvis:
  good_mask_correct_label = 26
  good_mask_wrong_label   = 2
```

반면 `synonym_mapped`는 좋은 mask를 가진 경우에도 wrong label이 9개 발생했다.
따라서 다음 normalization 개선은 무작정 alias를 늘리는 것이 아니라,
ambiguous alias를 더 조심스럽게 다루는 방향이어야 한다.

---

### Phase 17 결론

Phase 17은 open-ended 실패 원인을 처음으로 분리했다.

핵심 결론:

```text
1. VLM label correctness는 좋은 mask + evaluable label 조건에서 꽤 높다.
2. 전체 실패의 가장 큰 덩어리는 bad_mask 계열이다.
3. H3는 open-ended 단계에서 특별히 나쁘지 않다.
4. valid_lvis label은 매우 신뢰할 수 있다.
5. synonym_mapped label은 유용하지만, alias noise를 별도로 관리해야 한다.
6. unknown/invalid/generic 중 일부는 좋은 mask를 포함하므로,
   prompt 재시도는 source_stage가 아니라 label_status 기반으로 설계하는 것이 맞다.
```

따라서 다음 실험은 다음 두 갈래 중 하나가 합리적이다.

```text
A. mask/proposal 쪽 개선:
   bad_mask 계열을 줄이기 위한 proposal allocation/postprocess 개선

B. label 쪽 선택적 개선:
   good_mask + non-evaluable label만 대상으로 prompt retry 또는 normalization 개선
```

현재 비중만 보면 우선순위는 A가 더 높다.
다만 open-ended bridge의 완성도를 빠르게 올리려면 B를 작은 비용으로 먼저 해볼 수도 있다.

---

### Phase 17 Qualitative Examples

그래프만으로는 taxonomy bucket의 의미가 직관적으로 보이지 않기 때문에, 실제 이미지 위에 SAM proposal mask와 LVIS GT mask를 함께 overlay한 qualitative visualization을 추가했다.

시각화 규칙:

```text
cyan    = SAM proposal mask
magenta = best LVIS GT mask
yellow  = SAM ∩ GT overlap
border  = taxonomy bucket color
```

생성 스크립트:

```text
WGSM/visualize_openended_error_taxonomy_examples.py
```

출력:

```text
SAM evaluation/phase17_openended_error_taxonomy/
trackA_50img_top5_redbox_phase15e_norm_v2/
qualitative_examples/
```

대표 montage:

![Phase 17 qualitative error taxonomy examples](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/qualitative_examples/phase17_error_taxonomy_qualitative_montage.png>)

포함된 예시:

| bucket | image | 핵심 의미 |
|---|---|---|
| `good_mask_correct_label` | `000000004395` | H3 proposal이 necktie GT를 잘 덮고 label도 맞춤 |
| `good_mask_wrong_label` | `000000001532` | mask는 car를 잘 덮었지만 VLM/normalization은 taxi로 해석 |
| `good_mask_nonevaluable_label` | `000000003845` | glass object를 잘 덮었지만 label이 invalid로 남음 |
| `bad_mask_evaluable_label` | `000000000776` | teddy_bear label은 맞지만 mask IoU가 threshold 아래 |
| `bad_mask_nonevaluable_label` | `000000003501` | mask와 label 모두 open-ended 평가에 기여하지 못함 |

이 qualitative 결과는 Phase 17의 수치 해석을 시각적으로 뒷받침한다.
특히 `good_mask_wrong_label`과 `good_mask_nonevaluable_label`은 label-side 개선 대상이고,
`bad_mask_evaluable_label`과 `bad_mask_nonevaluable_label`은 proposal/mask-side 개선 대상이라는 구분이 실제 이미지에서도 확인된다.

---

## Phase 17B — Existing Phase 14 Proposal을 이용한 Controlled SAM-OED Evaluation

실행일: 2026-07-31
분석 및 문서화: 2026-08-03

### 1. 실험 목적

Phase 14까지의 평가는 주로 class-agnostic proposal recall과 SAM mask coverage를 중심으로 진행되었다.
이 단계에서는 WGSM이 생성한 point prompt가 실제 open-ended detection pipeline의 최종 출력까지 연결됐을 때도 유효한지를 검증해야 했다.

그러나 Seher의 `SAM_box_proposal.py`를 그대로 다시 실행하면 다음 조건들이 동시에 바뀐다.

```text
point-prompt SAM inference
vs
automatic/box-style SAM proposal generation
```

또한 Seher 기본 경로는 다음과 같은 별도 하이퍼파라미터를 사용한다.

```text
pred_iou_thresh
stability_thresh
generation NMS
crop layers
points stride
```

이 상태에서 결과를 직접 비교하면 성능 차이가 point selection strategy 때문인지,
SAM proposal 생성 방식이나 후처리 차이 때문인지 분리할 수 없다.

따라서 Phase 17B의 핵심 질문은 다음과 같이 제한했다.

> 동일한 Phase 14 SAM mask proposal과 동일한 open-ended labeling/mapping 조건에서,
> point selection strategy만 바꿨을 때 최종 LVIS bbox AP/AR이 어떻게 변하는가?

이 실험은 새로운 SAM proposal을 생성하지 않고, Phase 14에서 이미 같은 조건으로 생성한 proposal을 재사용한다.
즉 WGSM의 효과를 가능한 한 point-selection 차이로 고립시키는 controlled evaluation이다.

#### 주말 동안 실제로 수행한 작업과 각 작업의 목적

| 순서 | 수행 항목 | 실제로 한 일 | 이 작업이 필요했던 이유 |
|---:|---|---|---|
| 1 | Phase 14 결과 무결성 점검 | 400 images × 5 variants의 `masks.npz`, `smoke_report.json`, postprocess 결과와 proposal provenance를 확인 | 후속 open-ended 평가가 동일한 SAM 결과를 재사용한다는 전제를 보장하기 위해 |
| 2 | LVIS subset GT 생성 | Phase 14 image manifest와 LVIS val image ID의 교집합 389장만 포함하는 subset annotation 생성 | 전체 LVIS GT로 389장 prediction만 평가할 경우 미처리 이미지가 false negative로 들어가는 오류를 방지하기 위해 |
| 3 | 비교 variant 고정 | DenseGrid, UniformOnly, Hybrid Raw, Hybrid Rank의 네 variant를 동일 budget 128로 고정 | point-selection strategy 이외의 차이를 최소화하기 위해 |
| 4 | Top-5 Qwen labeling | 이미지별 SAM score 상위 5개 proposal을 동일 red-box prompt로 라벨링 | 제한된 VLM 예산에서 어느 selection policy가 더 좋은 proposal을 먼저 내보내는지 확인하기 위해 |
| 5 | Top-all Qwen labeling | postprocess 후 생존한 모든 proposal을 동일 prompt로 라벨링 | top-5 cut 때문에 가려진 proposal coverage의 전체 잠재력을 평가하기 위해 |
| 6 | CLIP→LVIS mapping | Qwen label을 CLIP text embedding으로 1,203개 LVIS category에 mapping | 자유형 자연어 label을 official LVIS evaluator가 요구하는 category ID로 변환하기 위해 |
| 7 | Official bbox AP/AR 평가 | subset GT와 prediction JSON을 `LVISEval(iou_type="bbox")`로 평가 | 내부 recall proxy가 아니라 공개 benchmark와 동일한 AP/AR 정의를 사용하기 위해 |
| 8 | Score-fusion ablation | `clip_only`, `clip×sam`, `clip×sam×vlm` 비교 | 분류 유사도, SAM mask confidence, VLM confidence가 최종 ranking에 각각 기여하는지 분리하기 위해 |
| 9 | Category top-N ablation | proposal당 LVIS category 후보를 top-1과 top-3로 비교 | 좋은 proposal이 category ambiguity 때문에 실패하는 비율을 확인하기 위해 |
| 10 | Visual-CLIP ablation | text CLIP과 crop visual CLIP을 50:50으로 합성한 조건 평가 | appearance evidence가 자유형 label의 category mapping 오류를 줄이는지 확인하기 위해 |
| 11 | Raw/Rank overlap audit | bbox/source/Qwen label 기준으로 두 Hybrid variant의 proposal overlap과 label agreement 계산 | AP 차이가 VLM stochasticity인지 실제 point selection 차이인지 구분하기 위해 |
| 12 | Unknown audit | `unknown` proposal을 LVIS GT와 class-agnostic IoU matching | unknown이 단순 배경인지, 찾았지만 이름 붙이기에 실패한 object인지 분리하기 위해 |
| 13 | 정량 시각화 생성 | 전체 AP, size별 AP/AR, fusion/top-N ablation 그래프 생성 | variant 간 차이와 trade-off를 발표·문서에서 한눈에 검증할 수 있게 하기 위해 |
| 14 | 실제 이미지 montage 생성 | 동일 이미지 632에서 네 variant의 top-all Qwen red-box 결과를 2×2로 비교 | 수치가 의미하는 proposal coverage, 중복, semantic granularity 문제를 실제 장면에서 확인하기 위해 |
| 15 | Segmentation evaluator 준비 | `original_mask_index`로 `masks.npz`를 복원해 COCO RLE로 저장하고 official `segm` AP/AR을 계산하는 Phase 18 evaluator 작성 | bbox 결과만으로 mask/prompt-selection 연구의 최종 성능을 주장할 수 없기 때문에 |

15번은 평가 로직과 실행 경로까지 준비했지만, 아래 Phase 17B 결과표에는 **완료된 bbox 결과만** 기록한다.
진행 중인 official mask AP/AR은 계산이 끝난 뒤 Phase 18로 분리해 추가한다.

---

### 2. 비교 Variant

| Variant | 의미 | 비교 목적 |
|---|---|---|
| `DenseGrid-128` | 고정형 dense grid 128점 | 단순하고 규칙적인 외부 grid baseline |
| `UniformOnly-128` | Budget Controller의 uniform branch만 128점 | 프로젝트 내부 uniform baseline |
| `Hybrid-M32-raw-u0.75` | uniform 75% + weighted 25%, M=32, raw quality | 단순성과 최종 proposal coverage를 중시한 대표 WGSM variant |
| `Hybrid-M32-rank_percentile-u0.75` | uniform 75% + weighted 25%, M=32, rank percentile | stage scale 불균형을 완화한 WGSM variant |

모든 variant의 point budget은 128로 고정했다.

```text
total_budget = 128
```

Hybrid 계열의 `u0.75`는 전체 budget의 75%를 uniform branch에,
나머지 25%를 WGSM weighted branch에 배분하는 설정이다.

---

### 3. Controlled 조건

다음 항목은 네 variant에서 전부 동일하게 유지했다.

| 통제 항목 | 설정 |
|---|---|
| SAM checkpoint | 동일한 SAM 2.1 Large checkpoint |
| SAM inference | point-prompt batched inference |
| point budget | 128 |
| SAM confidence | `conf=0.0`, 내부 silent filtering 방지 |
| Postprocessor | 동일한 `PostprocessConfig` |
| quality filter | `pred_iou_thresh=0.5` |
| minimum area | 16 px |
| maximum area | image area의 0.98 |
| duplicate IoU | 0.92 |
| duplicate area similarity | 0.92 |
| containment preservation | 0.85 |
| VLM | Qwen3-VL-4B-Instruct |
| VLM prompt | red-box prompt |
| category mapping | CLIP ViT-L/14 → 1,203 LVIS categories |
| LVIS GT source | `lvis_v1_val.json` |
| 평가 IoU type | `bbox` |
| LVIS max detections | 300 / image |

`SAM_box_proposal.py`는 이 controlled comparison에서 제외했다.
해당 경로는 자동 mask/box generation 방식이라 point-prompt pipeline과 직접 비교하면 confound가 발생하기 때문이다.
향후 external reference baseline으로만 별도로 평가한다.

---

### 4. 평가 Subset 구성

Phase 14에서 처리한 400개 이미지 중 LVIS val GT에 실제로 존재하는 이미지로 subset GT를 만들었다.

```text
Phase 14 selected images : 400
LVIS-valid images        : 389
LVIS GT annotations      : 4,155
represented categories   : 367 / 1,203
```

11개 이미지는 Phase 14 입력에는 있었지만 LVIS val GT image set에 없어서 평가에서 제외했다.
이 이미지를 full LVIS GT에 그대로 평가하면 나머지 LVIS 이미지 전체가 미검출로 처리될 위험이 있으므로,
다음 subset GT를 별도로 생성해 모든 조건에서 동일하게 사용했다.

```text
SAM evaluation/phase17_controlled_sam_oed/
gt/lvis_v1_val_phase14_subset.json
```

#### LVIS frequency 구성

| Frequency | 표현 category 수 | GT instance 수 |
|---|---:|---:|
| rare | 6 | 27 |
| common | 64 | 208 |
| frequent | 297 | 3,920 |

전체 GT instance의 약 94.3%가 frequent category에 속한다.
따라서 이 subset에서 `APr`은 표본이 매우 작고 계단식으로 변해 신뢰도가 낮다.
`APr`은 참고값으로만 보고, 전체 AP와 size-stratified 결과를 중심으로 해석해야 한다.

또한 선택된 image ID가 거의 오름차순이므로 완전한 seeded random subset은 아니다.
최종 일반화 결론은 별도의 random held-out subset에서 재검증해야 한다.

---

### 5. Open-Ended 평가 Pipeline

```text
Phase 14 point selection
    ↓
SAM point-prompt masks
    ↓
Postprocessor
    ↓
top-5 또는 top-all proposal 선택
    ↓
Qwen red-box labeling
    ↓
CLIP text embedding
    ↓
LVIS 1,203 category mapping
    ↓
confidence fusion
    ↓
official LVISEval (bbox)
```

#### Top-5

이미지별 SAM score 상위 약 5개 proposal만 VLM으로 전달한다.
VLM 비용을 크게 줄이는 high-confidence regime이다.

#### Top-all

Postprocess 이후 생존한 proposal 전체를 VLM으로 전달한다.
평균 proposal 수는 variant에 따라 약 34~39개/image다.

| Variant | top-all proposal 수 | 평균/image | unknown 수 | unknown 비율 |
|---|---:|---:|---:|---:|
| DenseGrid-128 | 13,622 | 34.05 | 4,281 | 31.43% |
| UniformOnly-128 | 14,077 | 35.19 | 4,706 | 33.43% |
| Hybrid-M32-raw-u0.75 | 15,596 | 38.99 | 5,646 | 36.20% |
| Hybrid-M32-rank-u0.75 | 15,600 | 39.00 | 5,660 | 36.28% |

LVIS GT image와 일치하지 않는 proposal과 `unknown` label은 CLIP→LVIS mapping 전에 제외한다.
최종 top-all LVIS prediction 수는 다음과 같다.

| Variant | mapped prediction 수 | prediction이 존재하는 이미지 |
|---|---:|---:|
| DenseGrid-128 | 9,148 | 389 |
| UniformOnly-128 | 9,189 | 389 |
| Hybrid-M32-raw-u0.75 | 9,740 | 389 |
| Hybrid-M32-rank-u0.75 | 9,728 | 389 |

---

### 6. 평가 지표 정의

#### AP

LVIS official Average Precision은 IoU threshold 0.50부터 0.95까지 0.05 간격으로 계산한 precision을 평균한다.

$$
AP = \frac{1}{10}\sum_{t \in \{0.50,0.55,\ldots,0.95\}} AP_t
$$

현재 Phase 17B에서는 `iou_type="bbox"`이므로 IoU는 bounding box 기준이다.

#### AP50 / AP75

```text
AP50 = IoU 0.50에서의 Average Precision
AP75 = IoU 0.75에서의 Average Precision
```

AP50은 비교적 느슨한 localization을 허용하고,
AP75는 더 정확한 box localization과 label correctness를 동시에 요구한다.

#### Object-size AP

LVIS/COCO 면적 기준을 사용한다.

```text
small  : area < 32²
medium : 32² ≤ area < 96²
large  : area ≥ 96²
```

```text
APs = small-object AP
APm = medium-object AP
APl = large-object AP
```

#### Frequency AP

```text
APr = rare-category AP
APc = common-category AP
APf = frequent-category AP
```

현재 subset에서는 rare 표본이 27개뿐이므로 `APr`의 분산이 매우 크다.

#### AR@300

이미지당 최대 300개의 detection을 허용했을 때 IoU 0.50~0.95에서의 평균 recall이다.

```text
AR@300  = 전체 평균 recall
ARs@300 = small recall
ARm@300 = medium recall
ARl@300 = large recall
```

---

### 7. 전체 결과 개요

![Phase 17B bbox AP overview](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_bbox_ap_overview.png>)

이 그림은 proposal budget과 category hypothesis budget을 늘릴 때 결과가 어떻게 변하는지 보여준다.

```text
top-5 / top-N=1
    → AP 약 6.3~7.5

top-all / top-N=1
    → AP 약 14.1~14.6

top-all / top-N=3
    → AP 약 16.0~16.6
```

즉 현재 성능을 제한하는 요인은 하나가 아니다.

```text
1. proposal 수가 너무 적으면 object coverage가 제한된다.
2. proposal이 충분해도 category mapping을 1개로 고정하면 semantic ambiguity가 남는다.
```

---

### 8. Top-5 결과

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 6.274 | 7.218 | 6.338 | 0.007 | 5.502 | 24.411 | 7.176 |
| UniformOnly-128 | 7.278 | 8.289 | **7.546** | 0.525 | 7.048 | 25.168 | 8.112 |
| Hybrid-M32-raw-u0.75 | 7.216 | 8.549 | 7.134 | 0.082 | 7.210 | **25.769** | 8.164 |
| Hybrid-M32-rank-u0.75 | **7.497** | **8.812** | 7.457 | **0.546** | **7.432** | 25.652 | **8.413** |

Top-5 regime에서는 rank-percentile이 가장 높은 전체 AP와 AR을 기록했다.
이는 stage-local rank normalization이 소수의 상위 proposal을 빠르게 끌어올리는 데 도움이 된다는 뜻이다.

그러나 top-5의 small-object AP는 최대 0.546에 불과하다.
이미지당 5개 proposal만 남기면 small object의 절대 coverage가 부족하기 때문이다.

특히 raw Hybrid는 top-5 APs가 0.082로 매우 낮지만 top-all에서는 APs 3.116으로 가장 높아진다.
raw quality가 small-object proposal을 못 만드는 것이 아니라,
그 proposal들이 SAM score 최상위 5개 안에는 잘 들어오지 못한다는 해석이 더 적절하다.

따라서 top-5 결과의 의의는 다음과 같다.

```text
rank-percentile = high-confidence/low-cost regime에서 유리
top-5 자체       = 최종 open-ended setting으로는 지나치게 공격적
```

---

### 9. Top-all / Product / Top-N=1 결과

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 14.125 | 17.936 | 14.665 | 2.638 | 23.817 | 32.868 | 18.281 |
| UniformOnly-128 | 14.271 | 18.480 | 14.827 | 2.593 | **24.318** | 32.692 | 18.321 |
| Hybrid-M32-raw-u0.75 | **14.610** | **19.100** | **14.976** | **3.116** | 23.160 | **33.640** | **18.801** |
| Hybrid-M32-rank-u0.75 | 14.487 | 18.773 | 14.823 | 3.063 | 23.295 | 33.580 | 18.772 |

#### Overall winner

`Hybrid-M32-raw-u0.75`가 다음 지표에서 가장 높다.

```text
AP
AP50
AP75
APs
APl
APc
APf
AR@300
ARs@300
ARl@300
```

Raw Hybrid의 AP 이득:

```text
vs DenseGrid : +0.485 AP
vs Uniform   : +0.339 AP
vs Rank      : +0.123 AP
```

방향은 일관되지만 차이는 크지 않다.
따라서 현재 결과를 “raw가 확실하게 우세하다”고 표현하려면 image-level paired bootstrap confidence interval이 필요하다.

#### Medium-object trade-off

UniformOnly는 APm 24.318, ARm 26.814로 medium object에서 가장 높다.
Raw Hybrid는 APm 23.160, ARm 25.730으로 uniform보다 낮다.

이는 WGSM의 weighted budget이 small/large object coverage를 늘리는 대신,
uniform grid가 안정적으로 잡던 일부 medium object opportunity를 희생할 수 있음을 보여준다.

---

### 10. Size-Stratified 결과

![Phase 17B size-stratified bbox metrics](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_size_stratified_bbox_metrics.png>)

Top-all/product/top-N=1에서 size별 승자는 다음과 같다.

| Size | AP winner | AR winner | 해석 |
|---|---|---|---|
| small | Hybrid Raw | Hybrid Raw | weighted branch가 작은 물체 opportunity를 추가 |
| medium | Uniform | Uniform | 규칙적인 uniform sampling이 중간 크기 물체에 안정적 |
| large | Hybrid Raw | Hybrid Raw | region-aware point가 큰 구조의 좋은 prompt 위치를 추가 |

Raw Hybrid가 모든 size에서 우세한 것은 아니다.
현재 WGSM의 강점은 small/large에 있고, medium에서는 uniform baseline이 더 강하다.

이 결과는 Phase 14 proposal recall에서 관찰한 다음 패턴과 일관된다.

```text
WGSM은 전체 공간 균일성만 극대화하기보다
일부 object-aware region에 point를 추가해 새로운 GT를 맞춘다.
```

---

### 11. Score Fusion Ablation

사용한 score 정의:

```text
clip_only = CLIP similarity
clip_sam  = CLIP similarity × SAM score
product   = CLIP similarity × SAM score × VLM score
```

| Variant | CLIP only AP | CLIP×SAM AP | CLIP×SAM×VLM AP |
|---|---:|---:|---:|
| DenseGrid | 12.021 | 13.675 | **14.125** |
| Uniform | 12.440 | 13.816 | **14.271** |
| Hybrid Raw | 12.623 | 14.230 | **14.610** |
| Hybrid Rank | 12.631 | 14.233 | **14.487** |

모든 variant에서 product fusion이 가장 좋다.

Raw Hybrid 기준:

```text
CLIP only → product : +1.986 AP
CLIP×SAM  → product : +0.379 AP
```

VLM score는 최종 confidence calibration에 실제로 기여한다.

한편 top-N=1에서 fusion mode를 바꿔도 AR은 거의 동일하다.
한 proposal 내부에서 SAM score와 VLM score는 모든 category 후보에 동일한 상수로 곱해지므로,
최상위 category 자체는 변하지 않고 proposal 간 score 순서만 바뀌기 때문이다.

따라서 score fusion의 역할은 다음과 같이 해석한다.

```text
category/proposal recall을 새로 만드는 것보다는
true positive가 false positive보다 앞에 오도록 confidence ranking을 개선한다.
```

---

### 12. Category Hypothesis Top-N Ablation

![Phase 17B bbox ablation summary](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_bbox_ablation_summary.png>)

Top-N=3에서는 하나의 SAM proposal에 대해 CLIP→LVIS 상위 category 세 개를 detection hypothesis로 방출한다.

| Variant | Top-N=1 AP | Top-N=3 AP | AP 증가 | Top-N=3 AR |
|---|---:|---:|---:|---:|
| DenseGrid | 14.125 | 16.197 | +2.072 | 21.820 |
| Uniform | 14.271 | 15.987 | +1.716 | 21.581 |
| Hybrid Raw | 14.610 | **16.622** | +2.013 | 22.159 |
| Hybrid Rank | 14.487 | 16.481 | +1.994 | **22.165** |

Top-N=3은 네 variant 모두에서 약 1.7~2.1 AP를 추가했다.
이는 현재 pipeline에서 CLIP→LVIS category ambiguity가 약 2 AP 규모의 병목이라는 직접적인 증거다.

최고 설정:

```text
Hybrid-M32-raw-u0.75
top-all
product fusion
top-N=3

AP    = 16.622
AP50  = 21.746
AP75  = 16.936
APs   = 3.914
APm   = 25.788
APl   = 38.865
AR300 = 22.159
```

Rank Hybrid의 AR 22.165는 Raw의 22.159보다 0.006 높지만, 실질적으로 동률이다.

Top-N=3 prediction 수:

| Variant | predictions | 평균/image | 최대/image | 300 초과 이미지 |
|---|---:|---:|---:|---:|
| DenseGrid | 27,444 | 70.6 | 213 | 0 |
| Uniform | 27,567 | 70.9 | 213 | 0 |
| Hybrid Raw | 29,220 | 75.1 | 198 | 0 |
| Hybrid Rank | 29,184 | 75.0 | 198 | 0 |

모든 이미지가 LVIS `maxDets=300` 아래에 있으므로 truncation은 없다.

그러나 top-N=3은 SAM decoder query 수를 늘리지는 않지만 category detection hypothesis 수를 약 3배 늘린다.
따라서 논문에서는 다음 budget을 분리해서 보고해야 한다.

```text
SAM point/query budget      : 동일한 128
postprocess proposal budget : variant별 약 34~39/image
category hypothesis budget  : top-N=1 또는 top-N=3
```

---

### 13. Visual-CLIP Ablation

Visual-CLIP 경로에서는 각 proposal bbox crop을 CLIP visual encoder에 통과시키고,
text embedding과 visual embedding을 동일 비율로 더한 뒤 정규화했다.

$$
e_{combined} = \frac{e_{text} + e_{visual}}{\lVert e_{text} + e_{visual} \rVert_2}
$$

| Variant | Text-only AP | Visual+Text AP | 변화 |
|---|---:|---:|---:|
| DenseGrid | 14.125 | 13.892 | -0.232 |
| Uniform | 14.271 | 14.104 | -0.166 |
| Hybrid Raw | 14.610 | 13.991 | **-0.619** |
| Hybrid Rank | 14.487 | 14.014 | -0.473 |

Visual fusion은 모든 variant에서 성능을 낮췄다.

Text-only와 Visual+Text의 top-1 LVIS category를 proposal 단위로 비교하면 약 10.2%가 다른 category로 변경됐다.
그러나 이 변경은 평균적으로 올바른 방향이 아니었다.

가능한 원인:

```text
1. Qwen label이 이미 비교적 정확한 object word를 제공한다.
2. bbox crop에는 object 외 배경/context가 포함된다.
3. 작은 물체와 partial proposal의 visual embedding이 불안정하다.
4. text와 visual의 1:1 결합이 visual signal을 과도하게 반영한다.
```

따라서 현재 결정은 다음과 같다.

```text
Naive 50:50 Visual-CLIP fusion은 채택하지 않는다.
```

Visual feature를 완전히 폐기하는 결론은 아니다.
추후 필요하면 text weight 0.75/0.90을 사용하는 shrinkage fusion을 dev split에서 제한적으로 검증할 수 있다.

---

### 14. Raw와 Rank가 비슷한 이유

Qwen top-all proposal의 bbox를 직접 비교했다.

```text
전체 proposal overlap       : 약 93.7%
uniform proposal Jaccard    : 약 96.2%
weighted proposal Jaccard   : 약 70.7%
```

Hybrid budget의 75%를 차지하는 uniform branch가 거의 동일하므로,
raw와 rank의 최종 결과도 비슷해지는 것이 자연스럽다.

공유 proposal에 대한 Qwen label consistency:

```text
shared top-all proposals : 14,402
same Qwen label          : 14,385
agreement                : 99.88%
```

따라서 raw/rank 차이가 작은 원인은 Qwen stochasticity가 아니라 실제 point-selection 차이가 작기 때문이다.

현재 정책적 해석:

```text
top-5 / 저비용 regime : rank-percentile이 유리
top-all / 최종 성능    : raw가 유리
대표 variant           : Hybrid-M32-raw-u0.75
```

Raw는 schema와 해석이 더 단순하면서 top-all 최종 AP도 가장 높다.

---

### 15. Unknown 분석과 WGSM 이득 손실

Hybrid의 unknown 비율은 약 36.2%로 baseline보다 높다.
Raw Hybrid 내부를 source별로 나누면 weighted branch의 unknown 비율은 약 43%로 uniform branch보다 높다.

unknown proposal이 단순 배경인지, 좋은 object proposal인데 label만 실패한 것인지 확인하기 위해
LVIS GT bbox와 class-agnostic IoU를 계산했다.

| Variant | unknown 중 IoU≥0.5 | unknown이 덮은 unique GT |
|---|---:|---:|
| DenseGrid | 6.0% | 208 |
| Uniform | 5.4% | 213 |
| Hybrid Raw | 5.7% | **277** |
| Hybrid Rank | 5.5% | 270 |

대부분의 unknown은 IoU 0.5를 넘지 못하므로 unknown 전체를 비싼 VLM prompt로 재처리하는 것은 효율이 낮다.

하지만 Raw Hybrid unknown은 277개 unique GT를 덮는다.
특히 Raw Hybrid의 unknown stage별 IoU≥0.5 비율은 다음과 같다.

```text
uniform : 4.5%
H1      : 9.1%
H2      : 6.2%
H3      : 7.2%
```

Weighted H1/H3 unknown은 uniform unknown보다 실제 GT를 덮을 가능성이 높다.

전체 class-agnostic unique-GT coverage:

```text
UniformOnly : 1,489 GT
Hybrid Raw  : 1,604 GT
difference  : +115 GT (+7.7%)
```

Known label proposal만 남기면:

```text
UniformOnly : 1,286 GT
Hybrid Raw  : 1,343 GT
difference  : +57 GT
```

즉 WGSM이 만든 proposal coverage 이득의 일부가 VLM `unknown` 단계에서 소실되고 있다.

이 결과는 다음 후속 실험의 근거가 된다.

```text
unknown 전체 재처리 X
H1/H3 + 높은 SAM score를 중심으로 targeted unknown recovery
```

---

### 16. 실제 이미지 시각화

Qwen red-box labeling은 top-5와 top-all 각각 4개 variant × 400장으로 저장됐다.

```text
top-5 visualizations  : 1,600 images
top-all visualizations: 1,600 images
total                 : 3,200 images
```

저장 위치:

```text
SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/
├── top5/visualizations/
└── topall/visualizations/
```

다음 montage는 LVIS image `000000000632`의 top-all 결과를 동일한 장면에서 비교한 것이다.

![Phase 17B image 632 four-variant montage](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_000000000632_topall_4variant_montage.jpg>)

이미지 632는 침실 내부에 bed, window, book, bookshelf, plant, dresser, mirror 등
다양한 크기의 object와 part가 밀집한 장면이다.

#### 커밋용 대표 실제 장면 6개

전체 3,200장 시각화를 Git에 모두 저장하지 않고, 정량 결과와 서로 다른 오류 유형을 설명할 수 있는
`Hybrid-M32-raw-u0.75` top-all 장면 6개만 대표 자료로 선별했다.

| Image ID | 대표성 | 주로 확인할 내용 |
|---|---|---|
| `000000000139` | 복잡한 실내 다중 객체 | 큰 가구와 작은 소품의 동시 coverage, 중복 box, context label |
| `000000000285` | 단일 대형 곰과 세부 부위 | `bear`와 `ear`/`eye`/`nose` 사이의 whole–part granularity |
| `000000000724` | 명확한 stop sign | 주요 object label 성공과 tree/cloud/house 등 배경 proposal의 공존 |
| `000000000776` | 화면을 채운 teddy bear | 동일 object에 여러 proposal이 생성되는 redundancy와 part ambiguity |
| `000000002157` | 음식과 식기가 밀집한 tabletop | dense-small object, cake/cheese/grape/glass 등 세부 category coverage |
| `000000005037` | 대형 bus 장면 | 큰 object localization과 windshield/door/sign 같은 part-level labeling |

![Phase 17B representative image 139](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000139.jpg>)

![Phase 17B representative image 285](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000285.jpg>)

![Phase 17B representative image 724](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000724.jpg>)

![Phase 17B representative image 776](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000776.jpg>)

![Phase 17B representative image 2157](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000002157.jpg>)

![Phase 17B representative image 5037](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000005037.jpg>)

시각적으로 확인되는 특징:

```text
DenseGrid / Uniform:
  규칙적인 공간 coverage를 통해 큰 가구와 창문을 안정적으로 포함한다.

Hybrid Raw / Rank:
  전체적인 큰 구조는 유지하면서 dresser, drawer, lamp, plant,
  book/bookshelf 등 weighted proposal이 섞인다.

공통 한계:
  동일 object에 대한 중복 box,
  book/bookshelf처럼 semantic granularity가 다른 label,
  plant/window처럼 주변 context의 영향을 받은 label이 존재한다.
```

이 실제 이미지 결과는 수치에서 관찰한 두 가지 병목을 시각적으로 보여준다.

```text
proposal coverage 문제
category ambiguity 문제
```

---

### 17. 핵심 결론 및 설계 결정

#### 채택

```text
대표 point-selection variant:
  Hybrid-M32-raw-u0.75

대표 score fusion:
  CLIP × SAM × VLM product

현재 최고 bbox configuration:
  top-all + product + top-N=3
```

#### 조건부 유지

```text
Hybrid-M32-rank-percentile-u0.75:
  top-5 또는 강한 proposal-budget 제한이 있는 경우 유리
```

#### 기각 또는 보류

```text
Naive 50:50 Visual-CLIP:
  네 variant 모두 AP 하락 → 현재 형태로는 기각

H3-only selective CoT:
  이전 Phase 15 결과대로 근거 부족 → 계속 기각

unknown 전체 재처리:
  유효 GT overlap 비율이 약 5~6% → 비용 대비 비효율적
```

---

### 18. 해석상의 한계

#### 18.1 현재 평가는 bbox AP/AR

`eval_lvis_map.py`는 다음 설정을 사용했다.

```python
LVISEval(..., iou_type="bbox")
```

Qwen/Seher proposal JSON의 `segmentation`은 빈 리스트이므로,
현재 AP/AR은 open-ended bounding-box detection 성능이다.

BAW-SAM은 mask/prompt-selection 연구이므로 최종적으로 mask AP/AR이 반드시 필요하다.
Phase 18에서는 `original_mask_index`를 이용해 Phase 14 `masks.npz`의 원본 mask를 COCO RLE로 복원하고
`iou_type="segm"` 평가를 추가한다.

#### 18.2 통계적 유의성 미확인

Raw와 Uniform의 AP 차이는 0.339, Raw와 Rank의 차이는 0.123이다.
이 정도 차이는 subset sampling에 따라 순위가 바뀔 수 있다.
paired image bootstrap으로 95% confidence interval을 계산해야 한다.

#### 18.3 subset 편향

389장은 LVIS val 전체의 무작위 stratified sample이 아니다.
rare category가 6개뿐이고 frequent instance 비율이 매우 높다.
최종 확인은 기존 subset과 겹치지 않는 seeded random held-out 1,000장 이상에서 수행해야 한다.

#### 18.4 Top-N의 budget 차이

Top-N=3은 SAM query budget은 동일하지만 category hypothesis를 세 배 방출한다.
따라서 top-N=1과 top-N=3의 개선을 순수 point selection 개선으로 해석하면 안 된다.

---

### 19. 다음 단계

우선순위:

```text
1. 공식 LVIS mask AP/AR
2. K={1,3,5,10,20,30,all} proposal-budget curve
3. top-N={1,2,3,4} category-hypothesis curve
4. paired bootstrap confidence interval
5. targeted unknown recovery
6. random held-out 1,000-image 평가
7. manifest-controlled SAM automatic proposal external baseline
```

Phase 18 mask evaluator는 다음 계약으로 구현한다.

```text
Qwen prediction
  → run_dir / variant / image_id / original_mask_index
  → Phase 14 masks.npz
  → bool mask
  → COCO compressed RLE
  → LVIS category_id + score
  → LVISEval(iou_type="segm")
```

---

### 20. 결과물 경로

```text
SAM evaluation/phase17_controlled_sam_oed/
├── gt/
│   └── lvis_v1_val_phase14_subset.json
├── inputs/
│   ├── top5/
│   └── topall/
├── qwen_redbox/
│   ├── top5/
│   └── topall/
├── eval_lvis_map/
│   ├── top5_subsetgt/
│   ├── topall_subsetgt/
│   ├── topall_ablation/
│   └── topall_visual_subsetgt/
└── report_visualizations/
    ├── phase17b_bbox_ap_overview.png
    ├── phase17b_size_stratified_bbox_metrics.png
    ├── phase17b_bbox_ablation_summary.png
    └── phase17b_000000000632_topall_4variant_montage.jpg
```

시각화 재생성 스크립트:

```text
WGSM/visualize_phase17_controlled_results.py
```

---

## Phase 18 — Official LVIS Segmentation AP/AR

실행일: 2026-08-03

### 1. 실험 목적

Phase 17B에서는 동일한 Phase 14 proposal을 재사용하여 4개 point-selection variant의
open-ended detection 성능을 official LVIS `bbox` AP/AR로 비교했다.

그러나 BAW-SAM의 핵심 연구 대상은 bounding box detector가 아니라 다음 파이프라인이다.

```text
point selection
  → SAM point prompt
  → segmentation mask proposal
  → open-ended category labeling
```

따라서 bbox 평가만으로는 다음 질문에 답할 수 없다.

> WGSM이 생성한 point prompt의 이득이 실제 pixel-level segmentation mask 평가에서도 유지되는가?

Box는 mask의 외접 사각형만 사용하므로 경계 품질, 구멍, 얇은 구조, 부분적 누락을 직접 평가하지 않는다.
Phase 18의 목적은 Phase 14에서 저장한 원본 SAM mask를 다시 복원하고,
official LVIS segmentation evaluator를 통해 `segm` AP/AR을 계산하는 것이다.

Phase 18에서 확인하고자 한 구체적인 질문은 다음과 같다.

```text
1. Bbox에서 1위였던 Hybrid-M32-raw-u0.75가 mask AP에서도 1위인가?
2. Raw와 rank-percentile의 차이는 mask 평가에서도 유지되는가?
3. WGSM의 small/medium/large trade-off는 pixel-level 평가에서 어떻게 변하는가?
4. Category top-N=3의 개선이 segmentation 평가에서도 반복되는가?
5. Phase 17B bbox 결과가 mask 성능을 왜곡한 proxy였는가?
```

---

### 2. 최초 실행 오류와 수정

최초 실행에서는 mask prediction JSON 생성까지 정상 완료됐지만 official LVIS evaluator의
`accumulate()` 단계에서 다음 오류가 발생했다.

```text
AttributeError: module 'numpy' has no attribute 'float'
```

원인은 프로젝트의 mask 변환 코드가 아니었다.
설치된 `lvis==0.5.3` 내부 구현이 누적 true-positive 배열을 변환할 때 deprecated alias인
`np.float`를 사용하고 있었고, 현재 NumPy에서는 이 alias가 제거됐기 때문이다.

```python
tp_sum = np.cumsum(tps, axis=1).astype(dtype=np.float)
```

평가 알고리즘이나 dtype 의미를 바꾸지 않고 호환성만 복원하기 위해 evaluator entrypoint에
다음 compatibility alias를 추가했다.

```python
if not hasattr(np, "float"):
    np.float = float
```

이 수정은 builtin `float`를 가리키게 할 뿐 precision/recall 계산식, matching, IoU threshold,
category ordering에는 영향을 주지 않는다.

수정 후 8개 평가 조건이 모두 완료됐고, log 전체에서 Traceback과 evaluation failure가 사라졌다.

---

### 3. Mask provenance 복원 계약

Phase 17B의 mapped prediction JSON에는 bbox와 category/score가 들어 있지만 segmentation은 없었다.
Phase 18에서는 Qwen prediction에 유지된 provenance를 통해 원본 SAM mask로 돌아간다.

```text
Qwen prediction
  → variant
  → image_id
  → original_mask_index
  → Phase 14 run_dir / variant / image_id / masks.npz
  → 원본 bool mask
  → COCO compressed RLE
  → LVIS category_id + fused score
  → LVISEval(iou_type="segm")
```

Mask는 `pycocotools.mask.encode()`가 요구하는 Fortran-order 배열로 변환한 뒤 compressed RLE로 저장했다.

```python
mask_rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
```

JSON serialization을 위해 RLE의 byte `counts`는 ASCII string으로 변환했다.

복원 과정에서 다음 세 가지 독립 검사를 수행했다.

```text
bbox check  : 복원 mask에서 계산한 bbox와 기존 mapped bbox가 일치하는가?
area check  : RLE area와 source mask의 foreground pixel 수가 일치하는가?
shape check : 복원 mask의 (H, W)가 원본 이미지 shape와 일치하는가?
```

이 검사는 prediction 개수만 맞는지를 보는 것이 아니라,
각 category prediction이 실제로 올바른 source mask와 다시 연결됐는지를 검증한다.

---

### 4. 평가 조건

Phase 17B와 동일한 controlled 조건을 유지했다.

| 항목 | 설정 |
|---|---|
| 평가 이미지 | LVIS-valid Phase 14 subset 389장 |
| LVIS GT instance | 4,155 |
| point budget | 128 / image |
| SAM checkpoint | SAM 2.1 Large |
| SAM inference | 동일 point-prompt batched inference |
| Postprocessor | 동일 `PostprocessConfig` |
| VLM | Qwen3-VL-4B-Instruct, red-box prompt |
| category mapping | CLIP ViT-L/14 → LVIS 1,203 categories |
| score fusion | CLIP × SAM × VLM product |
| proposal regime | top-all |
| category hypothesis | top-N=1, top-N=3 |
| official evaluator | `LVISEval(iou_type="segm")` |
| max detections | 300 / image |

비교 variant:

```text
DenseGrid-128
UniformOnly-128
Hybrid-M32-raw-u0.75
Hybrid-M32-rank_percentile-u0.75
```

평가 matrix는 `4 variants × 2 category top-N = 8 runs`다.

---

### 5. 무결성 진단

#### Top-N=1

| Variant | Qwen predictions | valid source masks | segm predictions | mask files | bbox mismatch | area mismatch | shape mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 13,622 | 9,148 | 9,148 | 389 | 0 | 0 | 0 |
| UniformOnly-128 | 14,077 | 9,189 | 9,189 | 389 | 0 | 0 | 0 |
| Hybrid-M32-raw-u0.75 | 15,596 | 9,740 | 9,740 | 389 | 0 | 0 | 0 |
| Hybrid-M32-rank-u0.75 | 15,600 | 9,728 | 9,728 | 389 | 0 | 0 | 0 |

#### Top-N=3

| Variant | encoded source masks | segm predictions | 배수 | bbox mismatch | area mismatch | shape mismatch |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 9,148 | 27,444 | 3.0× | 0 | 0 | 0 |
| UniformOnly-128 | 9,189 | 27,567 | 3.0× | 0 | 0 | 0 |
| Hybrid-M32-raw-u0.75 | 9,740 | 29,220 | 3.0× | 0 | 0 | 0 |
| Hybrid-M32-rank-u0.75 | 9,728 | 29,184 | 3.0× | 0 | 0 | 0 |

Top-N=3에서는 새로운 mask를 세 배 생성하지 않는다.
동일한 source mask에 LVIS category hypothesis 세 개를 각각 prediction으로 방출하기 때문에
segmentation prediction 수가 정확히 세 배가 된다.

모든 mismatch가 0이라는 결과는 다음을 의미한다.

```text
original_mask_index 보존 정상
variant/image 경로 해석 정상
RLE encoding 정상
mask와 category score의 순서 정합성 정상
```

따라서 이후 성능 차이를 mask 복원 버그로 설명할 근거가 없다.

---

### 6. Segmentation 평가 지표

#### Mask AP

Official segmentation AP는 prediction RLE와 GT segmentation 사이의 mask IoU를 사용한다.

$$
IoU_{mask}(P,G)=\frac{|P\cap G|}{|P\cup G|}
$$

$$
AP_{segm}=\frac{1}{10}\sum_{t\in\{0.50,0.55,\ldots,0.95\}} AP_t
$$

`AP50`은 mask IoU 0.50, `AP75`는 mask IoU 0.75에서 계산한다.

#### Size-stratified AP/AR

```text
APs / ARs : small object
APm / ARm : medium object
APl / ARl : large object
```

Small object는 foreground pixel 수가 적어 몇 픽셀의 경계·위치 오차에도 IoU가 크게 변한다.
따라서 mask APs는 bbox APs보다 더 엄격한 small-object segmentation 지표다.

#### Frequency-stratified AP

```text
APr : rare categories
APc : common categories
APf : frequent categories
```

현재 subset에는 rare category가 6개, rare instance가 27개뿐이므로 `APr`은 주 지표로 사용하지 않는다.

#### AR@300

`AR@300`은 이미지당 최대 300개의 class-aware segmentation prediction을 허용한 평균 recall이다.
Top-N=3에서 AR이 증가하는 것은 새로운 geometry가 추가됐기 때문이 아니라,
동일 mask가 정답 category를 hypothesis 안에 포함할 확률이 증가했기 때문이다.

---

### 7. 전체 Mask AP 결과

![Phase 18 official mask AP overview](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_mask_ap_overview.png>)

그래프는 top-all proposal에서 category top-N=1과 top-N=3을 비교한다.
두 조건 모두 `Hybrid-M32-raw-u0.75`가 AP, AP50, AP75 전체 1위다.

---

### 8. Top-N=1 결과

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 | ARs | ARm | ARl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 13.695 | 17.098 | 14.922 | 1.881 | 24.500 | 33.242 | 17.655 | 1.877 | 26.718 | 42.347 |
| UniformOnly-128 | 13.932 | 17.396 | 15.005 | 1.906 | **24.880** | 32.970 | 17.789 | 1.927 | 26.953 | 42.438 |
| **Hybrid-M32-raw-u0.75** | **14.488** | **18.088** | **15.471** | **2.643** | 24.487 | 34.285 | **18.741** | **2.983** | **26.969** | **44.989** |
| Hybrid-M32-rank-u0.75 | 14.269 | 17.810 | 15.335 | 2.504 | 24.223 | **34.426** | 18.592 | 2.814 | 26.701 | 44.737 |

#### Raw Hybrid vs Uniform

| 지표 | Raw | Uniform | 절대 차이 | 상대 변화 |
|---|---:|---:|---:|---:|
| AP | 14.488 | 13.932 | +0.556%p | +4.0% |
| AP50 | 18.088 | 17.396 | +0.692%p | +4.0% |
| AP75 | 15.471 | 15.005 | +0.467%p | +3.1% |
| APs | 2.643 | 1.906 | +0.736%p | **+38.6%** |
| APm | 24.487 | 24.880 | -0.393%p | -1.6% |
| APl | 34.285 | 32.970 | +1.315%p | +4.0% |
| AR@300 | 18.741 | 17.789 | +0.953%p | +5.4% |

가장 큰 상대 이득은 small mask AP에서 나온다.
절대 APs 자체는 여전히 낮지만, 고정 budget에서 Uniform 대비 약 38.6% 증가했다.

Medium AP는 Uniform이 0.393%p 높다.
그러나 medium AR에서는 Raw가 26.969, Uniform이 26.953으로 사실상 동률이다.
이는 Raw가 medium GT를 찾는 수 자체는 유지하지만, confidence ordering 또는 category correctness가
precision 측면에서 소폭 불리할 가능성을 시사한다.

Large object에서는 Hybrid 계열이 분명히 우세하다.
Rank가 APl 34.426으로 가장 높지만 Raw가 ARl 44.989로 가장 높고,
전체 AP/AR도 Raw가 우세하다.

---

### 9. Top-N=3 결과

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 | ARs | ARm | ARl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 15.705 | 19.827 | 16.997 | 2.552 | **28.426** | 37.188 | 21.042 | 2.745 | **31.877** | 49.325 |
| UniformOnly-128 | 15.610 | 19.806 | 16.580 | 2.285 | 27.799 | 37.294 | 20.717 | 2.347 | 31.099 | 50.102 |
| **Hybrid-M32-raw-u0.75** | **16.474** | **20.744** | **17.379** | **3.348** | 27.617 | 39.042 | **21.941** | **3.725** | 30.887 | **52.535** |
| Hybrid-M32-rank-u0.75 | 16.251 | 20.478 | 17.222 | 3.266 | 27.392 | **39.186** | 21.832 | 3.646 | 30.681 | 52.283 |

#### Raw Hybrid vs Uniform

| 지표 | Raw | Uniform | 절대 차이 | 상대 변화 |
|---|---:|---:|---:|---:|
| AP | 16.474 | 15.610 | +0.864%p | +5.5% |
| AP50 | 20.744 | 19.806 | +0.939%p | +4.7% |
| AP75 | 17.379 | 16.580 | +0.799%p | +4.8% |
| APs | 3.348 | 2.285 | +1.063%p | **+46.5%** |
| APm | 27.617 | 27.799 | -0.182%p | -0.7% |
| APl | 39.042 | 37.294 | +1.748%p | +4.7% |
| AR@300 | 21.941 | 20.717 | +1.224%p | +5.9% |

Top-N=3에서도 small/large 이득과 medium trade-off가 반복된다.
이는 Top-N=1의 패턴이 특정 category 후보 하나의 우연으로 생긴 것이 아님을 보여준다.

DenseGrid가 medium AP/AR 1위라는 점도 중요하다.
규칙적인 spatial coverage가 medium object에 여전히 강한 baseline이라는 뜻이며,
WGSM이 모든 size bucket에서 일괄 우세하다고 주장해서는 안 된다.

---

### 10. Object-size별 결과

![Phase 18 mask size-stratified metrics](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_mask_size_stratified_metrics.png>)

Size별 패턴을 정리하면 다음과 같다.

#### Small

```text
Raw Hybrid가 Top-N=1/3 모두 APs와 ARs 1위
Top-N=3 APs: Raw 3.348 vs Uniform 2.285
```

절대 성능은 낮다.
이는 Phase 14의 2,421개 small GT와 dense-small subset에서 확인한 어려움이
open-ended segmentation 단계에서도 계속 병목임을 뜻한다.

#### Medium

```text
Top-N=1 APm : Uniform 1위
Top-N=3 APm/ARm : DenseGrid 1위
```

Medium object는 object-aware weighted prompt보다 규칙적인 공간 coverage에서 이득을 보는 경향이 있다.
향후 WGSM을 개선할 때 uniform budget을 과도하게 줄이면 medium 성능이 먼저 손상될 수 있다.

#### Large

```text
APl : Rank가 근소하게 1위
ARl : Raw가 1위
Hybrid 두 variant가 Dense/Uniform보다 일관되게 높음
```

Large mask는 한 개의 좋은 prompt가 전체 object mask를 안정적으로 복원하기 쉬우며,
WGSM의 region-aware point가 이 조건에서 유리하게 작동한 것으로 해석된다.

---

### 11. Top-N=3의 효과와 비용

| Variant | AP 증가 | AP50 증가 | AP75 증가 | AR@300 증가 |
|---|---:|---:|---:|---:|
| DenseGrid-128 | +2.010%p | +2.728%p | +2.074%p | +3.388%p |
| UniformOnly-128 | +1.678%p | +2.409%p | +1.576%p | +2.928%p |
| Hybrid-M32-raw-u0.75 | +1.986%p | +2.656%p | +1.908%p | +3.199%p |
| Hybrid-M32-rank-u0.75 | +1.983%p | +2.668%p | +1.887%p | +3.239%p |

모든 variant에서 Top-N=3이 AP와 AR을 높였다.
따라서 proposal geometry뿐 아니라 category ambiguity도 end-to-end 병목이라는 결론이 mask 평가에서도 유지된다.

하지만 다음 budget 차이를 반드시 함께 보고해야 한다.

```text
Raw Top-N=1 segmentation predictions :  9,740
Raw Top-N=3 segmentation predictions : 29,220
```

SAM query 수와 unique mask 수는 그대로지만 category-conditioned detection 수가 세 배다.
따라서 Top-N=3의 약 2 AP 개선을 point-selection 개선으로 귀속하면 안 된다.

---

### 12. Bbox 결과와 Mask 결과 비교

![Phase 18 bbox and mask metrics side by side](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_bbox_vs_mask_side_by_side.png>)

위 그래프는 **동일한 prediction과 동일한 category score**를 사용한 상태에서
평가 geometry만 bbox IoU와 mask IoU로 바꿔 절대 지표를 나란히 보여준다.

```text
1행 : category Top-N=1
2행 : category Top-N=3
열  : AP, AP50, AP75, AR@300
파랑: official LVIS bbox metric
초록: official LVIS segmentation metric
```

이 그림의 목적은 mask가 bbox보다 무조건 높거나 낮은지를 판정하는 것이 아니라,
variant ranking과 Top-N 효과가 두 평가 방식에서 일관되는지 확인하는 것이다.

![Phase 18 mask vs bbox delta](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_mask_vs_bbox_delta.png>)

Heatmap의 값은 `mask metric - bbox metric`의 percentage-point 차이다.

#### 전체 AP

| Variant | Top-N=1 차이 | Top-N=3 차이 |
|---|---:|---:|
| DenseGrid-128 | -0.430%p | -0.492%p |
| UniformOnly-128 | -0.339%p | -0.376%p |
| Hybrid-M32-raw-u0.75 | **-0.122%p** | **-0.148%p** |
| Hybrid-M32-rank-u0.75 | -0.218%p | -0.230%p |

Raw Hybrid는 bbox AP와 mask AP의 차이가 가장 작다.

```text
Top-N=1 : bbox 14.610 → mask 14.488
Top-N=3 : bbox 16.622 → mask 16.474
```

따라서 Phase 17B에서 Raw를 1위로 선택한 결론은 box proxy의 착시가 아니다.

#### IoU threshold별 변화

대부분의 variant에서 다음 패턴이 반복된다.

```text
Mask AP50 : bbox보다 약 0.8~1.1%p 낮음
Mask AP75 : bbox보다 약 0.2~0.5%p 높음
```

이는 mask 평가가 loose overlap에서는 더 엄격하지만,
경계가 잘 맞는 prediction은 높은 IoU 구간에서 경쟁력이 있음을 시사한다.

다만 bbox IoU와 mask IoU는 서로 다른 geometry를 비교하므로
이 차이를 곧바로 "SAM 경계가 0.5%p 개선됐다"라고 해석하면 안 된다.
이 분석의 핵심은 절대 차이보다 variant ordering과 size별 방향성이 유지되는지다.

#### Size별 변화

```text
Small : mask가 bbox보다 일관되게 낮음
Medium: mask가 대체로 높음, Hybrid에서 +0.9~1.8%p
Large : Top-N=1 Hybrid에서 +0.6~0.8%p
```

Small mask는 작은 위치·경계 오차에도 IoU가 크게 감소한다.
반면 medium/large object에서는 SAM mask의 형태 정보가 bbox보다 높은 IoU matching에 기여한다.

---

### 13. Frequency별 Mask AP

| Top-N | Variant | APr | APc | APf |
|---:|---|---:|---:|---:|
| 1 | DenseGrid-128 | 23.333 | 8.233 | 14.677 |
| 1 | UniformOnly-128 | **25.000** | 10.031 | 14.549 |
| 1 | Hybrid-M32-raw-u0.75 | 14.167 | **10.857** | **15.277** |
| 1 | Hybrid-M32-rank-u0.75 | 14.167 | 10.739 | 15.031 |
| 3 | DenseGrid-128 | 23.333 | 9.126 | 16.968 |
| 3 | UniformOnly-128 | **25.000** | 11.251 | 16.360 |
| 3 | Hybrid-M32-raw-u0.75 | 14.167 | **12.582** | **17.359** |
| 3 | Hybrid-M32-rank-u0.75 | 14.167 | 12.464 | 17.110 |

Hybrid Raw는 common/frequent category에서 가장 높지만 rare AP는 낮다.
그러나 현재 rare category는 6개, instance는 27개뿐이므로 한두 category의 성공 여부가 APr을 크게 바꾼다.

따라서 다음과 같은 주장은 금지한다.

```text
"Uniform이 rare category에서 본질적으로 우세하다"
```

이 결론을 내려면 rare/common/frequent를 의도적으로 균형화한 random held-out subset이 필요하다.

---

### 14. Raw와 Rank의 최종 비교

#### Top-N=1

```text
Raw AP  : 14.488
Rank AP : 14.269
difference: Raw +0.219%p
```

#### Top-N=3

```text
Raw AP  : 16.474
Rank AP : 16.251
difference: Raw +0.223%p
```

Raw가 AP/AP50/AP75, overall AR, small AR, large AR에서 우세하다.
Rank는 large AP에서만 약 0.14%p 앞선다.

이 결과는 Phase 17B의 다음 해석과 일치한다.

```text
top-5 제한 regime에서는 Rank가 첫 proposal 선택에 도움
top-all 최종 regime에서는 Raw가 단순하고 더 안정적
```

Raw와 Rank의 차이는 작지만 top-N=1과 top-N=3에서 거의 같은 크기와 방향으로 반복된다.
따라서 현재 대표 variant는 계속 `Hybrid-M32-raw-u0.75`로 유지한다.

---

### 15. 핵심 결론

#### 확인된 결론

1. **WGSM의 이득은 bbox뿐 아니라 official LVIS segmentation AP/AR에서도 유지된다.**
2. `Hybrid-M32-raw-u0.75`가 Top-N=1과 Top-N=3 모두 전체 mask AP/AR 1위다.
3. Raw Hybrid는 Uniform 대비 small mask AP를 상대적으로 약 39~47% 개선한다.
4. Hybrid의 large-object 우세도 mask 평가에서 유지된다.
5. Medium object에서는 DenseGrid/Uniform이 여전히 강하며, WGSM이 모든 size에서 우세하지는 않다.
6. Category Top-N=3은 모든 variant를 개선하지만 prediction hypothesis budget을 세 배 사용한다.
7. Raw와 Rank의 최종 mask AP 차이는 작지만 두 Top-N 조건에서 일관되게 Raw 방향이다.

#### 현재 공식 대표 설정

```text
Point selection : Hybrid-M32-raw-u0.75
Proposal regime : top-all after postprocess
Score fusion    : CLIP × SAM × VLM product
Category budget : top-N=1 for strict comparison
Optional upper bound / expanded category budget : top-N=3
```

Strict category budget 기준:

```text
Mask AP     = 14.488
Mask AP50   = 18.088
Mask AP75   = 15.471
Mask AR@300 = 18.741
```

Expanded Top-N=3 기준:

```text
Mask AP     = 16.474
Mask AP50   = 20.744
Mask AP75   = 17.379
Mask AR@300 = 21.941
```

---

### 16. 한계와 해석 주의사항

#### 16.1 통계적 유의성

Raw와 Uniform의 Top-N=1 AP 차이는 0.556%p,
Raw와 Rank의 차이는 0.219%p다.
방향은 일관되지만 confidence interval은 아직 계산하지 않았다.

#### 16.2 Subset 편향

389장은 LVIS val의 seeded stratified random sample이 아니다.
특히 rare-category 대표성이 매우 약하다.

#### 16.3 Top-N budget

Top-N=3은 point/mask budget은 동일하지만 category-conditioned prediction 수가 세 배다.
Strict controlled comparison의 주 결과는 Top-N=1로 두고 Top-N=3은 expanded category-budget 결과로 분리해야 한다.

#### 16.4 Small-object 절대 성능

Hybrid가 baseline보다 상대적으로 좋아졌어도 APs 2.6~3.3은 낮다.
따라서 small-object 문제를 해결했다고 주장할 수 없다.

#### 16.5 Open-ended pipeline의 복합 병목

Mask AP는 다음 요소가 모두 결합된 결과다.

```text
point placement
SAM mask geometry
postprocess
VLM free-form label
CLIP-to-LVIS mapping
confidence ranking
```

성능 변화 전체를 point selection 하나에만 귀속하지 않고,
Phase 17A error taxonomy와 함께 해석해야 한다.

---

### 17. 다음 단계

우선순위:

```text
1. image-paired bootstrap confidence interval
2. proposal budget K={1,3,5,10,20,30,all} curve의 mask AP/AR 확장
3. category top-N={1,2,3,4} curve
4. random held-out LVIS 1,000-image evaluation
5. small-object 전용 prompt allocation 개선
6. targeted unknown recovery
7. SAM automatic mask generator external baseline
```

가장 먼저 해야 할 것은 paired bootstrap이다.
Raw–Uniform과 Raw–Rank의 차이가 image sampling에 대해 안정적인지 확인해야 한다.

---

### 18. 결과물과 재현 경로

Evaluator:

```text
WGSM/evaluate_phase17_lvis_mask_ap.py
```

Batch runner:

```text
WGSM/run_phase18_lvis_mask_ap.sh
```

결과 폴더:

```text
SAM evaluation/phase17_controlled_sam_oed/eval_lvis_mask/
├── topall_product_topn1/
│   ├── DenseGrid-128/
│   ├── UniformOnly-128/
│   ├── Hybrid-M32-raw-u0.75/
│   └── Hybrid-M32-rank_percentile-u0.75/
└── topall_product_topn3/
    ├── DenseGrid-128/
    ├── UniformOnly-128/
    ├── Hybrid-M32-raw-u0.75/
    └── Hybrid-M32-rank_percentile-u0.75/
```

각 폴더의 핵심 산출물:

```text
*_mask_metrics.json
*_mask_diagnostics.json
*_mask_per_category_ap.csv
eval_stdout.log
```

대용량 재생성 가능 산출물:

```text
*_lvis_mask_predictions.json  # 약 10~30MB/run
```

Git에는 대용량 prediction JSON 전체보다 metrics, diagnostics, report figure와 재생성 스크립트를 우선 저장한다.

시각화 재생성 스크립트:

```text
WGSM/visualize_phase18_lvis_mask_results.py
```

시각화 및 요약 파일:

```text
SAM evaluation/phase17_controlled_sam_oed/report_visualizations/
├── phase18_mask_ap_overview.png
├── phase18_mask_size_stratified_metrics.png
├── phase18_bbox_vs_mask_side_by_side.png
├── phase18_mask_vs_bbox_delta.png
├── phase18_mask_metrics_summary.csv
├── phase18_mask_vs_bbox_delta.csv
└── phase18_mask_integrity_summary.json
```

---

## Phase 19 — 이미지 단위 Paired Bootstrap 통계 검증

### 1. 실험 목적

Phase 17–18의 389-image controlled SAM-OED 평가에서는
`Hybrid-M32-raw-u0.75`가 관측값 기준으로 가장 높은 AP를 기록했다.
그러나 이 차이가 실제 point-selection 신호인지, 평가 이미지 구성에 따른 표본 변동인지 구분하려면
이미지 단위 paired uncertainty를 계산해야 한다.

Phase 19의 핵심 질문은 다음과 같다.

> 동일한 389개 이미지에서 Hybrid-Raw와 비교군의 성능 차이가
> 이미지를 다시 표본 추출해도 안정적으로 양수인가?

평가 전에 다음 항목을 사전 동결했다.

- resampling unit: 개별 detection이나 GT가 아니라 **image**
- paired resampling: 한 bootstrap replicate에서 모든 variant가 같은 image index를 공유
- bootstrap replicates: 1,000
- seed: 20260803
- primary hypothesis: Hybrid-Raw AP > Uniform AP
- fixed-sequence secondary: primary가 지지될 때에만 APs를 confirmatory로 해석
- 나머지 metric 및 비교는 secondary/exploratory
- method-selection family에는 Holm multiple-comparison correction 적용
- rare-category AP(APr)는 GT 희소성과 양자화 때문에 headline에서 제외

사전 분석 계획:

```text
SAM evaluation/phase19_paired_bootstrap/PHASE19_ANALYSIS_PLAN.md
```

### 2. Primary 및 key-secondary 결과

| 가설 | 관측 차이 | Bootstrap 95% CI | P(Δ>0) | 판정 |
|---|---:|---:|---:|---|
| Raw − Uniform, AP | +0.556%p | [-0.200, +1.465] | 0.928 | 지지되지 않음 |
| Raw − Uniform, APs | +0.736%p | [+0.190, +1.768] | 0.992 | primary gate 미통과로 exploratory |

AP의 관측 차이는 양수였지만 95% CI가 0을 포함했다.
따라서 현재 389-image 결과만으로는 “Hybrid-Raw가 Uniform보다 AP에서 통계적으로 확실히 우수하다”고 주장할 수 없다.

반면 APs는 CI 전체가 양수였다. 이는 small-object 개선 신호가 단순한 한두 이미지의 우연일 가능성이 낮다는 증거다.
다만 사전 등록된 fixed-sequence 규칙에서 H1이 통과하지 못했으므로,
APs 결과는 confirmatory success가 아니라 **강한 exploratory signal**로 기록한다.

### 3. Method-selection 결과

| 비교 | Metric | 관측 차이 | Bootstrap 95% CI | Holm 판정 |
|---|---|---:|---:|---|
| Raw − DenseGrid | AP | +0.793%p | [-0.029, +1.333] | 비유의 |
| Raw − DenseGrid | APs | +0.761%p | [+0.074, +1.314] | 비유의 |
| Raw − Rank | AP | +0.219%p | [-0.028, +0.369] | 비유의 |
| Raw − Rank | APs | +0.138%p | [-0.042, +0.271] | 비유의 |

개별 CI만 보면 Raw − DenseGrid APs는 양수지만,
사전 정의된 method-selection family의 Holm correction 이후에는 유의하지 않았다.
따라서 이 결과 역시 “일관된 방향성”으로는 해석할 수 있지만 확정적 우위로 과장해서는 안 된다.

### 4. 진단 지표

다음 지표는 exploratory family로 분석했다.

- AP50, AP75
- APm, APl
- AR@300, ARs@300, ARm@300, ARl@300

관찰된 주요 방향성은 다음과 같다.

- Raw − Uniform AR@300: +0.953%p, CI [+0.128, +1.986]
- Raw − Uniform ARs@300: +1.056%p, CI [+0.418, +2.078]
- Raw − Uniform ARl@300: +2.551%p, CI [+0.800, +3.729]
- Raw − DenseGrid AR@300: +1.087%p, CI [+0.189, +1.726]
- Raw − DenseGrid ARs@300: +1.106%p, CI [+0.335, +1.688]

다만 exploratory family 전체에 Holm correction을 적용하면 모두 유의하지 않았다.
따라서 이 값들은 후속 held-out 실험의 가설을 만드는 용도로만 사용한다.

### 5. Phase 19의 결론

1. Hybrid-Raw의 전체 AP 우위는 현재 표본에서 **확정되지 않았다**.
2. small-object AP/AR의 양의 신호는 여러 분석에서 반복되며, 후속 검증 가치가 높다.
3. Raw와 Rank의 차이는 작고 bootstrap CI가 0을 포함하지만, 관측 방향은 대부분 Raw 우세다.
4. 이후 단계에서는 단순 성능표를 더 늘리기보다, 어느 pipeline stage에서 차이가 만들어지는지 분석해야 한다.

![Phase 19 bootstrap effect forest](<SAM evaluation/phase19_paired_bootstrap/run_seed20260803/phase19_effect_forest.png>)

![Phase 19 primary delta distributions](<SAM evaluation/phase19_paired_bootstrap/run_seed20260803/phase19_primary_delta_distributions.png>)

재현 결과:

```text
SAM evaluation/phase19_paired_bootstrap/run_seed20260803/
├── phase19_paired_bootstrap_summary.csv
├── phase19_paired_bootstrap_summary.json
├── phase19_effect_forest.png
└── phase19_primary_delta_distributions.png
```

---

## Phase 20 — GT/Query Provenance 기반 Causal Failure Decomposition

### 1. 실험 목적

Phase 19는 “성능 차이가 얼마나 안정적인가”를 평가했지만,
그 차이가 **왜** 발생하는지는 설명하지 못한다.

Phase 20은 동일한 Phase 14/17 산출물을 다시 사용해,
각 LVIS GT가 pipeline의 어느 단계에서 처음 실패했는지를 추적한다.
새로운 SAM 또는 Qwen inference는 수행하지 않았다.

확인하고자 한 질문은 다음과 같다.

1. Hybrid의 이득이 실제 point/mask proposal 단계에서 발생하는가?
2. postprocess가 유효한 mask를 얼마나 제거하는가?
3. VLM free-form labeling 및 LVIS mapping이 얼마나 큰 병목인가?
4. Raw와 Rank가 서로 다른 GT를 맞히는가, 아니면 거의 같은 결과인가?
5. 이전에 발견한 dense-small 이미지의 medium-object 약점은 어느 단계에서 발생하는가?

### 2. 평가 범위와 무결성

| 항목 | 값 |
|---|---:|
| 이미지 | 389 |
| Variant | 4 |
| Case | 1,556 |
| LVIS GT annotation | 4,155 |
| IoU threshold | 0.50, 0.75 |
| GT × variant × threshold detail rows | 33,240 |
| Dense-small 진단 이미지 | 27 |

비교 variant:

- DenseGrid-128
- UniformOnly-128
- Hybrid-M32-raw-u0.75
- Hybrid-M32-rank_percentile-u0.75

모든 case가 존재하며 `(variant, image_id)` 중복이나 누락은 없었다.

### 3. 중요한 방법론 수정: point coverage는 causal gate가 아니다

초기 v1 구현에서는 다음 순서를 사용했다.

```text
GT 내부 point
→ 그 point에서 생성된 raw SAM mask
→ postprocess
→ VLM/LVIS mapping
→ final hit
```

그러나 이 정의에는 논리적 문제가 있었다.
SAM은 GT 경계 또는 GT 외부의 point에서도 해당 GT와 높은 IoU를 갖는 mask를 생성할 수 있다.
실제로 v1 결과에서 모든 variant의 `postprocess mask oracle`이
`inside-point raw-mask oracle`보다 높게 나타났다.
필수 관문이라면 뒤 단계가 앞 단계보다 높아질 수 없으므로,
이는 기존 funnel이 causal chain이 아니라 서로 다른 진단 지표를 섞었다는 증거다.

v2에서는 causal chain을 다음처럼 수정했다.

```text
전체 raw SAM masks 중 usable mask 존재
→ postprocess 후 usable mask 존재
→ VLM label / LVIS mapping 성공
→ final class-aware hit
```

Point-in-GT coverage는 제거하지 않고 다음 두 raw-mask 실패를 구분하는 보조 진단으로 유지했다.

- `no_usable_raw_mask_no_point`
- `no_usable_raw_mask_with_point`

즉, point coverage 자체를 성공의 필수조건으로 취급하지 않는다.

수정된 taxonomy version:

```text
v2_any_raw_mask_causal_chain
```

### 4. IoU 0.50 전체 causal-stage 결과

| Variant | Point coverage (진단) | Any raw-mask oracle | Postprocess oracle | Final class-aware hit |
|---|---:|---:|---:|---:|
| DenseGrid-128 | 43.44% | 39.04% | 37.86% | 19.90% |
| UniformOnly-128 | 43.49% | 38.48% | 37.26% | 19.57% |
| **Hybrid-M32-raw-u0.75** | **47.22%** | **41.68%** | **40.43%** | **20.41%** |
| Hybrid-M32-rank-percentile-u0.75 | 47.20% | 41.54% | 40.29% | 20.10% |

Hybrid-Raw의 개선은 최종 VLM 결과에서 갑자기 생기는 것이 아니다.
이미 point coverage와 raw-mask oracle 단계에서 DenseGrid/Uniform보다 높다.

Uniform 대비 Hybrid-Raw:

- point coverage: +3.73%p
- raw-mask oracle: +3.20%p
- postprocess oracle: +3.18%p
- final class-aware hit: +0.84%p

따라서 WGSM의 object-aware point allocation은 실제로 더 많은 GT에 대해 usable SAM mask를 만든다.
다만 이 proposal 이득의 상당 부분이 VLM/LVIS 단계까지 전달되지 못한다.

![Phase 20 causal stage oracles](<SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/phase20_stage_oracles_iou50.png>)

### 5. Earliest-failure taxonomy

IoU 0.50 기준 전체 GT를 상호 배타적 earliest-failure category로 나눴다.

| Variant | 성공 | Raw mask 없음 / no point | Raw mask 없음 / point 있음 | Postprocess | VLM/mapping |
|---|---:|---:|---:|---:|---:|
| DenseGrid | 19.90% | 52.37% | 8.59% | 1.18% | 17.95% |
| Uniform | 19.57% | 52.90% | 8.62% | 1.23% | 17.69% |
| Hybrid-Raw | **20.41%** | **49.48%** | 8.83% | 1.25% | 20.02% |
| Hybrid-Rank | 20.10% | 49.53% | 8.93% | 1.25% | 20.19% |

세부적으로 Hybrid-Raw의 VLM/mapping 실패는 다음과 같다.

- VLM label mismatch: 561 GT, 13.50%
- VLM unknown: 265 GT, 6.38%
- LVIS mapping failure: 6 GT, 0.14%

해석:

1. 가장 큰 병목은 여전히 raw proposal 단계다.
2. Hybrid는 `no raw mask / no point`를 약 3.4%p 줄인다.
3. Postprocess가 직접 제거하는 비율은 약 1.2%로 작다.
4. Hybrid가 더 많은 usable mask를 VLM 단계로 넘기기 때문에, 절대 VLM/mapping 실패 수도 함께 증가한다.
5. 따라서 Hybrid의 높은 VLM 실패율을 “VLM이 Hybrid mask에 더 약하다”고 곧바로 해석해서는 안 된다. 더 많은 어려운 GT가 해당 단계까지 도달한 exposure 효과가 포함되어 있다.

![Phase 20 earliest failure taxonomy](<SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/phase20_failure_taxonomy_iou50.png>)

### 6. 크기별 결과: small-object contribution

Hybrid-Raw의 IoU 0.50 결과:

| Size | GT | Point coverage | Raw-mask oracle | Postprocess oracle | Final hit |
|---|---:|---:|---:|---:|---:|
| Small | 2,421 | 19.50% | 16.81% | 15.99% | 4.30% |
| Medium | 1,235 | 80.24% | 69.31% | 67.21% | 37.49% |
| Large | 499 | 100.00% | 93.99% | 92.79% | 56.31% |

small GT에서 Uniform과 비교하면:

- Uniform raw-mask oracle: 11.52%
- Hybrid-Raw raw-mask oracle: 16.81% (**+5.29%p**)
- Uniform final hit: 3.26%
- Hybrid-Raw final hit: 4.30% (**+1.04%p**)

이는 Phase 19에서 APs와 ARs가 반복적으로 양의 방향을 보인 이유를 직접 설명한다.
WGSM의 가장 분명한 작동 지점은 small-object proposal coverage다.

동시에 raw-mask oracle 16.81%가 final hit 4.30%로 감소한다.
따라서 small-object 개선의 다음 병목은 point allocation만이 아니라
mask 품질·labeling·category mapping을 포함한 downstream 보존율이다.

### 7. Paired GT win/loss 분석

Hybrid-Raw를 기준으로 같은 GT annotation의 최종 hit를 pairwise 비교했다.

| 비교 대상 | Raw only | Comparator only | Shared hit | Shared miss | Raw 순이득 |
|---|---:|---:|---:|---:|---:|
| DenseGrid | 157 | 136 | 691 | 3,171 | +21 |
| Uniform | 160 | 125 | 688 | 3,182 | +35 |
| Hybrid-Rank | 17 | 4 | 831 | 3,303 | +13 |

Raw와 Rank는 831개 GT hit를 공유한다.
서로 결과가 다른 GT는 21개뿐이지만, 그중 Raw가 17개를 맞히고 Rank는 4개를 맞혔다.
이는 rank-percentile이 완전히 다른 detector를 만드는 것이 아니라,
소수의 allocation 선택을 바꾸며 현재 표본에서는 그 교환이 Raw에 불리하지 않다는 뜻이다.

Raw-only 17건의 최종 proposal provenance:

- H1: 8
- H3: 5
- uniform: 4

Rank-only 4건:

- H3: 2
- H2: 1
- H1: 1

현재 결과에서 rank-percentile을 기본값으로 선택할 실증적 근거는 약하다.
Raw가 단순하고, final hit 및 Phase 18 관측 성능에서도 일관되게 약간 높다.
다만 Phase 19 bootstrap에서 Raw–Rank AP 차이는 통계적으로 확정되지 않았으므로,
“Rank가 유의하게 나쁘다”가 아니라 **Raw를 더 보수적인 대표 설정으로 선택한다**고 표현해야 한다.

![Phase 20 paired GT wins and losses](<SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/phase20_paired_wins_losses_iou50.png>)

### 8. Dense-small 이미지의 medium-object 약점

small GT가 20개 이상인 27개 이미지에서 medium GT 279개를 별도로 분석했다.

| Variant | Point coverage | Raw-mask oracle | Postprocess oracle | Final hit |
|---|---:|---:|---:|---:|
| DenseGrid | **78.14%** | **70.97%** | **68.46%** | 35.13% |
| Uniform | 76.70% | 67.74% | 66.67% | **36.56%** |
| Hybrid-Raw | 76.70% | 68.10% | 64.87% | 34.77% |
| Hybrid-Rank | 76.70% | 67.38% | 64.52% | 34.05% |

이 결과는 dense-medium 약점을 단순히 “Hybrid가 medium 물체에 point를 찍지 않는다”로 설명할 수 없음을 보여준다.

- Hybrid-Raw와 Uniform의 point coverage는 동일하다.
- raw-mask 단계에서는 Hybrid-Raw가 Uniform보다 +0.36%p 높다.
- postprocess 후에는 Hybrid-Raw가 Uniform보다 -1.80%p 낮아진다.
- final hit 격차도 -1.79%p로 거의 그대로 유지된다.

즉 Raw-vs-Uniform의 dense-medium 역전은 주로 **postprocess 구간에서 발생**한다.
VLM 단계가 그 격차를 크게 추가 확대하지는 않는다.

반면 DenseGrid는 postprocess oracle이 Uniform보다 +1.79%p 높지만,
final hit에서는 Uniform보다 -1.43%p 낮다.
DenseGrid-vs-Uniform 역전에는 VLM label/mapping 또는 score/ranking 효율 차이가 개입한다.

따라서 dense-medium 문제에는 최소 두 가지 서로 다른 현상이 있다.

1. Hybrid-Raw: postprocess 생존율 문제
2. DenseGrid: downstream label/mapping/ranking 효율 문제

이 둘을 하나의 “medium recall 문제”로 묶어 동일한 수정으로 해결해서는 안 된다.

### 9. IoU 0.75에서의 변화

IoU 0.75에서는 usable raw mask를 만들지 못하는 비율이 더 커진다.

Hybrid-Raw 기준:

- no usable raw mask / no point: 51.34%
- no usable raw mask / point present: 15.62%
- postprocess: 0.70%
- VLM/mapping: 14.58%
- success: 17.76%

IoU 기준이 높아지면서 `point present but no usable raw mask`가 8.83%에서 15.62%로 증가했다.
이는 point가 물체에 도달하는 것과 정밀한 mask geometry를 얻는 것이 별개의 문제임을 보여준다.

### 10. Phase 20 최종 결론

1. **WGSM의 실질적인 기여가 raw-mask proposal 단계에서 확인됐다.**
   특히 small GT에 대한 point coverage와 usable mask oracle을 크게 높인다.
2. **전체 AP 우위는 Phase 19에서 아직 통계적으로 확정되지 않았다.**
   Phase 20은 효과의 존재 위치를 설명하지만 significance를 대신하지 않는다.
3. **가장 큰 실패 원인은 여전히 usable raw mask 부재다.**
   전체 GT의 약 58%가 이 단계에서 실패한다.
4. **Postprocess의 전체 손실은 작지만 dense-medium subset에서는 중요하다.**
   전체 평균만 보고 postprocess를 무시하면 특정 장면의 구조적 약점을 놓친다.
5. **VLM/mapping은 두 번째로 큰 병목이다.**
   usable postprocess mask의 약 절반만 최종 class-aware hit로 이어진다.
6. **대표 variant는 당분간 Hybrid-M32-raw-u0.75가 가장 타당하다.**
   Rank보다 단순하며 관측 결과가 일관되게 약간 높지만, 유의한 우위라고 과장하지 않는다.

### 11. 다음 단계에 주는 설계 지침

Phase 20 결과로 후속 실험의 우선순위를 다음처럼 좁힐 수 있다.

1. **Top-N category mapping curve**
   - 기존 top-N=1/3 사이에서 top-N=2/4를 평가해 VLM/LVIS mapping 손실을 비용 대비 얼마나 회복하는지 확인한다.
2. **Wavelet necessity ablation**
   - wavelet 고유 신호인지, multi-scale gradient에서도 같은 효과가 나는지 검증한다.
   - Sobel/Canny/Laplacian도 Gaussian pyramid를 사용해 동일한 cross-scale association 조건을 맞춘다.
3. **Small-object targeted improvement**
   - 전체 budget 증대보다 small GT의 `no usable raw mask`를 줄이는 방향으로 설계한다.
4. **Dense-medium postprocess audit**
   - dense 27장에 대해 quality/duplicate 제거 전후를 provenance와 함께 확인한다.
   - 전역 postprocess threshold 변경 전에 subset-specific 원인을 먼저 확정한다.

### 12. 결과물과 재현 경로

Evaluator:

```text
WGSM/evaluate_phase20_provenance_failures.py
```

Visualizer:

```text
WGSM/visualize_phase20_provenance_failures.py
```

최종 v2 결과:

```text
SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/
├── phase20_case_results.jsonl
├── phase20_gt_failure_details.csv
├── phase20_failure_summary.csv
├── phase20_oracle_stage_summary.csv
├── phase20_paired_gt_outcomes.csv
├── phase20_paired_gt_outcome_summary.csv
├── phase20_dense_medium_failure_summary.csv
├── phase20_diagnostics.json
├── phase20_failure_taxonomy_iou50.png
├── phase20_stage_oracles_iou50.png
└── phase20_paired_wins_losses_iou50.png
```

초기 v1 결과는 paired final-hit 비교를 제외하고 최종 taxonomy 근거로 사용하지 않는다.
논문, 발표, README 및 블로그에는 반드시 `run_389img_core4_v2` 결과를 사용한다.

---

## Phase 21 — Proposal Top-all 고정 Category Top-N 비용 곡선

### 1. 실험 목적과 용어 구분

Phase 17–18에서는 SAM proposal을 Top-5로 자르는 것보다 postprocess 후 전체를 사용하는
**Proposal Top-all**이 좋았고, 각 proposal에 LVIS category 후보를 3개 붙이는
**Category Top-N=3**이 N=1보다 높았다. Phase 21은 동일한 Top-all masks에 대해
category hypothesis 수만 N={1,2,3,4}로 바꾸어 성능과 prediction 비용을 측정한다.

> **중요: Proposal Top-all과 Category Top-N은 서로 다른 축이다.**

| 용어 | 의미 | Phase 21 조건 |
|---|---|---|
| Proposal Top-5 / Top-all | VLM으로 넘기는 SAM mask proposal 수 | **Top-all 고정** |
| Category Top-N | 각 mask에 부여하는 CLIP→LVIS category hypothesis 수 | **N=1,2,3,4 변화** |

예를 들어 postprocess 후 mask가 40개라면:

```text
Proposal Top-all + Category Top-N=1 = 40 masks × 1 category = 40 predictions
Proposal Top-all + Category Top-N=3 = 같은 40 masks × 3 categories = 120 predictions
```

Category N을 바꿔도 SAM point, mask geometry, postprocess, Qwen label은 바뀌지 않는다.
같은 mask를 서로 다른 LVIS category 가설로 복제하는 횟수만 달라진다.
따라서 이 실험은 Proposal Top-all 결론을 다시 검증하는 실험이 아니라,
Top-all을 고정한 상태에서 category mapping budget을 결정하는 실험이다.

### 2. 통제 조건과 무결성

고정 항목:

- Phase 14 point-prompt SAM masks 및 postprocess 결과
- Proposal Top-all
- Qwen red-box free-form label
- CLIP embedding 및 product fusion
- LVIS subset GT 389장
- official LVIS segmentation evaluation

계산 효율과 mapping 일관성을 위해 N=4를 한 번 생성하고 각 proposal의 앞 2개 후보를
N=2로 파생했다. 기존 N=1/3이 새 N=4의 정확한 prefix인지 `image_id`, `category_id`,
`bbox`, `score`로 검증했다.

검증 결과:

- 4개 variant 모두 Top-1 및 Top-3 prefix PASS
- 모든 16개 metric 조합 존재
- source proposal 수와 mapped image set이 N 전체에서 불변
- 이미지별 category prediction 수가 정확히 N배
- Traceback, FAIL, LVISEval warning, prefix mismatch 없음

### 3. Hybrid-Raw 결과

| Category N | Category predictions | 평균/image | AP | APs | APm | APl | AR@300 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9,740 | 25.04 | 14.4878 | 2.6426 | 24.4869 | 34.2850 | 18.7414 |
| 2 | 19,480 | 50.08 | 15.4588 | 2.8358 | 25.7850 | 37.1346 | 20.4670 |
| 3 | 29,220 | 75.12 | 16.4741 | 3.3477 | 27.6169 | 39.0418 | 21.9407 |
| 4 | 38,960 | 100.15 | **17.3540** | 3.6334 | 28.5033 | 40.6847 | **23.5115** |

N=1 대비 N=4 변화:

- AP +2.8662%p, AP50 +3.7249%p, AP75 +2.9012%p
- APs +0.9907%p, APm +4.0165%p, APl +6.3997%p
- AR@300 +4.7701%p, ARl@300 +9.8307%p

Category 후보 증가 효과는 small보다 medium/large에서 훨씬 컸다.
Small은 raw mask proposal 자체가 주된 병목인 반면, medium/large는 usable mask가 이미
존재하지만 category top-1 mapping이 틀리는 사례가 더 많다는 해석과 일치한다.

![Phase 21 category Top-N performance curve](<SAM evaluation/phase21_category_topn_curve/phase21_topn_performance_curve.png>)

### 4. 추가 category hypothesis의 한계효용

| 변화 | 추가 predictions/image | ΔAP | ΔAPs | ΔAPm | ΔAPl | ΔAR@300 |
|---|---:|---:|---:|---:|---:|---:|
| N=1→2 | +25.04 | +0.9710 | +0.1932 | +1.2981 | +2.8496 | +1.7256 |
| N=2→3 | +25.04 | +1.0153 | +0.5119 | +1.8319 | +1.9071 | +1.4737 |
| N=3→4 | +25.04 | +0.8799 | +0.2856 | +0.8864 | +1.6429 | +1.5708 |

N=3→4에서도 AP +0.8799%p와 AR +1.5708%p가 증가했다.
따라서 N=4에서 뚜렷한 saturation 또는 elbow는 관찰되지 않았다.

```text
올바른 표현: N=4가 시험 범위에서 최고 관측 성능을 기록했다.
부정확한 표현: N=4가 최적값이다.
```

![Phase 21 marginal category gain](<SAM evaluation/phase21_category_topn_curve/phase21_topn_marginal_gain.png>)

### 5. Category budget과 LVIS maxDets=300

Official LVIS `LVISResults`는 이미지당 score 상위 300 detection만 유지한다.
N=4의 실제 prediction 분포는 다음과 같다.

| Variant | Mean/image | P95/image | Max/image | 300 초과 이미지 |
|---|---:|---:|---:|---:|
| DenseGrid | 94.07 | 196.0 | 284 | 0 |
| Uniform | 94.49 | 186.4 | 284 | 0 |
| Hybrid-Raw | 100.15 | 202.4 | 264 | 0 |
| Hybrid-Rank | 100.03 | 200.0 | 264 | 0 |

N≤4에서는 truncation이 전혀 없었다. 따라서 성능 증가는 모든 category hypothesis가
평가된 결과다. 그러나 DenseGrid/Uniform의 N=4 최대값이 284이므로 N=5부터 일부 이미지가
300을 넘을 가능성이 높아, 순수 후보 증가와 score 기반 top-300 교체 효과가 섞일 수 있다.

![Phase 21 category budget efficiency](<SAM evaluation/phase21_category_topn_curve/phase21_topn_budget_efficiency.png>)

### 6. Variant 순위

| N | DenseGrid AP | Uniform AP | Hybrid-Raw AP | Hybrid-Rank AP | 승자 |
|---:|---:|---:|---:|---:|---|
| 1 | 13.6951 | 13.9319 | **14.4878** | 14.2687 | Raw |
| 2 | 14.6363 | 14.9354 | **15.4588** | 15.2416 | Raw |
| 3 | 15.7047 | 15.6102 | **16.4741** | 16.2513 | Raw |
| 4 | 16.7102 | 16.7820 | **17.3540** | 17.1906 | Raw |

Raw − Uniform AP 차이는 N=1–4에서 각각 +0.5559, +0.5235, +0.8639, +0.5720%p다.
Raw − Uniform APs 차이는 +0.7361, +0.7335, +1.0631, +1.3218%p로 증가했다.
Category budget이 커져도 WGSM의 small-object 이점은 사라지지 않았다.

Raw와 Rank의 전체 AP 차이는 모든 N에서 0.16–0.22%p로 작았다.
N=4 APs에서는 Rank 3.6472, Raw 3.6334로 Rank가 +0.0138%p 높지만 사실상 동률이며,
전체 AP/AR은 Raw가 계속 높았다.

### 7. 대표 설정 결정

#### Primary controlled comparison

```text
Proposal Top-all + Category Top-N=1
```

Mask 하나당 category prediction 하나를 허용하는 가장 엄격한 category budget이다.
Point-selection strategy를 비교하는 primary table은 N=1을 유지한다.

#### Maximum observed expanded-budget configuration

```text
Proposal Top-all + Category Top-N=4
```

N=4는 시험 범위의 AP/AR 최고값이고 아직 maxDets truncation도 없다.
단, category prediction 수가 N=1의 정확히 4배이므로 expanded-budget 결과로 분리한다.

#### Practical operating point

곡선에 뚜렷한 elbow가 없으므로 데이터만으로 N=2/3/4 중 practical optimum을 정할 수 없다.
latency, memory, 허용 detection 수 같은 외부 제약을 먼저 정해야 한다.

### 8. 최종 결론과 다음 단계

1. Proposal Top-all 결론은 유지된다. Phase 21은 proposal 수를 바꾸지 않았다.
2. Category N을 늘리면 N=4까지 모든 variant의 AP/AR가 계속 증가한다.
3. N=4는 최고 관측값이지만 최적값으로 확정할 수 없다.
4. N≤4에서는 maxDets truncation이 없다.
5. Hybrid-Raw는 모든 N에서 전체 AP 1위를 유지한다.
6. Strict primary result는 N=1, expanded-budget result는 N=4로 분리 보고한다.

다음 저비용 분석은 **Phase 21B category-rank attribution**이다. 새 inference 없이 Top-N=4
mapping을 사용해 최종 GT hit가 rank 1/2/3/4 중 어디에서 처음 회복됐는지, size와
proposal provenance별로 분석한다. 이 결과로 N을 더 키울지 category mapper를 개선할지 결정한다.

다음 core contribution 실험은 **Phase 22 multi-scale wavelet-necessity ablation**이다.
SWT를 multi-scale Sobel/Canny/Laplacian과 비교하되 동일 Gaussian pyramid,
threshold/morphology/CC/cross-scale association 및 candidate budget을 적용한다.

### 9. 결과물

```text
WGSM/run_phase21_topn_curve.sh
WGSM/prepare_phase21_topn_prefix.py
WGSM/analyze_phase21_topn_curve.py

SAM evaluation/phase21_category_topn_curve/
├── phase21_topn_curve_summary.csv
├── phase21_topn_curve_marginal.csv
├── phase21_topn_curve_diagnostics.json
├── phase21_topn_performance_curve.png
├── phase21_topn_budget_efficiency.png
├── phase21_topn_marginal_gain.png
└── run.log
```

---

## Phase 21B — Category-Rank Attribution: Top-N 증가가 무엇을 회복했는가

### 1. 목적과 해석 범위

Phase 21에서는 **Proposal Top-all을 고정**하고 Category Top-N을 1에서 4로 늘렸을 때
official LVIS AP/AR가 계속 증가했다. Phase 21B는 새 inference 없이 다음을 GT 단위로
분해한다.

> 정답 category가 rank 2, 3, 4에서 실제 새 GT를 회복했는가?
> 남은 실패는 mask가 없어서인가, mask는 있지만 category mapping이 틀려서인가?

- `Proposal Top-all`: postprocess 후 살아남은 mask를 전부 사용하며 Phase 21B에서도 고정.
- `Category Top-N`: 같은 mask에 부여하는 ordered LVIS category 가설 수.
- `hit@N`: `first_recovery_rank ≤ N`인 GT 비율.
- `hit@N`은 false positive와 전체 score ordering을 제외한 causal recall attribution이며
  official LVIS AP가 아니다.

### 2. 동결 입력과 판정 규칙

- Phase 14 SAM masks/scores/points/query provenance 및 Postprocessor kept indices
- Phase 17 Qwen red-box labels
- Phase 21 ordered Top-4 CLIP→LVIS mappings
- LVIS subset 389장, GT 4,155개
- IoU 0.50/0.75

각 GT에 대해 (1) 유효 mask가 없으면 `mask_unreachable`, (2) mask는 있지만 Top-4 어느
후보에도 정답 category가 없으면 `mapping_miss_top4`, (3) 정답이 있으면 가장 작은 rank를
`first_recovery_rank`로 기록했다. 같은 최소 rank에 여러 mask가 있으면 fused detection
score가 가장 높은 mask를 대표로 선택하고 query provenance를 보존했다.

### 3. 무결성

| 항목 | 결과 |
|---|---|
| 분석 이미지 / GT | 389 / 4,155 |
| 기대/실제 detail rows | 33,240 / 33,240 |
| query↔mask↔point↔score 순서 | PASS |
| Qwen `original_mask_index` | PASS |
| Postprocess partition count | PASS |
| Top-4 image ID/bbox/order 및 전량 소비 | PASS |

### 4. 전체 누적 회복

#### IoU 0.50

| Variant | Mask reachable | Hit@1 | Hit@4 | Rank 2–4 추가 회복 | Top-4 mapping miss |
|---|---:|---:|---:|---:|---:|
| DenseGrid | 37.86% | 19.90% | 23.10% | +133 GT | 14.75%p |
| Uniform | 37.26% | 19.57% | 22.77% | +133 GT | 14.49%p |
| **Hybrid-Raw** | **40.43%** | **20.41%** | **23.51%** | +129 GT | 16.92%p |
| Hybrid-Rank | 40.29% | 20.10% | 23.32% | +134 GT | 16.97%p |

Hybrid-Raw는 rank 1/2/3/4에서 각각 848/62/36/31개 GT를 최초 회복했다. N=1→4에서
20.41%→23.51%(+3.10%p), 총 129개 GT가 실제로 추가 회복됐다. Phase 21 AP 증가는
단순 prediction 복제만의 결과가 아니라 후순위 정답 category가 실제 hit를 만든 결과다.

#### IoU 0.75

| Variant | Mask reachable | Hit@1 | Hit@4 | Rank 2–4 추가 회복 | Top-4 mapping miss |
|---|---:|---:|---:|---:|---:|
| DenseGrid | 30.76% | 17.02% | 19.64% | +109 GT | 11.12%p |
| Uniform | 29.89% | 17.14% | 19.66% | +105 GT | 10.23%p |
| **Hybrid-Raw** | **32.35%** | **17.76%** | **20.26%** | +104 GT | 12.08%p |
| Hybrid-Rank | 32.13% | 17.55% | 20.10% | +106 GT | 12.03%p |

IoU 0.75에서도 같은 방향이 유지되므로 rank 2–4 회복은 느슨한 IoU 판정만의 현상이 아니다.

![Phase 21B cumulative recovery](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_cumulative_recovery_iou50.png>)

### 5. 핵심 발견: small object의 이중 병목

Hybrid-Raw, IoU 0.50:

| Size | GT | Mask reachable | Hit@1 | Hit@4 | Rank 2–4 추가 | Top-4 miss / reachable |
|---|---:|---:|---:|---:|---:|---:|
| Small | 2,421 | 387 (15.99%) | 104 (4.30%) | 130 (5.37%) | +26 | **257/387 (66.4%)** |
| Medium | 1,235 | 830 (67.21%) | 463 (37.49%) | 529 (42.83%) | +66 | 301/830 (36.3%) |
| Large | 499 | 463 (92.79%) | 281 (56.31%) | 318 (63.73%) | +37 | 145/463 (31.3%) |

**Small-object 문제는 한 단계가 아니라 두 단계 병목이다.**

1. 전체 small GT의 84.0%는 usable postprocess mask가 없어 mapping 이전에 실패한다.
   절대적인 1순위 병목은 point placement/mask proposal이다.
2. 그러나 mask가 존재하는 small GT 387개 중 257개(66.4%)는 Top-4 mapping에서도
   실패한다. Proposal 개선만으로 small 성능 문제가 모두 해결되지는 않는다.

따라서 이후 small-object 개선은 proposal recall과 category mapping quality를 분리해
보고해야 한다.

![Phase 21B bottleneck decomposition](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_bottleneck_decomposition_iou50.png>)

### 6. 추가 회복의 크기 및 provenance

Hybrid-Raw의 rank 2–4 추가 회복 129개는 small 26, medium 66, large 37개다.
Medium/large에서 category 후보 확장 효율이 더 크며 Phase 21의 APm/APl 증가가 APs보다
컸던 결과와 일치한다.

대표 query provenance는 uniform 90, H1 13, H2 1, H3 24, backfill 1개다. 후순위
category 회복은 uniform뿐 아니라 H1/H3 weighted proposal에서도 직접 발생했다. 다만
u0.75 prompt 구성 자체가 uniform 중심이므로 이를 stage 고유 정확도로 해석하면 안 된다.

![Phase 21B recovery by size](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_rank_by_size_iou50.png>)

![Phase 21B recovery provenance](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_rank_by_source_stage_iou50.png>)

### 7. Paired 비교와 official AP의 차이

IoU 0.50 paired net hit(`Raw-only − comparator-only`):

| Comparator | N=1 | N=4 |
|---|---:|---:|
| DenseGrid | +21 | +17 |
| Uniform | +35 | +31 |
| Hybrid-Rank | +13 | +8 |

Raw는 N=4에서도 paired GT hit 우위를 유지하지만 category budget이 커지면 Rank와의 차이가
일부 줄어든다. 한편 medium Hit@4에서는 DenseGrid 43.89%, Uniform 43.32%, Raw 42.83%,
Rank 42.27%인데 official 전체 AP는 Raw가 1위다. Cumulative GT hit는 false positive와
score ordering을 보지 않으므로 AP와 순위가 달라도 모순이 아니다. Phase 21B를 AP 대체
지표로 사용하지 않는다.

### 8. 결론과 다음 단계

1. Phase 21 Top-N 효과는 실제 rank 2–4 GT 회복으로 확인됐다.
2. N=4에서도 mapping miss가 크지만 N>4는 LVIS maxDets=300 confound 때문에 바로 실행하지 않는다.
3. 먼저 Top-4 miss를 `VLM label mismatch / CLIP retrieval miss / unknown`으로 나누는
   **Phase 21C mapper-miss audit**를 inference 없이 수행한다.
4. Core contribution 검증은 예정대로 **Phase 22 multi-scale wavelet-necessity ablation**으로
   진행한다. Small GT의 84% mask-unreachable가 proposal-side 개선 필요성을 직접 뒷받침한다.
5. Phase 22 이후 small-object targeted improvement에서는 mask recall과 category mapping을
   별도 headline으로 보고한다.

### 9. 결과물

```text
WGSM/evaluate_phase21b_category_rank_attribution.py
WGSM/visualize_phase21b_category_rank_attribution.py

SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/
├── phase21b_gt_rank_details.csv
├── phase21b_rank_summary.csv
├── phase21b_cumulative_recovery.csv
├── phase21b_rank_by_size.csv
├── phase21b_rank_by_source_stage.csv
├── phase21b_paired_summary.csv
├── phase21b_rank_attribution.json
├── phase21b_cumulative_recovery_iou{50,75}.png
├── phase21b_bottleneck_decomposition_iou{50,75}.png
├── phase21b_rank_by_size_iou{50,75}.png
└── phase21b_rank_by_source_stage_iou{50,75}.png
```

---

## Phase 21C — Top-4 Mapper-Miss Causal Audit

### 1. 목적

Phase 21B에서 Hybrid-Raw, IoU 0.50의 mask-reachable GT 1,680개 중 703개는
Top-4 category mapping에 실패했다. Phase 21C는 이 실패가 실제 CLIP→LVIS mapper
때문인지, 입력 VLM label 자체가 틀렸기 때문인지 inference 없이 분해했다.

상호 배타적 원인:

- `mapper_retrieval_or_fusion_miss`: VLM 의미는 GT와 일치하지만 Top-4에 정답이 없음
- `vlm_wrong_lvis_category`: 유효한 LVIS label이지만 GT category와 다름
- `vlm_non_lvis_or_unevaluable`: background/part/generic/invalid label
- `vlm_unknown`: VLM이 unknown 반환
- `vlm_missing`: label 누락

### 2. 무결성과 normalization contract

| 항목 | 결과 |
|---|---:|
| 이미지 / GT | 389 / 4,155 |
| Mapping-miss GT rows | **4,512** |
| Good-mask label rows | 5,400 |
| Phase 21B miss key-set | PASS |
| Query/mask/point/score 및 Qwen index | PASS |
| Postprocess partition 및 Top-4 order/bbox | PASS |
| GT-level cause 상호 배타성 | PASS |
| IoU 0.75 good mask ⊆ IoU 0.50 | PASS |

Audit normalizer는 LVIS exact name/synonym을 background/part/generic 규칙보다 먼저
적용했다. 1,203 categories와 1,827 name/synonym keys에서 collision은 0건이었다.
Legacy normalizer와 다른 837행 중 실제 category/evaluability가 달랐던 것은 2행뿐이고,
835행은 `alias_mapped`/`synonym_mapped` 같은 status 명칭 차이였다. 두 category 차이도 동일
proposal이 IoU 0.50/0.75에 중복 집계된 것으로, 실질적으로 한 사례(`box`)였다.

### 3. 전체 원인 분해

#### IoU 0.50

| Variant | Top-4 miss | Mapper | Wrong LVIS | Non-LVIS | Unknown | Missing |
|---|---:|---:|---:|---:|---:|---:|
| DenseGrid | 613 | 3 (0.49%) | 314 (51.22%) | 96 (15.66%) | 200 (32.63%) | 0 |
| Uniform | 602 | 2 (0.33%) | 312 (51.83%) | 85 (14.12%) | 203 (33.72%) | 0 |
| **Hybrid-Raw** | **703** | **2 (0.28%)** | **344 (48.93%)** | **92 (13.09%)** | **265 (37.70%)** | **0** |
| Hybrid-Rank | 705 | 2 (0.28%) | 351 (49.79%) | 93 (13.19%) | 259 (36.74%) | 0 |

#### IoU 0.75

Hybrid-Raw의 502 misses는 mapper 2(0.40%), wrong LVIS 237(47.21%), non-LVIS
81(16.14%), unknown 182(36.25%)로 분해됐다. 다른 세 variant도 mapper 0.47–0.65%,
VLM-side 99% 이상으로 같은 패턴을 보였다.

**가장 중요한 결론은 Top-4 mapper가 핵심 병목이 아니라는 점이다.** Hybrid-Raw에서
VLM label 의미가 이미 정답인데 mapper가 실패한 경우는 703개 중 단 2개다. 따라서 N>4나
CLIP fusion 튜닝은 현재 성능 개선의 주된 레버가 아니다.

![Phase 21C cause decomposition](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_cause_decomposition_iou50.png>)

### 4. 크기별로 서로 다른 VLM 실패

Hybrid-Raw, IoU 0.50:

| Size | Miss | Mapper | Wrong LVIS | Non-LVIS | Unknown |
|---|---:|---:|---:|---:|---:|
| Small | 257 | 0 | 68 (26.5%) | 19 (7.4%) | **170 (66.1%)** |
| Medium | 301 | 0 | **173 (57.5%)** | 47 (15.6%) | 81 (26.9%) |
| Large | 145 | 2 (1.4%) | **103 (71.0%)** | 26 (17.9%) | 14 (9.7%) |

- Small은 VLM이 틀린 category를 적극적으로 고르는 것보다 아예 `unknown`으로 abstain하는
  문제가 가장 크다.
- Medium/large는 mask를 인식하되 더 일반적이거나 인접한 category로 잘못 이름 붙이는
  semantic granularity 문제가 지배한다.
- Mapper miss 두 건은 모두 large `person` GT에 `woman` label이 나왔지만 Top-4가
  `honey/doll/nut/grill`로 구성된 특이 사례였다. Normalized exact-category injection으로
  고칠 수 있지만 전체 GT headroom은 2/4,155=0.048%p뿐이다.

![Phase 21C causes by size](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_cause_by_size_iou50.png>)

### 5. Causal headroom

Hybrid-Raw, IoU 0.50:

| Size | Current Hit@4 | Mapper-fix headroom | VLM/semantic headroom | Mask unreachable |
|---|---:|---:|---:|---:|
| All | 977 (23.51%) | **2 (0.05%p)** | 701 (16.87%p) | 2,475 (59.57%) |
| Small | 130 (5.37%) | 0 | 257 (10.62%p) | **2,034 (84.01%)** |
| Medium | 529 (42.83%) | 0 | 301 (24.37%p) | 405 (32.79%) |
| Large | 318 (63.73%) | 2 (0.40%p) | **143 (28.66%p)** | 36 (7.21%) |

이 수치는 GT-recall oracle이며 AP 예상 증가량이 아니다. 하지만 개발 우선순위는 명확하다.

- Small: proposal/mask가 절대적인 1순위 병목
- Medium/large: VLM semantic classification이 주요 후속 병목
- Mapper: 안전 규칙 수준의 수정 외에는 우선순위가 매우 낮음

![Phase 21C causal headroom](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_headroom_oracle_iou50.png>)

### 6. Source/stage 조건부 패턴

Hybrid-Raw의 mapping-miss 내부에서 unknown 비율은 uniform 29.0%, H3 48.2%, H1 59.2%였다.
반대로 wrong-LVIS 비율은 uniform 54.8%, H3 43.5%, H1 31.6%였다. H2는 n=3이라 해석하지
않는다. 이는 weighted branch가 더 작거나 애매한 대상을 제공해 VLM abstention이 늘어난다는
가설과 일치하지만, denominator가 전체 proposal이 아니라 mapping-miss subset이므로 stage의
절대 VLM 성능으로 해석해서는 안 된다.

### 7. 대표 confusion과 해석

상위 오류에는 다음이 포함됐다.

```text
motor_scooter ← motorcycle
ski_boot ← ski
wet_suit / jersey / dress / jacket / sweater ← person
bench / deck_chair / pillow ← chair
monitor ← laptop_computer
handle ← cabinet
```

상위 한 쌍의 빈도도 최대 4건이라 하나의 alias 버그가 전체를 지배하지 않는다. 오류는
hypernym, part-whole, 인접 category, 세부 category granularity 전반에 분산돼 있다.

![Phase 21C top confusions](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_top_confusions_iou50.png>)

### 8. 최종 의사결정

1. **N>4 확장을 core 실험에서 중단한다.** Phase 21 N=4는 expanded-budget 최고 관측값으로
   유지하지만 mapper miss 0.28% 때문에 추가 N의 원인적 근거가 약하다.
2. `normalized exact LVIS category`가 있으면 후보에 강제 포함하는 안전 규칙은 2개 사례를
   고칠 수 있으나 별도 대규모 phase로 다루지 않는다.
3. **다음 core 실험은 Phase 22 wavelet-necessity ablation**이다. Small GT의 84%가
   mask-unreachable라는 결과가 proposal-side 개선 필요성을 재확인했다.
4. VLM 후속은 Phase 22 이후로 둔다. Small/weighted unknown proposal을 겨냥한 selective
   re-prompt와 medium/large semantic granularity prompt를 서로 다른 정책으로 설계한다.
5. 모든 proposal을 비싼 CoT로 다시 처리하는 정책은 사용하지 않는다.

### 9. 결과물

```text
WGSM/evaluate_phase21c_mapper_misses.py
WGSM/visualize_phase21c_mapper_misses.py
WGSM/run_phase21c_mapper_miss_audit.sh
SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/
```

---

## Phase 22A — Wavelet Necessity 5장 응답 계약 및 SAM Smoke

### 1. 확인하려는 질문

Phase 21C에서 small GT의 84.01%가 어떤 raw SAM mask로도 IoU 0.50에 도달하지 못했다.
따라서 Phase 22는 proposal front-end를 다시 조사한다. 첫 단계의 목적은 성능 순위를 성급히
정하는 것이 아니라 다음 두 질문을 검증하는 것이다.

1. 기존 WGSM의 이득이 SWT-Haar 고유 표현에서 오는가, 일반적인 multi-scale response에서도
   재현되는가?
2. 연산자별 성능 차이가 생길 경우 그것이 response 의미의 차이인지, 단순한 component/region
   수 차이인지 구분할 수 있는가?

SWT만 multi-scale인 불공정한 비교를 피하기 위해 Sobel과 LoG도 Gaussian
`sigma={1,2,4}`의 3-level pyramid로 만들었다. 이후 percentile normalization, quantile
threshold, isolated-only morphology, CC/filter, cross-scale association, sampling region,
H1/H2/H3, Jitter, Budget Controller, SAM은 모두 동결했다. 대표 budget variant는
`Hybrid-M32-raw-u0.75`, total budget은 128이다.

### 2. 무결성 결과

- 3 operators × 5 images = **15/15 case 정상 종료**
- 모든 case에서 **128 points → 128 masks**
- out-of-bounds 및 mask-shape 오류 0건
- `smoke_report.json` 15개, `masks.npz` 15개 존재
- 기존 Phase 14와 새 SWT adapter의 5장 `points`, `masks`, `scores`가 모두
  **bitwise identical**

마지막 항목은 매우 중요하다. Phase 22에서 관측될 SWT 성능 차이가 adapter를 붙이면서 생긴
회귀가 아니라는 것을 실제 downstream 결과까지 포함해 확인했다.

### 3. 5장 front-end 결과

| Operator | Region 평균 | H1 후보 | H2 후보 | H3 후보 | Front-end 시간 |
|---|---:|---:|---:|---:|---:|
| SWT-Haar-L3 | 796.8 | 554.0 | 6,666.8 | 3,579.2 | 1.026 s |
| Gaussian-Sobel-L3 | **510.6** | **280.8** | **5,158.4** | **3,104.4** | **0.564 s** |
| Gaussian-LoG-L3 | 803.2 | 522.0 | **7,670.8** | 3,910.8 | 1.088 s |

동일 quantile threshold 때문에 각 level foreground 비율은 거의 정확히 10%다. 그러나
연결 형태가 달라 component와 region 수는 크게 달랐다.

- Sobel은 큰 경계를 매끄럽게 연결해 SWT보다 region이 35.9% 적고 front-end가 약 45% 빠르다.
- LoG는 양·음 곡률 주변의 이중 응답과 고주파 조각화를 만들어 region 수가 SWT와 비슷하고
  H2 후보는 SWT보다 15.1% 많다.
- SWT는 단순히 가장 많은 후보를 만드는 연산자는 아니지만, candidate density 관점에서는
  Sobel보다 LoG 쪽에 가깝다.

![Phase 22A response montage — image 139](<SAM evaluation/phase22_wavelet_necessity/response_smoke_5img_v1/000000000139_phase22_response_montage.png>)

### 4. Component-cap confound 조기 발견

5장 중 component cap이 발동한 이미지 수 `(L1,L2,L3)`는 다음과 같다.

| Operator | Cap 발동 이미지 수 | Level별 평균 cap 제거 수 |
|---|---:|---:|
| SWT-Haar-L3 | 4 / 3 / 3 | 635.6 / 362.6 / 188.2 |
| Gaussian-Sobel-L3 | 3 / 2 / 0 | 392.8 / 67.8 / 0.0 |
| Gaussian-LoG-L3 | 4 / 4 / 3 | 767.2 / 766.8 / 64.2 |

즉 frozen config만 비교하면 연산자 고유 response뿐 아니라 `max_components_per_level=400`
포화와 그 이후 살아남는 component ranking도 함께 비교하게 된다. 이것은 구현 오류가 아니라
예상했던 candidate-count mediator가 smoke 단계에서 실제로 나타난 것이다. 따라서 이후 결과는
반드시 다음 두 축으로 나눠 해석한다.

1. frozen-config: 실제 drop-in replacement로서의 성능
2. count-matched: component/region density를 SWT 기준으로 통제한 연산자 고유 효과

### 5. Budget 및 SAM 단계의 초기 관측

weighted budget은 항상 32개라 candidate 수가 수천 개 달라도 최종 stage 분포 차이는 작았다.

| Operator | 최종 H1 | 최종 H2 | 최종 H3 | IoU>0.98 mask pair 평균 |
|---|---:|---:|---:|---:|
| SWT-Haar-L3 | 10.4 | 0.8 | 20.8 | 986.6 |
| Gaussian-Sobel-L3 | 7.8 | 0.0 | 24.2 | 923.6 |
| Gaussian-LoG-L3 | 8.4 | 1.0 | 22.6 | **868.2** |

이 표본은 5장뿐이고 285.jpg의 대형 곰 mask 중복이 평균을 크게 지배하므로 성능 결론으로
사용하지 않는다. 또한 각 operator가 별도 프로세스로 실행되어 첫 이미지 SAM 시간에는 GPU
warm-up이 포함되므로 이 smoke의 SAM 평균 시간도 비교 지표로 사용하지 않는다.

### 6. 시각적 해석과 결정

- 세 연산자 모두 주요 물체 경계와 내부 texture에 유효한 response를 생성했다.
- Sobel은 scale이 커질수록 넓고 연속적인 윤곽을 유지하며 가장 희소한 region 집합을 만든다.
- LoG는 작은 texture와 반복 패턴을 매우 적극적으로 분해한다. dense-small에는 유리할 가능성이
  있지만 배경 조각화와 cap 포화 위험도 가장 크다.
- SWT는 세부 texture와 구조적 윤곽을 함께 유지하지만 이미지에 따라 800–1,000개 가까운
  region이 생성된다.

따라서 5장만으로 wavelet necessity를 판정하지 않는다. **다음 단계는 새 SAM inference 없이
50장 front-end density/runtime 진단을 수행해 cap 포화와 candidate-count 차이가 안정적인지
확인하는 것**이다. 그 결과가 정상일 때만 400장 frozen-config end-to-end 평가로 넘어간다.

![Phase 22A dense-texture example — image 632](<SAM evaluation/phase22_wavelet_necessity/response_smoke_5img_v1/000000000632_phase22_response_montage.png>)

### 7. 결과물

```text
WGSM/multiscale_response.py
WGSM/test_multiscale_response.py
WGSM/visualize_phase22_response_ablation.py
WGSM/evaluate_phase22_frontend_diagnostics.py
WGSM/run_phase22_wavelet_necessity.sh
SAM evaluation/phase22_wavelet_necessity/response_smoke_5img_v1/
SAM evaluation/phase22_wavelet_necessity/sam_smoke_5img_v1/
```

---

## Phase 22B — 50장 Front-End Candidate-Density 및 Runtime 진단

### 1. 실험 목적

Phase 22A의 5장 smoke에서 Sobel은 훨씬 적은 region을, LoG는 많은 CC/H2 후보를 만들었고
component cap도 연산자마다 다르게 발동했다. Phase 22B는 새 SAM inference 없이 50장으로
확장해 다음을 확인했다.

1. 5장 차이가 특정 이미지의 우연인지, 연산자 고유의 안정적인 구조인지
2. 동일 10% quantile support에서도 connectivity와 cross-scale association이 얼마나 달라지는지
3. frozen-config 성능을 해석할 때 component cap과 candidate density를 mediator로 반드시
   다뤄야 하는지
4. 400장 end-to-end 평가를 실행할 만큼 구현과 runtime이 안정적인지

### 2. 무결성

- 요청 이미지: 50장
- 예상 case: 50 × 3 operators = 150
- 성공: **150/150**
- 실패: **0**
- Gaussian scale: 사전 동결한 `sigma={1,2,4}` 유지
- level별 foreground ratio: 세 연산자 모두 약 0.10

따라서 이후 차이는 threshold가 더 많은 픽셀을 선택해서 생긴 것이 아니라, 같은 양의 픽셀이
어떤 형태로 연결되고 어떤 cross-scale group을 만드는지의 차이다.

### 3. 전체 front-end 결과

| Operator | Region | Singleton | Multilevel | Primary edge | H1 | H2 | H3 | Front-end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SWT-Haar-L3 | 690.56 | 542.14 | 148.42 | 190.36 | 398.72 | 4,973.08 | 3,031.20 | 0.707 s |
| Gaussian-Sobel-L3 | **379.64** | **278.66** | **100.98** | **127.08** | **183.10** | **3,451.32** | **2,299.38** | **0.362 s** |
| Gaussian-LoG-L3 | 698.46 | 510.68 | **187.78** | **235.96** | 401.98 | **6,021.56** | **3,534.76** | 0.756 s |

Sobel은 SWT 대비 평균 region이 45.0%, H1이 54.1%, H2가 30.6%, H3가 24.1% 적다.
중요하게도 **50장 전부에서 Sobel region 수가 SWT보다 적었다.** SWT와 Sobel region 수의
상관계수는 0.864이므로 이미지 난이도에 함께 반응하면서도 일관되게 더 희소한 front-end다.
속도도 SWT의 51.2% 수준이다.

LoG는 평균 region 수가 SWT와 거의 같다(+1.1%). 그러나 H2는 21.1%, H3는 16.6%,
multilevel region은 26.5% 더 많다. 즉 단순한 최종 region 개수만 보면 같은 밀도처럼 보이지만,
LoG는 더 많은 cross-scale 연결과 훨씬 큰 내부 후보 pool을 만든다.

![Phase 22B candidate flow](<SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1/phase22_frontend_candidate_flow.png>)

### 4. Component cap 정량화

| Operator | L1 cap | L2 cap | L3 cap | 평균 cap 제거 L1/L2/L3 |
|---|---:|---:|---:|---:|
| SWT-Haar-L3 | 66% | 36% | 24% | 252.72 / 108.84 / 40.92 |
| Gaussian-Sobel-L3 | 28% | 6% | **0%** | 90.84 / 9.66 / 0.00 |
| Gaussian-LoG-L3 | **70%** | **66%** | 14% | **337.46 / 292.26 / 12.62** |

특히 LoG L2는 이미지의 66%에서 cap이 발동하고 이미지당 평균 292.26개가 cap 때문에
제거됐다. SWT L2의 108.84개보다 2.68배 많다. 반면 Sobel L3는 cap이 단 한 번도 발동하지
않았다.

이는 매우 중요한 방법론적 발견이다. frozen config에서 operator를 바꾸면 response뿐 아니라
다음 정책도 함께 달라진다.

```text
raw connected components
→ min-area/filter
→ top-400 cap survivor ranking
→ cross-scale association
→ region/candidate pool
```

따라서 frozen-config 결과는 “현재 시스템에 그대로 넣었을 때 어느 연산자가 좋은가”에는 답하지만,
“wavelet 표현 자체가 gradient보다 우월한가”에는 단독으로 답하지 못한다. 후자는 반드시
count-matched diagnostic과 held-out 검증이 필요하다.

![Phase 22B component cap](<SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1/phase22_component_cap_profile.png>)

### 5. Runtime 해석

순수 response 계산은 SWT 0.0289초, Sobel 0.0145초, LoG 0.0147초로 Gaussian 연산자가 약
2배 빠르다. 그러나 LoG 전체 front-end는 0.756초로 SWT 0.707초보다 오히려 느리다. 절약한
response 시간이 더 많은 CC, association, region/candidate 처리 비용으로 상쇄됐기 때문이다.
Sobel은 response와 downstream이 모두 가벼워 전체에서도 0.362초로 가장 빠르다.

### 6. 의사결정

1. 구현은 150/150 성공했고 5장 관측이 50장에서 안정적으로 재현됐으므로 **400장
   frozen-config end-to-end 평가를 진행한다.**
2. frozen-config 결과는 drop-in replacement 결과로만 해석한다.
3. 400장 이후 SWT 기준으로 level별 CC 또는 최종 region 수를 맞추는 count-matching calibration을
   dev에서 수행한다.
4. Sobel이 frozen-config에서 비슷한 성능을 내면, 절반 수준의 계산량과 훨씬 적은 candidate로
   같은 성능을 내는 강력한 단순 baseline이 된다.
5. LoG가 좋아도 cap 포화의 영향과 연산자 표현 효과를 분리하기 전에는 wavelet 불필요 결론을
   내리지 않는다.

### 7. 결과물

```text
WGSM/visualize_phase22_frontend_diagnostics.py
SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1/
├── phase22_candidate_count_by_operator.csv
├── phase22_candidate_count_by_operator_summary.csv
├── phase22_frontend_diagnostic_summary.json
├── phase22_frontend_candidate_flow.png
└── phase22_component_cap_profile.png
```

---

## Phase 23A — 사수 Minival Production Baseline 재현 및 Prompt-Budget Curve 1차 검증

### 1. 이 실험에서 확인하려는 질문

기존 Phase 17~22의 official LVIS AP/AR 실험은 최종 open-ended detection 성능을 평가했다.
그러나 사수가 요구한 기준은 VLM category prediction 이전의 **class-agnostic SAM proposal
recall**이며, 핵심 비교 단위도 AP가 아니라 proposal 수였다. 따라서 다음 질문을 별도로
검증했다.

1. 사수가 제시한 Production-Uniform-AMG 기준값을 같은 minival protocol로 재현할 수 있는가?
2. 동일한 point-prompt budget에서 DenseGrid, Uniform, WGSM 중 어느 방법이 더 많은 GT box를
   회수하는가?
3. budget을 128에서 4,096까지 늘렸을 때 recall 증가율과 한계효용이 어떻게 달라지는가?
4. WGSM이 절대 proposal 수를 단순히 늘려 이기는 것이 아니라, 같은 prompt/proposal 비용에서
   Uniform보다 효율적인가?

이 단계에서는 proposal 생성기의 순수 효과를 보기 위해 WGSM Postprocessor와 VLM/CLIP-LVIS
mapping을 사용하지 않았다.

### 2. 평가 정의와 동결 조건

GT box \(g\)에 대해 score threshold \(t\) 이상인 proposal 중 하나라도 bbox IoU 0.50 이상이면
해당 GT를 회수한 것으로 정의했다.

$$
\operatorname{Recall}(t)
=
\frac{1}{|G|}
\sum_{g\in G}
\mathbf{1}\!\left[
\max_{p:\,s_p\ge t}\operatorname{IoU}_{bbox}(p,g)\ge 0.50
\right]
$$

| 항목 | 설정 |
|---|---|
| generation image universe | 로컬 COCO val2017 manifest 5,000장 |
| official recall universe | `/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json`, 4,809장 |
| GT box | 50,672개 |
| SAM checkpoint | `sam2.1_l.pt` |
| IoU | class-agnostic bbox IoU ≥ 0.50 |
| score sweep | 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90 |
| Production grid | `points_stride=64`, 이미지당 4,096 points |
| SAM batch | `points_batch_size=64` |
| crop | `crop_n_layers=0` |
| SAM filters | `pred_iou_thresh=0.50`, `stability_thresh=0.75` |
| generator NMS | `gen_nms_thresh=0.70` |
| WGSM Postprocessor | 미적용 |
| VLM/CLIP mapping | 미적용 |

여기서 score threshold는 저장된 SAM proposal score를 sweep하는 평가 threshold다. Production
생성 단계의 `pred_iou_thresh=0.50`보다 낮은 proposal은 애초에 저장되지 않으므로 0.50이
가장 포괄적인 operating point다.

### 3. Production-Uniform-AMG 5,000장 재현 결과

#### 3.1 실행 무결성

- generation 입력 이미지: **5,000/5,000 완료**
- official GT 평가 이미지: **4,809장**
- local generation manifest에만 있고 official GT에는 없는 이미지: **191장**
- 입력 point: **20,480,000개** = 5,000 × 4,096
- 출력 proposal: **586,207개**
- proposal image ID: **5,000개 unique, duplicate image record 0개**
- proposal/image: **117.24개**
- 누적 SAM 시간: **41,624.70초**, 이미지당 약 **8.32초**
- monitor wall-clock: 2026-08-03 16:28:45 ~ 2026-08-04 03:56:10 KST,
  약 **11시간 27분**
- evaluator 종료 코드: **0**

즉 사수 자료의 핵심 proposal count인 586,207개를 정확히 재현했다. proposal count는 local
5,000장 generation universe 전체를 기준으로 하고, recall은 official GT가 존재하는 4,809장을
기준으로 한다. checkpoint와 생성
하이퍼파라미터뿐 아니라 전체 image/proposal cardinality까지 일치하므로, 이후 차이는 protocol
불일치가 아니라 point selection 또는 후속 실험 조건의 차이로 해석할 수 있다.

프로젝트의 local `data/annotations/lvis_v1_minival.json`은 generation 편의를 위해 5,000개 image
record를 가진 manifest이고, official 파일은 4,809개 image record를 가진다. 두 파일의 평가
annotation은 같은 50,672개이므로 GT가 없는 191개 image record를 포함하더라도 recall
numerator/denominator와 최종 recall 값은 변하지 않는다. 하지만 논문과 사수 보고에서는
**official 4,809장 GT universe**와 **5,000장 proposal-generation universe**를 반드시 구분해
표기한다.

#### 3.2 사수 protocol과 동일한 bbox-area size bucket 결과

| SAM score threshold | Proposals | Overall | Small | Medium | Large |
|---:|---:|---:|---:|---:|---:|
| **0.50** | **586,207** | **70.14%** | **48.64%** | **86.72%** | **96.55%** |
| 0.60 | 498,941 | 67.40% | 45.67% | 83.50% | 95.27% |
| 0.70 | 407,929 | 63.60% | 41.49% | 79.28% | 93.16% |
| 0.75 | 357,461 | 60.94% | 38.24% | 76.73% | 91.78% |
| 0.80 | 301,179 | 57.02% | 33.48% | 72.94% | 89.81% |
| 0.85 | 234,284 | 50.69% | 25.96% | 66.66% | 86.43% |
| 0.90 | 153,269 | 39.71% | 14.51% | 53.73% | 80.01% |

**가장 중요한 재현 결과는 t=0.50에서 Overall 70.14%, Small 48.64%, Medium 86.72%,
Large 96.55%가 사수 표와 소수점까지 완전히 일치했다는 점이다.** 따라서 Production baseline
재현은 PASS로 판정한다.

![Production Uniform AMG bbox-area recall curve](<SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1/recall_bbox_area/minival_proposal_recall_curve.png>)

#### 3.3 annotation area와 bbox area를 섞으면 안 되는 이유

같은 proposal과 같은 bbox IoU hit를 사용해도 size bucket의 area source를 LVIS segmentation
annotation area로 두면 t=0.50에서 다음 값이 나온다.

| Area source | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| GT bbox area — 사수 protocol | 70.14% | **48.64%** | 86.72% | 96.55% |
| GT annotation area — LVIS/COCO 일반 size 분석 | 70.14% | **54.57%** | 92.32% | 97.92% |

Overall은 모든 GT를 합치므로 동일하지만, 각 GT가 small/medium/large 중 어느 bucket에 들어가는지가
달라 size recall은 바뀐다. 이는 모델 성능 변화가 아니라 **평가 bucket 정의 변화**다. 따라서
사수 보고용 headline은 반드시 `--size-area-source bbox` 결과를 사용하고, annotation-area 결과는
보조 진단으로만 보존한다.

### 4. Minival 50장 prompt-budget curve v1

Production 전체 재현 뒤 동일한 50장과 동일한 SAM 설정에서 point budget을
128/256/512/1,024/4,096로 바꾸고 다음 세 방법을 비교했다.

- `DenseGrid`: budget 크기에 맞춘 결정론적 dense grid
- `Uniform`: 기존 UniformOnly query allocation
- `WGSM`: `Hybrid-M32-raw-u0.75`, 즉 75% uniform + 25% weighted, M=32 고정

#### 4.1 v1의 t=0.50 결과

아래 값은 최초 실행에서 얻은 결과이며 **DenseGrid wiring 오류와 B4096 실패가 있으므로 최종
성능표가 아니라 디버깅 checkpoint**다.

| Budget | Method | Proposals | Overall | Small | Medium | Large |
|---:|---|---:|---:|---:|---:|---:|
| 128 | Uniform | 1,624 | 30.49% | 8.42% | 65.75% | 97.92% |
| 128 | WGSM | 1,692 | **30.84%** | 8.42% | **66.44%** | **100.00%** |
| 256 | Uniform | 2,464 | **42.16%** | **19.21%** | **82.88%** | 100.00% |
| 256 | WGSM | 2,400 | 38.85% | 16.58% | 76.71% | 100.00% |
| 512 | Uniform | 3,306 | **51.92%** | **31.58%** | **89.04%** | 100.00% |
| 512 | WGSM | 3,282 | 49.65% | 28.42% | 88.36% | 100.00% |
| 1,024 | Uniform | 4,324 | **59.58%** | **42.63%** | 90.41% | 100.00% |
| 1,024 | WGSM | 4,339 | 57.67% | 39.74% | 90.41% | 100.00% |

WGSM은 B128에서 Overall +0.35%p, Medium +0.69%p의 작은 이득을 보였으나 B256부터
Uniform보다 낮아졌다. 현재의 가장 설득력 있는 구조적 가설은 후보 부족이 아니라 **M=32
고정으로 인해 budget 증가분이 같은 32개 region에 누적되는 것**이다.

`uniform_fraction=0.75`이면 weighted budget은 \(0.25B\)다. 따라서 M=32 고정에서 활성
region당 평균 weighted quota는 다음처럼 증가한다.

$$
\frac{0.25B}{32}
=
1, 2, 4, 8, 32
\quad
\text{for }B=128,256,512,1024,4096
$$

budget이 커질수록 새로운 region을 탐색하기보다 기존 32개 region 안에서 더 많은 H1/H2/H3
후보를 선택하므로, 넓게 커버되는 Uniform보다 한계효용이 낮아질 수 있다. 이 가설은 M=32를
바꾸지 않은 primary curve가 끝난 뒤 별도 M-scaled ablation으로 검증한다.

### 5. v1에서 발견한 두 가지 구현 문제

#### 5.1 DenseGrid가 실제 DenseGrid가 아니었던 문제

v1에서 DenseGrid와 Uniform은 B128, B256, B512, B1024의 proposal count와 모든 recall 값이
완전히 같았다. 이는 우연한 동률이 아니라 `generate_minival_guided_amg_proposals.py`가
DenseGrid variant도 `allocate_queries()`로 보내 Uniform과 같은 좌표를 생성한 wiring 오류였다.

따라서 v1의 DenseGrid 행은 **무효**이며 논문/발표 비교표에 사용할 수 없다. Uniform과 WGSM
행은 각각 해당 경로로 생성됐지만, 전체 curve는 수정된 코드로 깨끗하게 재생성한다.

#### 5.2 B4096 exact-budget invariant 실패

v1 B4096은 첫 이미지에서 세 방법 모두 4,096 points로 SAM 실행을 완료한 뒤 두 번째 대상
`image_id=37777`에서 다음 오류로 종료됐다.

```text
RuntimeError: Budget invariant failed for DenseGrid-128/37777:
expected 4096, got 3321
```

원인은 DenseGrid가 잘못 Budget Controller 경로를 타는 문제와, 고밀도 uniform 후보를 global
dedup한 뒤 4,096개를 끝까지 채우지 못하는 문제의 결합이었다. 실패 결과는 삭제하지 않고
`BUDGET_CURVE_FAILED.txt` 및 1장 partial summary로 보존했다. 이 실패는 성능 결과가 아니라
고예산 입력 계약을 강화하게 만든 회귀 테스트 사례다.

### 6. 수정 사항과 corrected v2 조기 검증

다음 수정 후 결과 폴더를 `minival50_prompt_budget_curve_v2_corrected`로 분리해 처음부터 다시
실행했다.

1. DenseGrid variant는 `build_dense_grid_queries()`로 직접 분기한다.
2. B4096 규모의 uniform branch는 target-sized cell-centre grid와 spatial hash dedup을 사용한다.
3. weighted query는 quality 순서를, uniform query는 FPS/grid 순서를 global dedup까지 보존한다.
4. 정상 leftover backfill 이후에도 부족할 때만 거리 제약을 완화하는 exact-budget fallback을
   사용하고 `exact_budget_fallback_count`로 기록한다.
5. 최종 `points.shape[0] == total_budget` 하드 invariant는 제거하지 않는다. fallback까지 실패하면
   조용히 불완전 결과를 저장하지 않고 즉시 중단하는 최종 계약 검사로 유지한다.

#### 6.1 corrected v2 완료분 — 2026-08-04 08:56 KST snapshot

| Budget | Method | Proposals | Overall | Small | Medium | Large |
|---:|---|---:|---:|---:|---:|---:|
| 128 | DenseGrid | 1,539 | 28.05% | 7.37% | 58.22% | **100.00%** |
| 128 | Uniform | 1,624 | 30.49% | **8.42%** | 65.75% | 97.92% |
| 128 | WGSM | 1,692 | **30.84%** | **8.42%** | **66.44%** | **100.00%** |
| 256 | DenseGrid | 2,295 | **42.51%** | **19.74%** | **82.88%** | 100.00% |
| 256 | Uniform | 2,464 | 42.16% | 19.21% | **82.88%** | 100.00% |
| 256 | WGSM | 2,400 | 38.85% | 16.58% | 76.71% | 100.00% |

DenseGrid와 Uniform 결과가 분리됐으므로 routing fix는 실제 output level에서도 확인됐다.
B128에서는 WGSM이 Uniform보다 proposal을 68개 더 사용하면서 Overall +0.35%p이고 small은
동률이다. B256에서는 DenseGrid가 Uniform보다 proposal을 169개 적게 사용하면서 Overall
+0.35%p, Small +0.53%p로 약간 앞선다. 반면 WGSM은 B256에서 Uniform 대비 Overall -3.31%p,
Small -2.63%p다.

이 표본은 50장/574 GT의 pilot이며 B512 이상 corrected 결과가 아직 완료되지 않은 snapshot이다.
따라서 “DenseGrid가 최종 승자” 또는 “WGSM이 실패했다”는 결론을 내리지 않는다. 현재 확정할
수 있는 것은 다음 두 가지뿐이다.

1. corrected DenseGrid branch가 Uniform과 다른 실제 grid를 생성한다.
2. M=32 고정 WGSM은 B128의 작은 이득을 B256에서 유지하지 못하며, budget 증가분의 region
   집중 가설을 계속 조사할 필요가 있다.

![Corrected B128 recall curve](<SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected/B128/recall/minival_proposal_recall_curve.png>)

### 7. B4096 worst-case 검증 원칙

전체 corrected curve의 B4096에 들어가기 전에 raw image area가 아니라
`border_margin_px=8` 적용 후 usable area가 가장 작은 이미지를 우선 검사한다. 단, generation은
local 5,000장 manifest 전체에서 실행되므로 smoke-test 대상도 이 5,000장 universe에서 고른다.
official GT 4,809장 안에서의 순위는 별도로 병기한다.

| 역할 | Image ID | 원본 크기 | Usable 크기 | Usable pixels | Official 4,809장 내 상태 |
|---|---:|---:|---:|---:|---|
| local generation 최악 조건 | 149770 | 200×145 | 184×129 | 23,736 | 미포함, GT annotation 0개 |
| official GT 최악 조건 | 456394 | 220×176 | 204×160 | 32,640 | **rank 0** |
| 과거 실패 regression | 37777 | 352×230 | 336×214 | 71,904 | rank 18 |

`149770`은 official recall set에 없으므로 이 이미지에서 proposal을 성공적으로 생성해도 최종
recall 곡선의 numerator/denominator에는 영향을 주지 않는다. 그러나 실제 generation job은
local 5,000장 전체를 처리하므로 이 이미지에서 크래시가 나면 전체 run이 중단된다. 따라서
**generation robustness smoke test로는 여전히 가장 중요한 worst-case**다.

4,096 points를 23,736 usable pixel에 배치하면 point당 약 5.8 pixel뿐이다. 따라서 3px global
dedup을 끝까지 유지하지 못해 exact-budget fallback이 일부 발동할 수 있다. fallback 발생은
자동 실패로 간주하지 않지만 다음을 반드시 같이 보고한다.

- query count = 4,096
- 모든 좌표 unique 및 in-bounds
- `final_shortfall=0`
- `exact_budget_fallback_count`
- Uniform과 WGSM의 fallback 비율
- 실제 SAM proposal 생성 완료 여부

### 8. 다음 실행과 primary/diagnostic 구분

1. 현재 corrected v2의 M=32 고정 B128~B4096 실행을 primary curve로 끝까지 보존한다.
2. B4096은 최소 usable-area 2장과 과거 실패 이미지 37777을 regression case로 확인한다.
3. primary curve가 완료되면 동일 50장과 budget에서 `M(B)=weighted_budget/2=B/8`을 별도
   diagnostic ablation으로 실행한다.
4. M-scaled 결과가 좋아도 primary 기본값을 대체하지 않는다. 이는 결과를 보고 M을 튜닝한
   것이 아니라 M=32 집중 메커니즘을 검증하는 사후 진단으로 표시한다.
5. 최종 보고는 prompt budget뿐 아니라 실제 threshold별 proposal count를 x축으로 사용한
   recall-vs-proposal-count curve를 함께 제시한다.

M-scaled 진단의 사전 지정 값은 다음과 같다.

| Total budget | Weighted budget | Primary M | Diagnostic M(B) |
|---:|---:|---:|---:|
| 128 | 32 | 32 | 16 |
| 256 | 64 | 32 | 32 |
| 512 | 128 | 32 | 64 |
| 1,024 | 256 | 32 | 128 |
| 4,096 | 1,024 | 32 | 512 |

실제 region 수가 요청 M보다 적을 수 있으므로 `max_active_regions`와 `actual_active_regions`를
구분해 저장한다.

### 9. 결과물

```text
WGSM/evaluate_minival_proposal_recall.py
WGSM/generate_minival_guided_amg_proposals.py
WGSM/budget_controller.py
WGSM/rerun_minival50_prompt_budget_curve_corrected.sh

SAM evaluation/minival_proposal_protocol/
├── production_uniform_amg_5000_v1/
│   ├── production_uniform_amg_5000_v1_part00000_custom_amg.summary.json
│   ├── recall/                 # annotation-area 보조 결과
│   └── recall_bbox_area/       # 사수 protocol 재현 결과
├── minival50_prompt_budget_curve_v1/
│   ├── B128, B256, B512, B1024/
│   ├── B4096/                 # 1장 partial + invariant failure
│   └── BUDGET_CURVE_FAILED.txt
└── minival50_prompt_budget_curve_v2_corrected/
    ├── B128/
    ├── B256/
    └── B512~B4096/            # 기록 시점 진행 중
```

---

## Phase 23B — Minival 50장 B4096 완료 및 M=512 용량 포화 진단

### 1. 확인하려는 질문

Phase 23A의 primary 설정인 `Hybrid-M32-raw-u0.75`는 total budget이 4,096으로 증가해도
weighted branch가 사용할 수 있는 active region을 32개로 고정한다. 명목상 weighted budget은
1,024개이므로 단순 평균으로는 region당 32개를 배정해야 한다.

그러나 실제 region candidate capacity가 quota보다 작으면 남은 weighted budget은 uniform branch로
재배분된다. 따라서 B4096에서 WGSM의 성능이 Uniform에 근접하는 원인이 다음 중 무엇인지 분리할
필요가 있었다.

1. **M=32 용량 포화 가설:** weighted 후보를 담을 region이 너무 적어 명목 weighted budget을
   실제로 사용하지 못한다.
2. **과집중 가설:** 같은 32개 region에 많은 query를 집중하므로 새로운 물체를 탐색하지 못한다.
3. **유용성 가설:** M을 늘려 더 많은 region에 weighted query를 배치하면 실제 class-agnostic
   proposal recall도 증가한다.

이를 위해 M=32를 결과를 보고 변경한 새 기본값으로 취급하지 않고, 사전 지정한 진단 설정
`Hybrid-M512-raw-u0.75`를 **B4096에서만** 실행했다. M=512는

$$
M(B) = \frac{\text{weighted budget}}{2}
     = \frac{1024}{2}
     = 512
$$

로 정해, active region당 평균 약 2개의 weighted query를 배정하려는 설정이다.

### 2. 통제 조건

M 이외의 조건은 primary B4096과 완전히 동일하게 고정했다.

| 항목 | 설정 |
|---|---|
| 평가 subset | 동일한 LVIS minival 50장 |
| GT 수 | 574개 |
| point-prompt budget | 이미지당 4,096개 |
| uniform fraction | 0.75 |
| nominal weighted/uniform budget | 1,024 / 3,072 |
| quality mode | `raw` |
| SAM checkpoint | `sam2.1_l.pt` |
| SAM generation | `custom_amg`, point prompt |
| SAM batch | `points_batch_size=64` |
| crop | `crop_n_layers=0` |
| SAM filters | `pred_iou_thresh=0.50`, `stability_thresh=0.75` |
| generator NMS | `gen_nms_thresh=0.70` |
| WGSM Postprocessor | 미적용 |
| VLM/CLIP | 미적용 |
| Recall hit 정의 | GT bbox와 proposal bbox의 IoU ≥ 0.50 |
| size bucket | GT **bbox area** 기준 |
| headline score threshold | 0.50 |

이 비교는 point selection과 M의 영향만 확인하는 class-agnostic proposal 실험이다. Phase 17의
VLM/CLIP category-conditioned AP/AR과 섞어서 해석하지 않는다.

### 3. Primary M=32 budget curve 최종 완료

corrected v2는 B128, B256, B512, B1024, B4096의 5개 budget을 모두 50장에 대해 완료했다.
`BUDGET_CURVE_COMPLETE.json`의 완료 시각은 2026-08-04 00:36:25 UTC이며, 모든 budget에서
DenseGrid, Uniform, WGSM-M32 결과가 존재한다.

특히 B4096의 입력 계약은 다음과 같이 통과했다.

- 방법별 50/50 이미지 완료
- 이미지당 query 4,096개
- query 좌표 4,096개 unique
- out-of-bounds 0개
- `final_shortfall=0`
- 과거 실패 이미지 `37777`도 완료
- M32 exact-budget fallback은 `37777`에서만 88개 발생

M32의 nominal weighted budget은 1,024였지만 실제 positive region quota 합은 이미지당
최소 263, 평균 **431.18**, 최대 547에 그쳤다. 따라서 평균 **592.82개**의 weighted budget이
uniform 쪽으로 재배분됐고, 실제 uniform budget은 평균 **3,664.82개**였다.

이 결과로 **M=32에서 high-budget weighted capacity saturation이 실제로 발생한다는 가설은
확정**됐다. 즉 기존 B4096 WGSM은 명목상 75:25 hybrid이지만, 실제 query 구성은 평균적으로
약 89.5% uniform, 10.5% weighted에 가까웠다.

### 4. M=512 실행 무결성과 allocation 변화

M512 진단도 50/50 이미지를 정상 완료했다.

- 총 input point: 204,800개 = 50 × 4,096
- 총 output proposal: 6,547개
- 누적 SAM 시간: 415.44초, 이미지당 약 8.31초
- 모든 이미지 query count 4,096
- 모든 이미지 unique query count 4,096
- out-of-bounds 0
- `final_shortfall=0`

| Allocation 지표 | M=32 primary | M=512 diagnostic | 해석 |
|---|---:|---:|---|
| 요청 max active regions | 32 | 512 | 진단 레버 |
| 실제 active regions, 평균 | 32.00 | **490.56** | 훨씬 넓은 region 탐색 |
| weighted quota 합, 평균 | 431.18 | **1,022.12** | nominal 1,024를 거의 모두 사용 |
| 실제 uniform budget, 평균 | 3,664.82 | **3,073.88** | 의도한 3,072에 근접 |
| exact fallback, 합계 | 88 | 307 | 둘 다 `final_shortfall=0` |

M512의 quota histogram은 quota 1이 4,616개, quota 2가 15,514개, quota 3이 3,260개로,
대부분의 활성 region이 1~3개 query를 받았다. 이는 “region당 약 2개”라는 설계 의도가 실제로
구현됐음을 뜻한다.

예외는 usable area가 작은 `image_id=37777`이었다. 이 이미지는 active region 157개,
weighted quota 930개, effective uniform budget 3,166개였고, 최종 4,096개 unique point를
채우기 위해 exact fallback 307개가 사용됐다. 그러나 좌표 uniqueness, in-bounds,
`final_shortfall=0` 계약은 모두 유지됐다.

따라서 **M512는 M32의 용량 포화 문제를 성공적으로 제거했다.** 다음 질문은 이 구조적 수정이
실제 Recall 개선으로 이어졌는가이다.

### 5. Headline 결과 — bbox-area, IoU≥0.50, SAM score≥0.50

| Method | Proposals | Proposals/image | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| **DenseGrid-B4096** | 6,599 | 131.98 | **67.60%** | **49.70%** | **88.62%** | **97.47%** |
| Uniform-B4096 | 6,467 | 129.34 | 64.98% | 46.65% | 85.63% | **97.47%** |
| **WGSM-M32-B4096** | 6,475 | 129.50 | **66.03%** | **47.87%** | **86.83%** | **97.47%** |
| WGSM-M512-B4096 | 6,547 | 130.94 | 65.51% | 47.56% | 86.23% | 96.20% |

M32는 Uniform과 proposal 수가 거의 같다(+8개)는 조건에서 다음 이득을 유지했다.

- Overall: **+1.05%p**
- Small: **+1.22%p**
- Medium: **+1.20%p**
- Large: 동률

반면 M512는 M32보다 proposal을 72개 더 생성했지만 다음처럼 낮아졌다.

- Overall: **−0.52%p**
- Small: **−0.30%p**
- Medium: **−0.60%p**
- Large: **−1.27%p**

즉 **“M=32 용량 포화가 존재한다”는 진단은 맞았지만, “포화를 제거하면 Recall이 개선된다”는
후속 가설은 이 50장 표본에서 반증됐다.** 더 많은 weighted region에 예산을 넓게 뿌리는 것과
유용한 object proposal을 만드는 것은 같은 문제가 아니다.

![B4096 M32/M512 bbox-area recall comparison](<SAM evaluation/minival_proposal_protocol/minival50_b4096_m512_diagnostic_v1/comparison_bbox_area/minival_proposal_recall_curve.png>)

### 6. GT 단위 paired 분석

평균 Recall 차이가 몇 개 이미지의 우연인지 확인하기 위해 동일한 574개 GT 각각에 대해 M32와
M512의 IoU≥0.50 hit 여부를 직접 짝지었다.

| Paired outcome | GT 수 |
|---|---:|
| M32와 M512 모두 hit | 362 |
| **M32만 hit** | **17** |
| M512만 hit | 14 |
| 둘 다 miss | 181 |
| 합계 | 574 |

따라서 M32는 379개, M512는 376개 GT를 회수했고 순차는 정확히 3개다. 이미지 단위로는
M512 승 4장, 동률 40장, M512 패 6장이었다. 결과 차이는 극소수 이미지의 대규모 붕괴가 아니라,
여러 이미지에서 작은 득실이 교환된 끝에 M32가 근소하게 앞선 형태다.

| Size | M32만 hit | M512만 hit | Shared hit | Both miss | 순차(M512−M32) |
|---|---:|---:|---:|---:|---:|
| Small, 328 GT | 14 | 13 | 143 | 158 | −1 |
| Medium, 167 GT | 2 | 1 | 143 | 21 | −1 |
| Large, 79 GT | 1 | 0 | 76 | 2 | −1 |

모든 size bucket에서 M512가 정확히 1개씩 순손실했다. 따라서 “M512가 small을 개선하지만
large를 희생했다”처럼 특정 size에만 국한된 설명은 이 결과와 맞지 않는다.

### 7. Score threshold별 보조 관찰

headline인 0.50에서는 M32가 우세하지만, 높은 score threshold에서는 두 방법의 순위가 일부
바뀐다.

- t=0.60: Overall 동률 63.76%; M512 Medium +1.20%p, Small −0.30%p
- t=0.80: M512 Overall 55.57% vs M32 55.05%, Small +1.22%p
- t=0.85: M512 Overall 49.13% vs M32 48.95%
- t=0.90: M512 Overall 40.07% vs M32 39.55%, Medium +2.40%p, Large −1.27%p

이는 M512가 단순히 모든 operating point에서 열등한 것은 아니며 proposal score 분포를
재배치했음을 시사한다. 다만 사수 protocol의 가장 포괄적인 headline operating point는
SAM 생성 floor와 같은 t=0.50이므로, 현재 기본 결론은 M32 우세로 유지한다. 높은 threshold
역전은 후속 calibration 분석용 보조 결과이지 M512 채택 근거가 아니다.

### 8. 해석과 설계 결정

이번 진단으로 얻은 가장 중요한 교훈은 다음과 같다.

1. **구조 진단은 성공했다.** M32는 B4096에서 nominal weighted budget 1,024개 중 평균
   431개만 실제 region quota로 사용한다.
2. **단순 확장은 해결책이 아니었다.** M512는 평균 1,022개를 weighted branch에서 실제로
   사용했지만 t=0.50 Recall은 M32보다 낮았다.
3. **M32의 재배분은 일종의 regularization일 수 있다.** capacity가 부족한 weighted 예산을
   uniform으로 되돌리는 현재 동작이 과도한 구조 집중을 막고 넓은 공간 coverage를 보존했을
   가능성이 있다.
4. **weighted quantity보다 weighted precision이 다음 병목이다.** 더 많은 region을 활성화하기
   전에 새 region의 후보가 uniform point를 대체할 만큼 유용한지 판단하는 admission rule 또는
   confidence calibration이 필요하다.
5. **DenseGrid가 이 50장 pilot의 최상위다.** M512 튜닝을 계속하기보다 DenseGrid가 M32보다
   Overall +1.57%p, Small +1.83%p 앞서는 원인을 paired GT/provenance로 조사하는 편이 더 높은
   우선순위다.

따라서 당장은 M512를 기본 설정으로 채택하지 않고, M32를 primary curve로 유지한다. M=64/128
중간값 sweep은 가능한 후속 ablation이지만, 결과를 보고 M을 계속 조정하는 인상을 피하기 위해
시간이 촉박한 현재의 최우선 실험으로 두지 않는다. 다음 우선순위는 동일 50장에서
DenseGrid-only, M32-only GT를 추적해 WGSM의 weighted query가 실제로 이득/손실을 만드는 조건을
분석하는 것이다. 그 뒤에만 region admission 또는 adaptive M을 사전 정의해 재검증한다.

### 9. 결과물

```text
WGSM/run_minival50_b4096_m512_diagnostic.sh
WGSM/evaluate_budget_controller_with_sam.py

SAM evaluation/minival_proposal_protocol/
├── minival50_prompt_budget_curve_v2_corrected/
│   ├── B128, B256, B512, B1024, B4096/
│   ├── combined_recall/
│   └── BUDGET_CURVE_COMPLETE.json
└── minival50_b4096_m512_diagnostic_v1/
    ├── m512_allocation_diagnostics.json
    ├── recall_bbox_area/
    ├── comparison_bbox_area/
    └── M512_DIAGNOSTIC_COMPLETE.json
```

대용량 raw JSONL은 재현을 위해 로컬에 보존하되 Git에는 올리지 않는다. Git에는 실행 코드,
완료 마커, summary, compact CSV/JSON, 비교 curve와 본 문서만 포함한다.

---

## Phase 23C — Minival 500장 확장과 mid-budget adaptive-M 진단

### 1. 확인하려는 질문

이번 단계는 서로 다른 두 질문을 분리해 검증했다.

1. **50장 pilot의 B4096 결과가 500장에서도 유지되는가?** 50장에서는
   `Hybrid-M32-raw-u0.75`가 Uniform보다 높았지만 DenseGrid보다 낮았다. 표본을 10배 늘려
   Production-AMG와 직접 비교해 이 경향의 안정성을 확인했다.
2. **B512/B1024에서 WGSM이 Uniform보다 낮았던 원인이 M=32의 active-region 집중인가?**
   B4096/M512는 원래 WGSM이 Uniform을 이기던 지점에서 실행되어 원인 진단력이 약했다.
   따라서 실제 격차가 있던 B512와 B1024에서

   $$
   M(B)=\frac{\text{weighted budget}}{2}=\frac{0.25B}{2}=\frac{B}{8}
   $$

   을 적용해 각각 M=64, M=128을 진단 설정으로 실행했다.

M=32는 사전 고정된 primary 결과로 유지하고, M-scaled는 결과를 개선하기 위한 새 기본값이 아니라
**mid-budget regression의 원인을 확인하기 위한 진단 ablation**으로만 취급한다.

### 2. Minival 500장 평가 집합 정합성 복구

proposal 생성은 로컬 COCO val2017 manifest에서 500장을 정상 완료했지만, 그중 14장은 official
LVIS minival 4,809-image GT universe에 없었다. 이는 생성 실패가 아니라 서로 다른 image universe를
혼합한 평가 선택 오류다.

- 생성 완료: 500/500 이미지, 2,048,000 point prompt
- WGSM raw proposal: 53,403개
- official GT에 존재하는 paired image: 486장
- paired GT bbox: 5,257개
- official GT 밖 이미지: 14장

평가기는 기본적으로 이 불일치를 hard error로 유지하되,
`--selection-missing-gt-policy drop`을 명시했을 때만 교집합 평가를 허용하도록 보강했다. 최종 비교는
양쪽 방법 모두 동일한 official 486장만 사용했고, 500장 생성 결과 자체는 삭제하지 않았다.

### 3. Minival 500장 B4096 결과

조건은 bbox-area size bucket, class-agnostic bbox IoU≥0.50, SAM score≥0.50이며 VLM, CLIP,
WGSM postprocess는 사용하지 않았다.

| Method | Paired proposals | Proposals/image | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| **Production-AMG** | **53,930** | 110.97 | **65.02%** | **40.67%** | **84.50%** | **95.08%** |
| WGSM-M32-B4096 | 52,133 | 107.27 | 64.07% | 39.54% | 83.49% | 94.68% |

WGSM은 동일 486장에서 Production보다 proposal을 1,797개 적게 사용했지만 다음 차이를 보였다.

- Overall: −0.95%p
- Small: −1.13%p
- Medium: −1.01%p
- Large: −0.40%p

따라서 **고정 score threshold 0.50의 500장 결과에서는 Production-AMG가 우세**하다. 다만 proposal
수가 3.33% 적기 때문에 이 표만으로 proposal efficiency까지 단정하지 않는다. 정확한 동일 proposal
수 또는 Recall-vs-count 곡선이 별도로 필요하다.

Production 원본은 전체 5,000장/586,207 proposal이며, 위 53,930개는 그중 동일 486장에 해당하는
proposal만 집계한 값이다. WGSM의 500장 전체 생성 proposal은 53,403개이고, official 486장에 속한
것은 52,133개다. 이 세 숫자를 혼동하지 않는다.

![Minival 500 B4096 recall curve](<SAM evaluation/minival_proposal_protocol/minival500_b4096_m32_v1/recall_bbox_area/minival_proposal_recall_curve.png>)

### 4. M-scaled 실행 계약

두 진단 모두 기존 primary와 동일한 50장/574 GT, frozen SAM 및 evaluator 설정을 사용했다.

| Budget | Primary | Diagnostic | Weighted / Uniform | 실제 active regions | Query 계약 |
|---:|---:|---:|---:|---:|---|
| 512 | M=32 | **M=64** | 128 / 384 | 64/64, 모든 이미지 | 512 unique, OOB 0, shortfall 0 |
| 1,024 | M=32 | **M=128** | 256 / 768 | 128/128, 모든 이미지 | 1,024 unique, OOB 0, shortfall 0 |

- B512/M64: positive-quota region 64, weighted quota 합 128, exact fallback 0
- B1024/M128: positive-quota region 128, weighted quota 합 256, exact fallback 0
- quota는 양쪽 모두 대부분 region당 2개였으며, 의도한 “평균 2 weighted query/region” 구조가
  실제로 구현됐다.

예약 스크립트가 한 차례 중복 기동되어 B512는 85행, B1024는 100행이 기록됐다. image ID별 중복
payload를 비교한 결과 `sam_sec`를 제외한 query, proposal, bbox, score, diagnostic이 완전히 동일했다.
따라서 임의 선택으로 덮지 않고, 과학적 payload가 같은 경우에만 첫 record를 유지하는 검증형
dedup으로 정확히 50행을 복구했다. 이 운영 오류는 결과값을 바꾸지 않았으며 raw 파일과 복구 로그는
로컬에만 보존한다.

### 5. Score threshold 0.50 결과

#### B512

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| **Uniform-B512** | 3,306 | **51.92%** | **28.05%** | 77.84% | 96.20% |
| WGSM-M32-B512 | 3,282 | 49.65% | 23.78% | **78.44%** | 96.20% |
| WGSM-M64-B512 | 3,336 | 49.48% | 24.39% | 76.05% | **97.47%** |

M64는 M32 대비 Small +0.61%p와 Large +1.27%p를 얻었지만 Overall −0.17%p, Medium
−2.40%p였다. Uniform보다 proposal을 30개 더 쓰면서 Overall −2.44%p, Small −3.66%p이므로,
**B512 regression은 active-region 수를 64로 늘리는 것만으로 해결되지 않았다.**

#### B1024

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| **Uniform-B1024** | 4,324 | **59.58%** | **38.72%** | 83.23% | 96.20% |
| WGSM-M32-B1024 | 4,339 | 57.67% | 35.06% | 83.83% | 96.20% |
| WGSM-M128-B1024 | 4,407 | 58.89% | 36.59% | **85.03%** | 96.20% |

M128은 M32 대비 Overall +1.22%p, Small +1.52%p, Medium +1.20%p를 회복했다. M32와
Uniform의 Overall 격차 1.92%p 중 약 64%, Small 격차 3.66%p 중 약 42%를 회복했고 Medium은
Uniform보다 +1.80%p 높았다. 그러나 더 많은 proposal을 사용하고도 Overall과 Small은 Uniform에
각각 −0.70%p, −2.13%p로 남았다.

따라서 **active-region 집중은 B1024 regression의 일부 원인이지만 유일한 원인은 아니다.**

### 6. 동일 proposal 수 비교 — 최종 효율 판정

동일 score threshold에서는 방법별 proposal 수가 다르므로, 각 방법에서 score≥0.50 proposal을
전역 score 내림차순으로 정렬하고 같은 K만 남기는 deterministic global Top-K 비교를 추가했다.
동점은 `(score desc, image_id, source order)`로 고정했다.

#### B512, 공통 K=3,282

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| **Uniform-B512** | **51.92%** | **28.05%** | 77.84% | 96.20% |
| WGSM-M32-B512 | 49.65% | 23.78% | **78.44%** | 96.20% |
| WGSM-M64-B512 | 49.30% | 24.39% | 75.45% | **97.47%** |

K=1,000~3,282 전 구간에서 Uniform이 Overall과 Small의 최상위였다. M64는 M32보다 일부
Small/Large hit를 바꾸지만 B512의 proposal-efficiency 문제를 해결하지 못했다.

#### B1024

| K | Uniform Overall / Small | M32 Overall / Small | M128 Overall / Small | 해석 |
|---:|---:|---:|---:|---|
| 1,000 | 29.79 / 7.62 | 28.75 / 7.01 | 29.09 / 7.62 | Uniform 근소 우세 |
| **2,000** | 43.90 / 20.12 | 44.08 / 21.34 | **45.64 / 23.17** | **M128 우세** |
| 3,000 | 53.66 / 32.32 | 52.44 / 31.10 | 53.66 / **32.62** | Overall 동률, M128 Small +0.30%p |
| 4,000 | **58.71 / 37.80** | 57.14 / 34.76 | 57.67 / 35.67 | Uniform 재역전 |
| 4,324 | **59.58 / 38.72** | 57.67 / 35.06 | 58.54 / 36.28 | Uniform 우세 |

가장 중요한 새 결과는 K=2,000이다. M128은 동일 proposal 수에서 Uniform보다 Overall
**+1.74%p**, Small **+3.05%p** 높았다. 따라서 M128의 이득은 단순히 proposal을 더 많이 만든
결과가 아니며, **중간 score 구간까지는 유효 proposal을 더 앞쪽에 배치하는 ranking/selection
효율 개선**이 존재한다.

그러나 K가 4,000 이상이면 Uniform이 다시 앞선다. 즉 M128은 전체 recall ceiling을 높인 것이
아니라, 제한된 downstream proposal budget에서 더 유용한 후보가 일찍 나오도록 score 분포를
재배치한 것으로 해석한다.

![B512 matched-count recall](<SAM evaluation/minival_proposal_protocol/minival50_midbudget_mscaled_diagnostic_v1/B512/matched_count_bbox_area/minival_proposal_recall_at_matched_count.png>)

![B1024 matched-count recall](<SAM evaluation/minival_proposal_protocol/minival50_midbudget_mscaled_diagnostic_v1/B1024/matched_count_bbox_area/minival_proposal_recall_at_matched_count.png>)

### 7. 결론과 다음 실험 결정

1. 500장 B4096 headline에서는 Production-AMG가 WGSM-M32보다 Overall/Small 모두 약 1%p 높다.
2. B512에서는 M64 확장이 실패했으므로 고정 M 집중만으로 regression을 설명할 수 없다.
3. B1024에서는 M128이 M32 손실의 상당 부분을 회복한다. active-region 집중은 부분 원인이다.
4. 동일 K=2,000에서는 M128이 Uniform보다 Overall +1.74%p, Small +3.05%p 높다. 이는
   proposal-limited operating point에서 유효한 효율 신호다.
5. 높은 K에서는 Uniform이 재역전하므로, 다음 알고리즘 개선은 M을 계속 키우기보다
   **weighted candidate admission/score calibration**으로 후반부의 낮은 품질 후보가 uniform
   coverage를 대체하지 않도록 하는 방향이 적절하다.

가장 우선할 후속 실험은 새 GPU 추론이 아니라 기존 50장 결과에서 K=2,000의
Uniform-only/WGSM-only GT를 query provenance와 조인하는 분석이다. 그 결과로 weighted 후보의
어떤 stage/region 특성이 실제 Small hit 증가와 high-K 손실을 만드는지 확정한 뒤 admission rule을
사전 정의한다. 전체 4,809장/5,000장 실행은 이 규칙을 동결한 이후 최종 검증으로 남긴다.

### 8. 결과물

```text
WGSM/evaluate_minival_proposal_recall.py
WGSM/evaluate_minival_proposal_recall_at_count.py
WGSM/evaluate_budget_controller_with_sam.py
WGSM/queue_midbudget_mscaled_after_minival500.sh
WGSM/recover_minival500_evaluation_and_resume_queue.sh

SAM evaluation/minival_proposal_protocol/
├── minival500_b4096_m32_v1/
│   ├── minival500_b4096_m32_v1_part00000_custom_amg.summary.json
│   ├── recall_bbox_area/
│   └── MINIVAL500_M32_COMPLETE.txt
└── minival50_midbudget_mscaled_diagnostic_v1/
    ├── B512/allocation_diagnostics.json
    ├── B512/comparison_bbox_area/
    ├── B512/matched_count_bbox_area/
    ├── B1024/allocation_diagnostics.json
    ├── B1024/comparison_bbox_area/
    ├── B1024/matched_count_bbox_area/
    └── MIDBUDGET_MSCALED_COMPLETE.json
```

대용량 proposal JSONL과 queue/recovery 로그는 재현용으로 로컬에만 보존하고 Git에는 포함하지 않는다.

---

## Phase 23D — B512 `custom_amg` 대 direct `point_prompt` mode ablation

### 1. 확인하려는 질문

Phase 23A~C의 minival 결과는 WGSM point를 Ultralytics automatic-mask-generation의
`point_grids`로 주입한 `custom_amg` 경로에서 생성됐다. 이 경로는 direct point prompt와 달리
confidence, stability 및 internal NMS를 거친다. WGSM은 유망 영역에 point를 밀집시키므로, 서로
겹치는 proposal이 AMG 내부에서 더 많이 제거되어 Uniform보다 불리할 수 있다는 가설을 검증했다.

단순히 WGSM의 두 mode만 비교하면 mode 자체의 recall/출력 수 차이와 WGSM-specific penalty를
분리할 수 없다. 따라서 동일 50장, 동일 B512 query를 사용한 2×2 설계를 사용했다.

| Point allocation | AMG grid injection | Direct point prompt |
|---|---|---|
| Uniform | `Uniform-custom` | `Uniform-point` |
| WGSM-M32-raw-u0.75 | `WGSM-custom` | `WGSM-point` |

Primary 판정은 각 mode 내부의

$$
\Delta_{mode}=R(\mathrm{WGSM}_{mode})-R(\mathrm{Uniform}_{mode})
$$

이며, mode interaction은 $\Delta_{point}-\Delta_{custom}$으로 계산했다.

### 2. 실행 경로 차이

`custom_amg`는 custom point grid를 automatic generation 경로에 전달하며 다음 내부 설정을 쓴다.

- `conf_thres=0.50`
- `stability_score_thresh=0.75`
- `crop_nms_thresh=0.70`
- `crop_n_layers=0`

`point_prompt`는 `model.predict(points=..., conf=0.0)`을 직접 호출하고 입력 point당 mask 하나를
반환한다. AMG stability/NMS는 적용되지 않으며 score threshold는 저장 후 evaluator에서 적용한다.
따라서 이번 실험은 **generation path 전체의 ablation**이고 NMS 하나만의 단독 ablation은 아니다.

### 3. OOM 발견과 수정

초기 실행에서는 `--points-batch-size=64`가 `point_prompt` 경로에 wiring되지 않아 512점을 한 번에
mask decoder로 보냈다. 첫 이미지의 두 variant는 완료됐지만 CUDA reserved workspace가 누적되어
두 번째 이미지에서 추가 4 GiB 할당에 실패했다.

수정 후에는 point를 64개씩 chunk하고 각 batch 결과의 box/score 계약을 검증한 뒤 연결한다.
CPU로 결과를 옮긴 후 사용하지 않는 CUDA cache도 반환한다. 최초 1장 결과는 single-batch와
chunked 결과를 혼합하지 않도록 `--overwrite`로 삭제하고 50장을 처음부터 재실행했다.

최종 실행 계약은 모두 통과했다.

- 두 variant 모두 50/50 이미지
- 이미지당 input point 512
- 이미지당 output proposal 512
- 총 25,600 point/proposal per variant
- query provenance 512개/이미지
- custom-AMG 실행과 point-prompt 실행의 `(x,y,source,stage,region_id)` mismatch: **0/50**
- 평균 SAM 시간: WGSM 1.506초/이미지, Uniform 1.496초/이미지

따라서 mode 이외의 point allocation 차이는 없다.

### 4. Score threshold 0.50 결과

평가는 동일 50장/574 GT, bbox-area size bucket, class-agnostic bbox IoU≥0.50으로 수행했다.

| Method | Retained proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| **Uniform-custom** | 3,306 | **51.92%** | 28.05% | 77.84% | 96.20% |
| WGSM-custom | 3,282 | 49.65% | 23.78% | **78.44%** | 96.20% |
| **Uniform-point** | 23,616 | **54.36%** | **30.18%** | **82.63%** | 94.94% |
| WGSM-point | 23,418 | 52.44% | 29.88% | 76.65% | 94.94% |

WGSM−Uniform 차이는 다음과 같다.

| Mode | Overall gap | Small gap | Medium gap | Large gap |
|---|---:|---:|---:|---:|
| custom AMG | −2.26%p | **−4.27%p** | +0.60%p | 0.00%p |
| direct point | −1.92%p | **−0.30%p** | −5.99%p | 0.00%p |
| interaction, point−custom | +0.35%p | **+3.96%p** | −6.59%p | 0.00%p |

가장 중요한 결과는 두 가지다.

1. **AMG 경로가 WGSM의 Small 손실을 크게 증폭한다.** 동일 point에서 direct mode로 바꾸면
   Small 격차가 −4.27%p에서 −0.30%p로 거의 사라진다. 따라서 custom AMG와 WGSM의 밀집
   sampling 사이에 size-dependent incompatibility가 있다는 가설은 지지된다.
2. **그러나 AMG/NMS가 Overall 열세의 전부는 아니다.** direct point에서도 WGSM은 Overall
   −1.92%p이며 특히 Medium −5.99%p다. “NMS만 제거하면 WGSM이 Uniform을 이긴다”는 강한
   가설은 반증됐다.

높은 score threshold에서는 양상이 달라진다. t=0.90에서 direct point WGSM은 Uniform보다
Overall +0.70%p, Small +0.91%p 높고 proposal 수도 11,764 vs 12,496으로 적다. 이는 WGSM이
모든 operating point에서 열등한 것이 아니라, score calibration과 retained proposal 구간에 따라
우세 구간이 존재함을 뜻한다.

### 5. 동일 proposal 수 결과와 score-ranking 함정

score≥0.50 집합을 전역 score 순으로 잘라 동일 K를 비교하면 custom mode에서는 Uniform이 우세하지만
direct point mode에서는 WGSM이 우세했다.

| K | custom: WGSM−Uniform Overall | point: WGSM−Uniform Overall |
|---:|---:|---:|
| 1,000 | −2.96%p | +0.35%p |
| 2,000 | −0.70%p | +1.74%p |
| 3,000 | −1.74%p | +2.09%p |
| 3,282 | −2.26%p | **+2.61%p** |

그러나 direct point의 top-K를 Small-object 효율 결과로 해석해서는 안 된다. 두 방법 모두
K≤3,282에서 Small recall이 0%였다. top-3,282 proposal의 94% 이상이 이미지 면적 10%를 넘는
큰 mask였으며, SAM score가 큰 mask를 우선하는 경향이 강했다.

WGSM-point의 top-3,282 구성도 uniform 2,879개, weighted 391개, backfill 12개였다. 전체 query의
weighted 비율은 약 25%지만 top-score 집합에서는 약 12%만 남았다. 즉 raw SAM score ranking은
WGSM의 weighted small-object 후보를 후순위로 밀어내며, global Top-K만으로 small-object proposal
효율을 평가하면 잘못된 결론을 낼 수 있다.

![B512 mode-ablation threshold curve](<SAM evaluation/minival_proposal_protocol/minival50_mode_ablation_b512_v1/comparison_bbox_area/minival_proposal_recall_curve.png>)

![B512 mode-ablation matched-count curve](<SAM evaluation/minival_proposal_protocol/minival50_mode_ablation_b512_v1/comparison_bbox_area/matched_count/minival_proposal_recall_at_matched_count.png>)

### 6. 결론과 다음 우선순위

이번 실험으로 기존 direct point-prompt 파이프라인과 새 custom-AMG 결과의 차이를 일부 설명할 수
있게 됐다.

- custom AMG는 proposal 수를 약 23.5k에서 3.3k로 크게 줄이면서도 대부분의 recall을 보존해
  proposal 효율 자체는 높다.
- 하지만 그 압축 과정은 WGSM의 Small coverage를 Uniform보다 더 크게 손상한다.
- direct point prompt에서는 Small 격차가 거의 사라지지만 Overall/Medium 우세는 아직 회복되지
  않는다.
- raw direct point 결과는 중복 proposal이 매우 많고 기존 검증 파이프라인의 `postprocess.py`를
  아직 거치지 않았다. 따라서 과거 Phase 5~14와 완전히 같은 실행 경로를 재현한 결과는 아니다.

다음 최우선 실험은 direct point prompt의 512 masks를 이미지 단위 메모리에서만 유지하면서
Uniform과 WGSM에 동일한 `Postprocessor(PostprocessConfig)`를 적용하고, filtered masks를 bbox로
변환해 저장하는 streaming 평가다. raw 대 postprocess 결과를 함께 저장하면 다음을 분리할 수 있다.

1. point allocation 자체의 recall 차이
2. duplicate/quality/size postprocess의 상대적 영향
3. postprocess 후 동일 proposal 수에서의 실제 Small recall 효율

그 결과 전에는 B128 low-budget story를 headline으로 확정하지 않고, custom-AMG NMS 단독 튜닝도
후순위로 둔다.

---

## Phase 23E — 성능 저하 원인 후보 중 낮은 정보가치 실험 묶음: NMS와 generation filter

### 1. 기록 누락 감사와 분류 원칙

Phase 23D 이후 생성된 결과 디렉터리와 본 문서를 대조했다. 아직 기록되지 않은 실험은 다음처럼
분류했다.

| 분류 | 실험 | 기록 방식 |
|---|---|---|
| 강한 원인 증거 | 실제 LVIS segmentation 기반 query geometry audit | Phase 23F에서 상세 기록 |
| 직접 개입 | H2 비활성화 | Phase 23G에서 상세 기록 |
| 정책 탐색 | uniform fraction u0.75/u0.875/u0.9375 | Phase 23G에서 상세 기록 |
| 통계·공정성 | paired bootstrap, common Top-K, uniform lattice audit | Phase 23G에서 상세 기록 |
| 확인 실험 | pilot과 분리된 500장 u0.875 confirmatory run | Phase 23H에 사전 계획만 기록; 완료 전 결과 해석 금지 |
| 낮은 정보가치 음성 결과 | 잘못 연결된 crop-NMS sweep, 올바른 within-crop IoU sweep, confidence/stability sweep | 본 절에 함께 요약 |
| 불완전 실행 | `full_minival_b4096_m32_v1` 5,000장 시도 | 8/5,000장에서 중단되었으므로 성능 결과로 사용하지 않음 |

여기서 “낮은 정보가치”는 실행이 잘못됐다는 뜻이 아니다. **해당 레버가 proposal 수를 바꾸더라도
Uniform–WGSM 성능 격차의 방향을 설명하거나 해소하지 못했다**는 뜻이다. 같은 결론을 주는 실험을
각각 길게 나열하면 핵심 원인이 흐려지므로 세 실험을 하나의 음성 결과 묶음으로 정리한다.

### 2. 고정 평가 조건

- LVIS minival 50장 pilot, 574 GT
- B512, `custom_amg`
- `UniformOnly-128` 대 `Hybrid-M32-raw-u0.75`
- class-agnostic bbox Recall@0.50
- evaluator operating point: 저장 proposal score `>= 0.50`
- baseline: Uniform 3,306 proposals, Overall 51.92%, Small 28.05%; WGSM 3,282 proposals,
  Overall 49.65%, Small 23.78%

### 3. 세 가지 음성 결과

| 원인 가설 / 조작 | proposal 변화 | Recall@0.50 변화 | 판정 |
|---|---:|---:|---|
| `gen_nms_thresh` 0.70→0.85/0.95/1.00 | 전혀 없음: Uniform 3,306, WGSM 3,282 고정 | 소수점까지 baseline과 동일 | `crop_nms_thresh`를 바꾼 실험. `crop_n_layers=0`에서 문제의 within-crop NMS 레버가 아니었음 |
| 실제 within-crop `predictor.args.iou` 0.70→0.85/0.95/1.00 | Uniform 4,153→5,824→28,246; WGSM 4,217→5,886→27,890로 폭증 | WGSM Small 23.78→24.09%, Uniform 28.05→28.35%로 거의 정체 | NMS는 proposal 압축에는 강하게 작동하지만 격차의 주원인은 아님 |
| confidence/stability 0.30/0.50→0.10/0.25→0/0 | Uniform 3,679→3,852→4,055; WGSM 3,673→3,840→4,027 | evaluator t=0.50에서 두 방법 모두 baseline과 완전히 동일 | 낮은 score proposal만 추가됨. WGSM 특이적 손실을 설명하지 못함 |

within-crop IoU=1.00에서 proposal 수가 약 8.5배 늘어났는데도 WGSM Small recall은 23.78%에서
24.09%로 0.31%p만 회복했다. 따라서 “겹치는 WGSM mask가 NMS에서 제거되어 Small recall이
낮다”는 단일 원인 설명은 기각한다. NMS는 계산량과 proposal count를 결정하는 중요한 압축기지만,
**없던 object coverage를 만들어 주지는 못했다.**

confidence/stability를 완전히 해제한 경우도 동일하다. 저장 proposal 수는 늘었지만 evaluator가 쓰는
score>=0.50 proposal 집합과 hit GT는 바뀌지 않았다. 이는 generation filter가 공통 absolute bottleneck일
수는 있어도, 현재 operating point에서 WGSM−Uniform 격차를 만드는 differential bottleneck은 아님을
뜻한다.

### 4. 결론

다음 가설들은 후속 우선순위에서 내린다.

- crop/inter-crop NMS threshold 단독 튜닝
- within-crop NMS를 느슨하게 만드는 방식
- confidence/stability threshold 단독 튜닝

세 레버 모두 proposal 수는 바꾸지만 새로운 GT coverage를 거의 만들지 못했다. 이후 분석은
**point가 실제 객체 내부로 들어가는가, 어느 stage가 새로운 GT를 커버하는가, 제한된 weighted
budget이 uniform coverage를 대체할 가치가 있는가**로 이동한다.

재현 경로:

- `SAM evaluation/minival_proposal_protocol/minival50_b512_custom_nms_ablation_v1/`
- `SAM evaluation/minival_proposal_protocol/minival50_b512_within_crop_iou_ablation_v1/`
- `SAM evaluation/minival_proposal_protocol/minival50_b512_confidence_stability_ablation_v1/`

---

## Phase 23F — 실제 LVIS segmentation 기반 query geometry audit

### 1. 확인하려는 질문

Phase 23E에서 SAM 내부 filter/NMS만 완화해도 recall이 회복되지 않았다. 따라서 다음 질문을 직접
측정했다.

1. query가 실제 객체 segmentation 안쪽에 있을수록 유효 proposal을 만들 확률이 높아지는가?
2. H1/H2/H3는 Small GT에 대해 같은 효율을 보이는가?
3. weighted branch가 Uniform이 놓친 새로운 GT를 커버하는가, 아니면 이미 커버된 GT에 중복
   query를 쌓는가?

여기서 query hit는 해당 query가 만든 proposal이 score>=0.50이고 어떤 GT와 bbox IoU>=0.50이면
성공으로 정의했다. 경계 거리는 GT bbox가 아니라 **decoded LVIS segmentation union**의 signed
distance를 사용했다. 음수는 객체 밖, 양수는 객체 안이다.

### 2. v1 측정 오류와 v2 교정

초기 v1 audit은 “segmentation boundary”라고 표기했지만 실제 계산에는 채워진 GT bbox rectangle을
사용했다. bbox 내부는 배경과 다른 객체를 많이 포함하므로 boundary distance의 의미가 달라진다.
이 수치는 최종 근거에서 제외했다.

v2는 official 4,809-image minival bbox 집합을 기준으로 평가 이미지를 고정하고, project local LVIS
annotation의 동일 annotation id와 조인하여 polygon/RLE segmentation을 decode했다. 즉 v2의
`boundary_source=official_lvis_segmentation_union`만 해석에 사용한다.

### 3. 핵심 결과: 실제 객체 안쪽으로 들어갈수록 query hit가 급증

| True segmentation boundary distance | n | Query hit rate | Mean SAM score |
|---|---:|---:|---:|
| `< -20 px` 깊은 배경 | 3,984 | 2.89% | 0.7961 |
| `-20 ~ -5 px` 경계 근처 배경 | 651 | 5.38% | 0.7450 |
| `-5 ~ 0 px` 경계 바로 바깥 | 367 | 31.61% | 0.6780 |
| `0 ~ 5 px` 경계 바로 안쪽 | 328 | 65.24% | 0.7786 |
| `5 ~ 20 px` 적당한 내부 | 430 | **72.56%** | 0.8384 |
| `> 20 px` 깊은 내부 | 570 | 58.77% | 0.8311 |

가장 큰 변화는 경계를 통과할 때 나타난다. `-5~0 px`의 31.61%에서 `0~5 px`의 65.24%로
33.63%p 상승한다. Small GT만 따로 봐도 경향은 유지된다.

- 깊은 배경: 0.00%
- `-20~-5 px`: 0.82%
- `-5~0 px`: 26.67%
- `0~5 px`: 52.50%
- `5~20 px`: **67.74%**

따라서 단순히 “wavelet point의 SAM confidence가 낮다”보다 더 직접적인 병목은 **point가 실제
물체 내부, 특히 경계에서 몇 픽셀 안쪽으로 들어가느냐**다. 이 관계는 score와 독립적으로 강한
dose-response를 보인다.

![True-segmentation query geometry audit](<SAM evaluation/minival_proposal_protocol/minival50_query_gt_geometry_audit_v2_segmentation/query_gt_geometry_audit_key_findings.png>)

### 4. Stage별 Small-GT query 효율

| Query source/stage | n | Small-GT hit rate |
|---|---:|---:|
| Uniform | 2,548 | 8.48% |
| WGSM-uniform | 1,944 | 7.66% |
| **WGSM-H1** | 112 | **27.68%** |
| **WGSM-H2** | 44 | **0.00%** |
| WGSM-H3 | 448 | 13.62% |

이 결과는 “weighted query 전체가 나쁘다”는 해석을 반박한다. H1은 Uniform 대비 query당 hit
효율이 3배 이상이고 H3도 높다. 반면 H2는 Small 표본 44개에서 한 건도 hit하지 못했다.
H2 내부에서도 `q_minus` 15개와 `q_plus` 29개가 모두 0%였으므로 한쪽 방향만의 문제가 아니다.

H3에서는 representative가 Small 18.97%(174개), tight가 10.26%(273개)였다. H3 자체를 제거하기보다
representative/tight의 geometry와 중복을 분리해 다루는 편이 합리적이다.

### 5. Unique coverage와 opportunity cost

| Method | Unique GT coverage | Unique Small GT coverage | Weighted-only new GT | Weighted-only new Small GT |
|---|---:|---:|---:|---:|
| Uniform | 314/574 | 140/380 | — | — |
| WGSM | 300/574 | 127/380 | 27 | 25 |

weighted branch는 실제로 Uniform이 놓친 Small GT 25개를 새로 찾는다. 즉 wavelet signal은 완전히
무가치하지 않다. 그러나 Hybrid는 그 대가로 uniform point 128개를 weighted point로 교체하며,
잃은 coverage가 새로 얻은 coverage보다 커 전체 unique coverage가 감소한다. 현재 병목은
“weighted point가 전부 실패”가 아니라 다음 두 현상의 합이다.

1. H1/H3 일부는 강한 신규 신호를 제공한다.
2. H2와 중복 weighted query가 한정된 budget에서 uniform coverage를 과도하게 대체한다.

### 6. 설계 결정

이 audit은 다음 개입의 근거를 제공한다.

- H2 제거 또는 H2 budget 축소를 직접 개입으로 시험한다.
- weighted 비율을 25%보다 낮춰 uniform coverage의 opportunity cost를 줄인다.
- 향후 geometry 변경 시 H1/H3를 일괄 이동하지 않고 stage별로 분리한다.
- interiorization은 유망하지만 50장 GT를 보고 튜닝한 뒤 같은 표본으로 성능을 주장하지 않는다.

재현 경로:

- `SAM evaluation/minival_proposal_protocol/minival50_query_gt_geometry_audit_v2_segmentation/`
- 분석: `evaluate_minival_query_gt_geometry_audit.py`
- 그림: `visualize_minival_query_gt_geometry_audit.py`

---

## Phase 23G — H2 제거 개입, uniform-fraction refinement, 통계·공정성 감사

### 1. 실험 목적

Phase 23F에서 나온 두 원인 가설을 최소 변경으로 검증했다.

1. H2 Small hit=0%이므로 H2를 제거하면 전체 recall이 회복되는가?
2. weighted branch가 신규 Small GT를 찾더라도 uniform coverage를 너무 많이 대체하므로,
   uniform fraction을 0.75보다 높이면 균형이 회복되는가?

모든 실험은 동일 50장, B512, custom AMG, score>=0.50, bbox IoU>=0.50 조건이다.

### 2. H2Off 직접 개입 결과

`disabled_stages=("H2",)`를 variant에 추가하고 allocation 이전에 H2 candidate만 제거했다. 결과
query provenance에서 H2=0, 이미지당 512 point, `final_shortfall=0`을 확인했다.

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform B512 | 3,306 | **51.92%** | **28.05%** | 77.84% | 96.20% |
| Original u0.75 | 3,282 | 49.65% | 23.78% | **78.44%** | 96.20% |
| H2Off u0.75 | 3,306 | 49.48% | 24.09% | 77.25% | 96.20% |

H2Off는 Small을 +0.31%p만 회복했고 Overall은 오히려 −0.17%p였다. 이는 H2가 query당 효율이
낮다는 진단과 모순되지 않는다. H2를 제거해도 동일 25% weighted budget은 다른 weighted query나
backfill로 채워지므로 **H2의 opportunity cost가 자동으로 uniform coverage로 반환되지 않기 때문**이다.
따라서 H2Off 단독은 채택하지 않는다.

### 3. Uniform fraction refinement 결과

| Policy | Uniform / weighted points | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 512 / 0 | 3,306 | **51.92%** | **28.05%** | 77.84% | 96.20% |
| u0.75 | 384 / 128 | 3,282 | 49.65% | 23.78% | 78.44% | 96.20% |
| **u0.875** | **448 / 64** | **3,403** | **51.57%** | **27.44%** | **78.44%** | 94.94% |
| u0.9375 | 480 / 32 | 3,291 | 48.95% | 24.70% | 74.25% | 96.20% |

u0.875가 u0.75 손실의 대부분을 회복했지만 Uniform을 넘지는 못했다. annotation-area Small에서는
u0.875가 31.84%, Uniform이 31.58%로 u0.875가 GT 한 개를 더 맞혔다. 반면 bbox-area Small은
27.44% 대 28.05%로 Uniform이 두 개 더 맞혔다. **size 정의 하나에 따라 승패가 뒤집히는 차이**이므로
50장 결과를 성능 향상으로 주장할 수 없다.

u0.9375가 u0.875보다 나빠진 결과도 단순한 weighted 비율 단조 효과가 아님을 보여준다. 이유는
아래 lattice audit에서 확인된다.

![Uniform-fraction recall curve](<SAM evaluation/minival_proposal_protocol/minival50_b512_uniform_fraction_refinement_v1/recall_bbox_area/minival_proposal_recall_curve.png>)

### 4. Paired bootstrap: 50장 pilot의 불확실성

이미지 단위 paired bootstrap 10,000회 결과는 다음과 같다. 값은 candidate−Uniform 차이다.

| Candidate | Overall delta (95% CI) | Small delta (95% CI) | 판정 |
|---|---:|---:|---|
| u0.75 | −2.26%p [−5.10, +0.66] | **−4.27%p [−8.39, −0.27]** | Small 열세는 pilot에서 지지됨 |
| H2Off | −2.44%p [−5.32, +0.64] | −3.96%p [−8.30, +0.63] | 0 포함, 개선 증거 없음 |
| u0.875 | **−0.35%p [−2.65, +2.02]** | **−0.61%p [−3.99, +3.75]** | 사실상 불확실/동률 |
| u0.9375 | −2.96%p [−5.31, −0.19] | −3.35%p [−7.98, +1.04] | Overall 열세 |

따라서 u0.875는 “가장 유망한 확인 대상”이지 “개선이 입증된 정책”이 아니다.

### 5. 동일 proposal 수와 uniform lattice topology

가장 작은 공통 전역 proposal 수 K=3,282로 score ranking을 잘라도 t=0.50 결과가 사실상 그대로였다.
Uniform은 Overall 51.92%/Small 28.05%, u0.875는 51.57%/27.44%였다. u0.875가 121개 더 많은
proposal을 가진 것이 aggregate 결과를 만든 것은 아니다.

더 중요한 공정성 문제는 Hybrid의 uniform branch가 Uniform-only grid의 부분집합이 아니라는 점이다.

| Policy | Uniform points/image | Uniform-B512와 exact coordinate match | Mean nearest distance |
|---|---:|---:|---:|
| u0.75 | 384 | 0.260% | 8.92 px |
| u0.875 | 448 | 0.223% | 9.07 px |
| u0.9375 | 480 | 0.208% | 8.79 px |

즉 uniform fraction sweep은 “동일 512-grid에서 일부 point만 weighted로 치환”한 nested ablation이
아니다. 각 fraction에서 meshgrid가 새로 생성되므로 uniform lattice 전체의 위치도 바뀐다. 현재
결과에는 weighted 비율 효과와 lattice topology 효과가 섞여 있다. 향후 엄밀한 causal ablation은
512-point master lattice를 먼저 고정하고 그중 일부만 weighted point로 교체해야 한다.

### 6. 실제 이미지에서 본 policy-exclusive Small GT

aggregate recall이 비슷해도 두 정책이 맞히는 GT는 같지 않았다. 50장 중 u0.875-only Small GT가
있는 이미지는 13장, Uniform-only Small GT가 있는 이미지는 14장이었다. 대표 이미지는 녹색 GT
box가 hit, 빨간 GT box가 miss이며, `ONLY`가 두 정책 중 한쪽만 맞힌 GT다.

![u0.875-only Small-GT examples](<SAM evaluation/minival_proposal_protocol/minival50_u0875_vs_uniform_small_gt_visualization_v1/montage_hybrid_only.png>)

![Uniform-only Small-GT examples](<SAM evaluation/minival_proposal_protocol/minival50_u0875_vs_uniform_small_gt_visualization_v1/montage_uniform_only.png>)

이 교환 양상은 u0.875가 Uniform을 단순히 열화한 복제본이 아님을 보여준다. weighted 64개는 일부
Small GT를 새로 찾지만, 다른 Small GT의 uniform coverage를 잃는다. 다음 설계 목표는 weighted
신호를 없애는 것이 아니라 **신규 hit는 보존하면서 master uniform lattice의 기존 hit를 덜 잃는
교체 정책**이다.

### 7. 결과물

- H2Off: `SAM evaluation/minival_proposal_protocol/minival50_b512_h2off_intervention_v1/`
- Fraction refinement: `SAM evaluation/minival_proposal_protocol/minival50_b512_uniform_fraction_refinement_v1/`
- Bootstrap/Top-K/lattice: `SAM evaluation/minival_proposal_protocol/minival50_b512_policy_uncertainty_v1/`
- 실제 이미지 비교: `SAM evaluation/minival_proposal_protocol/minival50_u0875_vs_uniform_small_gt_visualization_v1/`
- 시각화 코드: `visualize_minival_b512_u0875_small_gt_swaps.py`

---

## Phase 23H — 500장 held-out B512 confirmatory 실험

### 1. 왜 500장이 필요한가

u0.875는 50장 pilot에서 Uniform과 거의 동률이었고 신뢰구간이 넓었다. 같은 50장에서 정책을 고르고
같은 50장으로 결론을 내리면 selection bias가 생긴다. 따라서 official minival에서 pilot 50장을
제외하고 고정 seed `20260804`로 500장을 추출했다.

![B512 confirmatory analysis design](<SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1/confirmatory_analysis_design.png>)

### 2. 결과 확인 전 고정한 primary 분석

- Primary candidate: `Hybrid-M32-raw-u0.875`
- Comparator: `UniformOnly-128` label을 유지하되 실제 budget은 둘 다 512
- Primary metric: bbox-area Small Recall@0.50
- Primary uncertainty: image-paired bootstrap 10,000회, seed `20260804`
- Secondary: Overall/Medium/Large, annotation-area size, recall-vs-count, common Top-K
- u0.75/u0.9375는 secondary ablation이며 500장 결과를 본 뒤 primary로 교체하지 않음

명확한 개선은 Small delta의 paired 95% CI 하한이 0보다 크고 Overall 손실이 관찰되지 않을 때만
주장한다. CI가 0을 포함하면 point estimate가 양수여도 동률/불확실로 분류한다.

### 3. 생성 계약 검증

완료 후 `contract_validation.json`을 확인했다. 네 policy 모두 500장, 이미지당 512 point, shortfall=0,
exact-budget fallback=0을 만족했다. 생성 proposal 수는 이미지당 약 58.6~59.7개로 거의 같은 범위에
있다.

| Policy | Uniform / weighted points | Proposals | Proposals/image | 주요 stage 분포 |
|---|---:|---:|---:|---|
| Uniform | 512 / 0 | 29,689 | 59.38 | uniform 256,000 |
| u0.75 | 384 / 128 | 29,298 | 58.60 | H3 45,148 / H1 11,740 / H2 6,434 |
| u0.875 | 448 / 64 | 29,857 | 59.71 | H3 23,567 / H1 6,114 / H2 2,171 |
| u0.9375 | 480 / 32 | 29,648 | 59.30 | H3 11,395 / H1 3,884 / H2 703 |

### 4. 500장 recall 결과

아래 수치는 score threshold 0.50, bbox IoU 0.50, class-agnostic proposal recall이다. 500장 중
evaluable image-paired bootstrap에는 496장이 사용되었다.

| Policy | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform B512 | 29,689 | 52.44% | 20.69% | **76.41%** | 94.83% |
| u0.75 B512 | 29,298 | 51.93% | 20.41% | 75.32% | 94.74% |
| u0.875 B512 | 29,857 | 53.06% | 21.68% | **76.51%** | **95.39%** |
| u0.9375 B512 | 29,648 | **53.33%** | **23.02%** | 75.53% | 95.02% |

annotation-area 기준도 같은 방향이다. Small recall은 Uniform 28.54%, u0.875 29.55%, u0.9375 30.20%였다.

![500-image B512 recall curve](<SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1/recall_bbox_area/minival_proposal_recall_curve.png>)

### 5. Paired bootstrap 판정

사전 고정한 primary hypothesis는 `u0.875 - Uniform`의 bbox-area Small Recall@0.50 개선이다.

| Candidate | Overall delta (95% CI) | Small delta (95% CI) | P(delta>0) | 판정 |
|---|---:|---:|---:|---|
| u0.75 | -0.51%p [-1.66, +0.66] | -0.27%p [-2.21, +1.74] | 0.374 | 개선 증거 없음 |
| **u0.875** | +0.62%p [-0.38, +1.64] | +1.00%p [-0.64, +2.68] | 0.882 | **primary 불확실/동률** |
| **u0.9375** | +0.89%p [-0.11, +1.87] | **+2.34%p [+0.54, +4.06]** | 0.995 | 탐색적으로 가장 유망 |

따라서 이 confirmatory 실험의 정직한 결론은 “u0.875가 검증됐다”가 아니다. 사전 등록된 u0.875
primary는 CI가 0을 포함하므로 명확한 개선으로 판정하지 않는다. 대신 secondary였던 u0.9375가
Small에서 가장 강한 positive signal을 보였다. 다만 사전 계획에서 secondary를 결과 확인 후 headline으로
교체하지 않기로 했으므로, u0.9375는 **새로운 confirmatory 후보**로만 승격한다.

사전 계획 전문:

- `SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1/MINIVAL500_B512_ANALYSIS_PLAN.md`

결과물:

- `SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1/`
- Bootstrap summary: `confirmatory_analysis/confirmatory_bootstrap_summary.json`
- Recall curves: `recall_bbox_area/`, `recall_annotation_area/`

---

## Phase 23I — 3,000장 B512 u0.875 scale-up 재검증

### 1. 실험 목적

500장 confirmatory에서 u0.875 primary는 positive point estimate를 보였지만 CI가 0을 포함했다.
따라서 더 큰 표본에서 u0.875가 실제로 Uniform을 이기는지, 아니면 500장 point estimate가 표본 변동인지
확인하기 위해 official minival 내 disjoint 3,000장 scale-up을 수행했다. 이 실험은 `u0.875`만 대상으로
하며, u0.9375는 포함하지 않는다.

### 2. 실행 및 복구 기록

실행 중 서버 전원/세션 단절로 JSONL 마지막 줄이 깨졌고, 두 파일 모두 `.before_truncate` 백업을 만든 뒤
깨진 마지막 줄만 제거하고 같은 output directory에서 resume했다. 최종 확인 결과 두 JSONL 모두
3,000 unique image, bad line 0이었다.

| Variant | Images | Bad lines | Proposals | Proposals/image |
|---|---:|---:|---:|---:|
| Uniform B512 | 3,000 | 0 | 178,270 | 59.42 |
| u0.875 B512 | 3,000 | 0 | 180,098 | 60.03 |

주의: resume 후 summary JSON의 `completed_images`는 재개 이후 처리량만 반영할 수 있으므로 최종 계약은
summary가 아니라 JSONL unique image count와 evaluator output으로 검증한다.

### 3. 3,000장 recall 결과

score threshold 0.50, bbox IoU 0.50, class-agnostic proposal recall:

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform B512 | 178,270 | 53.28% | 21.25% | **76.58%** | 94.25% |
| u0.875 B512 | 180,098 | **53.38%** | **21.46%** | 76.43% | **94.45%** |
| Delta | +1.03% proposals | +0.10%p | +0.21%p | -0.15%p | +0.20%p |

annotation-area 기준:

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform B512 | 53.28% | 28.49% | **87.77%** | 96.69% |
| u0.875 B512 | **53.38%** | **28.61%** | 87.75% | **96.92%** |
| Delta | +0.10%p | +0.12%p | -0.02%p | +0.23%p |

![3,000-image B512 u0.875 recall curve](<SAM evaluation/minival_proposal_protocol/minival_scaleup_u0875_v1/recall_bbox_area/minival_proposal_recall_curve.png>)

### 4. Bootstrap 판정

3,000장 scale-up의 paired bootstrap 결과는 500장보다 더 좁은 CI를 제공했지만, u0.875의 개선은 여전히
확정되지 않았다.

| Area source | Metric | Delta | 95% CI | P(delta>0) | 판정 |
|---|---|---:|---:|---:|---|
| bbox | Overall | +0.095%p | [-0.345, +0.541] | 0.654 | 동률 |
| bbox | Small | +0.210%p | [-0.549, +0.974] | 0.706 | 동률 |
| bbox | Medium | -0.142%p | [-0.827, +0.563] | 0.343 | 동률 |
| bbox | Large | +0.202%p | [-0.148, +0.547] | 0.868 | 약한 positive signal |
| annotation | Small | +0.114%p | [-0.594, +0.820] | 0.619 | 동률 |

따라서 u0.875는 “해롭지 않은 수준으로 균형을 회복한다”는 해석은 가능하지만, 3,000장에서도
Uniform 대비 Small recall 향상을 입증하지 못했다. 500장에서 보였던 u0.9375의 더 강한 signal을
다음 confirmatory 대상으로 삼는 것이 합리적이다.

### 5. 다음 결정

현재 evidence 기준으로 다음 실행 우선순위는 다음과 같다.

1. 퇴근 전 빠른 확인: 남은 official split에서 u0.9375 B512 500장 quick check.
2. 긍정적이면 야간 실행: `run_minival4259_b512_u09375_final_confirmatory.sh`로 official 4,809장 전체
   u0.9375 B512 final confirmation.
3. B4096 transfer는 B512 u0.9375의 full-minival 결론 이후에 실행한다. B4096은 사수 baseline과
   point-budget을 맞추는 중요한 실험이지만, 현재 가장 유망한 정책 후보를 먼저 확정해야 한다.

결과물:

- `SAM evaluation/minival_proposal_protocol/minival_scaleup_u0875_v1/`
- Recall curves: `recall_bbox_area/`, `recall_annotation_area/`
- Bootstrap: `paired_bootstrap_vs_uniform_scaleup3000.csv`, `policy_uncertainty_summary_scaleup3000.json`

---

## Phase 23J — u0.9375 B512 full-minival 실행 전 500장 quick check

### 1. 실험 목적

Phase 23H에서 secondary policy였던 u0.9375가 bbox-area Small에서 가장 강한 positive signal을 보였다.
그러나 이는 pre-registered primary가 아니었으므로 곧바로 headline으로 승격할 수 없다. Phase 23I에서
u0.875가 3,000장 scale-up에서도 사실상 동률로 수렴했기 때문에, 다음 후보를 u0.9375로 옮겨도 되는지
남은 official split에서 빠르게 확인했다.

이 quick check의 목적은 최종 결론이 아니라, 야간에 긴 `minival4259_b512_u09375_final_v1` run을 걸
가치가 있는지 판단하는 것이다. 사용한 500장은 full 4,259장 selector의 앞 500장이다.

### 2. 실행 계약

조건은 이전 minival proposal protocol과 동일하게 고정했다.

- Dataset: official minival split에서 pilot 50장과 confirmatory 500장을 제외한 remaining split의 첫 500장
- Methods: `UniformOnly-128` vs `Hybrid-M32-raw-u0.9375`
- Budget: B512, 즉 둘 다 image당 512 point
- WGSM policy: uniform 480 + weighted 32, `max_active_regions=32`, raw stage quality
- SAM mode: `custom_amg`
- Filters: `pred_iou_thresh=0.50`, `stability_thresh=0.75`, `within_crop_iou=0.70`, `crop_n_layers=0`
- Metric: score threshold 0.50, bbox IoU 0.50, class-agnostic proposal recall

최종 JSONL 검증 결과:

| Variant | Images | Bad lines | Proposals | Proposals/image |
|---|---:|---:|---:|---:|
| Uniform B512 | 500 | 0 | 29,110 | 58.22 |
| u0.9375 B512 | 500 | 0 | 29,355 | 58.71 |

### 3. 결과

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform B512 | 29,110 | **52.25%** | 19.42% | **75.19%** | **93.44%** |
| u0.9375 B512 | 29,355 | 52.18% | **20.09%** | 74.27% | 92.97% |
| Delta | +0.84% proposals | -0.07%p | **+0.67%p** | -0.91%p | -0.48%p |

![u0.9375 quickcheck recall curve](<SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1/quickcheck_500/recall_bbox_area/minival_proposal_recall_curve.png>)

중간 389장 snapshot에서도 같은 방향의 Small 개선이 먼저 관찰되었다. 최종 500장에서는 Small 개선폭이
유지되었지만, Overall은 거의 동률이고 Medium/Large에서는 작은 손실이 있다.

### 4. 해석

이 결과는 u0.9375가 “확실히 전체적으로 우수하다”는 결론은 아니다. 더 정확한 해석은 다음과 같다.

1. Small recall 개선 신호는 별도 500장 quick check에서도 재현되었다.
2. 개선폭은 Phase 23H의 +2.34%p보다 작아져 +0.67%p 수준이다.
3. u0.9375는 weighted point 32개만 넣는 보수적 정책이라 Uniform coverage 손실을 크게 줄이지만,
   Medium/Large에서 작은 trade-off가 남는다.
4. 따라서 full official-minival 평가의 질문은 “u0.9375가 무조건 이기는가”가 아니라,
   **Small 개선이 전체 4,809장에서도 유지되는가, 그리고 그 대가로 Overall/Medium 손실이 허용 가능한가**다.

### 5. 결정

퇴근 전 quick check의 목적은 충족되었다. u0.9375는 full remaining 4,259장 confirmatory run을 걸어볼
충분한 근거를 제공한다. 다만 최종 paper/report headline은 full 4,809장 combined result와 paired
uncertainty 분석을 본 뒤 결정한다.

결과물:

- `SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1/quickcheck_500/`
- 최종 recall: `recall_bbox_area/minival_proposal_recall_by_threshold.csv`
- 중간 snapshot: `interim_snapshot/`

---

## Phase 23K — u0.9375 B512 official minival final confirmation

### 1. 실험 목적

Phase 23H의 500장 confirmatory에서 `u0.9375`는 pre-registered primary가 아니었지만,
bbox-area Small recall에서 가장 강한 positive signal을 보였다. Phase 23I의 3,000장 scale-up에서는
`u0.875`가 사실상 Uniform과 동률로 수렴했고, Phase 23J의 남은 split 500장 quick check에서도
`u0.9375`의 Small 개선 방향은 재현되었다.

따라서 이번 실험의 질문은 다음처럼 고정했다.

> **official LVIS minival 4,809장 전체에서, B512 point budget을 동일하게 맞췄을 때
> `Hybrid-M32-raw-u0.9375`가 Uniform 대비 Small proposal recall을 실제로 올리는가?
> 그 대가로 Overall/Medium/Large recall 손실은 어느 정도인가?**

이 실험은 새로운 모델 또는 새 post-hoc 튜닝이 아니라, 기존 결과로 선택된 보수적 정책
`u0.9375`를 official minival 전체에 확장해 확인하는 final confirmation 성격이다.

### 2. Controlled setting

조건은 기존 minival proposal protocol과 동일하게 유지했다.

- Evaluation GT: official LVIS minival  
  `/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json`
- Official images: 4,809
- Evaluation unit: class-agnostic proposal recall
- Recall rule: GT bbox와 proposal bbox가 IoU ≥ 0.50이면 해당 GT를 recovered로 계산
- Score threshold: SAM proposal score ≥ 0.50
- Size split: bbox-area 기준과 annotation-area 기준을 모두 기록
- SAM checkpoint: `sam2.1_l.pt`
- SAM mode: `custom_amg`
- Point budget: B512, 즉 image당 512 point
- Crop setting: `crop_n_layers=0`
- SAM filters: `pred_iou_thresh=0.50`, `stability_thresh=0.75`, `within_crop_iou=0.70`
- Compared methods:
  - `Uniform-B512`
  - `WGSM-u0.9375-B512` = 480 uniform points + 32 WGSM weighted points

Split 구성:

| Split | Images | 역할 |
|---|---:|---|
| Pilot | 50 | 초기 protocol/정책 탐색 |
| Confirmatory | 500 | Phase 23H pre-registered 확인 |
| Remaining final split | 4,259 | 이번 단계에서 새로 생성 |
| Combined official minival | 4,809 | 최종 보고용 전체 결과 |

remaining 4,259장은 pilot 50장과 confirmatory 500장을 제외한 official minival 이미지로 고정했고,
세 split은 pairwise disjoint임을 확인했다.

### 3. Generation contract

remaining 4,259장 생성 결과:

| Variant | Images | Points/image | Weighted budget | Proposals | Proposals/image | exact budget fallback |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 4,259 | 512 | 0 | 254,418 | 59.74 | 0 |
| WGSM-u0.9375-B512 | 4,259 | 512 | 32 | 255,280 | 59.94 | 0 |

검증:

- 두 JSONL 모두 4,259 unique image rows
- bad line 0
- duplicate image row 0
- `final_shortfall=0`
- `exact_budget_fallback_count=0`

즉 이번 결과는 budget invariant가 깨진 상태에서 나온 값이 아니라,
두 방법 모두 동일하게 image당 512 point를 사용한 controlled comparison이다.

### 4. Remaining 4,259장 결과

#### bbox-area 기준

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 254,418 | 53.21% | 58.77% | **52.46%** | 53.22% | 21.45% | **76.18%** | **94.15%** |
| WGSM-u0.9375-B512 | 255,280 | **53.27%** | **59.21%** | 51.80% | **53.32%** | **21.77%** | 76.02% | 93.93% |
| Delta | +0.34% proposals | +0.06%p | +0.44%p | -0.67%p | +0.10%p | **+0.32%p** | -0.17%p | -0.23%p |

#### annotation-area 기준

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B512 | 53.21% | 28.84% | **87.35%** | **96.60%** |
| WGSM-u0.9375-B512 | **53.27%** | **29.04%** | 87.21% | 96.42% |
| Delta | +0.06%p | **+0.20%p** | -0.14%p | -0.18%p |

remaining split만 보면 `u0.9375`는 Small에서 작지만 일관된 개선을 보이며,
Overall은 사실상 동률이고 Medium/Large에서는 작은 비용이 있다.

### 5. Combined official 4,809장 결과

pilot 50장 + confirmatory 500장 + remaining 4,259장을 합친 official minival 전체 결과다.

#### bbox-area 기준

| Method | Proposals | Proposals/image | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 287,413 | 59.77 | 53.10% | 61.57% | **53.68%** | 53.02% | 21.45% | **76.23%** | **94.25%** |
| WGSM-u0.9375-B512 | 288,219 | 59.93 | **53.22%** | 61.57% | 52.72% | **53.21%** | **21.96%** | 75.94% | 94.07% |
| Delta | +0.28% proposals | +0.17 | **+0.12%p** | +0.00%p | -0.96%p | +0.19%p | **+0.51%p** | -0.28%p | -0.18%p |

#### annotation-area 기준

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B512 | 53.10% | 28.84% | **87.60%** | **96.64%** |
| WGSM-u0.9375-B512 | **53.22%** | **29.16%** | 87.42% | 96.46% |
| Delta | **+0.12%p** | **+0.32%p** | -0.18%p | -0.18%p |

![u0.9375 B512 full-minival recall curve](<SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1/recall_full_bbox_area/minival_proposal_recall_curve.png>)

### 6. Interpretation

이번 결과는 “WGSM이 모든 지표에서 크게 이긴다”는 결론이 아니다. 오히려 더 정직한 결론은 다음과 같다.

1. **Small recall 개선은 official minival 전체에서도 유지된다.**  
   bbox-area 기준 +0.51%p, annotation-area 기준 +0.32%p로, 개선폭은 크지 않지만 방향은
   quick check와 final split에서 모두 일관적이다.

2. **Overall은 거의 동률이다.**  
   combined official minival에서 Overall은 +0.12%p로 사실상 tie에 가깝다.
   이는 `u0.9375`가 weighted point를 32개만 사용하는 매우 보수적 정책이라,
   Uniform coverage를 크게 해치지 않으면서 Small 쪽에 약한 bias를 주는 형태로 작동했기 때문이다.

3. **Medium/Large에는 작은 비용이 있다.**  
   bbox-area 기준 Medium -0.28%p, Large -0.18%p다.
   따라서 이 정책은 “무상 개선”이라기보다는, 아주 작은 수의 weighted points를 투입해
   Small recall을 조금 올리고 Medium/Large에서 미세한 손실을 감수하는 trade-off다.

4. **proposal count는 사실상 동일하다.**  
   u0.9375는 Uniform보다 proposal이 806개 많고, 전체 4,809장 기준 +0.28% 수준이다.
   따라서 이 결과는 proposal 수를 크게 늘려서 얻은 recall 상승이 아니다.

### 7. 현재 결론과 다음 단계

B512 조건에서는 `Hybrid-M32-raw-u0.9375`가 지금까지 가장 방어 가능한 WGSM 정책이다.
그러나 개선폭이 작기 때문에 paper/report headline으로 쓰려면 paired bootstrap 또는
이미지 단위 uncertainty 분석을 추가해 “작지만 안정적인 개선인지”를 확인해야 한다.

동시에 사수 baseline과 point budget을 맞추는 B4096 transfer 실험이 자동으로 시작되었다.
이 다음 질문은 다음과 같다.

> B512에서 보인 Small 개선이 더 큰 point budget B4096에서도 유지되는가,
> 아니면 high-budget regime에서는 Uniform이 이미 충분히 촘촘해서 WGSM의 이점이 사라지는가?

결과물:

- `SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1/`
- Generation contract: `contract_validation.json`
- Remaining split recall:
  - `recall_remaining_bbox_area/`
  - `recall_remaining_annotation_area/`
- Combined official minival recall:
  - `recall_full_bbox_area/`
  - `recall_full_annotation_area/`

---

## Phase 23L — B4096 transfer check on 500 held-out official-minival images

### 1. 실험 목적

Phase 23K에서 B512 조건의 `Hybrid-M32-raw-u0.9375`는 official minival 전체에서 Small recall을
작게 올렸지만, 사수 production baseline은 본질적으로 훨씬 큰 point budget을 사용하는 4096-point
automatic mask generation regime이다. 따라서 다음 질문을 바로 확인했다.

> **B512에서 관찰된 u0.9375의 Small 개선이 B4096 high-budget regime에서도 유지되는가?**

이 실험은 official minival 전체를 바로 다시 도는 최종 실험이 아니라, 이미 준비해 둔 500장 held-out
selector에서 수행한 transfer check다. 이 500장은 pilot 50장, B512 confirmatory 500장, B512 3,000장
scale-up, smoke 30장과 겹치지 않도록 official minival image pool에서 별도로 고정했다.

### 2. Controlled setting

- Dataset: official LVIS minival 내 held-out 500 images
- Selector: `SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/heldout_500_b4096_image_ids.jsonl`
- GT: `/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json`
- Metric: class-agnostic proposal recall, bbox IoU ≥ 0.50
- Score threshold: SAM proposal score ≥ 0.50
- Point budget: B4096, 즉 image당 4096 points
- SAM mode: `custom_amg`
- Filters: `pred_iou_thresh=0.50`, `stability_thresh=0.75`, `within_crop_iou=0.70`, `crop_n_layers=0`
- Compared methods:
  - `Uniform-B4096`
  - `WGSM-u0.875-B4096`
  - `WGSM-u0.9375-B4096`

각 WGSM variant의 point allocation:

| Variant | Uniform fraction | Uniform points | Weighted points | max_active_regions |
|---|---:|---:|---:|---:|
| Uniform-B4096 | 1.0000 | 4096 | 0 | 없음 |
| WGSM-u0.875-B4096 | 0.8750 | 3584 | 512 | 32 |
| WGSM-u0.9375-B4096 | 0.9375 | 3840 | 256 | 32 |

### 3. Generation contract

| Variant | Images | Points/image | Proposals | Proposals/image | final shortfall | exact budget fallback |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 500 | 4096 | 58,094 | 116.19 | 0 | 1,937 |
| WGSM-u0.875-B4096 | 500 | 4096 | 59,086 | 118.17 | 0 | 2,943 |
| WGSM-u0.9375-B4096 | 500 | 4096 | 58,926 | 117.85 | 0 | 2,566 |

검증:

- 세 JSONL 모두 500 unique image rows
- bad line 0
- duplicate image row 0
- `final_shortfall=0`
- 모든 방법이 image당 4096 point budget을 만족

주의: `exact_budget_fallback_count`가 0은 아니지만, 이것은 high-budget에서 margin/dedup/capacity 제약 때문에
정확히 budget을 채우기 위해 fallback이 동원된 횟수다. 최종 `final_shortfall=0`이므로 budget invariant는
깨지지 않았다.

### 4. bbox-area 결과

score threshold 0.50, bbox-area size split:

| Method | Proposals | Proposals/image | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 58,094 | 116.19 | 70.53% | **86.67%** | 83.72% | 69.83% | 48.28% | 87.10% | 95.88% |
| WGSM-u0.875-B4096 | 59,086 | 118.17 | 70.84% | 80.00% | **84.50%** | 70.14% | 48.74% | 87.37% | 95.88% |
| WGSM-u0.9375-B4096 | 58,926 | 117.85 | **71.24%** | **86.67%** | 83.72% | **70.58%** | **49.36%** | **87.63%** | **95.98%** |

Uniform 대비 delta:

| Method | Proposal delta | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| WGSM-u0.875-B4096 | +1.71% | +0.31%p | +0.46%p | +0.27%p | +0.00%p |
| WGSM-u0.9375-B4096 | +1.43% | **+0.71%p** | **+1.08%p** | **+0.53%p** | **+0.10%p** |

![B4096 transfer bbox recall curve](<SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/run_b4096_500img_u0875_u09375_v1/recall_bbox_area/minival_proposal_recall_curve.png>)

### 5. annotation-area 결과

score threshold 0.50, annotation-area size split:

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B4096 | 70.53% | 55.56% | 93.19% | **96.39%** |
| WGSM-u0.875-B4096 | 70.84% | 56.00% | 93.40% | 96.24% |
| WGSM-u0.9375-B4096 | **71.24%** | **56.39%** | **94.01%** | 96.24% |

Uniform 대비 delta:

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| WGSM-u0.875-B4096 | +0.31%p | +0.44%p | +0.21%p | -0.15%p |
| WGSM-u0.9375-B4096 | **+0.71%p** | **+0.83%p** | **+0.82%p** | -0.15%p |

### 6. Interpretation

이 결과는 B512보다 훨씬 긍정적이다.

1. **u0.9375가 B4096에서도 가장 안정적으로 우세하다.**  
   bbox-area 기준 Overall +0.71%p, Small +1.08%p, Medium +0.53%p, Large +0.10%p다.
   B512에서는 Small 개선과 Medium/Large 손실이 trade-off였지만, 이 500장 B4096 transfer에서는
   Small뿐 아니라 Overall/Medium도 같이 좋아졌다.

2. **proposal count 증가는 작다.**  
   u0.9375는 Uniform보다 proposal이 832개 많고, 500장 기준 +1.43%다.
   따라서 “proposal을 크게 늘려서 얻은 개선”이라기보다는, 거의 같은 proposal budget에서의
   sampling policy 차이로 보는 것이 가능하다.

3. **u0.875보다 u0.9375가 더 낫다.**  
   B512 3,000장 scale-up에서 u0.875가 동률로 수렴했던 것과 일관되게,
   weighted budget을 너무 많이 주는 것보다 256 weighted points만 넣는 보수적 u0.9375가 더 안정적이다.

4. **사수 production baseline과 매우 가까운 regime이다.**  
   이 500장 subset에서 Uniform-B4096의 bbox recall은 Overall 70.53%, Small 48.28%로,
   사수 baseline 표의 Overall 70.14%, Small 48.64%와 매우 가까운 수준이다.
   즉 프로토콜과 scale이 supervisor setting에 상당히 맞춰졌고, 이 조건에서 WGSM-u0.9375가
   Small 49.36%까지 올랐다는 점이 중요하다.

### 7. 현재 결론과 다음 단계

현재까지의 가장 설득력 있는 policy는 `Hybrid-M32-raw-u0.9375`다.

- B512 official minival 전체: Small은 작게 개선되지만 Medium/Large에 약간의 비용이 있음.
- B4096 held-out 500장: Small/Overall/Medium이 함께 개선됨.

다만 B4096 결과는 아직 500장 subset이므로, 최종 보고 전에 다음 중 하나가 필요하다.

1. 같은 B4096 u0.9375 setting을 더 큰 official minival split으로 확장한다.
2. 또는 500장 결과에 대해 paired/bootstrap uncertainty를 계산해 개선의 안정성을 먼저 확인한다.

결과물:

- `SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/run_b4096_500img_u0875_u09375_v1/`
- Generation contract: `contract_validation.json`
- Bbox-area recall: `recall_bbox_area/`
- Annotation-area recall: `recall_annotation_area/`

---

## 2026-08-06 — Full Minival B4096 u0.9375 final proposal-recall evaluation

### 1. Question

Does the conservative WGSM policy (`Hybrid-M32-raw-u0.9375`) improve class-agnostic SAM proposal recall over Uniform under the full official Minival B4096 protocol?

### 2. Setup

- Run directory: `SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1`
- Dataset/GT: `data/annotations/lvis_v1_minival.json`
- GT boxes: 50,672
- Proposal images: 4,809 official Minival images
- Mode: `custom_amg`
- Point budget: 4096 points/image
- Variants:
  - `Uniform-B4096`
  - `WGSM-u0.9375-B4096`
- SAM/proposal filters:
  - `crop_n_layers=0`
  - `pred_iou_thresh=0.50`
  - `stability_thresh=0.75`
  - `gen_nms_thresh=0.70`
  - `within_crop_iou=0.70`
- Metric: class-agnostic proposal Recall@IoU≥0.50
- Main size split: bbox-area
- Auxiliary size split: annotation-area

The generation step completed all 4,809 images. The automatic evaluation initially failed because the runner used the old evaluator CLI format (`--proposal PATH`) rather than the required `--proposal NAME=PATH`; manual evaluation was rerun with the correct syntax.

### 3. bbox-area Recall@0.50

| Method | Proposals | Proposals/image | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 107.60 | 66.86% | 77.25% | 66.92% | 66.80% | 45.83% | 82.90% | 93.05% |
| WGSM-u0.9375-B4096 | 542,997 | 108.60 | 66.97% | 78.43% | 67.35% | 66.89% | 45.91% | 83.01% | 93.23% |

Uniform 대비 delta:

| Metric | Delta |
|---|---:|
| Proposal count | +4,994 (+0.93%) |
| Overall | +0.11%p |
| Rare | +1.18%p |
| Common | +0.43%p |
| Frequent | +0.08%p |
| Small | +0.09%p |
| Medium | +0.11%p |
| Large | +0.18%p |

### 4. annotation-area Recall@0.50

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B4096 | 66.86% | 51.50% | 88.63% | 94.59% |
| WGSM-u0.9375-B4096 | 66.97% | 51.59% | 88.77% | 94.72% |

Uniform 대비 delta:

| Metric | Delta |
|---|---:|
| Overall | +0.11%p |
| Small | +0.09%p |
| Medium | +0.15%p |
| Large | +0.13%p |

### 5. Interpretation

Full Minival에서도 `WGSM-u0.9375-B4096`이 Uniform보다 모든 주요 bbox bucket에서 약간 높았지만, effect size는 매우 작다.

가장 중요한 비교:

| Setting | Small delta vs Uniform | Proposal delta |
|---|---:|---:|
| B4096 held-out 500 | +1.08%p | +1.43% |
| B4096 full Minival | +0.09%p | +0.93% |

따라서 최종 해석은 다음과 같다.

1. 500장 held-out result는 좋은 positive transfer signal이었다.
2. 그러나 full Minival에서는 그 개선폭이 크게 줄어 strong improvement claim은 어렵다.
3. Conservative WGSM `u0.9375`는 full Minival에서 Uniform과 거의 동률이며, 아주 약한 positive trend를 보인다.
4. 논문/발표에서는 `u0.9375`를 “large gain”으로 주장하기보다, aggressive wavelet guidance의 실패를 진단하고 conservative wavelet bias가 Uniform coverage를 해치지 않는다는 방향으로 정직하게 제시하는 것이 안전하다.

### 6. Result artifacts

- `SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1/recall_full_bbox_area/minival_proposal_recall_by_threshold.csv`
- `SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1/recall_full_annotation_area/minival_proposal_recall_by_threshold.csv`
