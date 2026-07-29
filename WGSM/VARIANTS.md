# Variants (Ablation Study)

SAM 평가에 가져갈 실험 조건 7개를 정의한다. 같은 pipeline(SWT → Sampling Region →
H1/H2/H3 → Jitter → Region Score → Budget Controller)을 쓰되, `BudgetConfig.uniform_fraction`,
`BudgetConfig.max_active_regions`(M), `QualityDiversityConfig.stage_quality_normalization`
세 축만 바꿔서 "어떤 설계 선택이 어떤 효과를 내는지"를 분리해서 보는 ablation set이다.
전부 `total_budget=128` 기준.

재현/정의는 `WGSM/compare_baseline_variants.py`의 `VARIANTS` 리스트가 source of truth이고,
snapshot 단계(SAM 붙이기 전) 실측 결과 전체 표는 `WGSM/EXPERIMENT_LOG.md`에 있다. 이 문서는
그 결과를 variant별로 해설한 것.

---

## 1. `UniformOnly-128`

```text
uniform_fraction = 1.0
max_active_regions = None
stage_quality_normalization = raw
```

**의미**: SAM query 128개를 전부 uniform grid/FPS로 뿌리는 baseline. WGSM weighted branch를
쓰지 않는다 — 즉 SWT/Region Score/H1/H2/H3/Jitter가 만든 object-aware 후보는 최종 query에
들어가지 않는다.

**답하는 질문**: 아무 object prior 없이, 그냥 공간적으로 균등하게 128개를 뿌리면 SAM 성능이
어느 정도인가?

**역할**: 가장 중요한 baseline (하한선).

**특징**: coverage가 가장 균등하다(`nn_mean`/`cov_radius`가 가장 좋게 나옴). 하지만
object-aware하지 않아서 small/thin object를 잘 찍을지는 보장되지 않는다.

**snapshot 결과** (`budget-controller-baseline-comparison` 태그, 5개 이미지 평균):

```text
nn_mean    = 41.1
cov_radius = 46.2
```

공간 커버리지 자체는 7개 중 가장 좋았다.

---

## 2. `WeightedOnly-128-raw`

```text
uniform_fraction = 0.0
max_active_regions = None
stage_quality_normalization = raw
```

**의미**: SAM query 128개를 전부 WGSM weighted branch에서만 뽑는 variant. uniform safety
net이 없다.

**답하는 질문**: Wavelet-guided 후보만 믿으면 어떻게 되는가?

**역할**: WGSM signal의 순수 성향을 보는 diagnostic baseline (최종 후보가 아니라 진단용).

**특징**: object-like/textured/high-response region에 강하게 몰린다. uniform coverage가
없어 coverage hole이 생길 수 있고, raw quality mismatch(H3 dominance)가 가장 노골적으로
드러난다.

**snapshot 결과**:

```text
H1 = 23.4    H2 = 12.2    H3 = 92.4
jit_seed = 102.6   jit_copy = 25.4
nn_mean = 21.5     cov_radius = 124.3
```

H3가 92.4/128(약 72%)를 차지했고, `cov_radius=124.3`으로 7개 중 coverage가 가장 나빴다.
object-aware signal만 쓰면 공간적으로 과도하게 clustering된다는 걸 수치로 보여준다.

---

## 3. `Hybrid-MNone-raw` — `Hybrid-TopKRegion`

```text
uniform_fraction = 0.5
max_active_regions = None
stage_quality_normalization = raw
```

**의미**: weighted 64개 + uniform 64개. **현재 기본 동작.**

이 variant를 `Hybrid-TopKRegion`이라고 부르는 이유: region 수는 수백 개인데
`weighted_budget`은 64개뿐이고 `max_active_regions=None`이라, largest-remainder
allocation 결과가 거의 `{0,1}` quota로 붕괴한다. 즉 실질적으로 **"상위 64개 region에서
대표 후보 1개씩" 뽑는 정책**이 된다 — Quality-Diversity의 다중 선택이 아니라 반올림의
부산물로 만들어지는 top-K 선택.

**답하는 질문**: 현재 기본 hybrid 방식은 uniform-only보다 나은가?

**역할**: 대표 baseline / 현재 기본 정책.

**snapshot 결과**:

```text
H1 = 17.0    H2 = 2.6    H3 = 44.2
jit_seed = 48.8   jit_copy = 15.0
nn_mean = 29.9    cov_radius = 67.5
```

uniform branch 덕분에 `WeightedOnly`보다 coverage가 크게 좋아졌다. 하지만 weighted
branch 내부에서는 H3 dominance가 여전히 강하고, quota가 대부분 1이라 QD diversity는
거의 작동하지 않는다.

이건 버릴 baseline이 아니라 가장 중요한 "현재 기본값"이다.

---

## 4. `Hybrid-M32-raw`

```text
uniform_fraction = 0.5
max_active_regions = 32
stage_quality_normalization = raw
```

**의미**: weighted 64개를 score 상위 32개 region에만 배분. stage quality는 raw 그대로.

**답하는 질문**: M만 도입해서 quota≥2 regime을 만들면 무엇이 달라지는가?

**역할**: `max_active_regions`(M)의 순수 효과만 분리해서 보는 ablation.

기대: region당 평균 quota ≈ 64/32 = 2, QD diversity 항이 실제로 작동하기 시작.

**snapshot 결과**:

```text
H1 = 15.0    H2 = 3.2    H3 = 45.4
jit_seed = 41.8   jit_copy = 21.8
nn_mean = 28.3    cov_radius = 66.8
```

M을 켜도 H3 dominance는 거의 줄지 않았다(44.2 → 45.4, 오차범위 수준). 대신 quota≥2인
region이 생겨 QD diversity는 실제로 작동하기 시작했다. 즉 **M은 stage quality 문제의
해결책이 아니라 quota regime 조절 장치**라는 게 이 variant로 분리돼서 확인된다.

---

## 5. `Hybrid-M32-rank_percentile`

```text
uniform_fraction = 0.5
max_active_regions = 32
stage_quality_normalization = rank_percentile
```

**의미**: M=32로 quota≥2 regime을 만들고, H1/H2/H3 stage별 rank percentile로 candidate
quality를 보정.

**답하는 질문**: M으로 QD를 실제로 켜고 stage별 quality scale도 보정하면 더 나아지는가?

**역할**: 현재 가장 중요한 calibrated hybrid 후보.

> **참고 — rank_percentile tie-break 버그와 그 수정** (`budget-controller-rank-percentile-tiefix` 태그):
> `stage_quality_normalization`의 초기 구현은 동점(quality가 정확히 같은) 후보를
> `enumerate` 순번으로 rank를 매겨서, Jitter copy(원본 seed와 항상 동점)와 H3의
> tier-상수 동점 그룹이 리스트 순서 때문에 인위적으로 차별받는 버그가 있었다. 아래
> "tie-fix 이전" 수치는 이 버그가 있던 시점, "tie-fix 이후"는 average-rank 방식으로
> 수정한 현재 코드 기준이다 — **tie-fix 이후 수치가 현재 신뢰할 수 있는 값**이다.

**tie-fix 이전** (초기 측정, 버그 있었음):

```text
H1 = 9.0     H2 = 31.4    H3 = 23.6
jit_seed = 62.8   jit_copy = 1.2
nn_mean = 28.3    cov_radius = 65.7
```

**tie-fix 이후** (현재 값):

```text
H1 = 11.4    H2 = 16.6    H3 = 35.8
jit_seed = 44.4   jit_copy = 19.4
nn_mean = 27.2    cov_radius = 66.2
```

해석: `jit_copy`가 tie-fix로 정상 범위(raw 계열과 비슷한 15~22 수준)로 회복됐다. H3
감소 효과는 이전 측정(23.6)보다 약해졌지만(35.8), 그래도 raw M32의 45.4보다는 뚜렷하게
낮다 — tie-fix 이전에 측정된 감소분의 상당 부분은 버그 산물이었지만, 진짜 효과도 일부
남아있다는 뜻. H2는 여전히 raw 대비 크게 높다(16.6 vs 3.2) — "H2 sparse-stage bonus"는
tie-fix 이후에도 미해결로 남은 별도 이슈.

이 variant는 SAM 평가에서 가장 먼저 보고 싶은 후보 중 하나다.

---

## 6. `Hybrid-M24-rank_percentile`

```text
uniform_fraction = 0.5
max_active_regions = 24
stage_quality_normalization = rank_percentile
```

**의미**: weighted 64개를 score 상위 24개 region에 더 집중 배분하고, stage별 rank
percentile 보정을 적용.

**답하는 질문**: M=32보다 더 적은 region에 집중하면 어떻게 달라지는가?

**역할**: 더 집중된 QD + calibrated hybrid 후보.

M=24에서는 평균 quota가 64/24 ≈ 2.67. 실제로 quota histogram은 5개 이미지 모두에서
`{2: 8, 3: 16}`로 나왔다 (8·2 + 16·3 = 64, 매우 결정론적).

**tie-fix 이전**:

```text
H1 = 10.4    H2 = 25.4    H3 = 28.0
jit_seed = 60.6   jit_copy = 3.2
nn_mean = 27.8    cov_radius = 66.8
```

**tie-fix 이후** (현재 값):

```text
H1 = 11.6    H2 = 19.0    H3 = 33.2
jit_seed = 42.2   jit_copy = 21.6
nn_mean = 27.3    cov_radius = 67.7
```

해석: M32보다 더 집중된 region selection이다. quota 2~3이 많아져 한 region 안에서
여러 stage가 공존할 여지가 M32보다 조금 더 크다. H3 dominance도 raw보다는 낮다(33.2 vs
raw 계열 ~45). 다만 region coverage(`cov_radius`)는 M32와 사실상 비슷한 수준.

Phase 7의 7개 전체 비교에서는 포함하는 게 좋지만, Phase 2~4 초기 smoke test에서는
`M32-rank_percentile`과 family가 비슷해서 잠시 보류해도 된다.

---

## 7. `Hybrid-MNone-rank_percentile`

```text
uniform_fraction = 0.5
max_active_regions = None
stage_quality_normalization = rank_percentile
```

**의미**: quota는 여전히 `{0,1}` TopKRegion regime인데, candidate 선택에만 stage rank
normalization을 적용.

**답하는 질문**: quota=1 상태에서도 stage normalization만으로 H3 dominance를 줄일 수
있는가?

**역할**: `rank_percentile`의 한계를 확인하는 diagnostic variant (최종 후보라기보다
"M 없이는 한계가 있다"를 보여주는 ablation).

**tie-fix 이전**: H3 = 28.4/64 — 크게 줄어드는 것처럼 보였다.

**tie-fix 이후** (현재 값):

```text
H1 = 10.0    H2 = 6.2    H3 = 47.6
jit_seed = 50.8   jit_copy = 13.0
nn_mean = 29.6    cov_radius = 67.5
```

참고로 raw `Hybrid-MNone-raw`의 H3는 44.2/64다. 즉 tie-fix 이후에는 **rank_percentile을
켜도 H3가 raw와 거의 같거나 오히려 살짝 더 많다.**

해석: H3의 tier-상수 동점 그룹이 average-rank tie 처리 후 함께 높은 percentile을
받으면서, quota=1 regime에서는 rank_percentile만으로 H3 dominance를 줄이기 어렵다는
게 확인됐다. **stage normalization은 `max_active_regions`로 quota≥2 regime을 만들
때(`M=32`/`M=24`) 결합돼야 실제로 의미가 있다** — 이게 이 variant가 존재하는 이유다.

---

## 7개 variant 한 줄 요약

| Variant | 한 줄 의미 |
|---|---|
| `UniformOnly-128` | 공간 균등 baseline |
| `WeightedOnly-128-raw` | WGSM-only 극단 baseline (진단용) |
| `Hybrid-MNone-raw` | 현재 기본값, `Hybrid-TopKRegion` |
| `Hybrid-M32-raw` | M만 켠 ablation |
| `Hybrid-M32-rank_percentile` | M + stage normalization 대표 후보 |
| `Hybrid-M24-rank_percentile` | 더 집중된 M + stage normalization 후보 |
| `Hybrid-MNone-rank_percentile` | stage normalization만 켠 한계 확인용 |

## 핵심 비교쌍

| # | 비교 | 질문 |
|---|---|---|
| 1 | `UniformOnly-128` vs `Hybrid-MNone-raw` | 기본 WGSM hybrid가 uniform-only보다 실제 SAM 성능이 좋은가? |
| 2 | `Hybrid-MNone-raw` vs `Hybrid-M32-raw` | M을 켜서 quota≥2 regime을 만들면 성능이 좋아지는가? |
| 3 | `Hybrid-M32-raw` vs `Hybrid-M32-rank_percentile` | stage quality normalization이 SAM 성능에 도움이 되는가? |
| 4 | `Hybrid-M32-rank_percentile` vs `Hybrid-M24-rank_percentile` | 상위 region을 더 좁게 집중하는 것이 좋은가, 더 넓게 가져가는 것이 좋은가? |
| 5 | `Hybrid-MNone-rank_percentile` vs `Hybrid-M32-rank_percentile` | stage normalization은 quota=1에서도 의미가 있는가, M으로 quota≥2를 만들어야 의미가 있는가? |

## 이 7개로 덮는 설계축

```text
Uniform이냐 WGSM이냐               (1 vs 2, 3)
Weighted-only냐 Hybrid냐           (2 vs 3)
TopKRegion이냐 QD regime이냐       (3 vs 4)
Raw quality냐 stage-normalized냐   (4 vs 5)
M=32냐 M=24냐                      (5 vs 6)
quota=1에서 normalization 단독 효과 (3 vs 7)
```

단순히 "이것저것 돌려보는 실험"이 아니라, 각 설계 선택을 하나씩 분리해서 보는
ablation matrix다.

## 재현

```bash
# snapshot 단계(SAM 없이) 7개 variant 전체 재현
python WGSM/compare_baseline_variants.py

# 개별 variant는 visualize_budget_controller.py로도 재현 가능
python WGSM/visualize_budget_controller.py --uniform-fraction 1.0                                  # UniformOnly-128
python WGSM/visualize_budget_controller.py --uniform-fraction 0.0                                  # WeightedOnly-128-raw
python WGSM/visualize_budget_controller.py                                                          # Hybrid-MNone-raw
python WGSM/visualize_budget_controller.py --max-active-regions 32                                  # Hybrid-M32-raw
python WGSM/visualize_budget_controller.py --max-active-regions 32 --stage-quality-normalization rank_percentile   # Hybrid-M32-rank_percentile
python WGSM/visualize_budget_controller.py --max-active-regions 24 --stage-quality-normalization rank_percentile   # Hybrid-M24-rank_percentile
python WGSM/visualize_budget_controller.py --stage-quality-normalization rank_percentile             # Hybrid-MNone-rank_percentile
```

전체 수치/진단(quota histogram, stage 분포, jitter seed/copy 비율, NN distance, covering
radius 등)은 `WGSM/EXPERIMENT_LOG.md`에 있다. SAM 붙인 이후의 GT recall 등 성능 지표는
이 문서와 별개로 `WGSM/SAM Evaluation/`(진행 중) 쪽에 기록될 예정.
