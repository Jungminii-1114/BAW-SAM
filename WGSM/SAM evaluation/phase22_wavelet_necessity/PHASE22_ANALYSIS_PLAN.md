# Phase 22 — Multi-Scale Wavelet-Necessity Ablation Plan

## 연구 질문

> WGSM의 small-object proposal 개선이 SWT 고유의 multi-scale wavelet response에서 오는가,
> 아니면 일반적인 multi-scale edge/gradient response로도 동일하게 얻을 수 있는가?

이 실험은 논문의 핵심 contribution을 검증한다. 결과를 확인하기 전에 비교 조건과 판정 규칙을 동결한다.

## Primary 비교군

1. `SWT-Haar-L3`: 현재 시스템의 3-level stationary Haar wavelet response
2. `Gaussian-Sobel-L3`: matched Gaussian scales의 Sobel gradient magnitude
3. `Gaussian-LoG-L3`: matched Gaussian scales의 absolute Laplacian-of-Gaussian response

`Canny-L3`는 hysteresis threshold를 연산자 내부에 포함하므로 동일 ThresholdBuilder 조건을
엄밀히 만족하지 않는다. 따라서 primary necessity test에서 제외하고 exploratory secondary로만 둔다.

## Response builder 공통 계약

새 `MultiScaleResponseBuilder` 인터페이스는 operator와 무관하게 다음을 반환한다.

```text
dict[level, normalized_response_map]
```

공통 조건:

- level 수: 3
- 모든 response map은 원본 H×W 좌표계 유지
- dtype/범위: float32, [0,1]
- 현재 SWT와 동일한 percentile normalization 및 flat-span guard
- non-finite 값 금지
- level ordering 고정

Gaussian 대안의 sigma는 SWT level의 유효 receptive-field 증가를 근사하도록 사전 지정하고,
결과를 본 뒤 조정하지 않는다. 초기 후보는 level 1/2/3에 sigma={1,2,4}다.

## 반드시 동일하게 유지할 downstream

```text
response pyramid
→ ThresholdBuilder
→ MorphologyBuilder
→ ConnectedComponentBuilder + ComponentFilter
→ ConservativeCrossScaleAssociationBuilder
→ SamplingRegionBuilder
→ H1/H2/H3
→ Jitter
→ RegionScore
→ BudgetController
→ SAM point-prompt inference
→ Postprocessor
```

고정 config:

- total prompt budget=128
- representative variant=Hybrid-M32-raw-u0.75
- max_active_regions=32
- stage_quality_normalization=raw
- uniform_fraction=0.75
- SAM checkpoint 및 PostprocessConfig
- Category Top-N=1 primary mapping budget

## Candidate-count confound 통제

연산자마다 threshold 후 component 수가 크게 달라질 수 있다. 이를 숨기지 않고 두 분석을 병행한다.

### A. Frozen-config end-to-end comparison

모든 config를 현재 값으로 고정한다. 이는 실제 drop-in replacement 성능을 평가한다.

### B. Candidate-count-matched diagnostic

각 level의 threshold 후 eligible component 수 또는 최종 region 수를 SWT 기준과 맞춘다.
이 보정은 dev subset에서만 결정하고 validation subset에는 그대로 적용한다.

보고 항목:

- binary foreground ratio by level
- eligible CC count by level
- associated group/region count
- H1/H2/H3 candidate 수
- active region 수 및 quota histogram
- final source-stage 분포
- raw/postprocess mask oracle
- LVIS AP/APs/APm/APl 및 AR
- runtime과 peak memory

## 데이터 분리

- 기존 389장은 dev/diagnostic 용도
- operator 또는 threshold calibration은 dev에서만 수행
- 최종 주장은 별도 held-out subset에서 확인
- dense-small subset은 표본 수를 함께 보고하고 headline significance에는 사용하지 않음

## Primary endpoints

1. Small-object raw-mask oracle at IoU 0.50
2. APs at Category Top-N=1

Secondary endpoints:

- overall AP
- ARs@300
- point coverage
- medium/large AP
- runtime

APr은 희소·양자화 문제 때문에 headline에서 제외한다.

## 통계 계획

- image-paired bootstrap
- SWT − Sobel, SWT − LoG 비교
- primary endpoint family에 Holm correction
- 95% percentile CI
- effect size를 %p로 보고
- 관측값과 CI를 함께 제시

## 판정 규칙

- SWT가 count-matched Sobel/LoG보다 APs 또는 small raw-mask oracle에서 안정적으로 높으면
  wavelet-specific contribution을 지지한다.
- 차이가 사라지면 contribution을 “wavelet”이 아니라 “multi-scale response-guided prompting”으로 수정한다.
- gradient가 더 좋으면 SWT 고집을 버리고 더 단순한 operator를 채택하는 방향을 검토한다.
- frozen-config와 count-matched 결과가 다르면 candidate density가 주요 mediator임을 명시한다.

## 단계적 실행

1. response builder unit test: shape/range/flat-image/scale ordering
2. 5-image visualization smoke: level response, threshold, CC, association 비교
3. 50-image candidate-count 및 runtime diagnostic
4. 389-image frozen-config end-to-end comparison
5. dev count-matching calibration
6. held-out validation 및 paired bootstrap

## 예정 산출물

```text
phase22_response_contract.json
phase22_candidate_count_by_operator.csv
phase22_region_stage_diagnostics.csv
phase22_lvis_metrics_by_operator.csv
phase22_paired_bootstrap.csv
phase22_response_montage.png
phase22_candidate_flow.png
phase22_ap_aps_comparison.png
```
