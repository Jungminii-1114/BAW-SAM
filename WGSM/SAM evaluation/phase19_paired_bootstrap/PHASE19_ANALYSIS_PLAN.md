# Phase 19 사전등록 분석 계획 — Paired LVIS Bootstrap

작성일: 2026-08-03

사전등록 기준 코드 커밋: `0e1588ab359dbd435a8190885ce352db9d625c03`

상태: **결과를 열람하기 전에 동결한 confirmatory analysis plan**

## 1. 목적

Phase 18의 389-image controlled evaluation에서는
`Hybrid-M32-raw-u0.75`가 `UniformOnly-128`보다 official LVIS segmentation
AP와 APs에서 높은 점 추정치를 보였다. Phase 19의 목적은 이 차이가 동일한
이미지 집합에 대한 paired resampling에서도 일관되게 유지되는지 검증하는 것이다.

이 단계에서는 SAM, Qwen, CLIP inference를 다시 수행하지 않는다. Phase 18에서
저장한 동일 이미지의 GT와 Top-N=1 mask prediction만 재표본화한다.

## 2. 동결 입력

### 2.1 평가 조건

- 평가 이미지: Phase 14/17 공통 subset 389장
- GT annotation: 4,155개
- LVIS categories: 1,203개
- IoU type: `segm`
- category hypothesis: **Top-N=1만 사용**
- evaluator: official `LVISEval`, `AR@300`
- point budget, SAM checkpoint, Postprocessor, Qwen red-box prompt,
  CLIP→LVIS mapping은 Phase 18 결과에서 동결

### 2.2 파일과 SHA-256

| 역할 | 파일 | SHA-256 |
|---|---|---|
| LVIS subset GT | `gt/lvis_v1_val_phase14_subset.json` | `ba7a948ae6c27350b36c66b9a311e5237e3c5900388e7a3b7660b609a2655973` |
| DenseGrid | `eval_lvis_mask/topall_product_topn1/DenseGrid-128/DenseGrid-128_topall_qwen_redbox_lvis_mask_predictions.json` | `e1aac5820b8dbf1a090874b3659c215553f0a1eadf1a65735055dcd3ad502773` |
| Uniform | `eval_lvis_mask/topall_product_topn1/UniformOnly-128/UniformOnly-128_topall_qwen_redbox_lvis_mask_predictions.json` | `b991de2777b303935e53c46d75d17edf4421eba5668b449847d867abf09804eb` |
| Hybrid Raw | `eval_lvis_mask/topall_product_topn1/Hybrid-M32-raw-u0.75/Hybrid-M32-raw-u0.75_topall_qwen_redbox_lvis_mask_predictions.json` | `ef761c9e05c56806c6245e088ca6fd16db42f4e499c98d7e76bfade7cb85bf87` |
| Hybrid Rank | `eval_lvis_mask/topall_product_topn1/Hybrid-M32-rank_percentile-u0.75/Hybrid-M32-rank_percentile-u0.75_topall_qwen_redbox_lvis_mask_predictions.json` | `8e0adfb7709d2a38b8d558f7935bba3117a83ab2ea0324bc3a3dc2ab4bc0c052` |

상대 경로의 기준은
`WGSM/SAM evaluation/phase17_controlled_sam_oed/`이다. 실행 시 hash가 다르면
분석을 시작하지 않고 실패해야 한다.

## 3. Resampling unit과 paired 계약

### 3.1 표본추출 단위

독립 표본추출 단위는 **이미지**이다. 각 bootstrap replicate에서 389개 image ID를
복원추출한다.

### 3.2 Paired resampling

한 replicate에서 추출된 image ID와 multiplicity를 네 variant 모두에 동일하게
적용한다. variant별로 서로 다른 image sample을 만들지 않는다.

따라서 replicate `b`의 비교값은 다음과 같다.

$$
\Delta_b(A,B;m)=m_b(A)-m_b(B)
$$

여기서 `m`은 official LVIS metric이며, 동일한 bootstrap image sample에서 계산된
두 variant의 차이다.

### 3.3 중복 image ID 처리

LVIS/COCO 형식은 image ID의 유일성을 요구하므로 같은 원본 이미지가 여러 번
추출되면 각 occurrence에 새로운 synthetic image ID를 배정한다.

- GT image record를 occurrence마다 복제
- 해당 image의 모든 GT annotation을 복제하고 annotation ID도 새로 배정
- 네 variant prediction의 image ID를 동일한 synthetic ID로 치환
- segmentation RLE, category ID, bbox, score는 변경하지 않음
- 원본 image ID→synthetic image ID 매핑을 replicate manifest에 저장

단순히 중복 ID를 한 번만 남기거나 per-image AP를 평균하는 구현은 허용하지 않는다.
LVIS AP는 비선형이므로 매 replicate마다 전체 official evaluation을 다시 수행한다.

## 4. 사전 지정 가설과 검정 순서

모든 effect는 percentage point 단위로 보고한다.

### 4.1 Confirmatory fixed-sequence family

#### Primary hypothesis H1

$$
H_1:\ AP_{HybridRaw} > AP_{Uniform}
$$

#### Key secondary hypothesis H2

$$
H_2:\ APs_{HybridRaw} > APs_{Uniform}
$$

- H1은 two-sided 95% percentile bootstrap CI의 하한이 0보다 클 때 지지된 것으로 판정한다.
- H2는 **H1이 지지된 경우에만** 같은 기준으로 confirmatory 판정한다.
- 이 fixed-sequence gate로 H1/H2 family-wise alpha를 0.05로 유지한다.
- H1이 실패하면 H2의 effect와 CI는 보고하되 exploratory로 표기한다.

### 4.2 Method-selection secondary family

다음 네 비교는 Holm 방식으로 보정한다.

1. Hybrid Raw − DenseGrid의 AP
2. Hybrid Raw − DenseGrid의 APs
3. Hybrid Raw − Hybrid Rank의 AP
4. Hybrid Raw − Hybrid Rank의 APs

보정 전 95% CI와 Holm-adjusted p-value를 함께 보고한다.

### 4.3 Diagnostic family

다음 metric에 대한 Hybrid Raw−각 comparator(DenseGrid, Uniform, Hybrid Rank)
차이는 exploratory diagnostic family로 취급한다.

- AP50, AP75
- APm, APl
- AR@300, ARs@300, ARm@300, ARl@300

이 family 안에서 bootstrap two-sided p-value를 Holm 보정한다. 보정 전 CI도
제시하지만, 보정 후 결과와 exploratory 상태를 명시한다.

## 5. APr/APc/APf 처리

- `APr`은 headline 및 통계적 검정에서 제외한다.
- Phase 18 subset에서 rare category/instance 표본이 너무 적어 APr이 강하게
  양자화되므로 bootstrap CI가 일반적인 연속 effect처럼 해석될 수 없다.
- APr은 rare category 수와 GT instance 수를 동반한 descriptive 값으로만 기록한다.
- APc/APf도 이번 confirmatory family에는 포함하지 않고 descriptive 결과로 남긴다.

## 6. Bootstrap 설정

- RNG: NumPy `Generator(PCG64)`
- seed: `20260803`
- pilot: 100 replicates
- interim stability check: 500 replicates
- primary final result: 1,000 replicates
- optional sensitivity run: 2,000 replicates

2,000회 sensitivity run은 1,000회 결과의 방향을 보고 선택적으로 결론을 바꾸는
용도로 사용하지 않는다. 실행할 경우 같은 seed stream의 첫 1,000회를 그대로
포함하며, Monte Carlo 안정성 확인용으로 별도 표기한다.

각 replicate에서 evaluator error, prediction/GT count mismatch, synthetic ID collision,
variant 간 sample mismatch가 발생하면 해당 replicate를 건너뛰지 않고 전체 실행을
실패시킨다.

## 7. CI와 p-value

- effect estimate: 원본 389-image 평가의 observed difference
- CI: paired bootstrap difference의 2.5/97.5 percentile
- two-sided bootstrap p-value:

$$
p=2\min\left(
\frac{1+\#(\Delta_b\le0)}{B+1},
\frac{1+\#(\Delta_b\ge0)}{B+1}
\right)
$$

최댓값은 1로 제한한다. p-value는 Holm 보정 대상 family별로 분리한다.

추가로 다음 값을 저장한다.

- `P(delta > 0)`
- bootstrap mean/standard deviation
- CI endpoint의 Monte Carlo 변화(500회 대 1,000회)
- replicate별 metric과 pairwise difference

## 8. 필수 무결성 검사

1. 원본 GT image ID는 정확히 389개여야 한다.
2. 네 prediction JSON은 모두 동일한 389개 image ID를 포함해야 한다.
3. 모든 prediction image ID가 GT에 존재해야 한다.
4. synthetic image/annotation ID는 replicate 안에서 유일해야 한다.
5. 네 variant가 replicate마다 동일한 source/synthetic ID mapping을 사용해야 한다.
6. replicate GT annotation 수는 선택된 원본 이미지별 annotation 수에 multiplicity를
   적용한 값과 같아야 한다.
7. 원본 전체 표본을 한 번씩만 넣은 identity evaluation이 Phase 18 metric과 허용
   오차 안에서 일치해야 한다.

## 9. 보고 규칙

Phase 19 결과 문서에는 다음을 모두 포함한다.

- 사전등록 문서와 commit hash
- 입력 파일 hash
- pilot/final replicate 수와 seed
- observed metric 표
- paired effect, CI, raw p, adjusted p
- confirmatory gate 통과 여부
- APr 제외 사유
- bootstrap distribution 시각화
- 실패/누락 replicate 수(정상 실행에서는 0)
- 500회와 1,000회 CI 안정성 비교

CI가 0을 포함하면 “성능이 같다”고 결론 내리지 않고, 현재 표본에서 차이를
확정할 근거가 부족하다고 표현한다.

## 10. 이후 단계에 대한 동결 원칙

### 10.1 Phase 20 provenance 분석과 dev/validation

389장의 70/30 분할을 사용하기 전에 dense-medium subset이 validation에 몇 장
남는지 먼저 계산한다. validation dense subset이 10장 미만이면 internal validation은
AP/APs headline 확인에만 사용하고, dense-medium 세부 결론은 신규 held-out까지
보류한다.

### 10.2 Wavelet-necessity ablation

Sobel/Canny/Laplacian comparator는 단일 scale로 사용하지 않는다. 동일한 Gaussian
pyramid/blur scale에서 response를 만들고, SWT variant와 같은 threshold, morphology,
CC, cross-scale association, candidate cap을 적용한다. 이 ablation은
“multi-scale vs single-scale”이 아니라 “wavelet response vs multi-scale gradient/edge
response”를 비교해야 한다.

### 10.3 External baseline

External baseline은 두 표로 구분한다.

- 389-image dev sanity comparison
- Phase 24와 동일한 held-out image set의 final comparison

최종 논문 표에서 external baseline과 WGSM을 비교할 때 image set, GT, evaluator,
category mapping 조건이 동일해야 한다. proposal generator와 decoder workload가 다른
점은 별도 confound로 명시한다.

## 11. 변경 정책

이 문서의 confirmatory 가설, 입력, seed, metric family, alpha/gating 규칙은 Phase 19
결과 확인 후 수정하지 않는다. 구현상 오류로 변경이 필요하면 기존 문서를 덮어쓰지
않고 amendment를 추가하며, 변경 사유와 결과 열람 여부를 커밋 기록에 남긴다.
