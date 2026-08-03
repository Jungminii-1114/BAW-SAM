# Phase 22 실행 가이드 — Wavelet Necessity Ablation

## 이번 단계에서 확인하려는 것

이번 실험은 단순히 새로운 연산자의 성능 순위를 정하는 실험이 아니다. 핵심 질문은 다음과 같다.

> WGSM의 이득이 SWT 고유의 wavelet 표현에서 발생하는가, 아니면 일반적인 multi-scale response-guided prompting에서도 재현되는가?

따라서 SWT만 3-scale이고 비교군은 single-scale인 불공정한 구성을 피했다. Sobel과 LoG도 사전 고정한 Gaussian scale `sigma={1,2,4}`에서 계산하며, 세 연산자 모두 동일한 percentile normalization과 downstream 파이프라인을 통과한다.

## 구현된 비교군

- `swt_haar_l3`: 기존 SWT-Haar 3-level 기준선
- `gaussian_sobel_l3`: Gaussian pyramid의 Sobel L2 gradient magnitude
- `gaussian_log_l3`: Gaussian pyramid의 absolute Laplacian response

공통 응답 계약은 다음과 같다.

- level key: `1,2,3`
- shape: 원본 이미지의 `(H,W)`
- dtype/range: `float32`, `[0,1]`
- normalization: percentile 1–99, epsilon `1e-8`, flat-span guard `1e-6`
- NaN/Inf 금지

## 동결된 조건

- Threshold: quantile
- Morphology: isolated-only
- CC/Component Filter/Association/Sampling Region: 기존 config
- H1/H2/H3/Jitter/Region Score: 기존 config
- representative budget variant: `Hybrid-M32-raw-u0.75`
- total prompt budget: 128
- max active regions: 32
- stage quality: raw
- uniform fraction: 0.75
- SAM checkpoint와 Postprocessor: 기존 Phase 14와 동일

## 실행 순서

### 1. 계약 테스트 + 5장 실제 이미지 smoke

```bash
cd /mnt/nvme1/Jungmin/WGSM
bash run_phase22_wavelet_necessity.sh smoke
```

이 단계는 다음을 확인한다.

- SWT adapter가 기존 SWT normalized response를 bitwise 동일하게 보존하는가
- 세 연산자의 shape/range/flat-image guard가 정상인가
- 실제 이미지에서 level별 response, threshold support, region이 합리적인가
- 세 연산자 모두 128 points → 128 SAM masks 계약을 유지하는가

대표 시각화는 다음 경로에 저장된다.

```text
SAM evaluation/phase22_wavelet_necessity/response_smoke_5img_v1/
```

각 montage의 행은 연산자, 열은 원본/Level 1/Level 2/Level 3/threshold union/region overlay다.

### 2. 50장 front-end density/runtime 진단

```bash
cd /mnt/nvme1/Jungmin/WGSM
bash run_phase22_wavelet_necessity.sh frontend50
```

이 단계에서는 SAM을 실행하지 않는다. 연산자별 성능 차이가 단순히 더 많은 foreground/component/region/candidate를 만들어서 생긴 것인지 먼저 진단한다.

주요 출력:

- `phase22_candidate_count_by_operator.csv`: 이미지×연산자 상세값
- `phase22_candidate_count_by_operator_summary.csv`: 연산자 평균
- `phase22_frontend_diagnostic_summary.json`: 실패 및 동결 계약 요약

반드시 확인할 항목:

- level별 foreground ratio
- raw/filtered CC 수와 component cap 발동 여부
- singleton/multilevel region 수
- H1/H2/H3 후보 수
- response 계산 시간과 전체 front-end 시간

### 3. 400장 frozen-config end-to-end

Smoke와 50장 진단이 정상일 때만 실행한다.

```bash
cd /mnt/nvme1/Jungmin/WGSM
bash run_phase22_wavelet_necessity.sh full400
```

각 연산자에 대해 Phase 14와 동일하게 앞 400장을 실행하며 LVIS annotation이 있는 약 389개 case가 평가된다. 이 단계는 raw SAM mask 저장, postprocess 기반 LVIS metric, size-stratified metric까지 수행한다.

출력 루트:

```text
SAM evaluation/phase22_wavelet_necessity/frozen_config_400img_v1/
├── swt_haar_l3/
├── gaussian_sobel_l3/
└── gaussian_log_l3/
```

## 진행/중단 기준

다음 중 하나라도 발생하면 400장 실행 전에 중단하고 원인을 확인한다.

- response level/shape/range 계약 실패
- SWT adapter와 기존 SWT 결과 불일치
- 5장 중 pipeline/SAM validation failure 발생
- 특정 연산자에서 component cap이 거의 모든 level/image에 포화
- 특정 연산자의 region/candidate 수가 SWT보다 극단적으로 증가 또는 붕괴

50장 count 차이가 크더라도 그 자체가 구현 오류라는 뜻은 아니다. 다만 그 경우 frozen-config 성능 차이를 곧바로 “wavelet 고유 효과”로 해석하면 안 되며, 다음 단계에서 SWT 기준 candidate-count matching calibration이 필요하다.

## 400장 이후

1. 세 run의 raw/postprocess small-object oracle 비교
2. 동일 proposal에 Qwen red-box + CLIP→LVIS mapping 적용
3. Category Top-N=1의 AP/APs 비교
4. SWT−Sobel, SWT−LoG image-paired bootstrap + Holm 보정
5. dev에서만 threshold/count matching calibration
6. count-matched 설정을 별도 held-out subset에 고정 적용

