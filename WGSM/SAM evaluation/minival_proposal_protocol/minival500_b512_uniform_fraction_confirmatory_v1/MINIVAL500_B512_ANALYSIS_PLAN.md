# Minival 500장 B512 Uniform-Fraction 확인 실험 사전 분석 계획

## 1. 목적

50장 탐색 실험에서 `Hybrid-M32-raw-u0.875`는 `UniformOnly-128`과 가장 가까운 결과를 냈다.
그러나 50장은 정책 선택과 결론 검증에 동시에 쓰기에는 너무 작고, paired bootstrap 신뢰구간도 0을
포함했다. 이 실험은 **50장에서 고른 u0.875 정책이 서로 겹치지 않는 500장 표본에서 Uniform보다
Small-object proposal recall을 높이는지** 확인한다.

이 문서는 500장 결과를 읽기 전에 분석 규칙을 동결하기 위한 사전 계획이다. 50장 결과를 근거로
u0.875를 primary candidate로 지정하되, 500장 결과를 본 뒤 다른 비율로 headline을 바꾸지 않는다.

## 2. 고정된 실험 조건

- 평가 집합: 공식 LVIS minival 4,809장 중 50장 pilot과 겹치지 않는 500장
- 표본 추출: 고정 난수 seed `20260804`
- SAM checkpoint: `sam2.1_l.pt`
- prompt budget: 이미지당 512 point
- proposal mode: `custom_amg`
- SAM generation/filter/NMS 설정: 50장 refinement 실험과 동일
- score operating point: proposal score `>= 0.50`
- hit 정의: class-agnostic bbox IoU `>= 0.50`인 proposal이 GT마다 하나 이상 존재
- size bucket primary definition: GT bbox area 기준 COCO small/medium/large
- 비교 정책:
  - `UniformOnly-128`
  - `Hybrid-M32-raw-u0.75`
  - `Hybrid-M32-raw-u0.875`
  - `Hybrid-M32-raw-u0.9375`

정책 이름의 `UniformOnly-128`은 역사적으로 유지된 label이며, 이 실험의 실제 budget은 모든 정책이
512로 동일하다.

## 3. 사전 지정 가설과 지표

### Primary comparison

`Hybrid-M32-raw-u0.875` 대 `UniformOnly-128`의 **bbox-area Small Recall@0.50** 차이를 primary로 둔다.
이미지 단위 paired bootstrap 10,000회, seed `20260804`로 차이의 95% 신뢰구간을 계산한다.

### Secondary metrics

- bbox-area Overall / Medium / Large Recall@0.50
- annotation-area Overall / Small / Medium / Large Recall@0.50
- retained proposal 수와 recall-vs-proposal-count 관계
- 동일 전역 proposal 수로 맞춘 common Top-K 비교
- 이미지별 승/패/동률과 GT density별 분해

Secondary 결과는 원인 해석과 robustness 용도이며 primary 결론을 대체하지 않는다.

## 4. 판정 규칙

다음 세 수준으로 보고한다.

1. **명확한 개선**: u0.875−Uniform Small 차이의 paired 95% CI 하한이 0보다 크고, Overall에서
   실질적인 손실이 관찰되지 않는다.
2. **불확실/동률**: point estimate가 양수여도 CI가 0을 포함하거나, Small 이득과 Overall 손실이
   함께 나타난다.
3. **반증**: Small 차이의 point estimate가 음수이고 CI 상한도 0보다 작다.

Overall의 “실질적 손실”에는 임의의 사후 임계값을 새로 만들지 않고 point estimate와 95% CI를
그대로 보고한다.

## 5. 다중 비교와 탐색 정책 처리

- u0.875 대 Uniform만 primary다.
- u0.75와 u0.9375는 사전 지정 secondary ablation이다.
- secondary 정책이 우연히 가장 높아도 이를 새 primary 결과처럼 바꾸지 않는다.
- size/area 정의, score threshold 또는 Top-K를 결과를 본 뒤 바꾸지 않는다.
- common Top-K는 proposal-count 민감도를 보는 보조 분석이며 자연 score>=0.50 결과보다 우선하지
  않는다.

## 6. 해석 범위

500장은 50장 pilot보다 강한 내부 확인 실험이지만 공식 minival 전체 4,809장 결론은 아니다.
500장 결과가 긍정적이어도 최종 주장은 동일 설정의 전체 4,809장 평가에서 다시 확인해야 한다.
반대로 500장에서 반증되면 50장 u0.875 이득은 탐색 표본 변동으로 분류하고 비율 튜닝을 중단한다.

## 7. 재현 파일

- 실행 스크립트: `WGSM/run_minival500_b512_uniform_fraction_confirmatory.sh`
- 결과 디렉터리: 이 문서가 위치한 디렉터리
- 50장 탐색 실험: `minival50_b512_uniform_fraction_refinement_v1/`
- 50장 불확실성/공정성 분석: `minival50_b512_policy_uncertainty_v1/`

