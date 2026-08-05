# Minival Supporting Experiments Report — Non-B4096 Results and Diagnostic Evidence

작성일: 2026-08-05  
권장 저장 위치: `WGSM/reports/MINIVAL_SUPPORTING_EXPERIMENTS_REPORT.md`

이 문서는 B4096 held-out 500 본 실험을 제외하고, WGSM의 설계 방향을 결정하는 데 의미 있었던 supporting experiments를 정리한다. 특히 성능 개선 신호가 있었던 실험, 성능 저하 원인을 좁힌 진단 실험, 그리고 supervisor baseline과의 비교를 가능하게 만든 protocol validation을 중심으로 작성했다.

## 1. Executive summary

핵심 결론은 다음과 같다.

1. Production Uniform-AMG baseline은 정확히 재현되었다.
   - Overall 70.14%, Small 48.64%, Medium 86.72%, Large 96.55%
   - Proposals 586,207
   - 이로써 evaluator/protocol이 supervisor table과 일치함을 확인했다.

2. B512 500-image confirmatory에서는 `WGSM-u0.9375-B512`가 가장 강한 small-object 개선 신호를 보였다.
   - Uniform Small 20.69% → u0.9375 Small 23.02%
   - Delta +2.34%p

3. B512 full Minival에서는 u0.9375의 효과가 유지되지만 작아졌다.
   - Uniform Small 21.45% → u0.9375 Small 21.96%
   - Delta +0.51%p
   - 즉, 방향은 양수지만 큰 성능 향상은 아니다.

4. u0.875 scale-up 3000장에서는 효과가 약했다.
   - Uniform Small 21.25% → u0.875 Small 21.46%
   - Delta +0.21%p
   - 따라서 u0.875보다 u0.9375가 더 안정적인 후보로 보인다.

5. 진단 실험들은 aggressive WGSM의 실패 이유를 설명해준다.
   - wavelet-guided points가 boundary/thin-object 근처에 몰리면 SAM proposal IoU가 불안정해진다.
   - point가 GT 근처에 있어도 final proposal box가 IoU≥0.50을 넘지 못하면 recall 실패로 기록된다.
   - H1/H3는 query-level 효율이 나쁘지 않지만, 중복 coverage와 H2 boundary failure가 순이익을 줄인다.

## 2. Protocol validation: production baseline reproduction

### Purpose

Supervisor가 제시한 baseline table과 동일한 protocol을 우리 evaluator에서 재현할 수 있는지 확인했다. 이 단계가 중요한 이유는 이후 WGSM 결과가 기존 AP/AR, VLM evaluation이 아니라 “SAM proposal recall” 기준으로 비교되어야 하기 때문이다.

### Artifacts

- Run directory: `WGSM/SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1`
- Summary JSON: `production_uniform_amg_5000_v1_part00000_custom_amg.summary.json`
- Recall CSV: `recall_bbox_area/minival_proposal_recall_by_threshold.csv`

### Settings

| Item | Setting |
|---|---|
| Dataset | LVIS Minival official GT with local 5,000 image manifest |
| Mode | Production Uniform AMG |
| Point budget | 4096 uniform points / image equivalent |
| `pred_iou_thresh` | 0.50 |
| Evaluation | class-agnostic bbox Recall@IoU≥0.50 |

### Computation

| Method | Images | Input points | SAM seconds | SAM hours | Proposals | Proposals / image |
|---|---:|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 5,000 | 20,480,000 | 41,624.70 | 11.56 | 586,207 | 117.24 |

### Result

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 586,207 | 70.14% | 79.22% | 70.75% | 70.05% | 48.64% | 86.72% | 96.55% |

### Interpretation

이 값은 supervisor table의 `70.14% / 48.64% / 86.72% / 96.55%`와 소수점까지 일치한다. 따라서 이후 보고에서 사용할 proposal recall evaluator는 baseline protocol과 일치한다고 말할 수 있다.

## 3. B512 500-image confirmatory experiment

### Purpose

50-image pilot에서 `u0.875`와 `u0.9375`가 aggressive `u0.75`보다 안정적으로 보였기 때문에, 500장으로 확장해 실제 개선 신호가 유지되는지 확인했다.

### Artifacts

- Run directory: `WGSM/SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1`
- Analysis plan: `MINIVAL500_B512_ANALYSIS_PLAN.md`
- Summary JSON: `minival500_b512_uniform_fraction_confirmatory_v1_part00000_custom_amg.summary.json`
- Recall CSV: `recall_bbox_area/minival_proposal_recall_by_threshold.csv`

### Settings

| Item | Setting |
|---|---|
| Images | 500 |
| Mode | `custom_amg` |
| Point budget | 512 points / image |
| Variants | Uniform, u0.75, u0.875, u0.9375 |
| `points_batch_size` | 64 |
| `pred_iou_thresh` | 0.50 |
| `stability_thresh` | 0.75 |
| Evaluation | bbox-area class-agnostic Recall@IoU≥0.50 |

### Computation

| Variant | Images | Input points | SAM seconds | SAM sec / image | Proposals | Proposals / image |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 500 | 256,000 | 521.58 | 1.04 | 29,689 | 59.38 |
| WGSM-u0.75-B512 | 500 | 256,000 | 521.19 | 1.04 | 29,298 | 58.60 |
| WGSM-u0.875-B512 | 500 | 256,000 | 521.41 | 1.04 | 29,857 | 59.71 |
| WGSM-u0.9375-B512 | 500 | 256,000 | 521.44 | 1.04 | 29,648 | 59.30 |

### Result

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 29,689 | 52.44% | 88.24% | 59.08% | 51.83% | 20.69% | 76.41% | 94.83% |
| WGSM-u0.75-B512 | 29,298 | 51.93% | 76.47% | 57.14% | 51.46% | 20.41% | 75.32% | 94.74% |
| WGSM-u0.875-B512 | 29,857 | 53.06% | 76.47% | 56.17% | 52.75% | 21.68% | 76.51% | 95.39% |
| WGSM-u0.9375-B512 | 29,648 | 53.33% | 88.24% | 58.35% | 52.84% | 23.02% | 75.53% | 95.02% |

Delta vs Uniform:

| Method | Δ Overall | Δ Small | Δ Medium | Δ Large | Interpretation |
|---|---:|---:|---:|---:|---|
| WGSM-u0.75-B512 | -0.51%p | -0.27%p | -1.08%p | -0.09%p | Aggressive weighting is harmful/unstable |
| WGSM-u0.875-B512 | +0.62%p | +1.00%p | +0.10%p | +0.55%p | Positive but moderate |
| WGSM-u0.9375-B512 | +0.89%p | +2.34%p | -0.88%p | +0.18%p | Strongest small-object signal |

### Interpretation

이 실험에서 가장 중요한 발견은 `u0.9375`가 small recall을 크게 올렸다는 점이다. 다만 이 실험의 primary hypothesis가 u0.875에 가까웠고, u0.9375는 탐색적/secondary 성격이 강했기 때문에, 이 결과만으로 headline을 즉시 바꾸는 것은 조심해야 한다. 이후 full Minival B512와 B4096 transfer에서 u0.9375를 추가 확인한 이유가 여기에 있다.

## 4. B512 full Minival u0.9375 final confirmation

### Purpose

500장 subset에서 보인 u0.9375의 개선 신호가 official Minival 전체에서도 유지되는지 확인했다.

### Artifacts

- Run directory: `WGSM/SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1`
- Completion marker: `MINIVAL4259_B512_U09375_FINAL_COMPLETE.txt`
- Summary JSON: `minival4259_b512_u09375_final_v1_part00000_custom_amg.summary.json`
- Recall CSV, bbox-area: `recall_full_bbox_area/minival_proposal_recall_by_threshold.csv`
- Recall CSV, annotation-area: `recall_full_annotation_area/minival_proposal_recall_by_threshold.csv`

### Settings

| Item | Setting |
|---|---|
| Full evaluation images | 4,809 official Minival images |
| Newly generated held-out remainder | 4,259 images |
| Reused existing data | previous 50 + 500 image u0.9375/Uniform outputs |
| Point budget | 512 points / image |
| Mode | `custom_amg` |
| Variants | Uniform-B512, WGSM-u0.9375-B512 |
| `points_batch_size` | 64 |
| Evaluation | bbox-area and annotation-area class-agnostic Recall@IoU≥0.50 |

### Computation

The summary JSON for this run was affected by resume/restart bookkeeping, so `completed` and `proposal` counts inside the summary should not be used as final run counts. The reliable final counts are taken from the combined recall CSV.

Recorded SAM generation time for the newly generated 4,259-image remainder:

| Variant | Input points recorded | SAM seconds | SAM hours |
|---|---:|---:|---:|
| Uniform-B512 | 2,146,816 | 4,370.45 | 1.21 |
| WGSM-u0.9375-B512 | 2,146,304 | 4,367.99 | 1.21 |

Final combined evaluation proposal counts:

| Method | Full Minival proposals | Proposals / image |
|---|---:|---:|
| Uniform-B512 | 287,413 | 59.77 |
| WGSM-u0.9375-B512 | 288,219 | 59.93 |

### Bbox-area result

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 287,413 | 53.10% | 61.57% | 53.68% | 53.02% | 21.45% | 76.23% | 94.25% |
| WGSM-u0.9375-B512 | 288,219 | 53.22% | 61.57% | 52.72% | 53.21% | 21.96% | 75.94% | 94.07% |

Delta vs Uniform:

| Metric | Delta |
|---|---:|
| Proposal count | +806 (+0.28%) |
| Overall Recall | +0.12%p |
| Small Recall | +0.51%p |
| Medium Recall | -0.28%p |
| Large Recall | -0.18%p |

### Annotation-area result

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B512 | 53.10% | 28.84% | 87.60% | 96.64% |
| WGSM-u0.9375-B512 | 53.22% | 29.16% | 87.42% | 96.46% |

### Interpretation

Full Minival B512 결과는 u0.9375가 small recall을 올리는 방향은 유지하지만, 500장 subset에서 보였던 +2.34%p보다 훨씬 작은 +0.51%p로 축소됨을 보여준다.

따라서 안전한 해석은 다음과 같다.

- u0.9375는 aggressive WGSM보다 안정적이다.
- full Minival에서도 small recall 개선 방향은 유지된다.
- 그러나 B512에서의 개선폭은 작기 때문에, 최종 주장은 B4096 full Minival 결과까지 기다려야 한다.

## 5. B512 u0.875 scale-up 3000

### Purpose

500장 confirmatory에서 primary였던 u0.875가 통계적으로 확실한 개선인지 확인하기 위해, 기존 pilot/confirmatory 이미지와 겹치지 않는 3000장으로 확장했다.

### Artifacts

- Run directory: `WGSM/SAM evaluation/minival_proposal_protocol/minival_scaleup_u0875_v1`
- Summary JSON: `minival_scaleup_u0875_v1_part00000_custom_amg.summary.json`
- Recall CSV: `recall_bbox_area/minival_proposal_recall_by_threshold.csv`

### Result

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 178,270 | 53.28% | 56.55% | 51.20% | 53.40% | 21.25% | 76.58% | 94.25% |
| WGSM-u0.875-B512 | 180,098 | 53.38% | 60.12% | 51.74% | 53.44% | 21.46% | 76.43% | 94.45% |

Delta vs Uniform:

| Metric | Delta |
|---|---:|
| Proposal count | +1,828 (+1.03%) |
| Overall Recall | +0.09%p |
| Small Recall | +0.21%p |
| Medium Recall | -0.14%p |
| Large Recall | +0.20%p |

### Interpretation

u0.875는 3000장 scale-up에서 약한 양수 신호만 보였다. 이 결과는 u0.875를 강하게 주장하기 어렵다는 쪽에 가깝다. 반대로, u0.9375가 더 보수적인 policy로서 왜 이후 주 후보가 되었는지 설명하는 근거가 된다.

## 6. Earlier budget curve and diagnostic experiments

이 섹션의 실험들은 headline claim보다는 “왜 어떤 policy가 실패하거나 성공하는가”를 이해하기 위한 진단 목적이 강하다.

### 6.1 50-image prompt budget curve

Run directory:

`WGSM/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected`

Purpose:

- Uniform, DenseGrid, Hybrid-M32를 같은 image subset과 같은 point budget에서 비교
- B128, B256, B512, B1024, B4096 across-budget behavior 확인

Main lesson:

- 저예산에서는 WGSM이 일부 효율 신호를 보였지만, budget이 커질수록 uniform coverage의 장점이 커지고 WGSM의 region concentration/redundancy 문제가 드러났다.
- 50장 결과는 방향성 진단에는 유용하지만, sample size가 작기 때문에 최종 성능 claim에는 부적합하다.

### 6.2 Mode ablation: `custom_amg` vs `point_prompt`

Run directory:

`WGSM/SAM evaluation/minival_proposal_protocol/minival50_mode_ablation_b512_v1`

Purpose:

- WGSM 성능 저하가 SAM internal AMG filtering/NMS와 관련 있는지 확인
- 같은 512-point budget에서 `custom_amg`와 direct `point_prompt` 경로 비교

Observed lesson:

- `point_prompt`는 거의 모든 point를 proposal로 살리는 경향이 있어 proposal 수가 크게 증가한다.
- 그러나 SAM score가 좁은 범위에 몰려 proposal ranking/filtering이 비효율적이었다.
- 따라서 supervisor가 원하는 “proposal-efficient recall” 관점에서는 `custom_amg` 경로가 더 적절하다.

Interpretation:

이 실험은 “기존 검증 파이프라인에서 WGSM이 좋아 보이는데 왜 새 minival protocol에서는 다르게 보이는가”라는 질문을 설명하는 데 중요하다. 두 경로는 proposal 생성과 내부 filtering 방식이 다르므로, 결과를 직접 섞어 해석하면 안 된다.

### 6.3 NMS / within-crop IoU ablations

Representative directories:

- `WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_custom_nms_ablation_v1`
- `WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_within_crop_iou_ablation_v1`

Purpose:

- WGSM의 clustered points가 SAM 내부 NMS에서 더 많이 제거되는지 확인
- `gen_nms_thresh`, `within_crop_iou` 변화가 recall/proposal count를 회복시키는지 확인

Main lesson:

- 단순히 NMS threshold를 조정하는 것만으로는 큰 회복이 관측되지 않았다.
- 한때 인자 wiring 문제가 의심되었고 이후 override 경로를 점검했지만, 최종적으로 성능 저하 원인을 NMS 하나로 설명하기는 어렵다.

Interpretation:

NMS는 가능한 상호작용 요인 중 하나지만, primary failure cause로 보기에는 증거가 약하다.

### 6.4 Confidence / stability filter and boundary hypothesis

Representative directories:

- `WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_confidence_stability_ablation_v1`
- `WGSM/SAM evaluation/minival_proposal_protocol/minival50_query_gt_geometry_audit_v1`
- `WGSM/SAM evaluation/minival_proposal_protocol/minival50_query_gt_geometry_audit_v2_segmentation`

Purpose:

- Wavelet-guided points가 object interior가 아니라 boundary/thin structure에 몰릴 때 SAM mask quality가 낮아지는지 확인
- Query point의 GT geometry 관계와 hit rate를 분석

Key qualitative lesson:

- 작은 객체, 특히 얇은 객체는 point가 근처에 있어도 final proposal bbox IoU가 0.50을 넘기 어렵다.
- 경계 근처 point는 SAM의 multimask 후보를 애매하게 만들 수 있고, confidence/stability filtering에서 손해를 볼 수 있다.
- H1/H3는 query-level 효율이 나쁘지 않지만, H2는 boundary 성향이 강하고, 전체적으로는 중복 coverage가 순이익을 줄인다.

Interpretation:

이 진단은 aggressive wavelet weighting이 왜 Uniform보다 항상 좋아지지 않는지 설명해준다. 그래서 최종 후보가 `u0.75`나 `u0.875`가 아니라 더 보수적인 `u0.9375`로 이동했다.

## 7. Overall learning trajectory

이번 실험 흐름은 단순히 “성능이 올랐다/안 올랐다”가 아니라, WGSM을 어떤 방식으로 써야 하는지 점점 좁혀간 과정이다.

1. 처음에는 wavelet-guided points를 많이 넣으면 small recall이 크게 오를 것이라고 기대했다.
2. 그러나 aggressive WGSM은 coverage redundancy와 boundary sensitivity 때문에 불안정했다.
3. 50/500장 실험에서 uniform component를 많이 유지하는 u0.875/u0.9375가 더 안정적으로 보였다.
4. 3000장 u0.875 scale-up에서는 효과가 매우 약했다.
5. 500장 B512와 full Minival B512에서는 u0.9375가 small recall에서 일관된 양수 신호를 보였다.
6. B4096 held-out 500에서는 u0.9375가 가장 의미 있는 결과를 냈다.

즉 현재까지의 가장 안전한 연구 결론은:

> WGSM은 uniform grid를 대체하는 방식으로 쓰면 불안정하지만, uniform coverage를 거의 유지한 상태에서 conservative structural bias를 추가하는 방식으로 쓰면 small-object proposal recall을 소폭 개선할 수 있다.

## 8. Recommended report positioning

발표/보고에서는 다음 순서를 추천한다.

1. Production baseline reproduction으로 protocol 신뢰성 확보
2. B512 500장과 full Minival B512로 u0.9375 policy의 등장 배경 설명
3. Diagnostic experiments로 aggressive WGSM이 왜 실패했는지 설명
4. B4096 held-out 500 결과를 현재 가장 강한 positive result로 제시
5. Full Minival B4096은 진행 중이며, 최종 conclusion gate로 남겨두기

## 9. Limitations

1. B512 full Minival의 u0.9375 개선폭은 작다.
2. u0.875는 scale-up에서 강한 신호를 보이지 않았다.
3. 여러 diagnostic experiment는 50-image subset 기반이므로 원인 분석에는 유용하지만 정량 claim에는 제한이 있다.
4. full B4096 Minival 결과가 아직 최종 확정되지 않았다.
5. 이 문서의 대부분은 proposal recall 단계이며, VLM labeling과 final open-ended detection AP까지 연결된 end-to-end 성능 claim은 별도 문서에서 다뤄야 한다.

## 10. Recommended next actions

1. Full Minival B4096 run 완료 및 bbox/annotation recall 평가.
2. Full B4096에서 Uniform vs WGSM-u0.9375 paired bootstrap 수행.
3. Full B4096 결과가 positive면 B4096 report의 conclusion을 업데이트.
4. Full B4096 결과가 flat이면, 최종 story를 “conservative WGSM gives small but inconsistent proposal-recall gains; diagnostics explain boundary/redundancy failure modes”로 조정.
5. VLM bridge / final detection AP 문서는 proposal-recall 문서와 분리해 작성.

