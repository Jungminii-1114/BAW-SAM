# Minival Held-out 500 — B4096 Proposal-Budget Transfer Report

작성일: 2026-08-05  
권장 저장 위치: `WGSM/reports/MINIVAL_B4096_TRANSFER_REPORT.md`  
핵심 실험 경로: `WGSM/SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/run_b4096_500img_u0875_u09375_v1`

## 1. Executive summary

이 실험은 supervisor baseline과 가장 가까운 형태로 WGSM을 검증하기 위해 수행한 500-image held-out Minival 실험이다. 핵심 질문은 다음과 같다.

> 같은 4096-point prompt budget에서, Wavelet-guided sampling이 Uniform grid보다 class-agnostic proposal recall, 특히 Small-object recall을 높이는가?

결론부터 말하면, 500장 held-out subset 기준에서는 `WGSM-u0.9375-B4096`이 가장 좋은 결과를 보였다.

| Method | Proposals | Proposals / image | Overall Recall | Small Recall | Medium Recall | Large Recall |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 58,094 | 116.19 | 70.53% | 48.28% | 87.10% | 95.88% |
| WGSM-u0.875-B4096 | 59,086 | 118.17 | 70.84% | 48.74% | 87.37% | 95.88% |
| WGSM-u0.9375-B4096 | 58,926 | 117.85 | 71.24% | 49.36% | 87.63% | 95.98% |

Uniform 대비 `WGSM-u0.9375-B4096`의 변화량은 다음과 같다.

| Metric | Delta vs Uniform |
|---|---:|
| Proposal count | +832 proposals (+1.43%) |
| Overall Recall | +0.71%p |
| Small Recall | +1.08%p |
| Medium Recall | +0.53%p |
| Large Recall | +0.10%p |

해석: 이 결과는 “더 많은 proposal을 무작정 써서 recall을 올린 것”이라기보다, 거의 같은 proposal/image 범위에서 small-object recall을 소폭 개선한 결과다. 특히 supervisor baseline의 핵심 약점이 small object였다는 점에서, 발표/보고용으로 가장 의미 있는 완료 실험이다.

이후 official full Minival B4096 평가까지 완료했다. Full Minival에서도 `WGSM-u0.9375-B4096`은 Uniform보다 약간 높은 recall을 보였지만, held-out 500장에서 관측된 개선폭보다는 훨씬 작았다. 따라서 최종 해석은 “강한 성능 향상”이 아니라, **동일 B4096 조건에서 거의 동률이며 very small positive trend가 유지됨**에 가깝다.

## 2. Why this experiment matters

초기 WGSM 실험들은 주로 128/512-point budget 또는 50/500/3000장 subset에서 진행되었다. 그러나 supervisor가 제시한 production baseline은 다음 조건을 따른다.

- LVIS Minival 기준
- SAM automatic mask generation 계열
- `points_per_side=64`, 즉 4096 uniform points에 해당하는 dense prompt budget
- `pred_iou_thresh=0.50`
- class-agnostic proposal recall: GT box 하나당 IoU ≥ 0.50인 proposal이 하나라도 있으면 recovered
- label/VLM/classification을 포함하지 않는 순수 localization upper bound

따라서 B4096 조건에서 WGSM을 비교하는 것은 연구의 “동일 조건 비교”를 위해 필수적이다. 이 실험은 full Minival에 앞서, 기존 pilot/confirmatory/scale-up 실험과 겹치지 않는 500장 held-out split에서 빠르게 transfer 가능성을 확인하기 위한 실험이다.

## 3. Experimental setup

### Dataset

| Item | Setting |
|---|---|
| Dataset | LVIS Minival official annotations |
| GT file | `data/annotations/lvis_v1_minival.json` |
| Image directory | `data/val2017` |
| Evaluation subset | 500 official Minival images |
| Split property | Previous pilot/confirmatory/scale-up images excluded |
| Selection artifact | `heldout_500_b4096_selection_summary.json` |

이 500장은 기존 pilot 50장, B512 confirmatory 500장, scale-up 3000장 등과 겹치지 않도록 구성되었다. 즉, u0.9375가 이미 좋아 보였던 데이터에 다시 맞춘 것이 아니라, 새로운 held-out subset에서 transfer를 확인한 실험이다.

### Proposal generation

| Item | Setting |
|---|---|
| SAM checkpoint | `sam2.1_l.pt` |
| Generation mode | `custom_amg` |
| Total point budget | 4096 points / image |
| Variants | `UniformOnly-128`, `Hybrid-M32-raw-u0.875`, `Hybrid-M32-raw-u0.9375` |
| `points_batch_size` | 128 |
| `crop_n_layers` | 0 |
| `pred_iou_thresh` | 0.50 |
| `stability_thresh` | 0.75 |
| `gen_nms_thresh` | 0.70 |
| `within_crop_iou` | 0.70 |
| Query provenance | saved |

`u0.875`와 `u0.9375`는 uniform budget을 얼마나 유지할지 조절하는 WGSM policy다. 값이 클수록 uniform component가 더 강하고, wavelet-guided weighted component는 더 보수적으로 들어간다.

### Evaluation

| Item | Setting |
|---|---|
| Metric | Class-agnostic bbox Recall@IoU≥0.50 |
| Matching | GT box별로 IoU≥0.50 proposal이 하나라도 있으면 recovered |
| Category labels | Ignored |
| Main area source | bbox area |
| Auxiliary area source | annotation area |
| Proposal count scope | selected GT images |

이 평가는 VLM classification, CLIP-LVIS mapping, AP/AR 공식 detection evaluation이 아니다. 순수 SAM proposal generation 단계의 localization recall이다.

## 4. Runtime and computation log

주요 기록물:

- Summary JSON: `minival500_b4096_transfer_v1_part00000_custom_amg.summary.json`
- Recall CSV, bbox-area: `recall_bbox_area/minival_proposal_recall_by_threshold.csv`
- Recall CSV, annotation-area: `recall_annotation_area/minival_proposal_recall_by_threshold.csv`
- Queue log: `WGSM/run_after_current_minival_queue.log`
- Completion marker: `MINIVAL500_B4096_TRANSFER_COMPLETE.txt`

Per-variant SAM runtime:

| Variant | Completed images | Input points | SAM seconds | SAM sec / image | Proposals | Proposals / image |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 500 | 2,048,000 | 2,903.20 | 5.81 | 58,094 | 116.19 |
| WGSM-u0.875-B4096 | 500 | 2,048,000 | 2,903.40 | 5.81 | 59,086 | 118.17 |
| WGSM-u0.9375-B4096 | 500 | 2,048,000 | 2,903.87 | 5.81 | 58,926 | 117.85 |

Runtime interpretation:

- Variant별 SAM time은 거의 동일하다.
- WGSM query allocation 자체는 SAM inference 시간에 비해 큰 overhead로 관측되지 않았다.
- 3개 variant 전체의 SAM compute 합은 약 8,710초, 즉 약 2.42시간이다.
- 전체 queue 기준 완료 시각은 `2026-08-05 04:28:31 KST`로 기록되어 있다. 단, queue log에는 이전 dependency/waiting 단계도 포함되므로 순수 B4096 generation wall-clock과는 구분해야 한다.

## 5. Main bbox-area recall results

Score threshold는 supervisor baseline과 같은 `0.50`이다.

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 58,094 | 70.53% | 86.67% | 83.72% | 69.83% | 48.28% | 87.10% | 95.88% |
| WGSM-u0.875-B4096 | 59,086 | 70.84% | 80.00% | 84.50% | 70.14% | 48.74% | 87.37% | 95.88% |
| WGSM-u0.9375-B4096 | 58,926 | 71.24% | 86.67% | 83.72% | 70.58% | 49.36% | 87.63% | 95.98% |

Delta vs Uniform:

| Method | Δ Proposals | Δ Overall | Δ Rare | Δ Common | Δ Frequent | Δ Small | Δ Medium | Δ Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WGSM-u0.875-B4096 | +992 | +0.31%p | -6.67%p | +0.78%p | +0.31%p | +0.46%p | +0.27%p | +0.00%p |
| WGSM-u0.9375-B4096 | +832 | +0.71%p | +0.00%p | +0.00%p | +0.75%p | +1.08%p | +0.53%p | +0.10%p |

## 6. Annotation-area auxiliary results

Annotation-area 기준으로 size bucket을 나누면 small/medium/large 값은 달라지지만, 전체 recall은 bbox-area와 동일하다.

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B4096 | 70.53% | 55.56% | 93.19% | 96.39% |
| WGSM-u0.875-B4096 | 70.84% | 56.00% | 93.40% | 96.24% |
| WGSM-u0.9375-B4096 | 71.24% | 56.39% | 94.01% | 96.24% |

Delta vs Uniform:

| Method | Δ Overall | Δ Small | Δ Medium | Δ Large |
|---|---:|---:|---:|---:|
| WGSM-u0.875-B4096 | +0.31%p | +0.44%p | +0.20%p | -0.15%p |
| WGSM-u0.9375-B4096 | +0.71%p | +0.83%p | +0.82%p | -0.15%p |

## 7. Interpretation

### 7.1 u0.9375 is the strongest current B4096 policy

`WGSM-u0.9375-B4096` improves overall recall and small recall simultaneously while keeping the proposal count very close to Uniform.

This matters because earlier aggressive WGSM settings often showed a failure mode: wavelet-guided points concentrated too strongly around structural/boundary regions, which could reduce unique GT coverage or create redundant proposals. `u0.9375` is a more conservative policy: it keeps most of the uniform coverage while adding a smaller amount of wavelet-guided objectness bias.

### 7.2 The gain is modest, but aligned with the research question

The gain is not a large jump. It is approximately +1.08%p for bbox-area small recall on 500 held-out images. However, this is a useful signal because:

- the evaluation is class-agnostic proposal recall, directly matching the supervisor’s requested protocol;
- the point budget is identical at 4096 points/image;
- proposal count increases by only about 1.43%;
- the target failure mode is small objects, and the largest useful gain appears exactly there.

### 7.3 u0.875 is weaker than u0.9375 at B4096

`u0.875` improves small recall by +0.46%p but also drops rare recall by -6.67%p on this 500-image split. Since rare count is usually smaller and noisier, this should not be overinterpreted, but it does suggest that `u0.875` is less stable than `u0.9375`.

### 7.4 Relationship to production baseline

The reproduced production baseline on 5,000 local images / official Minival GT gives:

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 586,207 | 70.14% | 48.64% | 86.72% | 96.55% |

The held-out 500 Uniform-B4096 result is close in overall and small recall:

| Method | Proposals / image | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Production-Uniform-AMG full baseline | 117.24 | 70.14% | 48.64% | 86.72% | 96.55% |
| Uniform-B4096 held-out 500 | 116.19 | 70.53% | 48.28% | 87.10% | 95.88% |
| WGSM-u0.9375-B4096 held-out 500 | 117.85 | 71.24% | 49.36% | 87.63% | 95.98% |

This makes the B4096 held-out result suitable as a near-production controlled comparison. However, the full official Minival result below shows that the stronger held-out improvement shrinks substantially at full scale.

## 8. Full official Minival B4096 result

After the held-out 500-image transfer experiment, we completed the full official Minival B4096 evaluation for `Uniform-B4096` and `WGSM-u0.9375-B4096`.

Run directory:

`WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1`

Artifacts:

- `recall_full_bbox_area/minival_proposal_recall_by_threshold.csv`
- `recall_full_annotation_area/minival_proposal_recall_by_threshold.csv`
- `minival_full_b4096_u09375_v1_part00000_custom_amg.summary.json`

### 8.1 Full Minival bbox-area Recall@0.50

| Method | Proposals | Proposals / image | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 107.60 | 66.86% | 77.25% | 66.92% | 66.80% | 45.83% | 82.90% | 93.05% |
| WGSM-u0.9375-B4096 | 542,997 | 108.60 | 66.97% | 78.43% | 67.35% | 66.89% | 45.91% | 83.01% | 93.23% |

Delta vs Uniform:

| Metric | Delta |
|---|---:|
| Proposal count | +4,994 (+0.93%) |
| Overall Recall | +0.11%p |
| Rare Recall | +1.18%p |
| Common Recall | +0.43%p |
| Frequent Recall | +0.08%p |
| Small Recall | +0.09%p |
| Medium Recall | +0.11%p |
| Large Recall | +0.18%p |

### 8.2 Full Minival annotation-area Recall@0.50

| Method | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|
| Uniform-B4096 | 66.86% | 51.50% | 88.63% | 94.59% |
| WGSM-u0.9375-B4096 | 66.97% | 51.59% | 88.77% | 94.72% |

Delta vs Uniform:

| Metric | Delta |
|---|---:|
| Overall Recall | +0.11%p |
| Small Recall | +0.09%p |
| Medium Recall | +0.15%p |
| Large Recall | +0.13%p |

### 8.3 Full Minival interpretation

The full Minival result is positive but much smaller than the held-out 500-image result. The held-out split showed `Small +1.08%p`, whereas full Minival shows only `Small +0.09%p` under bbox-area buckets.

This changes the safest conclusion:

- The held-out 500 result remains a useful positive transfer signal.
- The full Minival result does not support a strong claim that WGSM substantially improves small-object recall at B4096.
- However, WGSM-u0.9375 remains essentially proposal-count matched and does not degrade recall; it gives a very small positive trend across overall, small, medium, and large recall.
- The most defensible paper claim is that **conservative wavelet guidance is comparable to Uniform at full Minival scale, with a weak positive trend, while stronger subset gains require further validation or improved interiorized prompting.**

This result reinforces the design lesson from the diagnostics: wavelet guidance should be used conservatively, and future improvements should focus on reducing boundary-biased prompts and redundant region coverage.

## 9. Limitations

1. The held-out 500-image result is stronger than the full Minival result; it should be reported as a subset transfer signal, not the final headline.
2. The full Minival improvement is very small: bbox-area Small Recall improves by only +0.09%p.
3. The result is proposal recall only. It does not include VLM labeling, CLIP-LVIS mapping, postprocessing for final detection AP, or category-conditioned LVISEval.
4. Statistical confirmation should use paired bootstrap on per-image or per-GT recovered indicators.
5. The proposal count is slightly higher for WGSM-u0.9375 (+0.93% on full Minival), so final reporting should always show both recall and proposal count.

## 10. Recommended presentation claim

Safe version:

> Under a production-like 4096-point SAM proposal budget, our conservative WGSM policy (`u=0.9375`) improved small-object proposal recall from 48.28% to 49.36% on a 500-image held-out Minival split, with only a 1.43% increase in proposal count. This suggests that wavelet-guided prompting can add useful small-object coverage when it is used conservatively rather than replacing the uniform grid.

Full-Minival version:

> On full LVIS Minival under the same B4096 proposal-generation protocol, conservative WGSM (`u=0.9375`) is nearly tied with Uniform and shows a very small positive trend: Overall Recall improves from 66.86% to 66.97%, and Small Recall improves from 45.83% to 45.91%, with a 0.93% increase in proposal count. This indicates that the held-out subset gain does not scale into a large full-Minival improvement, but the conservative wavelet bias also does not harm proposal recall.

## 11. Next actions

1. Run paired bootstrap for Uniform-B4096 vs WGSM-u0.9375-B4096 on full Minival.
2. Update the presentation to distinguish the stronger held-out 500 result from the much smaller full-Minival trend.
3. Keep `u0.9375` as the safest conservative WGSM setting, but do not claim a large full-Minival gain.
4. Prioritize future method work on interiorized prompts, H2 correction, and redundancy reduction.
5. Use proposal recall as the localization analysis and keep VLM/open-ended AP as a separate downstream evaluation.
