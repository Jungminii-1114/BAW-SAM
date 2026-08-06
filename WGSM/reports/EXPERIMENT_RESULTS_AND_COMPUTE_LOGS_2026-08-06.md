# WGSM Experiment Results and Computation Logs

Date: 2026-08-06  
Repository root on cvml06: `/mnt/nvme1/Jungmin`  
Local Codex report copy: `/home/ljm/Documents/Codex/2026-07-28/create-a-scheduled-task-called-weekday/outputs/EXPERIMENT_RESULTS_AND_COMPUTE_LOGS_2026-08-06.md`

This document records the main LVIS minival proposal-generation experiments, with emphasis on the JSON summary fields that preserve computation time, point budgets, proposal counts, and SAM runtime.

The goal is not only to report the best-looking recall number, but to make the experimental path auditable: what was run, how many images were processed, how many prompt points were spent, how many proposals survived, how long SAM took, and what the recall/evaluation outcome was.

---

## 1. Protocol Shared by the Main Experiments

Unless otherwise noted, the experiments below used the class-agnostic proposal-generation protocol:

- Dataset: LVIS minival / COCO val2017 images.
- Evaluation target: class-agnostic GT boxes.
- Main metric: Recall@IoU >= 0.50.
- Size split:
  - `bbox-area`: object size is determined from GT bounding-box area.
  - `annotation-area`: object size is determined from LVIS annotation area.
- Proposal generator: SAM / SAM2.1 large checkpoint through the WGSM proposal-generation scripts.
- Mode: `custom_amg`.
- Crop layers: `crop_n_layers=0`.
- Confidence filter: `pred_iou_thresh=0.50`.
- Stability filter: `stability_thresh=0.75`.
- Within-crop NMS: `within_crop_iou=0.70` when explicitly controlled.
- Production-like point budget: 4096 points/image, corresponding to a 64 x 64 uniform grid.

Important interpretation rule:

```text
The fair comparison is not “which method gets the largest recall by spending more points.”
The fair comparison is “which method obtains better recall at the same point-prompt budget and similar proposal count.”
```

---

## 2. Summary JSON Field Guide

The run-level `*.summary.json` files were used as the primary source for compute/runtime statistics.

Common useful fields:

| Field | Meaning |
|---|---|
| `run_name` | Experiment run identifier. |
| `selected_image_count` | Intended number of images selected for generation. |
| `mode` | Proposal-generation mode, usually `custom_amg`. |
| `variants` | Per-method statistics. |
| `variants[...].input_points` | Total prompt points sent to SAM for that variant. |
| `variants[...].output_proposals` | Total proposals written for that variant. |
| `variants[...].sam_seconds` | Total measured SAM inference seconds for that variant. |
| `variants[...].settings.total_budget` | Requested point budget per image. |
| `variants[...].settings.uniform_fraction` | Fraction of points assigned to uniform sampling. |
| `variants[...].settings.max_active_regions` | Maximum number of wavelet-guided active regions. |
| `variants[...].settings.stage_quality_normalization` | Region-score normalization mode, usually `raw`. |

Some JSON summaries did not populate `images`, `proposals_per_image`, or `sam_seconds_per_image` directly. In those cases, this report computes them from:

```text
images = selected_image_count, when the final run completed without missing images
proposals_per_image = output_proposals / images
sam_seconds_per_image = sam_seconds / images
```

For resumed runs, the summary JSON can be stale if the generation script was restarted and final evaluation was performed manually. Those cases are marked explicitly below.

---

## 3. Production Baseline Reproduction

### 3.1 Run identity

| Item | Value |
|---|---|
| Run directory | `/mnt/nvme1/Jungmin/WGSM/SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1` |
| Summary JSON | `production_uniform_amg_5000_v1_part00000_custom_amg.summary.json` |
| Recall CSV | `recall_bbox_area/minival_proposal_recall_by_threshold.csv` |
| Run name | `production_uniform_amg_5000_v1` |
| Selected images | 5,000 local val2017 images |
| Official evaluable minival GT | 4,809 images / 50,672 GT boxes |
| Mode | `custom_amg` |
| Point setting | Production uniform AMG, 64 x 64 grid = 4096 points/image |
| `points_batch_size` | 64 |
| `crop_n_layers` | 0 |
| `pred_iou_thresh` | 0.50 |
| `stability_thresh` | 0.75 |
| `gen_nms_thresh` | 0.70 |

This run is the direct reproduction of the supervisor/Seher baseline. It matched the reported baseline exactly under bbox-area evaluation.

### 3.2 Compute and generation statistics

| Method | Images | Input points | Output proposals | Proposals/img | SAM seconds | SAM sec/img |
|---|---:|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 5,000 | 20,480,000 | 586,207 | 117.24 | 41,624.70 | 8.325 |

Runtime note:

```text
41,624.70 SAM seconds = 11.56 GPU-hours of measured SAM inference time.
```

### 3.3 Recall@0.50, bbox-area

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 586,207 | 70.14% | 48.64% | 86.72% | 96.55% |

Interpretation:

```text
This is the trusted reproduction anchor. It validates that the evaluator, GT file,
size-area source, and proposal protocol can reproduce the supervisor baseline.
```

---

## 4. Full Minival B4096: Uniform vs WGSM-u0.9375

### 4.1 Run identity

| Item | Value |
|---|---|
| Run directory | `/mnt/nvme1/Jungmin/WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1` |
| Summary JSON | `minival_full_b4096_u09375_v1_part00000_custom_amg.summary.json` |
| Bbox recall CSV | `recall_full_bbox_area/minival_proposal_recall_by_threshold.csv` |
| Annotation recall CSV | `recall_full_annotation_area/minival_proposal_recall_by_threshold.csv` |
| Run name | `minival_full_b4096_u09375_v1` |
| Selected images | 4,809 official LVIS minival images |
| Mode | `custom_amg` |
| Point budget | 4096 points/image |
| `points_batch_size` | 128 |
| `crop_n_layers` | 0 |
| `pred_iou_thresh` | 0.50 |
| `stability_thresh` | 0.75 |
| `gen_nms_thresh` | 0.70 |
| `within_crop_iou` | 0.70 |

Completion marker:

```text
2026-08-06 08:53:42 KST generation(4809/4809) + bbox eval + annotation eval + full bootstrap all completed manually
(the shell script's eval step had a NAME=PATH argument bug)
```

Important caveat:

```text
The summary JSON for this run is stale/incomplete because the job was resumed and
the final evaluation was completed manually. The final recall CSVs and completion
marker are authoritative for recall. The JSON runtime fields below are still useful
as measured partial SAM-time logs but should not be interpreted as complete 4809-image
runtime totals.
```

### 4.2 JSON-recorded compute statistics

The summary JSON records the following partial/resumed state:

| Method | JSON images implied by points | Input points | Output proposals in JSON | Proposals/img from JSON | SAM seconds | SAM sec/img from JSON |
|---|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 3,424 | 14,024,704 | 383,942 | 112.13 | 19,866.70 | 5.802 |
| Hybrid-M32-raw-u0.9375 | 3,423 | 14,020,608 | 387,396 | 113.17 | 19,860.20 | 5.802 |

Because final JSONL/evaluation completed all 4,809 images, the authoritative proposal counts from the recall CSV are:

| Method | Final proposals | Final proposals/img |
|---|---:|---:|
| Uniform-B4096 | 538,003 | 111.88 |
| WGSM-u0.9375-B4096 | 542,997 | 112.92 |

### 4.3 Recall@0.50, bbox-area

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 66.86% | 77.25% | 66.92% | 66.80% | 45.83% | 82.90% | 93.05% |
| WGSM-u0.9375-B4096 | 542,997 | 66.97% | 78.43% | 67.35% | 66.89% | 45.91% | 83.01% | 93.23% |
| Delta, WGSM - Uniform | +4,994 | +0.11%p | +1.18%p | +0.43%p | +0.08%p | +0.09%p | +0.11%p | +0.18%p |

### 4.4 Recall@0.50, annotation-area

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 66.86% | 77.25% | 66.92% | 66.80% | 51.50% | 88.63% | 94.59% |
| WGSM-u0.9375-B4096 | 542,997 | 66.97% | 78.43% | 67.35% | 66.89% | 51.59% | 88.77% | 94.72% |
| Delta, WGSM - Uniform | +4,994 | +0.11%p | +1.18%p | +0.43%p | +0.08%p | +0.09%p | +0.14%p | +0.13%p |

### 4.5 Interpretation

This is the highest-budget full-minival comparison. WGSM-u0.9375 is slightly above Uniform on all major bbox-area metrics, but the effect is extremely small:

```text
At B4096, the proposal budget is high enough that Uniform already covers most objects.
WGSM-u0.9375 does not hurt, but it also does not produce a large recall gain.
The correct conclusion is near-parity with a very small positive trend, not a major win.
```

This matters for the final story: the strongest claim should not be “WGSM beats production-like uniform sampling at high budget.” The more defensible claim is that conservative WGSM can preserve production-like high-budget recall while showing clearer small-object gains at lower budgets.

---

## 5. Held-out 500-image B4096 Transfer

### 5.1 Run identity

| Item | Value |
|---|---|
| Run directory | `/mnt/nvme1/Jungmin/WGSM/SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/run_b4096_500img_u0875_u09375_v1` |
| Summary JSON | `minival500_b4096_transfer_v1_part00000_custom_amg.summary.json` |
| Recall CSV | `recall_bbox_area/minival_proposal_recall_by_threshold.csv` |
| Selected images | 500 held-out official minival images |
| Mode | `custom_amg` |
| Point budget | 4096 points/image |
| `points_batch_size` | 128 |
| `crop_n_layers` | 0 |
| `pred_iou_thresh` | 0.50 |
| `stability_thresh` | 0.75 |
| `gen_nms_thresh` | 0.70 |
| `within_crop_iou` | 0.70 |

This run tested whether the conservative uniform-fraction variants observed at lower budget transfer to the production-like 4096-point setting.

### 5.2 Compute and generation statistics

| Method | Images | Input points | Output proposals | Proposals/img | SAM seconds | SAM sec/img | Uniform fraction | Max active regions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 500 | 2,048,000 | 58,094 | 116.19 | 2,903.20 | 5.806 | 1.0000 | n/a |
| Hybrid-M32-raw-u0.875 | 500 | 2,048,000 | 59,086 | 118.17 | 2,903.40 | 5.807 | 0.8750 | 32 |
| Hybrid-M32-raw-u0.9375 | 500 | 2,048,000 | 58,926 | 117.85 | 2,903.87 | 5.808 | 0.9375 | 32 |

Runtime note:

```text
Each 500-image B4096 variant required about 2,903 SAM seconds,
or roughly 48.4 minutes of measured SAM inference time.
```

### 5.3 Recall@0.50, bbox-area

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 58,094 | 70.53% | 86.67% | 83.72% | 69.83% | 48.28% | 87.10% | 95.88% |
| WGSM-u0.875-B4096 | 59,086 | 70.84% | 80.00% | 84.50% | 70.14% | 48.74% | 87.37% | 95.88% |
| WGSM-u0.9375-B4096 | 58,926 | 71.24% | 86.67% | 83.72% | 70.58% | 49.36% | 87.63% | 95.98% |

Delta vs Uniform:

| Method | Proposal delta | Overall delta | Small delta | Medium delta | Large delta |
|---|---:|---:|---:|---:|---:|
| WGSM-u0.875-B4096 | +992 / +1.71% | +0.31%p | +0.46%p | +0.27%p | +0.00%p |
| WGSM-u0.9375-B4096 | +832 / +1.43% | +0.71%p | +1.08%p | +0.53%p | +0.10%p |

### 5.4 Interpretation

This 500-image transfer run was the strongest B4096 evidence in favor of WGSM-u0.9375:

```text
On a held-out 500-image subset, WGSM-u0.9375 improved small recall by +1.08%p
with only +1.43% more proposals.
```

However, the full-minival B4096 result later showed that this effect shrinks substantially over all 4,809 official minival images. Therefore, this 500-image run should be described as a promising transfer signal, not the final conclusion.

---

## 6. Full Minival B512: Uniform vs WGSM-u0.9375

### 6.1 Run identity

| Item | Value |
|---|---|
| Run directory | `/mnt/nvme1/Jungmin/WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b512_u09375_v1` |
| Summary JSON | `minival_full_b512_u09375_v1_part00000_custom_amg.summary.json` |
| Bbox recall CSV | `recall_bbox_area/minival_proposal_recall_by_threshold.csv` |
| Annotation recall CSV | `recall_annotation_area/minival_proposal_recall_by_threshold.csv` |
| Selected images | 4,809 official LVIS minival images |
| Mode | `custom_amg` |
| Point budget | 512 points/image |
| `points_batch_size` | 128 |
| `crop_n_layers` | 0 |
| `pred_iou_thresh` | 0.50 |
| `stability_thresh` | 0.75 |
| `gen_nms_thresh` | 0.70 |
| `within_crop_iou` | 0.70 |

This is the most important full-minival low-budget result because it tests whether conservative WGSM improves small-object recall when prompt budget is scarce.

### 6.2 Compute and generation statistics

| Method | Images | Input points | Output proposals | Proposals/img | SAM seconds | SAM sec/img | Uniform fraction | Max active regions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 4,809 | 2,462,208 | 284,743 | 59.21 | 3,507.82 | 0.729 | 1.0000 | n/a |
| Hybrid-M32-raw-u0.9375 | 4,809 | 2,462,208 | 285,729 | 59.42 | 3,508.41 | 0.730 | 0.9375 | 32 |

Runtime note:

```text
Each full-minival B512 variant required about 3,508 SAM seconds,
or roughly 58.5 minutes of measured SAM inference time.
```

The B512 run is much faster than B4096 because the number of prompt points is exactly one eighth:

```text
B512: 512 points/image
B4096: 4096 points/image
```

### 6.3 Recall@0.50, bbox-area

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 284,743 | 52.98% | 60.89% | 53.44% | 52.91% | 21.37% | 76.32% | 94.37% |
| Hybrid-M32-raw-u0.9375 | 285,729 | 53.10% | 61.29% | 52.37% | 53.11% | 21.91% | 76.01% | 94.17% |
| Delta, WGSM - Uniform | +986 | +0.12%p | +0.40%p | -1.07%p | +0.19%p | +0.53%p | -0.32%p | -0.19%p |

### 6.4 Recall@0.50, annotation-area

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 284,743 | 52.98% | 60.89% | 53.44% | 52.91% | 28.68% | 87.62% | 96.76% |
| Hybrid-M32-raw-u0.9375 | 285,729 | 53.10% | 61.29% | 52.37% | 53.11% | 28.99% | 87.47% | 96.52% |
| Delta, WGSM - Uniform | +986 | +0.12%p | +0.40%p | -1.07%p | +0.19%p | +0.31%p | -0.15%p | -0.23%p |

### 6.5 Interpretation

The full-minival B512 result is the clearest final evidence for a small-object benefit:

```text
WGSM-u0.9375 improves bbox-area small recall by +0.53%p at almost identical proposal count
(+986 proposals over 4,809 images, +0.35%).
```

The improvement is not broad across all size groups: medium and large recall slightly decrease. Therefore, the honest interpretation is:

```text
Conservative WGSM reallocates a small portion of prompt budget toward structural regions.
At B512, this produces a measurable small-object correction, but it is not a universal recall improvement.
```

This supports using B512 as the main budget-efficiency story and B4096 as the production-like saturation check.

---

## 7. B512 500-image Confirmatory Uniform-Fraction Study

### 7.1 Run identity

| Item | Value |
|---|---|
| Run directory | `/mnt/nvme1/Jungmin/WGSM/SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1` |
| Summary JSON | `minival500_b512_uniform_fraction_confirmatory_v1_part00000_custom_amg.summary.json` |
| Recall CSV | `recall_bbox_area/minival_proposal_recall_by_threshold.csv` |
| Selected images | 500 official minival images |
| Mode | `custom_amg` |
| Point budget | 512 points/image |
| `points_batch_size` | 64 |

This run compared different uniform fractions and provided the first strong clue that conservative WGSM, especially u0.9375, was more promising than the earlier aggressive u0.75 configuration.

### 7.2 Compute and generation statistics

| Method | Images | Input points | Output proposals | Proposals/img | SAM seconds | SAM sec/img | Uniform fraction | Max active regions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UniformOnly-128 | 500 | 256,000 | 29,689 | 59.38 | 521.58 | 1.043 | 1.0000 | n/a |
| Hybrid-M32-raw-u0.75 | 500 | 256,000 | 29,298 | 58.60 | 521.19 | 1.042 | 0.7500 | 32 |
| Hybrid-M32-raw-u0.875 | 500 | 256,000 | 29,857 | 59.71 | 521.41 | 1.043 | 0.8750 | 32 |
| Hybrid-M32-raw-u0.9375 | 500 | 256,000 | 29,648 | 59.30 | 521.44 | 1.043 | 0.9375 | 32 |

Runtime note:

```text
Each 500-image B512 variant required about 521 SAM seconds,
or roughly 8.7 minutes of measured SAM inference time.
```

### 7.3 Recall@0.50, bbox-area

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 29,689 | 52.44% | 88.24% | 59.08% | 51.83% | 20.69% | 76.41% | 94.83% |
| WGSM-u0.75-B512 | 29,298 | 51.93% | 76.47% | 57.14% | 51.46% | 20.41% | 75.32% | 94.74% |
| WGSM-u0.875-B512 | 29,857 | 53.06% | 76.47% | 56.17% | 52.75% | 21.68% | 76.51% | 95.39% |
| WGSM-u0.9375-B512 | 29,648 | 53.33% | 88.24% | 58.35% | 52.84% | 23.02% | 75.53% | 95.02% |

Delta vs Uniform:

| Method | Proposal delta | Overall delta | Small delta | Medium delta | Large delta |
|---|---:|---:|---:|---:|---:|
| WGSM-u0.75-B512 | -391 / -1.32% | -0.51%p | -0.27%p | -1.08%p | -0.09%p |
| WGSM-u0.875-B512 | +168 / +0.57% | +0.62%p | +1.00%p | +0.10%p | +0.55%p |
| WGSM-u0.9375-B512 | -41 / -0.14% | +0.89%p | +2.34%p | -0.88%p | +0.18%p |

### 7.4 Bootstrap interpretation

The pre-registered primary hypothesis in this run was u0.875 small recall vs Uniform:

```text
u0.875 observed small delta = +0.997%p
paired bootstrap 95% CI = [-0.64%p, +2.68%p]
pre-registered decision = uncertain / tie, not a confirmed win
```

The exploratory secondary result was stronger for u0.9375:

```text
u0.9375 observed small delta = +2.34%p
paired bootstrap 95% CI = [+0.54%p, +4.06%p]
```

Because u0.9375 was secondary in the pre-registered analysis plan, it should be described as a strong exploratory signal that motivated the later full-minival B512 run, not as the original primary confirmed claim.

---

## 8. B512 3,000-image Scale-up: u0.875

### 8.1 Run identity

| Item | Value |
|---|---|
| Run directory | `/mnt/nvme1/Jungmin/WGSM/SAM evaluation/minival_proposal_protocol/minival_scaleup_u0875_v1` |
| Summary JSON | `minival_scaleup_u0875_v1_part00000_custom_amg.summary.json` |
| Recall CSV | `recall_bbox_area/minival_proposal_recall_by_threshold.csv` |
| Selected images | 3,000 official minival images |
| Mode | `custom_amg` |
| Point budget | 512 points/image |

Important caveat:

```text
This run was interrupted/restarted. The summary JSON appears stale/incomplete and
records only a small early subset. The recall CSV is the better source for final
proposal counts and recall.
```

### 8.2 JSON-recorded compute statistics

The stale summary JSON records:

| Method | JSON-implied images | Input points | Output proposals in JSON | SAM seconds | SAM sec/img from JSON |
|---|---:|---:|---:|---:|---:|
| UniformOnly-128 | 290 | 148,480 | 17,304 | 211.83 | 0.731 |
| Hybrid-M32-raw-u0.875 | 288 | 147,456 | 17,359 | 210.25 | 0.730 |

### 8.3 Recall@0.50, bbox-area

| Method | Proposals | Proposals/img | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 178,270 | 59.42 | 53.28% | 56.55% | 51.20% | 53.40% | 21.25% | 76.58% | 94.25% |
| WGSM-u0.875-B512 | 180,098 | 60.03 | 53.38% | 60.12% | 51.74% | 53.44% | 21.46% | 76.43% | 94.45% |
| Delta, WGSM - Uniform | +1,828 | +0.61 | +0.09%p | +3.57%p | +0.54%p | +0.05%p | +0.21%p | -0.14%p | +0.20%p |

### 8.4 Interpretation

The 3,000-image u0.875 scale-up showed only a weak gain:

```text
u0.875 improved small recall by +0.21%p, but this is much smaller than the
500-image confirmatory point estimate.
```

This weakened u0.875 as the main final setting and shifted attention toward u0.9375, which spends only 6.25% of points on wavelet-guided regions and therefore behaves as a conservative correction to the uniform grid.

---

## 9. Cross-experiment Runtime Comparison

The following table uses JSON-recorded `sam_seconds` whenever reliable. For stale/resumed summaries, the row is marked as partial.

| Experiment | Variant count | Images | Budget | Batch size | Reliable runtime? | Total SAM seconds per variant | SAM sec/img per variant | Approx measured GPU time per variant |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Production baseline | 1 | 5,000 | 4096 | 64 | yes | 41,624.70 | 8.325 | 11.56 h |
| Held-out B4096 transfer | 3 | 500 | 4096 | 128 | yes | ~2,903 | ~5.807 | 48.4 min |
| Full minival B4096 | 2 | 4,809 | 4096 | 128 | partial JSON only | ~19,860 through ~3,423 images | ~5.802 | partial |
| 500-image B512 confirmatory | 4 | 500 | 512 | 64 | yes | ~521 | ~1.043 | 8.7 min |
| 3,000-image B512 u0.875 scale-up | 2 | 3,000 | 512 | 128 | stale JSON | partial only | ~0.730 in partial JSON | partial |
| Full minival B512 | 2 | 4,809 | 512 | 128 | yes | ~3,508 | ~0.729 | 58.5 min |

Runtime observations:

1. Increasing `points_batch_size` from 64 to 128 substantially improved throughput.
2. B4096 is approximately 8x the prompt budget of B512, and its per-image SAM time is correspondingly much larger.
3. Production baseline used batch size 64 and took 8.325 sec/image, while later B4096 experiments used batch size 128 and recorded about 5.8 sec/image in JSON.
4. B512 with batch size 128 recorded about 0.73 sec/image, making it suitable for full-minival iteration.

---

## 10. Cross-experiment Result Comparison

### 10.1 Main recall comparison, bbox-area

| Experiment | Method | Budget | Images | Proposals | Overall | Small | Medium | Large |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Production baseline | Production-Uniform-AMG | 4096 | 4,809 eval / 5,000 gen | 586,207 | 70.14% | 48.64% | 86.72% | 96.55% |
| Full B4096 | Uniform-B4096 | 4096 | 4,809 | 538,003 | 66.86% | 45.83% | 82.90% | 93.05% |
| Full B4096 | WGSM-u0.9375-B4096 | 4096 | 4,809 | 542,997 | 66.97% | 45.91% | 83.01% | 93.23% |
| Full B512 | UniformOnly-128 | 512 | 4,809 | 284,743 | 52.98% | 21.37% | 76.32% | 94.37% |
| Full B512 | Hybrid-M32-raw-u0.9375 | 512 | 4,809 | 285,729 | 53.10% | 21.91% | 76.01% | 94.17% |
| 500-image B512 | Uniform-B512 | 512 | 500 | 29,689 | 52.44% | 20.69% | 76.41% | 94.83% |
| 500-image B512 | WGSM-u0.9375-B512 | 512 | 500 | 29,648 | 53.33% | 23.02% | 75.53% | 95.02% |
| 3,000-image B512 | Uniform-B512 | 512 | 3,000 | 178,270 | 53.28% | 21.25% | 76.58% | 94.25% |
| 3,000-image B512 | WGSM-u0.875-B512 | 512 | 3,000 | 180,098 | 53.38% | 21.46% | 76.43% | 94.45% |
| 500-image B4096 | Uniform-B4096 | 4096 | 500 | 58,094 | 70.53% | 48.28% | 87.10% | 95.88% |
| 500-image B4096 | WGSM-u0.9375-B4096 | 4096 | 500 | 58,926 | 71.24% | 49.36% | 87.63% | 95.98% |

### 10.2 Most defensible deltas

| Comparison | Overall delta | Small delta | Proposal delta | Interpretation |
|---|---:|---:|---:|---|
| Full B512, u0.9375 - Uniform | +0.12%p | +0.53%p | +0.35% | Best final evidence for low-budget small-object improvement. |
| Full B4096, u0.9375 - Uniform | +0.11%p | +0.09%p | +0.93% | Production-like budget is nearly saturated; effect shrinks to near parity. |
| Held-out 500 B4096, u0.9375 - Uniform | +0.71%p | +1.08%p | +1.43% | Promising subset signal, but not representative of full-minival effect size. |
| 500 B512, u0.9375 - Uniform | +0.89%p | +2.34%p | -0.14% | Strong exploratory signal that motivated full-minival B512. |
| 3,000 B512, u0.875 - Uniform | +0.09%p | +0.21%p | +1.03% | u0.875 weaker than expected; supports switching to conservative u0.9375. |

---

## 11. Final Experimental Interpretation

The experiments support a nuanced conclusion:

```text
WGSM did not produce a large high-budget recall improvement over production-like uniform AMG on full LVIS minival.
At B4096, Uniform already has high coverage, so WGSM-u0.9375 reaches near parity with only tiny positive deltas.
```

However, WGSM did reveal a consistent lower-budget small-object signal:

```text
At B512 on full LVIS minival, WGSM-u0.9375 improved bbox-area small recall by +0.53%p
with only +0.35% more proposals.
```

This leads to the most defensible research framing:

1. The original aggressive WGSM settings over-concentrated prompts and suffered from redundancy/boundary placement.
2. Conservative WGSM-u0.9375 works better because it preserves the uniform grid as the main coverage prior and uses wavelet-guided prompts as a small structural correction.
3. The method is most useful in lower-budget regimes where prompt allocation matters more.
4. In high-budget regimes, uniform grid coverage becomes strong enough that WGSM gains saturate.

Recommended final wording:

```text
WGSM is best understood as a budget-efficient structural correction to uniform SAM prompting,
rather than a replacement for dense uniform AMG.
```

---

## 12. Reporting Caveats

These caveats should be preserved in the final report:

1. Some resumed runs have stale summary JSONs. Use final recall CSVs for recall; use JSON runtime fields only when the run is explicitly marked reliable.
2. The production baseline generated proposals over 5,000 local images, while official LVIS minival evaluation uses 4,809 images with annotations.
3. B4096 full-minival WGSM improvement is very small and should not be over-claimed.
4. u0.9375 emerged as a conservative setting after u0.875/u0.75 experiments; its strongest early result was exploratory, then later confirmed more modestly on full B512.
5. Proposal count should always be reported with recall because recall gains from more proposals alone are not meaningful.

---

## 13. Files to Preserve

Compact artifacts worth preserving in the repository or handoff package:

| Artifact type | Example |
|---|---|
| Summary JSON | `*_custom_amg.summary.json` |
| Recall CSV | `minival_proposal_recall_by_threshold.csv` |
| Bootstrap summaries | paired-bootstrap CSV/JSON summaries, if present |
| Completion markers | `*_COMPLETE.txt` |
| Analysis reports | `EXPERIMENT_LOG.md`, final report drafts, handoff docs |
| Visualization PNGs | compact qualitative/summary figures |

Large artifacts that should normally not be committed:

| Artifact type | Reason |
|---|---|
| Raw `*_custom_amg.jsonl` proposal files | Very large; reproducible from scripts/checkpoints. |
| `*.before_truncate` backups | Resume/debug only. |
| Long nohup logs | Useful locally, but too noisy for a clean research repo unless curated. |
| `__pycache__`, `.pyc` | Generated Python cache files. |

