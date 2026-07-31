# WGSM / BAW-SAM Experiment Log

[한국어](EXPERIMENT_LOG.md) | [English](EXPERIMENT_LOG_EN.md)

This document is the English-facing summary of the WGSM / BAW-SAM experiment log.
The Korean file, [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md), remains the canonical
working log. This English version is intentionally more compact and public-facing:
it summarizes the research trajectory, key findings, representative artifacts, and
the current next steps.

---

## Overview

WGSM / BAW-SAM explores a budget-controlled prompting strategy for SAM-based
class-agnostic proposal generation and open-ended object detection.

The central idea is simple:

```text
Instead of spending all SAM point prompts uniformly,
allocate part of the fixed prompt budget to wavelet/morphology-guided regions
where object-like structures are more likely to exist.
```

The current pipeline is:

```text
SWT / morphology
  -> sampling regions
  -> H1 / H2 / H3 candidate generation
  -> region scoring
  -> budget controller
  -> SAM point-prompt inference
  -> postprocess
  -> LVIS proposal evaluation
  -> VLM labeling
  -> open-ended correctness analysis
```

---

## Current Main Candidate

At the 400-image LVIS proposal scale, the strongest overall candidate is:

```text
Hybrid-M32-raw-u0.75
```

Meaning:

```text
max_active_regions = 32
stage_quality_normalization = raw
uniform_fraction = 0.75
total_budget = 128
```

The high-level interpretation is:

```text
WGSM helps small-object recall.
Dense/uniform coverage remains competitive for medium objects.
Rank-percentile helps in some cases but is not the final default yet.
```

---

## Representative Visuals

### Proposal behavior on a dense LVIS scene

The following diagnostic overlay was used to compare postprocessed proposals
against LVIS GT on image `000000000632`, a dense scene with many small objects.

![GT and proposal overlay for image 632](<SAM evaluation/phase6_lvis_gt_metric_smoke/phase6_632_overlay_diagnosis/000000000632_gt_and_3variant_postprocess_overlay.png>)

This image was useful because it exposed the central failure mode:
small GT objects are numerous, but a 128-point SAM prompt budget still struggles
to cover many of them.

### Open-ended VLM red-box labeling

The red-box VLM smoke test checks whether Qwen can name SAM proposals when each
proposal is highlighted visually.

![VLM red-box smoke visualization](<SAM evaluation/phase15_openended_smoke/visualizations/phase15_raw_u075_50img_top5_redbox_smoke_provenancefix/000000000285.jpg>)

This test confirmed that the VLM bridge is operational and that provenance
metadata can be preserved through the proposal-to-label pipeline.

### H3 prompt diagnosis

H3-specific prompting was tested because early small-sample results suggested
that H3 proposals might be unusually difficult for the VLM.

![H3 two-image CoT visualization](<SAM evaluation/phase15_openended_smoke/visualizations/phase15_raw_u075_50img_top5_h3only_from_trackA_two_image_cot/000000000872.jpg>)

The larger paired comparison did not support adopting H3-only selective CoT.

---

## Key Findings

### 1. Budget Controller Degeneration

When the number of scored regions is much larger than the weighted prompt budget,
largest-remainder quota allocation degenerates into a `{0, 1}` regime.

In practice, this means:

```text
M = None behaves like "one representative per top-scored region",
not like true multi-point quality-diversity selection.
```

Adding `max_active_regions = M` fixes the quota regime by concentrating the
weighted budget into fewer active regions.

---

### 2. H3 Dominance

Raw stage qualities made H3 structurally dominant because H3 uses tier-like
quality constants while H1/H2 use different continuous scores.

`stage_quality_normalization = rank_percentile` reduced H3 dominance in some
settings, but after fixing rank tie handling, its effect became more nuanced:

```text
M = None: rank_percentile barely reduces H3 dominance.
M = 32 / 24: rank_percentile reduces H3 more clearly.
```

However, rank-percentile also introduces a sparse-stage bonus, especially for H2.
This is still an open design issue.

---

### 3. Postprocess Is Necessary

Uniform and hybrid prompting can generate many near-duplicate SAM masks.
The postprocess module removes low-quality, too-small/too-large, and near-duplicate
masks while preserving containment cases when the smaller mask may represent a
real object inside a larger object.

Current postprocess stages:

```text
quality filter
  -> size filter
  -> greedy duplicate removal with containment preservation
```

The high-level SAM `predict()` API does not expose stability scores for
point-prompted masks, so `stability_thresh` is currently documented but inactive.

---

### 4. Proposal-Stage LVIS Evaluation

The proposal-stage evaluation uses class-agnostic LVIS mask recall.

At the 400-image scale, the strongest overall proposal variant is:

```text
Hybrid-M32-raw-u0.75
```

This result is important because earlier 50-image and 100-image results were not
fully stable. The 400-image evaluation gave a more reliable ranking.

Size-stratified evaluation further clarified the behavior:

```text
small objects: WGSM-guided variants are strongest
medium objects: dense/uniform coverage is highly competitive
large objects: rank-percentile variants remain strong
```

This means WGSM is not simply "better everywhere"; it creates a specific trade-off
between object-aware sampling and spatial coverage.

---

### 5. Open-Ended VLM Bridge

Qwen red-box labeling was connected to WGSM-SAM proposals through a Seher-style
proposal export format.

The first larger stream used:

```text
50 images
top-5 SAM-score proposals per image
250 proposals total
Hybrid-M32-raw-u0.75
```

After label normalization audit:

```text
125 / 250 labels were LVIS-evaluable
evaluable rate = 50.0%
```

The H3-only selective CoT hypothesis was tested and rejected:

```text
H3 red-box evaluable: 17 / 36 = 47.2%
H3 two-image CoT evaluable: 15 / 36 = 41.7%
```

Conclusion:

```text
Do not apply expensive CoT only because a proposal came from H3.
If prompt escalation is revisited, trigger it by label status
such as unknown / invalid / generic, not by source_stage.
```

---

## Phase 16: Open-Ended Label Correctness

Phase 16 moved from labelability to correctness:

```text
If a proposal mask overlaps an LVIS GT object,
does the normalized VLM label match the GT category?
```

Input:

```text
250 VLM-labeled proposals
240 evaluated proposals
10 skipped because their image ids were absent from the LVIS val annotation table
```

Overall correctness:

| IoU threshold | matched proposals | correct labels | accuracy among matched | accuracy among matched evaluable |
|---|---:|---:|---:|---:|
| IoU >= 0.50 | 57 / 240 = 23.8% | 39 | 68.4% | 78.0% |
| IoU >= 0.75 | 46 / 240 = 19.2% | 36 | 78.3% | 87.8% |

The key interpretation:

```text
The VLM is reasonably accurate when the mask is good and the label is evaluable.
The larger bottlenecks are proposal-GT matching and label-space normalization.
```

H3 is not a special VLM failure case:

| source/stage | proposals | evaluable | IoU>=0.50 matched | correct | matched-evaluable accuracy |
|---|---:|---:|---:|---:|---:|
| H3 | 36 | 17 | 9 | 7 | 87.5% |
| uniform | 191 | 99 | 45 | 30 | 76.9% |

This supports the current decision not to use H3-only selective CoT.

---

## Phase 17 Plan: Error Taxonomy

Phase 17 splits end-to-end open-ended failures into interpretable buckets.

Proposed taxonomy:

| bucket | condition | meaning |
|---|---|---|
| `good_mask_correct_label` | IoU >= T, evaluable, category correct | full success |
| `good_mask_wrong_label` | IoU >= T, evaluable, category wrong | VLM/normalization failure |
| `good_mask_nonevaluable_label` | IoU >= T, not evaluable | object found, label not usable |
| `bad_mask_evaluable_label` | IoU < T, evaluable | plausible label but insufficient mask |
| `bad_mask_nonevaluable_label` | IoU < T, not evaluable | neither mask nor label contributes |

Recommended script:

```text
WGSM/analyze_openended_error_taxonomy.py
```

Recommended input:

```text
SAM evaluation/phase16_openended_correctness_smoke/
trackA_50img_top5_redbox_phase15e_norm_v2/
openended_label_correctness_by_proposal.csv
```

Recommended output:

```text
SAM evaluation/phase17_openended_error_taxonomy/
trackA_50img_top5_redbox_phase15e_norm_v2/
```

### Phase 17 Results

The taxonomy script was run on the Phase 16 proposal-level CSV.

| IoU threshold | good mask + correct label | good mask + wrong label | good mask + non-evaluable label | bad mask + evaluable label | bad mask + non-evaluable label |
|---|---:|---:|---:|---:|---:|
| IoU >= 0.50 | 39 / 240 = 16.3% | 11 / 240 = 4.6% | 7 / 240 = 2.9% | 74 / 240 = 30.8% | 109 / 240 = 45.4% |
| IoU >= 0.75 | 36 / 240 = 15.0% | 5 / 240 = 2.1% | 5 / 240 = 2.1% | 83 / 240 = 34.6% | 111 / 240 = 46.3% |

![Phase 17 overall error taxonomy](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/visualizations/phase17_error_taxonomy_bucket_overview.png>)

The main conclusion is:

```text
The largest failure mass is still in the bad-mask buckets.
Good-mask but wrong-label cases exist, but they are not the dominant failure mode.
```

Stage-level taxonomy also supports the earlier H3 conclusion:

| source/stage | proposals | good mask + correct label @0.50 |
|---|---:|---:|
| H3 | 36 | 7 / 36 = 19.4% |
| uniform | 191 | 30 / 191 = 15.7% |

![Phase 17 source-stage error taxonomy](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/visualizations/phase17_error_taxonomy_by_source_stage_iou050.png>)

This does not prove that H3 is better than uniform, because the sample sizes are
different. But it does show that H3 is not a special VLM/open-ended failure case.

Current decision:

```text
Do not adopt H3-only selective CoT.
Prioritize proposal/mask improvement and label-status-triggered retries.
```

### Qualitative Examples

To make the taxonomy visually interpretable, qualitative overlays were generated
on real images.

Color convention:

```text
cyan    = SAM proposal mask
magenta = best LVIS GT mask
yellow  = overlap between SAM and GT
border  = taxonomy bucket color
```

![Phase 17 qualitative error taxonomy examples](<SAM evaluation/phase17_openended_error_taxonomy/trackA_50img_top5_redbox_phase15e_norm_v2/qualitative_examples/phase17_error_taxonomy_qualitative_montage.png>)

The montage includes one representative example for each bucket:

```text
good mask + correct label
good mask + wrong label
good mask + non-evaluable label
bad mask + evaluable label
bad mask + non-evaluable label
```

---

## Current Research Direction

The most productive next direction is not to immediately scale the VLM labeling
system blindly. The better next step is to make the error decomposition explicit:

```text
mask bottleneck vs label bottleneck vs normalization bottleneck
```

Once the bottleneck is clearly separated, the project can decide whether to:

```text
1. improve WGSM proposal allocation,
2. tune postprocess,
3. improve VLM prompt/label normalization,
4. or scale toward a full open-ended object detection evaluation.
```
