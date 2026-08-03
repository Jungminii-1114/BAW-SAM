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

## Phase 17A: Open-Ended Error Taxonomy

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

### Phase 17A Interim Research Direction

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

---

## Phase 17B: Controlled SAM-OED Evaluation with Existing Phase 14 Proposals

Run date: July 31, 2026
Analysis and documentation: August 3, 2026

### Purpose and Experimental Question

Previous phases established that WGSM changes class-agnostic SAM proposal recall,
especially under a fixed point-prompt budget. Phase 17B asks a stricter downstream
question:

> When the SAM checkpoint, point budget, inference path, postprocessor, VLM,
> category mapper, and LVIS evaluator are held fixed, does changing only the
> point-selection strategy improve end-to-end open-ended detection AP/AR?

The official Seher `SAM_box_proposal.py` path was intentionally excluded from this
controlled comparison. It uses automatic/box-style proposal generation and its own
proposal thresholds, crop strategy, and NMS. Re-running it as a direct baseline
would change several variables at once. Instead, Phase 17B reuses the already
generated Phase 14 point-prompt masks so that the comparison isolates the proposal
allocation policy as closely as possible.

### Compared Variants

| Variant | Interpretation |
|---|---|
| `DenseGrid-128` | Fixed dense-grid baseline with 128 point prompts |
| `UniformOnly-128` | Internal uniform-only Budget Controller baseline |
| `Hybrid-M32-raw-u0.75` | 75% uniform + 25% WGSM weighted prompts, raw stage quality |
| `Hybrid-M32-rank_percentile-u0.75` | Same budget split with stage-local percentile normalization |

All variants use exactly 128 SAM point prompts per image.

### Controlled Conditions

| Component | Shared setting |
|---|---|
| SAM checkpoint | SAM 2.1 Large |
| SAM inference | Batched point-prompt inference |
| SAM wrapper confidence | `conf=0.0` to prevent silent filtering |
| Point budget | 128 |
| Postprocessor | Identical `PostprocessConfig` |
| Quality threshold | predicted IoU score >= 0.5 |
| Mask area limits | >= 16 px and <= 98% of image area |
| Duplicate removal | IoU 0.92 and area similarity 0.92 |
| Containment preservation | 0.85 |
| VLM | Qwen3-VL-4B-Instruct |
| Prompt | Identical red-box prompt |
| Category mapping | CLIP ViT-L/14 to 1,203 LVIS categories |
| Ground truth | LVIS v1 validation annotations |
| Official evaluator | `LVISEval`, `iou_type="bbox"`, `maxDets=300` |

### Evaluation Subset

The Phase 14 manifest contains 400 images. Of those, 389 are present in the LVIS
validation image set and are therefore evaluable.

```text
Phase 14 images          : 400
LVIS-valid images        : 389
LVIS GT instances        : 4,155
represented categories   : 367 / 1,203
```

| LVIS frequency group | Represented categories | GT instances |
|---|---:|---:|
| rare | 6 | 27 |
| common | 64 | 208 |
| frequent | 297 | 3,920 |

The subset is strongly frequent-category dominated. Rare-category AP is therefore
high variance and should not be treated as a stable headline result. The image IDs
are also close to ascending order rather than a seeded stratified sample, so a
larger random held-out evaluation remains necessary.

### End-to-End Pipeline

```text
point-selection variant
    -> SAM point-prompt masks
    -> shared postprocessor
    -> top-5 or top-all proposal selection
    -> Qwen red-box labeling
    -> CLIP-to-LVIS category mapping
    -> confidence fusion
    -> official LVIS bbox AP/AR
```

`top-5` sends only the five highest-SAM-score proposals per image to the VLM.
`top-all` sends every postprocessed proposal, averaging approximately 34--39
proposals per image.

| Variant | Top-all proposals | Mean/image | Unknown labels | Unknown rate |
|---|---:|---:|---:|---:|
| DenseGrid-128 | 13,622 | 34.05 | 4,281 | 31.43% |
| UniformOnly-128 | 14,077 | 35.19 | 4,706 | 33.43% |
| Hybrid-M32-raw-u0.75 | 15,596 | 38.99 | 5,646 | 36.20% |
| Hybrid-M32-rank-u0.75 | 15,600 | 39.00 | 5,660 | 36.28% |

### Metric Definitions

The main LVIS AP averages precision over ten IoU thresholds:

$$
AP = \frac{1}{10}\sum_{t \in \{0.50,0.55,\ldots,0.95\}} AP_t.
$$

- `AP50` and `AP75` evaluate localization/classification at IoU 0.50 and 0.75.
- `APs`, `APm`, and `APl` use the standard small, medium, and large object bins.
- `AR@300` averages recall over IoU 0.50--0.95 with at most 300 detections/image.
- `ARs`, `ARm`, and `ARl` are the corresponding size-stratified recalls.

These Phase 17B numbers are **bounding-box metrics**. They are not mask AP/AR.
Official segmentation evaluation is handled separately in Phase 18 by restoring
the original masks from `masks.npz` through `original_mask_index`.

### Overall Result

![Phase 17B bbox AP overview](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_bbox_ap_overview.png>)

The result has three clear regimes:

```text
top-5, top-N=1        : AP about 6.3--7.5
top-all, top-N=1      : AP about 14.1--14.6
top-all, top-N=3      : AP about 16.0--16.6
```

The dominant gain comes from retaining more proposals. Allowing additional LVIS
category hypotheses per proposal gives a second, smaller gain.

### Top-5 Results

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 6.274 | 7.218 | 6.338 | 0.007 | 5.502 | 24.411 | 7.176 |
| UniformOnly-128 | 7.278 | 8.289 | 7.546 | 0.525 | 7.048 | 25.168 | 8.112 |
| Hybrid-M32-raw-u0.75 | 7.216 | 8.549 | 7.134 | 0.082 | 7.210 | **25.769** | 8.164 |
| Hybrid-M32-rank-u0.75 | **7.497** | **8.812** | 7.457 | **0.546** | **7.432** | 25.652 | **8.413** |

Rank-percentile is the strongest policy when the VLM budget is tightly capped at
five proposals per image. This agrees with the earlier observation that percentile
normalization changes the first few selected representatives more strongly than it
changes the full surviving proposal set.

### Top-All, Top-1 Results

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 14.125 | 17.936 | 14.665 | 2.638 | 23.817 | 32.868 | 18.281 |
| UniformOnly-128 | 14.271 | 18.480 | 14.827 | 2.593 | **24.318** | 32.692 | 18.321 |
| Hybrid-M32-raw-u0.75 | **14.610** | **19.100** | **14.976** | **3.116** | 23.160 | **33.640** | **18.801** |
| Hybrid-M32-rank-u0.75 | 14.487 | 18.773 | 14.823 | 3.063 | 23.295 | 33.580 | 18.772 |

With all surviving proposals available, raw quality becomes the best overall
configuration. Relative to UniformOnly, it gains 0.339 AP and 0.480 AR points.
The improvement is concentrated in small and large objects; UniformOnly remains
slightly better for medium objects.

![Phase 17B size-stratified bbox metrics](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_size_stratified_bbox_metrics.png>)

This size-dependent trade-off is important: WGSM does not uniformly dominate the
baseline. It reallocates a fixed prompt budget toward structures that benefit small
and large object coverage, while regular uniform coverage remains competitive for
medium objects.

### Confidence-Fusion Ablation

| Variant | CLIP only AP | CLIP x SAM AP | CLIP x SAM x VLM AP |
|---|---:|---:|---:|
| DenseGrid-128 | 12.021 | 13.675 | 14.125 |
| UniformOnly-128 | 12.440 | 13.816 | 14.271 |
| Hybrid-M32-raw-u0.75 | 12.623 | 14.230 | **14.610** |
| Hybrid-M32-rank-u0.75 | 12.631 | 14.233 | 14.487 |

Both SAM and VLM confidence add useful ranking information. AR remains unchanged
in this top-1 comparison because the same proposal-category pairs are emitted; the
fusion changes confidence ordering, not proposal coverage.

### Category-Hypothesis Top-N Ablation

| Variant | Top-1 AP | Top-3 AP | Gain | Top-3 AR@300 |
|---|---:|---:|---:|---:|
| DenseGrid-128 | 14.125 | 16.197 | +2.072 | 21.820 |
| UniformOnly-128 | 14.271 | 15.987 | +1.716 | 21.581 |
| Hybrid-M32-raw-u0.75 | **14.610** | **16.622** | +2.012 | 22.159 |
| Hybrid-M32-rank-u0.75 | 14.487 | 16.481 | +1.994 | **22.165** |

![Phase 17B bbox ablation summary](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_bbox_ablation_summary.png>)

Top-3 consistently improves AP, indicating that category ambiguity is a genuine
open-ended bottleneck. However, it emits roughly three category predictions per
proposal. It therefore increases the category-hypothesis budget even though the
SAM query budget stays fixed, and must be reported separately from top-1.

The current best bbox configuration is:

```text
Hybrid-M32-raw-u0.75 + top-all + product fusion + category top-N=3
AP = 16.622
```

### Visual-CLIP Ablation

A naive equal-weight text/visual CLIP fusion changed about 10.2% of category
assignments but reduced AP for all four variants:

| Variant | Product AP | Visual-fusion AP | Delta |
|---|---:|---:|---:|
| DenseGrid-128 | 14.125 | 13.892 | -0.232 |
| UniformOnly-128 | 14.271 | 14.104 | -0.166 |
| Hybrid-M32-raw-u0.75 | 14.610 | 13.991 | -0.619 |
| Hybrid-M32-rank-u0.75 | 14.487 | 14.014 | -0.473 |

The visual branch is not useless merely because labels change, but the current
50:50 fusion is not calibrated well enough to adopt.

### Raw vs Rank Overlap

Raw and rank-percentile share approximately 93.7% of final top-all boxes. Their
uniform proposal Jaccard overlap is 96.2%, while their weighted-proposal overlap is
70.7%. Among 14,402 shared proposals, Qwen labels agree in 99.88% of cases.

Therefore, the small end-to-end raw/rank gap is not VLM randomness. The two methods
modify mainly the weighted quarter of the query budget, while most proposals remain
shared.

### Unknown-Label Audit

Unknown proposals were matched class-agnostically against LVIS GT boxes:

| Variant | Unknown proposals with IoU >= 0.5 | Unique GT covered by unknowns |
|---|---:|---:|
| DenseGrid-128 | 6.0% | 208 |
| UniformOnly-128 | 5.4% | 213 |
| Hybrid-M32-raw-u0.75 | 5.7% | **277** |
| Hybrid-M32-rank-u0.75 | 5.5% | 270 |

Most unknown proposals are not strong GT overlaps, so retrying every unknown label
would be inefficient. Yet the raw hybrid covers 1,604 unique GT objects before
requiring a known label, versus 1,489 for UniformOnly (+115, +7.7%). After unknowns
are removed, the gap shrinks to +57 GT objects. Part of WGSM's proposal-coverage
gain is therefore lost at the VLM-labeling stage.

Within raw hybrid unknowns, H1 and H3 have higher GT-overlap rates than uniform:

```text
uniform : 4.5%
H1      : 9.1%
H2      : 6.2%
H3      : 7.2%
```

This supports targeted unknown recovery for high-quality weighted proposals, not a
blanket retry of every unknown.

### Qualitative Controlled Comparison

The weekend run saved 3,200 Qwen red-box visualizations: 1,600 for top-5 and 1,600
for top-all. The following montage compares all four top-all variants on LVIS image
`000000000632`.

![Phase 17B image 632 four-variant montage](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase17b_000000000632_topall_4variant_montage.jpg>)

The scene contains large furniture and many small or part-level objects. Dense and
uniform policies preserve regular spatial coverage, whereas both hybrid policies
add weighted proposals around drawers, books, plants, lamps, and other structured
regions. The montage also exposes the common downstream errors: duplicate boxes,
semantic granularity ambiguity such as `book` versus `bookshelf`, and context-driven
labels.

To avoid committing all 3,200 generated visualizations, six additional raw-hybrid
top-all scenes were selected as a compact qualitative gallery. They cover cluttered
indoor objects (`139`), whole-part granularity on a bear (`285`), a clear stop-sign
case (`724`), duplicate teddy-bear proposals (`776`), dense small tabletop objects
(`2157`), and bus/part-level labels (`5037`).

![Phase 17B representative image 139](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000139.jpg>)

![Phase 17B representative image 285](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000285.jpg>)

![Phase 17B representative image 724](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000724.jpg>)

![Phase 17B representative image 776](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000000776.jpg>)

![Phase 17B representative image 2157](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000002157.jpg>)

![Phase 17B representative image 5037](<SAM evaluation/phase17_controlled_sam_oed/qwen_redbox/topall/visualizations/phase17_controlled_Hybrid-M32-raw-u0.75_topall_redbox/000000005037.jpg>)

### Decisions

```text
Representative full-budget policy : Hybrid-M32-raw-u0.75
Best tight top-5 policy            : Hybrid-M32-rank-percentile-u0.75
Preferred confidence fusion       : CLIP x SAM x VLM
Current best bbox setting          : top-all + product + category top-N=3
Rejected for now                   : naive 50:50 visual-CLIP fusion
Not justified                      : H3-only selective CoT
Inefficient                        : retrying every unknown label
```

### Limitations and Next Steps

1. Phase 17B reports bbox AP/AR, not segmentation AP/AR.
2. Raw versus rank differs by only 0.123 AP in top-all top-1; paired image bootstrap
   confidence intervals are required.
3. The 389-image subset is not a seeded stratified random sample and contains only
   27 rare-category instances.
4. Top-N=3 changes the category-hypothesis budget and is not directly equivalent to
   top-N=1.
5. A held-out random 1,000-image evaluation is required before a generalization
   claim.

Immediate priority:

```text
1. official LVIS segmentation AP/AR from restored Phase 14 masks
2. proposal-budget curve over K={1,3,5,10,20,30,all}
3. category-hypothesis curve over top-N={1,2,3,4}
4. paired bootstrap confidence intervals
5. targeted recovery of promising unknown weighted proposals
6. random held-out evaluation
7. manifest-controlled SAM automatic-proposal external baseline
```

Reproducible summary figures are generated by:

```text
WGSM/visualize_phase17_controlled_results.py
```

---

## Phase 18: Official LVIS Segmentation AP/AR

Run date: August 3, 2026

### Objective

Phase 17B evaluated the controlled open-ended pipeline with official LVIS bounding-box
AP/AR. That result was useful but incomplete because BAW-SAM is fundamentally a
point-prompt and mask-proposal method. Phase 18 restores the original Phase 14 SAM
masks and evaluates them with `LVISEval(iou_type="segm")`.

The primary question is:

> Does the WGSM advantage remain when prediction-to-GT overlap is computed on the
> full pixel mask instead of the mask's bounding box?

### Compatibility Failure and Fix

The first run successfully encoded all source masks, then failed in the legacy
`lvis==0.5.3` accumulator because it still calls the removed NumPy alias `np.float`.

```text
AttributeError: module 'numpy' has no attribute 'float'
```

The evaluator entrypoint now adds a compatibility alias only when the alias is
missing:

```python
if not hasattr(np, "float"):
    np.float = float
```

This does not change matching, IoU thresholds, precision/recall accumulation, or
category ordering. After the fix, all eight evaluation conditions completed without
a traceback.

### Mask-Reconstruction Contract

```text
Qwen prediction
  -> variant / image_id / original_mask_index
  -> Phase 14 masks.npz
  -> original boolean SAM mask
  -> COCO compressed RLE
  -> LVIS category_id and fused score
  -> official LVIS segmentation evaluation
```

Every reconstructed mask is checked against the existing mapped prediction:

```text
recomputed mask bbox == mapped bbox
RLE area == source foreground-pixel count
mask shape == original image shape
```

All bbox, area, and shape mismatch counts are zero.

### Controlled Evaluation Matrix

The same 389-image subset, 128-point budget, SAM checkpoint, postprocessor, Qwen
red-box labels, CLIP-to-LVIS mapper, and product confidence fusion are reused.

| Variant | Top-N=1 source masks | Top-N=3 category predictions | Loaded image mask files |
|---|---:|---:|---:|
| DenseGrid-128 | 9,148 | 27,444 | 389 |
| UniformOnly-128 | 9,189 | 27,567 | 389 |
| Hybrid-M32-raw-u0.75 | 9,740 | 29,220 | 389 |
| Hybrid-M32-rank-u0.75 | 9,728 | 29,184 | 389 |

Top-N=3 does not generate new masks. It emits three category hypotheses for each
source mask, so the number of class-conditioned predictions is exactly tripled.

### Official Mask AP Overview

![Phase 18 official mask AP overview](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_mask_ap_overview.png>)

`Hybrid-M32-raw-u0.75` is the best variant for AP, AP50, and AP75 under both
category-budget settings.

### Top-N=1 Segmentation Results

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 13.695 | 17.098 | 14.922 | 1.881 | 24.500 | 33.242 | 17.655 |
| UniformOnly-128 | 13.932 | 17.396 | 15.005 | 1.906 | **24.880** | 32.970 | 17.789 |
| **Hybrid-M32-raw-u0.75** | **14.488** | **18.088** | **15.471** | **2.643** | 24.487 | 34.285 | **18.741** |
| Hybrid-M32-rank-u0.75 | 14.269 | 17.810 | 15.335 | 2.504 | 24.223 | **34.426** | 18.592 |

Relative to UniformOnly, raw hybrid gains:

```text
AP      : +0.556 percentage points (+4.0% relative)
APs     : +0.736 percentage points (+38.6% relative)
APl     : +1.315 percentage points (+4.0% relative)
AR@300  : +0.953 percentage points (+5.4% relative)
APm     : -0.393 percentage points
```

The improvement is concentrated in small and large objects. Uniform remains slightly
better for medium-object precision.

### Top-N=3 Segmentation Results

| Variant | AP | AP50 | AP75 | APs | APm | APl | AR@300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DenseGrid-128 | 15.705 | 19.827 | 16.997 | 2.552 | **28.426** | 37.188 | 21.042 |
| UniformOnly-128 | 15.610 | 19.806 | 16.580 | 2.285 | 27.799 | 37.294 | 20.717 |
| **Hybrid-M32-raw-u0.75** | **16.474** | **20.744** | **17.379** | **3.348** | 27.617 | 39.042 | **21.941** |
| Hybrid-M32-rank-u0.75 | 16.251 | 20.478 | 17.222 | 3.266 | 27.392 | **39.186** | 21.832 |

Relative to UniformOnly, raw hybrid gains 0.864 AP, 1.063 APs, 1.748 APl, and
1.224 AR points. APm is 0.182 points lower.

### Size-Stratified Interpretation

![Phase 18 mask size-stratified metrics](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_mask_size_stratified_metrics.png>)

- **Small:** raw hybrid is best in APs and ARs for both Top-N settings, but absolute
  small-mask performance remains low.
- **Medium:** Uniform wins Top-N=1 APm; DenseGrid wins Top-N=3 APm/ARm. Regular
  spatial coverage is still a strong medium-object baseline.
- **Large:** rank has marginally higher APl, while raw has the highest ARl and the
  strongest overall AP/AR.

WGSM therefore does not dominate every size bucket. Its repeatable gain is in small
and large objects, with a modest medium-object trade-off.

### Category Top-N Effect

| Variant | AP gain, N=3 vs N=1 | AR gain |
|---|---:|---:|
| DenseGrid-128 | +2.010 | +3.388 |
| UniformOnly-128 | +1.678 | +2.928 |
| Hybrid-M32-raw-u0.75 | +1.986 | +3.199 |
| Hybrid-M32-rank-u0.75 | +1.983 | +3.239 |

This confirms that category ambiguity is a downstream bottleneck. It must not be
described as a point-selection gain because Top-N=3 triples the category-hypothesis
budget while keeping the unique SAM masks fixed.

### Mask Metrics vs Bbox Metrics

![Phase 18 bbox and mask metrics side by side](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_bbox_vs_mask_side_by_side.png>)

The side-by-side figure uses exactly the same predictions and category scores. Only
the evaluation geometry changes from bounding-box IoU to segmentation-mask IoU.
The first row reports Top-N=1, the second row Top-N=3, and the columns show AP,
AP50, AP75, and AR@300. Its purpose is to verify whether variant ordering and the
Top-N effect remain consistent—not to treat the numeric bbox/mask gap as a direct
measure of contour improvement.

![Phase 18 mask vs bbox delta](<SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_mask_vs_bbox_delta.png>)

Raw hybrid has the smallest overall AP change when moving from bbox to mask metrics:

```text
Top-N=1: bbox AP 14.610 -> mask AP 14.488 (-0.122)
Top-N=3: bbox AP 16.622 -> mask AP 16.474 (-0.148)
```

The raw-hybrid ordering is therefore not an artifact of evaluating mask bounding
boxes. Across variants, mask AP50 is roughly 0.8--1.1 points lower than bbox AP50,
whereas mask AP75 is often 0.2--0.5 points higher. Small-mask metrics are lower;
medium and large mask metrics often improve. Bbox and mask IoU are different tasks,
so these differences are diagnostic and should not be interpreted as direct contour
improvement percentages.

### Frequency-Stratified Caution

Raw hybrid has the highest common/frequent AP, but Dense/Uniform have higher rare AP.
The subset contains only 6 rare categories and 27 rare instances, so rare AP is too
unstable for a general rare-category claim.

### Raw vs Rank Decision

```text
Top-N=1: Raw 14.488 vs Rank 14.269 (+0.219 AP)
Top-N=3: Raw 16.474 vs Rank 16.251 (+0.223 AP)
```

The difference is small but repeats with nearly identical magnitude and direction.
Raw remains the representative full-budget variant. Rank remains useful only in the
tight Top-5 proposal regime identified in Phase 17B.

### Final Phase 18 Decision

Strict category-budget result:

```text
Hybrid-M32-raw-u0.75 + top-all + product + top-N=1
Mask AP     = 14.488
Mask AP50   = 18.088
Mask AP75   = 15.471
Mask AR@300 = 18.741
```

Expanded category-budget result:

```text
Hybrid-M32-raw-u0.75 + top-all + product + top-N=3
Mask AP     = 16.474
Mask AP50   = 20.744
Mask AP75   = 17.379
Mask AR@300 = 21.941
```

### Limitations and Next Steps

1. Raw–Uniform and Raw–Rank gaps still require image-paired bootstrap confidence
   intervals.
2. The 389-image subset is not a seeded stratified random sample.
3. Small-object absolute mask AP remains low despite relative WGSM gains.
4. Top-N=3 changes the class-conditioned prediction budget.
5. End-to-end mask AP combines point placement, SAM geometry, postprocess, VLM
   labeling, category mapping, and confidence ranking.

Immediate next steps:

```text
1. paired bootstrap confidence intervals
2. mask AP/AR proposal-budget curve over K={1,3,5,10,20,30,all}
3. category top-N={1,2,3,4} curve
4. random held-out 1,000-image evaluation
5. small-object allocation improvements
6. targeted recovery of promising unknown weighted proposals
7. controlled SAM automatic-mask external baseline
```

Reproduction and report artifacts:

```text
WGSM/evaluate_phase17_lvis_mask_ap.py
WGSM/run_phase18_lvis_mask_ap.sh
WGSM/visualize_phase18_lvis_mask_results.py

SAM evaluation/phase17_controlled_sam_oed/eval_lvis_mask/
SAM evaluation/phase17_controlled_sam_oed/report_visualizations/phase18_*
```

---

## Phase 19 — Image-Paired Bootstrap Validation

### Purpose and Pre-Registered Design

Phase 19 tested whether the observed Phase 18 gains were stable to image sampling.
The resampling unit was the image, and every variant shared the same resampled image
indices within a bootstrap replicate. The analysis used 1,000 replicates and seed
20260803.

The confirmatory sequence was frozen before the analysis:

1. primary: Hybrid-M32-raw-u0.75 AP > UniformOnly-128 AP;
2. key secondary: APs was confirmatory only if the primary gate passed;
3. method-selection and diagnostic families were secondary/exploratory;
4. Holm correction was applied within the method-selection family;
5. APr was excluded from headline inference because of sparse, quantized rare-category GT.

The full plan is stored at:

```text
SAM evaluation/phase19_paired_bootstrap/PHASE19_ANALYSIS_PLAN.md
```

### Main Results

| Hypothesis | Observed delta | Bootstrap 95% CI | P(delta > 0) | Decision |
|---|---:|---:|---:|---|
| Raw − Uniform, AP | +0.556 pp | [-0.200, +1.465] | 0.928 | not supported |
| Raw − Uniform, APs | +0.736 pp | [+0.190, +1.768] | 0.992 | exploratory; primary gate closed |

The overall AP advantage was positive but its confidence interval crossed zero.
The 389-image experiment therefore does not support a confirmatory claim that Raw
outperforms Uniform in overall AP.

The APs interval was entirely positive and provides a strong small-object signal.
Under the pre-registered fixed-sequence rule, however, it remains exploratory because
the primary AP gate did not pass.

Method-selection comparisons were also not Holm-significant:

| Comparison | Metric | Observed delta | 95% CI |
|---|---|---:|---:|
| Raw − DenseGrid | AP | +0.793 pp | [-0.029, +1.333] |
| Raw − DenseGrid | APs | +0.761 pp | [+0.074, +1.314] |
| Raw − Rank | AP | +0.219 pp | [-0.028, +0.369] |
| Raw − Rank | APs | +0.138 pp | [-0.042, +0.271] |

The correct conclusion is therefore directional rather than confirmatory: WGSM shows
a recurring small-object signal, but overall AP superiority requires larger held-out
validation.

![Phase 19 bootstrap effect forest](<SAM evaluation/phase19_paired_bootstrap/run_seed20260803/phase19_effect_forest.png>)

![Phase 19 primary delta distributions](<SAM evaluation/phase19_paired_bootstrap/run_seed20260803/phase19_primary_delta_distributions.png>)

---

## Phase 20 — GT/Query Provenance and Causal Failure Decomposition

### Purpose

Phase 20 reused the frozen Phase 14/17 masks, queries, postprocess partitions, Qwen
labels, and LVIS mappings. No new SAM or Qwen inference was performed.

The analysis asked where each LVIS GT first failed:

```text
any usable raw SAM mask
-> usable mask after postprocess
-> successful VLM label / LVIS mapping
-> final class-aware hit
```

Evaluation coverage:

| Item | Value |
|---|---:|
| Images | 389 |
| Variants | 4 |
| Cases | 1,556 |
| LVIS GT annotations | 4,155 |
| IoU thresholds | 0.50, 0.75 |
| Detailed rows | 33,240 |
| Dense-small diagnostic images | 27 |

### Taxonomy Correction

The initial v1 taxonomy incorrectly treated a point inside the GT as a mandatory
causal gate. An outside or boundary point can still prompt SAM to return a mask that
overlaps the GT. This was directly exposed by postprocess oracle rates exceeding the
inside-point raw-mask oracle rates.

The final v2 taxonomy uses any raw mask as the causal mask-stage oracle. Point
coverage remains an independent diagnostic and subdivides raw-mask failures into:

- `no_usable_raw_mask_no_point`;
- `no_usable_raw_mask_with_point`.

Final taxonomy identifier:

```text
v2_any_raw_mask_causal_chain
```

### Causal Stage Results at IoU 0.50

| Variant | Point coverage | Any raw-mask oracle | Postprocess oracle | Final class-aware hit |
|---|---:|---:|---:|---:|
| DenseGrid-128 | 43.44% | 39.04% | 37.86% | 19.90% |
| UniformOnly-128 | 43.49% | 38.48% | 37.26% | 19.57% |
| **Hybrid-M32-raw-u0.75** | **47.22%** | **41.68%** | **40.43%** | **20.41%** |
| Hybrid-M32-rank-percentile-u0.75 | 47.20% | 41.54% | 40.29% | 20.10% |

Relative to Uniform, Hybrid-Raw gained 3.73 pp in point coverage, 3.20 pp in the
raw-mask oracle, 3.18 pp after postprocess, and 0.84 pp in final class-aware hits.
This localizes the WGSM contribution to point allocation and mask proposal, while also
showing that much of the proposal gain is lost downstream.

![Phase 20 causal stage oracles](<SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/phase20_stage_oracles_iou50.png>)

### Earliest-Failure Taxonomy at IoU 0.50

| Variant | Success | No raw mask / no point | No raw mask / point present | Postprocess | VLM/mapping |
|---|---:|---:|---:|---:|---:|
| DenseGrid | 19.90% | 52.37% | 8.59% | 1.18% | 17.95% |
| Uniform | 19.57% | 52.90% | 8.62% | 1.23% | 17.69% |
| Hybrid-Raw | **20.41%** | **49.48%** | 8.83% | 1.25% | 20.02% |
| Hybrid-Rank | 20.10% | 49.53% | 8.93% | 1.25% | 20.19% |

The dominant bottleneck is still the absence of a usable raw mask. Hybrid reduces the
largest failure category, no raw mask with no covered point, by roughly 3.4 pp.
Postprocess causes only about 1.2% of all-GT failures, although it matters more in the
dense-medium subset. VLM/mapping is the second major bottleneck.

![Phase 20 earliest failure taxonomy](<SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/phase20_failure_taxonomy_iou50.png>)

### Small-Object Localization of the WGSM Gain

For 2,421 small GT annotations:

- Uniform raw-mask oracle: 11.52%;
- Hybrid-Raw raw-mask oracle: 16.81% (+5.29 pp);
- Uniform final hit: 3.26%;
- Hybrid-Raw final hit: 4.30% (+1.04 pp).

This directly explains the recurring positive APs/ARs direction observed in Phase 19.
The strongest demonstrated contribution of WGSM is small-object proposal coverage.

### Paired GT Wins and Losses

| Comparator | Raw only | Comparator only | Shared hit | Shared miss | Net Raw gain |
|---|---:|---:|---:|---:|---:|
| DenseGrid | 157 | 136 | 691 | 3,171 | +21 |
| Uniform | 160 | 125 | 688 | 3,182 | +35 |
| Hybrid-Rank | 17 | 4 | 831 | 3,303 | +13 |

Raw and Rank agree on almost all GTs. Raw-only hits were attributed to H1 (8), H3 (5),
and uniform (4), whereas Rank-only hits came from H3 (2), H2 (1), and H1 (1).
Raw remains the conservative representative configuration, but Phase 19 does not
support claiming a statistically significant Raw-over-Rank AP advantage.

![Phase 20 paired GT wins and losses](<SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/phase20_paired_wins_losses_iou50.png>)

### Dense-Medium Diagnosis

The 27 dense-small images contained 279 medium GT annotations.

| Variant | Point coverage | Raw-mask oracle | Postprocess oracle | Final hit |
|---|---:|---:|---:|---:|
| DenseGrid | **78.14%** | **70.97%** | **68.46%** | 35.13% |
| Uniform | 76.70% | 67.74% | 66.67% | **36.56%** |
| Hybrid-Raw | 76.70% | 68.10% | 64.87% | 34.77% |
| Hybrid-Rank | 76.70% | 67.38% | 64.52% | 34.05% |

Hybrid-Raw slightly exceeds Uniform before postprocess but falls 1.80 pp behind after
postprocess; the final gap is nearly identical. The Raw-versus-Uniform dense-medium
reversal is therefore primarily a postprocess-stage problem, not a point-coverage
problem.

DenseGrid has the best postprocess oracle but falls behind Uniform at the final stage,
indicating an additional labeling/mapping/ranking efficiency issue for DenseGrid.

### Final Interpretation and Next Steps

1. WGSM's contribution is localized to raw mask proposal, especially for small GTs.
2. Overall AP superiority remains unconfirmed by Phase 19.
3. The largest bottleneck is still the lack of a usable raw mask.
4. VLM/mapping is the second major bottleneck.
5. Global postprocess loss is small, but the dense-medium subset requires a targeted
   postprocess audit.
6. Hybrid-M32-raw-u0.75 remains the most defensible representative variant, without a
   claim of statistically significant superiority over Rank.

The next core experiments are:

1. category top-N={1,2,3,4} cost/performance curve;
2. multi-scale, candidate-count-controlled wavelet-necessity ablation;
3. targeted small-object proposal improvement;
4. dense-medium postprocess provenance audit.

Final artifacts:

```text
WGSM/evaluate_phase20_provenance_failures.py
WGSM/visualize_phase20_provenance_failures.py
SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v2/
```

The v1 failure taxonomy must not be used for papers, presentations, or reports. The
paired final-hit outcomes remain valid, but all causal-stage reporting must use v2.

---

## Phase 21 — Category Top-N Curve with Proposal Top-all Fixed

### Do Not Confuse the Two “Top” Axes

> **Proposal Top-all and Category Top-N are orthogonal decisions.**

| Term | Meaning | Phase 21 condition |
|---|---|---|
| Proposal Top-5 / Top-all | Number of SAM masks sent downstream | **Top-all fixed** |
| Category Top-N | CLIP-to-LVIS category hypotheses emitted per mask | **N={1,2,3,4} varied** |

With 40 surviving masks, Top-all plus Category N=1 emits 40 predictions, while the
same Top-all masks plus Category N=3 emit 120 category-conditioned predictions.
Phase 21 does not revisit the Phase 17 proposal Top-all decision.

### Integrity Contract

Top-N=4 was computed once and Top-N=2 was derived as the first two entries of each
four-candidate group. Frozen Top-N=1/3 mappings were verified as exact prefixes using
image ID, category ID, bbox, and score. All eight prefix checks passed; source counts,
image sets, and exact N-fold per-image prediction counts were invariant.

### Hybrid-Raw Results

| Category N | Predictions/image | AP | APs | APm | APl | AR@300 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25.04 | 14.4878 | 2.6426 | 24.4869 | 34.2850 | 18.7414 |
| 2 | 50.08 | 15.4588 | 2.8358 | 25.7850 | 37.1346 | 20.4670 |
| 3 | 75.12 | 16.4741 | 3.3477 | 27.6169 | 39.0418 | 21.9407 |
| 4 | 100.15 | **17.3540** | 3.6334 | 28.5033 | 40.6847 | **23.5115** |

From N=1 to N=4, Hybrid-Raw gained 2.8662 pp AP, 0.9907 pp APs, 4.0165 pp
APm, 6.3997 pp APl, and 4.7701 pp AR@300.

Incremental AP gains were +0.9710, +1.0153, and +0.8799 pp for 1→2, 2→3, and
3→4. Because N=3→4 still produced a substantial gain, the curve has no demonstrated
elbow. N=4 is the best observed point, not a demonstrated optimum.

![Phase 21 category Top-N performance curve](<SAM evaluation/phase21_category_topn_curve/phase21_topn_performance_curve.png>)

![Phase 21 marginal category gain](<SAM evaluation/phase21_category_topn_curve/phase21_topn_marginal_gain.png>)

### LVIS maxDets and Budget Safety

At N=4, maximum predictions per image were 284 for DenseGrid/Uniform and 264 for
Raw/Rank. No image exceeded LVIS maxDets=300, so N≤4 results are free from result
truncation. N>4 is likely to introduce score-based top-300 replacement for some images.

![Phase 21 category budget efficiency](<SAM evaluation/phase21_category_topn_curve/phase21_topn_budget_efficiency.png>)

### Variant Ordering and Reporting Decision

Hybrid-Raw had the highest overall AP at every N. Its AP advantage over Uniform was
+0.5559, +0.5235, +0.8639, and +0.5720 pp for N=1–4. Its APs advantage over Uniform
increased from +0.7361 pp at N=1 to +1.3218 pp at N=4.

Raw and Rank remained close. Rank exceeded Raw APs by only 0.0138 pp at N=4, while
Raw retained higher overall AP and AR.

- **Primary controlled comparison:** Proposal Top-all + Category Top-N=1.
- **Maximum observed expanded-budget result:** Proposal Top-all + Category Top-N=4.
- **Practical operating point:** not identifiable without an external latency, memory,
  or prediction-count constraint because no empirical elbow is visible.

N=3/4 results must not be presented as if they used the same category budget as N=1.

### Next Steps

Phase 21B is a no-inference category-rank attribution analysis. It will identify which
GT hits are first recovered at category ranks 2, 3, and 4, stratified by object size
and proposal provenance. This decides whether to increase N or improve the mapper.

The next core contribution test is Phase 22: a candidate-count-controlled multi-scale
wavelet-necessity ablation. SWT will be compared with Sobel, Canny, and Laplacian over
matched Gaussian-pyramid scales and the same threshold, morphology, connected-component,
cross-scale-association, and prompt-budget pipeline.

Artifacts:

```text
WGSM/run_phase21_topn_curve.sh
WGSM/prepare_phase21_topn_prefix.py
WGSM/analyze_phase21_topn_curve.py
SAM evaluation/phase21_category_topn_curve/
```

---

## Phase 21B — GT-Level Category-Rank Attribution

### Question and Integrity Contract

Phase 21B determines whether Phase 21's Category Top-N=2–4 gains correspond to
newly recovered GT instances and whether remaining failures occur before or after
category mapping. **Proposal Top-all remains fixed.** `hit@N` is a GT-level causal
recall diagnostic (`first_recovery_rank ≤ N`), not official LVIS AP; it excludes
false positives and global score ordering.

The analysis used frozen Phase 14 masks/query provenance, Phase 17 Qwen labels,
Phase 21 ordered Top-4 mappings, and 4,155 GT annotations over 389 images. All 33,240
expected rows were produced. Query/mask/point/score ordering, Qwen mask indices,
postprocess partitions, and Top-4 image/bbox/order contracts all passed.

### Overall Recovery

At IoU 0.50:

| Variant | Mask reachable | Hit@1 | Hit@4 | Added GT at ranks 2–4 |
|---|---:|---:|---:|---:|
| DenseGrid | 37.86% | 19.90% | 23.10% | 133 |
| Uniform | 37.26% | 19.57% | 22.77% | 133 |
| **Hybrid-Raw** | **40.43%** | **20.41%** | **23.51%** | 129 |
| Hybrid-Rank | 40.29% | 20.10% | 23.32% | 134 |

Hybrid-Raw first recovered 848, 62, 36, and 31 GT instances at ranks 1–4.
Its N=1→4 change is therefore a real +3.10 pp cumulative recovery. At IoU 0.75,
the same variant increases from 17.76% to 20.26% (+104 GT), showing that the effect
does not depend only on a lenient IoU threshold.

![Phase 21B cumulative recovery](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_cumulative_recovery_iou50.png>)

### Key Finding: Two Small-Object Bottlenecks

For Hybrid-Raw at IoU 0.50:

| Size | GT | Mask reachable | Hit@1 | Hit@4 | Top-4 miss among reachable |
|---|---:|---:|---:|---:|---:|
| Small | 2,421 | 387 (15.99%) | 4.30% | 5.37% | **257/387 (66.4%)** |
| Medium | 1,235 | 830 (67.21%) | 37.49% | 42.83% | 301/830 (36.3%) |
| Large | 499 | 463 (92.79%) | 56.31% | 63.73% | 145/463 (31.3%) |

The primary absolute small-object bottleneck is proposal/mask generation: 84.0% of
small GT has no valid postprocessed mask. Yet 66.4% of the reachable small GT also
misses the correct category within Top-4. Proposal recall and mapping quality must
therefore be treated as separate optimization targets.

![Phase 21B bottleneck decomposition](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_bottleneck_decomposition_iou50.png>)

### Size, Provenance, and Paired Effects

The 129 additional Hybrid-Raw GT instances comprise 26 small, 66 medium, and 37
large instances, matching Phase 21's stronger APm/APl gains. Their representative
query provenance is 90 uniform, 13 H1, 1 H2, 24 H3, and 1 backfill. Later-rank
recovery therefore occurs in both uniform and weighted proposals.

At N=4, Hybrid-Raw retains paired net GT-hit advantages of +17 over DenseGrid,
+31 over Uniform, and +8 over Hybrid-Rank at IoU 0.50. These values must not replace
official AP: medium Hit@4 is highest for DenseGrid, while overall official AP remains
highest for Hybrid-Raw, because AP also penalizes false positives and uses score order.

![Phase 21B recovery by size](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_rank_by_size_iou50.png>)

![Phase 21B recovery provenance](<SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/phase21b_rank_by_source_stage_iou50.png>)

### Decision

1. Phase 21's Top-N gain is confirmed as real GT recovery at ranks 2–4.
2. Top-4 mapping remains unsaturated, but N>4 should not be run blindly because
   LVIS maxDets=300 can introduce truncation confounds.
3. Phase 21C will split Top-4 misses into VLM-label mismatch, CLIP-retrieval miss,
   and unknown-label failures without new inference.
4. Phase 22 remains the next core experiment: a candidate-count-controlled,
   multi-scale wavelet-necessity ablation. The 84% small mask-unreachable rate
   directly motivates proposal-side improvement.

Artifacts:

```text
WGSM/evaluate_phase21b_category_rank_attribution.py
WGSM/visualize_phase21b_category_rank_attribution.py
SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1/
```

---

## Phase 21C — Top-4 Mapper-Miss Causal Audit

Phase 21C split each Phase 21B Top-4 miss into mapper retrieval/fusion failure,
wrong LVIS label, non-LVIS/unevaluable label, VLM unknown, or missing label. It used
frozen results only. All 4,512 expected GT-level miss keys and 5,400 good-mask label
rows were recovered; all alignment, postprocess, Top-4 order, and cause-exclusivity
checks passed.

### Main Result

At IoU 0.50, Hybrid-Raw's 703 misses consist of:

| Cause | Count | Share of misses |
|---|---:|---:|
| Mapper retrieval/fusion | **2** | **0.28%** |
| Wrong LVIS category | 344 | 48.93% |
| Non-LVIS/unevaluable | 92 | 13.09% |
| VLM unknown | 265 | 37.70% |
| Missing | 0 | 0% |

The same result holds across variants and at IoU 0.75: mapper failures remain below
0.7%, while more than 99% of Top-4 misses originate from VLM semantics. Increasing
N or tuning CLIP fusion is therefore not the primary lever.

![Phase 21C cause decomposition](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_cause_decomposition_iou50.png>)

### Size-Dependent Failure Modes

For Hybrid-Raw at IoU 0.50, 66.1% of small misses are VLM `unknown`, whereas wrong
LVIS categories dominate medium (57.5%) and large (71.0%) misses. Small objects need
better proposal coverage first and targeted abstention handling second. Medium/large
objects primarily need semantic-granularity improvements.

The mapper-fix oracle adds only 2/4,155 GT (0.048 pp), while VLM/semantic headroom is
701 GT (16.87 pp). Small mask-unreachable headroom remains dominant at 2,034/2,421
GT (84.01%). These are recall oracles, not AP estimates.

![Phase 21C causal headroom](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_headroom_oracle_iou50.png>)

### Decision

1. N>4 is removed from the core experiment path; N=4 remains the maximum observed
   expanded-budget configuration.
2. Exact normalized LVIS-category injection can fix two anomalous mapper cases but
   is a safety rule, not a major experiment.
3. Phase 22 multi-scale wavelet-necessity ablation is the next core experiment.
4. VLM work follows Phase 22 and separates unknown-targeted re-prompting for
   small/weighted proposals from semantic-granularity prompting for medium/large ones.
5. Full expensive CoT re-labeling is not justified.

![Phase 21C top confusions](<SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/phase21c_top_confusions_iou50.png>)

Artifacts:

```text
WGSM/evaluate_phase21c_mapper_misses.py
WGSM/visualize_phase21c_mapper_misses.py
WGSM/run_phase21c_mapper_miss_audit.sh
SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1/
```

---

## Phase 22A — Five-Image Wavelet-Necessity Contract and SAM Smoke

Phase 22 asks whether WGSM's proposal gain is specific to the SWT-Haar response or
generalizes to a generic multi-scale response front-end. The controlled operators
are SWT-Haar-L3, Gaussian-Sobel-L3, and Gaussian-LoG-L3. Sobel and LoG use the
pre-registered Gaussian scales `sigma={1,2,4}`; normalization and every downstream
stage are frozen. The representative budget policy is Hybrid-M32-raw-u0.75 with
128 prompts.

All 15 operator-image cases passed, each preserving the 128-point to 128-mask
contract. The new SWT adapter was also compared against the Phase 14 run: points,
masks, and scores were bitwise identical on all five images, excluding an adapter
regression.

| Operator | Mean regions | H1 candidates | H2 candidates | H3 candidates | Front-end time |
|---|---:|---:|---:|---:|---:|
| SWT-Haar-L3 | 796.8 | 554.0 | 6,666.8 | 3,579.2 | 1.026 s |
| Gaussian-Sobel-L3 | **510.6** | **280.8** | **5,158.4** | **3,104.4** | **0.564 s** |
| Gaussian-LoG-L3 | 803.2 | 522.0 | **7,670.8** | 3,910.8 | 1.088 s |

Although per-level foreground ratios are fixed near 10% by quantile thresholding,
connectivity differs strongly. Sobel produces fewer, smoother regions; LoG produces
fragmented double-edge/high-frequency responses; SWT is much closer to LoG than to
Sobel in candidate density.

![Phase 22A response montage](<SAM evaluation/phase22_wavelet_necessity/response_smoke_5img_v1/000000000139_phase22_response_montage.png>)

The component cap already acts as a mediator. Cap activation counts across five
images at levels 1/2/3 are 4/3/3 for SWT, 3/2/0 for Sobel, and 4/4/3 for LoG.
Therefore frozen-config results cannot alone establish wavelet specificity: they
also include density, cap, and survivor-ranking effects. The study will report both
drop-in frozen-config and SWT-referenced count-matched comparisons.

No performance conclusion is drawn from five images. Duplicate-mask averages are
dominated by the bear close-up, and first-image SAM timings include process/GPU
warm-up. The next gate is a 50-image front-end density/runtime diagnostic without
new SAM inference, followed by the 400-image frozen-config run only if the diagnostic
is stable.

![Phase 22A dense-texture example](<SAM evaluation/phase22_wavelet_necessity/response_smoke_5img_v1/000000000632_phase22_response_montage.png>)

---

## Phase 22B — 50-Image Front-End Density and Runtime Diagnostic

Phase 22B tested whether the five-image density differences were stable before
running new SAM inference. All 150 image-operator cases succeeded. Per-level
foreground ratios remain fixed near 10%, so the observed differences originate from
connectivity, component filtering, association, and candidate generation rather than
different selected-pixel mass.

| Operator | Regions | Multilevel | H1 | H2 | H3 | Front-end |
|---|---:|---:|---:|---:|---:|---:|
| SWT-Haar-L3 | 690.56 | 148.42 | 398.72 | 4,973.08 | 3,031.20 | 0.707 s |
| Gaussian-Sobel-L3 | **379.64** | **100.98** | **183.10** | **3,451.32** | **2,299.38** | **0.362 s** |
| Gaussian-LoG-L3 | 698.46 | **187.78** | 401.98 | **6,021.56** | **3,534.76** | 0.756 s |

Sobel produced fewer regions than SWT on all 50 images and ran at 51.2% of SWT's
front-end time. LoG had nearly the same final region count as SWT but substantially
more multilevel regions and H2/H3 candidates.

![Phase 22B candidate flow](<SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1/phase22_frontend_candidate_flow.png>)

Component-cap activation at levels 1/2/3 was 66/36/24% for SWT, 28/6/0% for
Sobel, and 70/66/14% for LoG. LoG level 2 alone removed 292.26 components per image
on average, 2.68 times SWT level 2. The cap is therefore a major mediator, not a
minor implementation detail.

![Phase 22B component cap](<SAM evaluation/phase22_wavelet_necessity/frontend_diagnostic_50img_v1/phase22_component_cap_profile.png>)

The 400-image frozen-config run is approved because the implementation is stable and
the operator-specific patterns replicated. Its interpretation is explicitly limited
to drop-in behavior. A subsequent SWT-referenced count-matched calibration is required
to isolate response semantics from density/cap effects.
