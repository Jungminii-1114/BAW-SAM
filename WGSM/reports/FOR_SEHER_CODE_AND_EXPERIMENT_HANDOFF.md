# For Seher — BAW-SAM / WGSM Code and Experiment Handoff

Date: 2026-08-06  
Project: BAW-SAM / WGSM  
Purpose: code, experiment, and result handoff for continuing or reviewing the project

---

## 1. Purpose of This Document

This document is a practical handoff guide for the BAW-SAM / WGSM research codebase. The repository contains several different types of files:

- core pipeline code;
- final result reproduction scripts;
- production baseline reproduction code;
- ablation and variant experiment code;
- diagnostic and failure-analysis tools;
- visualization scripts;
- downstream VLM / open-ended evaluation code;
- local-only experiment outputs that should not be committed.

Because the project evolved through many experimental phases, the repository should not be read as a single linear software package. It is better understood as a research codebase organized around the following flow:

```text
Problem
  → proposal-generation bottleneck for small objects
  → wavelet-guided prompt allocation idea
  → controlled SAM proposal-recall protocol
  → ablation and failure analysis
  → final conservative WGSM setting
  → final reports and documentation
```

The goal of this handoff is to explain which files matter, what each group of files does, and how the pieces connect.

---

## 2. Repository Map

Important top-level structure:

```text
BAW-SAM/
├── README.md
├── config.py
├── main_execution.py
├── L-SWT Fusing Module/
│   ├── README.md
│   └── SWT.py
├── WGSM/
│   ├── EXPERIMENT_LOG.md
│   ├── reports/
│   ├── budget_controller.py
│   ├── generate_minival_guided_amg_proposals.py
│   ├── evaluate_minival_proposal_recall.py
│   ├── evaluate_minival_query_gt_geometry_audit.py
│   ├── visualize_*.py
│   └── SAM evaluation/
├── Presentation Visualizations/
├── data/                  # local dataset, git-ignored
├── sam2.1_l.pt             # local checkpoint, git-ignored
└── Seher_code/             # external/reference code, git-ignored
```

Recommended reading order:

1. `README.md`
2. `WGSM/reports/MINIVAL_B4096_TRANSFER_REPORT.md`
3. `WGSM/EXPERIMENT_LOG.md`
4. `L-SWT Fusing Module/README.md`
5. this handoff document

---

## 3. High-Level Research Flow

The current WGSM pipeline is:

```text
Input image
  ↓
Structural Response Extraction
  - SWT response maps
  - per-level normalization
  ↓
Wavelet-Guided Prompt Region Generation
  - thresholding
  - morphology
  - connected components
  - cross-scale association
  ↓
Budget Controller
  - preserve uniform prompt coverage
  - allocate a small weighted budget to structural regions
  ↓
SAM Proposal Generation
  - class-agnostic proposals
  - proposal boxes and scores
  ↓
Proposal Recall Evaluation
  - bbox IoU >= 0.50
  - class-agnostic recall
  - proposal count always reported
  ↓
Optional VLM Bridge
  - label generated proposals
  - map open-ended labels to LVIS categories
  - evaluate downstream detection quality
```

The main final result is **not** the VLM result. The primary final result is the **SAM proposal recall** result under a supervisor-compatible Minival protocol.

---

## 3A. Detailed Pipeline Explanation

This section explains the WGSM pipeline in more detail. It is written as a method-level walkthrough: for each stage, the input, operation, output, and connection to the next stage are described.

The most important conceptual distinction is:

```text
WGSM is not a detector by itself.
WGSM is a prompt-allocation module that changes where SAM is asked to generate proposals.
```

In other words, the pipeline does not directly predict object categories. It first tries to improve the class-agnostic proposal set. Semantic labeling, if used, happens later through the VLM bridge.

---

### 3A.1 From Pixels to Class-Agnostic Structural Supports

Purpose:

```text
Find image regions that contain visual structure without using category labels.
```

Input:

```text
RGB image or grayscale image path
```

Main code:

```text
L-SWT Fusing Module/SWT.py
```

Main operation:

The image is converted into per-level Stationary Wavelet Transform responses. For each wavelet level, the module computes horizontal, vertical, and diagonal detail coefficients:

```text
cH_l, cV_l, cD_l
```

Then it converts them into a structural response map:

```text
M_l = |cH_l| + |cV_l| + |cD_l|
```

Each level is normalized independently with percentile normalization:

```text
M_tilde_l ∈ [0, 1]
```

Output:

```text
dict[level_id, WaveletLevelData]
  - raw detail coefficients
  - raw response map M_l
  - normalized response map M_tilde_l
  - normalization diagnostics
```

Why SWT:

SWT is spatially aligned with the input image because it does not downsample between levels. This is useful because downstream prompt locations must be mapped back to original image coordinates.

Important interpretation:

The output is **not** an object mask and not an object proposal. It is a structural evidence map. Strong response can mean object boundary, texture, part edge, or small structure. This is useful, but also dangerous if used too aggressively.

Connection to next stage:

The normalized response maps are passed to thresholding and connected-component extraction to form candidate prompt regions.

---

### 3A.2 Thresholding, Morphology, and Connected Components

Purpose:

```text
Convert dense structural response maps into discrete promptable regions.
```

Input:

```text
per-level normalized wavelet responses M_tilde_l
```

Representative code:

```text
WGSM/threshold.py
WGSM/light_morphology.py
WGSM/CC.py
```

Main operation:

1. Threshold each normalized response map.
2. Clean small or noisy binary fragments with light morphology.
3. Extract connected components from the cleaned binary support.
4. Compute component-level statistics such as area, centroid, response-weighted centroid, and bounding extent.

Output:

```text
per-level connected components
  - binary support
  - component area
  - centroid / weighted centroid
  - response statistics
  - geometry metadata
```

Why this stage exists:

SAM takes point prompts, not dense response maps. Therefore the wavelet response must be converted into a smaller set of spatial regions where prompt points can be placed.

Connection to next stage:

The connected components are passed to cross-scale association so that the pipeline can reason about whether a structure is stable across wavelet scales.

---

### 3A.3 Cross-Scale Association

Purpose:

```text
Distinguish isolated noisy responses from structures that persist across scales.
```

Input:

```text
connected components from multiple SWT levels
```

Representative code:

```text
WGSM/association.py
```

Main operation:

The pipeline compares components across wavelet levels. Components that overlap spatially or are geometrically related can be associated into a cross-scale structural region.

The exact association logic is implementation-dependent, but conceptually it asks:

```text
Does this visual structure appear only at one scale,
or does it have support across multiple scales?
```

Output:

```text
associated structural regions
  - linked components across levels
  - multi-scale support metadata
  - candidate region geometry
```

Why this matters:

A simple Sobel/Canny/Laplacian response is usually single-scale unless explicitly extended. WGSM uses multi-scale wavelet structure, so the cross-scale association is part of the method rather than a minor implementation detail.

Connection to next stage:

Associated regions become the sampling space for multiple prompt hypotheses.

---

### 3A.4 Sampling Regions as a Shared Space for Multiple Hypotheses

Purpose:

```text
Use each structural region as a shared sampling space for different prompt-placement hypotheses.
```

Input:

```text
associated structural regions
```

Main idea:

A strong wavelet response does not uniquely determine the best SAM prompt point. A response peak may lie on:

- object boundary;
- texture;
- thin part;
- background-object transition;
- object interior close to an edge.

Because of this ambiguity, the pipeline treats each region as a space where multiple prompt hypotheses can be generated.

Output:

```text
candidate prompt points with provenance
  - source region
  - source scale/stage
  - hypothesis type
  - response score
  - geometry metadata
```

Connection to next stage:

Candidate points are scored and filtered before entering the budget controller.

---

### 3A.5 Multi-Hypothesis Candidate Generation

Purpose:

```text
Generate several possible prompt locations from each structural region.
```

Input:

```text
sampling regions from cross-scale association
```

Hypothesis family:

```text
H1: interior-biased candidate
H2: boundary / high-response candidate
H3: broader context or support candidate
```

Why multiple hypotheses:

SAM point-prompt quality depends strongly on where the point lands relative to the object. A point inside an object tends to produce a more stable object mask. A point exactly on the boundary can produce ambiguous masks. Therefore the pipeline explores multiple possible prompt locations rather than assuming the response maximum is always best.

Important diagnostic finding:

The experiments showed that H2-style boundary-proximal prompts are often weak for small objects, while H1/H3 can be individually more useful. This is one reason the final policy is conservative.

Output:

```text
candidate prompt list
  - x, y coordinates
  - hypothesis/stage label
  - response score
  - region ID
  - optional query provenance
```

Connection to next stage:

The candidate list is passed to region scoring and budget allocation.

---

### 3A.6 Region Scoring

Purpose:

```text
Rank or prioritize structural regions and candidate prompts before allocating the limited prompt budget.
```

Input:

```text
candidate prompts and their source-region diagnostics
```

Typical signals:

- wavelet response strength;
- component area;
- cross-scale support;
- hypothesis type;
- region geometry;
- duplicate or near-duplicate status.

Output:

```text
ranked or filtered candidate prompts
```

Important caveat:

High wavelet response does not always mean high SAM utility. The failure analysis showed that high response can correspond to boundary points, which may be less useful than interior points. Therefore scoring should not be interpreted as semantic objectness.

Connection to next stage:

The ranked candidates enter the budget controller, where the final number of points is fixed.

---

### 3A.7 Budget Controller

Purpose:

```text
Guarantee a fixed point-prompt budget while preserving uniform coverage.
```

Main code:

```text
WGSM/budget_controller.py
```

Input:

```text
uniform grid candidates
wavelet-guided weighted candidates
total point budget B
uniform fraction u
```

Main operation:

The budget is split into two parts:

```text
uniform_budget  = round(B * u)
weighted_budget = B - uniform_budget
```

For the final conservative policy:

```text
B4096, u0.9375:
  uniform_budget  = 3840
  weighted_budget = 256

B512, u0.9375:
  uniform_budget  = 480
  weighted_budget = 32
```

The controller then:

1. keeps the uniform component;
2. selects wavelet-guided points from scored candidate regions;
3. removes invalid or duplicate coordinates;
4. backfills if the budget is short;
5. records diagnostics such as `final_shortfall` and fallback counts.

Output:

```text
final point prompt set
  - exactly B points when possible
  - in-bounds coordinates
  - optional provenance
  - budget diagnostics
```

Why this is central:

The supervisor's specification emphasized that simply increasing proposal count is not a win. Therefore WGSM must be compared under the same point budget and with proposal count reported.

Connection to next stage:

The final point set is passed to SAM proposal generation.

---

### 3A.8 SAM Proposal Generation

Purpose:

```text
Generate class-agnostic SAM proposals from the selected point prompts.
```

Main code:

```text
WGSM/generate_minival_guided_amg_proposals.py
```

Input:

```text
image
final point prompts
SAM checkpoint
SAM generation settings
```

Key final settings:

```text
mode: custom_amg
crop_n_layers: 0
pred_iou_thresh: 0.50
stability_thresh: 0.75
within_crop_iou: 0.70
points_batch_size: 128 for recent runs
```

Output:

```text
proposal JSONL
  - image metadata
  - proposal boxes
  - SAM scores
  - optional query provenance
summary JSON
```

Important distinction:

This stage generates class-agnostic proposals only. It does not assign LVIS categories.

Connection to next stage:

Proposal JSONL files are passed to the class-agnostic proposal recall evaluator.

---

### 3A.9 Post-processing

Purpose:

```text
Clean or reduce raw SAM proposals when running the older end-to-end pipeline.
```

Representative code:

```text
WGSM/postprocess.py
```

Important note:

For the supervisor-compatible proposal recall protocol, we intentionally avoid additional post-processing beyond the SAM generation thresholds. The goal is to compare proposal generation under the same conditions as the production baseline.

Therefore:

```text
Production-style proposal recall:
  no extra WGSM postprocess

Older end-to-end VLM pipeline:
  may use quality / size / duplicate / containment postprocess
```

This distinction is important because post-processing can remove small-object proposals and make recall look worse.

---

### 3A.10 Proposal Recall Evaluation

Purpose:

```text
Measure whether GT boxes are covered by at least one class-agnostic proposal.
```

Main code:

```text
WGSM/evaluate_minival_proposal_recall.py
```

Input:

```text
LVIS Minival GT
proposal JSONL files
evaluation image selector, if using a subset
```

Metric:

```text
A GT box is recovered if any proposal has IoU >= 0.50 with it.
```

Output:

```text
minival_proposal_recall_by_threshold.csv
minival_proposal_recall_details.json
minival_proposal_recall_curve.png
```

Important reporting choices:

```text
--size-area-source bbox
--proposal-count-scope selected_gt
```

For partial-prefix evaluation, always use:

```text
--evaluation-image-ids-from <prefix proposal jsonl>
```

Otherwise, the evaluator may divide by the full GT denominator, causing artificially low recall.

Connection to final result:

This evaluator produces the supervisor-compatible recall tables used in the final report.

---

### 3A.11 VLM Labeling and Evaluation Bridge

Purpose:

```text
Convert class-agnostic SAM proposals into open-ended detection predictions.
```

Representative files:

```text
WGSM/evaluate_openended_label_correctness.py
WGSM/visualize_openended_error_taxonomy.py
WGSM/SAM evaluation/phase17_controlled_sam_oed/
WGSM/SAM evaluation/phase21_category_topn_curve/
```

Input:

```text
SAM proposals
cropped or boxed visual regions
VLM predictions
LVIS category mapping
```

Output:

```text
open-ended labels
mapped LVIS predictions
AP/AR-style evaluation outputs
error taxonomy visualizations
```

Important distinction:

The VLM bridge evaluates semantic labeling after proposals exist. Proposal recall evaluates whether the proposal exists at all.

Therefore:

```text
Proposal recall = localization/proposal upper bound
VLM bridge      = semantic labeling and mapping quality
```

The two should be reported separately.

---

## 4. Core Pipeline Code

This section contains the files that implement the actual WGSM method.

### 4.1 Structural Response Extraction

| File | Role | Input | Output | Final-use status |
|---|---|---|---|---|
| `L-SWT Fusing Module/SWT.py` | Extracts multi-scale SWT structural response maps | image path | `dict[level, WaveletLevelData]` | Yes |
| `L-SWT Fusing Module/README.md` | Documentation for SWT response extraction | n/a | n/a | Yes |

`SWT.py` reads an image, applies Stationary Wavelet Transform, computes per-level response maps, and independently normalizes each level.

Conceptually:

```text
image
  → SWT coefficients cH, cV, cD
  → M_l = |cH_l| + |cV_l| + |cD_l|
  → percentile-normalized M_tilde_l
```

Important note:

> Wavelet response is useful as a structural cue, but it is boundary-biased. The final method uses it conservatively.

### 4.2 Prompt Region and Candidate Generation

Representative files:

```text
WGSM/threshold.py
WGSM/light_morphology.py
WGSM/CC.py
WGSM/association.py
```

Role:

- threshold normalized wavelet response maps;
- clean binary structural supports;
- extract connected components;
- associate structures across wavelet scales;
- generate promptable regions and candidate prompts.

These files correspond to the method sections:

```text
Structural Response Extraction
→ Wavelet-Guided Prompt Region Generation
```

### 4.3 Budget Controller

Main file:

```text
WGSM/budget_controller.py
```

Role:

- allocates a fixed total point budget;
- preserves a uniform component;
- assigns a small weighted component to wavelet-guided structural regions;
- performs backfill and shortfall diagnostics;
- records budget allocation diagnostics.

Important final policy:

```text
WGSM-u0.9375
  total budget B4096:
    uniform budget  = 3840 points
    weighted budget = 256 points

  total budget B512:
    uniform budget  = 480 points
    weighted budget = 32 points
```

Interpretation:

`u=0.9375` is the safest current policy because it keeps most of the uniform grid and injects only a small structural bias.

### 4.4 SAM Proposal Generation

Main file:

```text
WGSM/generate_minival_guided_amg_proposals.py
```

Role:

- loads LVIS Minival image IDs;
- builds Uniform or WGSM point prompts;
- injects custom point grids into SAM AMG-style proposal generation;
- saves proposal JSONL files;
- writes summary JSON;
- optionally saves query provenance.

Important arguments:

```text
--gt
--img-dir
--checkpoint
--output-dir
--run-name
--variants
--total-budget
--mode custom_amg
--points-batch-size
--crop-n-layers
--pred-iou-thresh
--stability-thresh
--gen-nms-thresh
--within-crop-iou
--save-query-provenance
```

This script is used both for final experiments and for many ablations.

---

## 5. Final Evaluation / Result Reproduction Code

This section contains the code needed to reproduce the final tables and README numbers.

### 5.1 Proposal Recall Evaluator

Main file:

```text
WGSM/evaluate_minival_proposal_recall.py
```

Role:

- loads LVIS Minival GT;
- loads one or more proposal JSONL files;
- computes class-agnostic proposal recall;
- reports recall by score threshold;
- reports recall by frequency bucket and object size bucket;
- saves CSV, JSON details, and recall curves.

Core metric:

```text
GT box is recovered if any proposal box has IoU >= 0.50 with it.
Recall = recovered GT boxes / total GT boxes
```

This evaluator is class-agnostic. It does **not** use VLM labels.

Important reporting mode:

```text
--size-area-source bbox
```

Use bbox-area numbers when comparing against the supervisor table.

### 5.2 Final B4096 Full Minival Script

Main script:

```text
WGSM/run_minival_full_b4096_u09375.sh
```

Purpose:

- runs full Minival B4096 generation;
- compares `Uniform-B4096` against `WGSM-u0.9375-B4096`;
- uses the production-like 4096-point budget;
- produces proposal JSONL files and summary JSON.

Main output directory:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1/
```

Final bbox-area Recall@0.50:

| Method | Proposals | Proposals/Image | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 107.60 | 66.86% | 45.83% | 82.90% | 93.05% |
| WGSM-u0.9375-B4096 | 542,997 | 108.60 | 66.97% | 45.91% | 83.01% | 93.23% |

Interpretation:

WGSM-u0.9375 is essentially tied with Uniform at full-Minival B4096, with a very small positive trend.

### 5.3 Final B512 Full Minival Script

Main run directory:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b512_u09375_v1/
```

This run compares:

```text
Uniform-B512
WGSM-u0.9375-B512
```

Purpose:

- tests whether the conservative WGSM policy is more useful in a lower-budget regime;
- evaluates the hypothesis that B4096 is already close to uniform coverage saturation;
- checks whether small-object recall gains are stronger at B512.

As of the latest mid-run check:

```text
completed images: 1,527 / 4,809
prefix evaluated: 1,500 images
```

1,500-image prefix bbox-area Recall@0.50:

| Method | Proposals | Proposals/Image | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B512 | 87,971 | 58.65 | 52.68% | 20.26% | 76.14% | 94.23% |
| WGSM-u0.9375-B512 | 88,154 | 58.77 | 53.02% | 21.28% | 75.88% | 93.89% |

Current mid-run interpretation:

- WGSM-u0.9375 improves Small recall by about +1.03%p on the 1,500-image prefix.
- Medium and Large recall are slightly lower.
- This suggests a small-object correction effect at B512, but the final full-Minival result is still needed.

---

## 6. Production Baseline Reproduction

The production baseline reproduction is one of the most important sanity checks in the project.

Relevant files:

```text
WGSM/generate_minival_guided_amg_proposals.py
WGSM/evaluate_minival_proposal_recall.py
WGSM/SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1/
```

Supervisor-compatible setup:

```text
Dataset: LVIS Minival
SAM mode: automatic mask generation / uniform grid
Point grid: 4096 points/image
crop_n_layers: 0
pred_iou_thresh: 0.50
stability_thresh: 0.75
Evaluation: class-agnostic bbox Recall@IoU>=0.50
```

Reproduced result:

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 586,207 | 70.14% | 79.22% | 70.75% | 70.05% | 48.64% | 86.72% | 96.55% |

Important interpretation:

The baseline was reproduced exactly, so later comparisons are grounded in the correct proposal-recall protocol.

---

## 7. Ablation and Variant Experiment Code

This section contains scripts and output directories used to test design choices. These are important for understanding the research path, but they are not all part of the final pipeline.

### 7.1 Prompt Budget Ablation

Question:

```text
How does WGSM behave as the point budget changes?
```

Budgets:

```text
B128, B256, B512, B1024, B4096
```

Representative directories:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival50_prompt_budget_curve_v2_corrected/
```

Methods compared:

```text
Uniform
DenseGrid
Hybrid/WGSM
```

Use:

- early budget curve inspection;
- checking whether same-budget comparison is fair;
- diagnosing where WGSM helps or hurts.

### 7.2 Uniform Fraction Ablation

Question:

```text
How much of the prompt budget should remain uniform?
```

Variants:

```text
u0.75
u0.875
u0.9375
```

Representative directories:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_uniform_fraction_refinement_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1/
```

Conclusion:

More conservative settings were safer. `u0.9375` became the final candidate because it preserves uniform coverage while adding a small wavelet-guided component.

### 7.3 Active Region / M-Scaling Ablation

Question:

```text
Does fixed M=32 become a bottleneck as budget increases?
```

Representative variants:

```text
M32
M64
M128
M512
```

Representative directories:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival50_midbudget_mscaled_diagnostic_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival50_b4096_m512_diagnostic_v1/
```

Conclusion:

M-scaling helped diagnose whether active-region concentration explained mid-budget regressions. However, larger M alone did not solve the core boundary/redundancy problem.

### 7.4 SAM Mode Ablation

Question:

```text
Is custom AMG behavior different from direct point-prompt behavior?
```

Representative directory:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival50_mode_ablation_b512_v1/
```

Conclusion:

Direct point-prompt mode produced many more proposals per point, but those proposals were not suitable for the supervisor-style recall-vs-proposal-count setting. The custom AMG path remained the correct comparison mode for the final protocol.

### 7.5 SAM Filtering / NMS / Confidence-Stability Ablations

Questions:

```text
Does SAM internal NMS penalize clustered WGSM prompts?
Do confidence/stability thresholds remove boundary-biased masks?
```

Representative directories:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_custom_nms_ablation_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_confidence_stability_ablation_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival50_b512_within_crop_iou_ablation_v1/
```

Conclusion:

NMS alone did not fully explain the performance gap. The stronger explanation became boundary-biased prompt placement plus redundant coverage.

---

## 8. Diagnostic and Failure-Analysis Code

This section explains why aggressive wavelet prompting did not produce a large full-dataset improvement.

### 8.1 Query-GT Geometry Audit

Main file:

```text
WGSM/evaluate_minival_query_gt_geometry_audit.py
```

Purpose:

- checks whether query points fall inside GT boxes or near boundaries;
- estimates boundary distance;
- compares stage-wise hit rates;
- analyzes whether H1/H2/H3 candidates are useful.

Main finding:

Points deeper inside objects are much more likely to recover GT boxes. Boundary-proximal points are much less reliable.

### 8.2 Boundary Bias Visualization

Main files:

```text
WGSM/visualize_minival_boundary_bias_failures.py
WGSM/visualize_minival_b512_small_object_gap.py
```

Purpose:

- visualize small GTs recovered by Uniform but missed by WGSM;
- visualize small GTs recovered by WGSM but missed by Uniform;
- show how boundary-biased prompts can fail;
- provide qualitative examples for presentation and reports.

### 8.3 Full Dataset GT Visualization

Main file:

```text
WGSM/visualize_full_dataset_gt.py
```

Purpose:

- visualizes GT distribution and representative small-object cases;
- useful for explaining why small-object recall is difficult.

### 8.4 Diagnostic Interpretation

The diagnostic results support the following failure mode:

```text
wavelet response peak
  → boundary-proximal prompt placement
  → ambiguous SAM mask candidates
  → redundant or filtered proposals
  → limited unique GT recall gain
```

This is why the final method uses wavelet guidance conservatively.

---

## 9. VLM Bridge and Open-Ended Evaluation Code

The VLM bridge is downstream from proposal generation. It should not be mixed with proposal-recall results.

Representative files and directories:

```text
WGSM/evaluate_openended_label_correctness.py
WGSM/visualize_openended_error_taxonomy.py
WGSM/visualize_openended_error_taxonomy_examples.py
WGSM/SAM evaluation/phase17_controlled_sam_oed/
WGSM/SAM evaluation/phase21_category_topn_curve/
```

Conceptual difference:

| Proposal Recall | VLM Bridge / Open-ended Evaluation |
|---|---|
| class-agnostic | semantic/category-aware |
| checks whether any proposal overlaps GT | checks whether proposal is labeled/mapped correctly |
| no VLM used | VLM and category mapping used |
| measures proposal upper bound | measures downstream open-ended detection |

Important warning:

Do not directly compare proposal recall numbers with VLM-based AP/AR numbers. They answer different questions.

---

## 10. Visualization and Presentation Artifacts

Representative directories:

```text
Presentation Visualizations/
WGSM/SAM evaluation/minival_proposal_protocol/minival50_small_object_gap_visualization_v1/
WGSM/SAM evaluation/minival_proposal_protocol/minival50_boundary_bias_failure_examples_v1/
```

Purpose:

- presentation figures;
- qualitative examples;
- visual explanation of small-object gaps;
- boundary-bias failure cases.

These are useful for communication, but they are not required for numeric result reproduction.

---

## 11. Reports and Documentation

Important documents:

```text
README.md
WGSM/EXPERIMENT_LOG.md
WGSM/reports/MINIVAL_B4096_TRANSFER_REPORT.md
L-SWT Fusing Module/README.md
```

Local draft documents may also exist under Codex outputs:

```text
outputs/FINAL_REPORT_AND_DISCUSSION_DRAFT_2026-08-06.md
outputs/FOR_SEHER_CODE_AND_EXPERIMENT_HANDOFF.md
```

Recommended reading order:

1. `README.md`
2. `WGSM/reports/MINIVAL_B4096_TRANSFER_REPORT.md`
3. `WGSM/EXPERIMENT_LOG.md`
4. `L-SWT Fusing Module/README.md`
5. this handoff file

---

## 12. Data, Checkpoints, and Local-Only Artifacts

The following are required for local reproduction but should generally not be committed to Git:

```text
data/val2017/
data/annotations/lvis_v1_minival.json
sam2.1_l.pt
sam2.1_hiera_large.pt
large proposal JSONL files
large logs
before_truncate / before_dedup backups
temporary partial-evaluation prefixes
```

Reason:

- datasets and checkpoints are large;
- proposal JSONL files can be several GB;
- logs and backups are reproducible runtime artifacts;
- committing them would make the repository difficult to use.

Use `.gitignore` and selective `git add` commands.

Do not use:

```bash
git add .
```

Prefer:

```bash
git add README.md
git add WGSM/EXPERIMENT_LOG.md
git add WGSM/reports/...
git add "L-SWT Fusing Module/README.md"
```

---

## 13. Common Pitfalls

### 13.1 Proposal Recall vs VLM AP/AR

Proposal recall and VLM-based AP/AR are not directly comparable.

Proposal recall:

```text
class-agnostic localization upper bound
```

VLM AP/AR:

```text
semantic labeling + category mapping + detection evaluation
```

### 13.2 B512 vs B4096

B512 and B4096 answer different questions.

```text
B512:
  lower-budget regime;
  uniform coverage is sparse;
  WGSM may help small-object recall more.

B4096:
  production-like high-budget regime;
  uniform grid is already dense;
  WGSM marginal gain is much smaller.
```

### 13.3 Held-out 500 vs Full Minival

The held-out 500-image B4096 result was stronger than the full-Minival result.

Do not use the 500-image result as the final headline.

Correct interpretation:

```text
Held-out 500:
  useful positive transfer signal.

Full Minival:
  final headline; near-tie with very small positive trend.
```

### 13.4 u0.9375 Is the Safest Policy

Earlier policies such as `u0.75` and `u0.875` were useful for ablation, but the safest current policy is:

```text
WGSM-u0.9375
```

Reason:

- preserves most of the uniform grid;
- reduces coverage loss;
- avoids aggressive boundary-biased sampling;
- gives the most stable results so far.

### 13.5 Use bbox-area for Supervisor Comparison

When comparing against the supervisor's table, use:

```text
size-area-source = bbox
```

Annotation-area numbers are useful as a secondary check, but the supervisor baseline table aligns with bbox-area recall.

---

## 14. Minimal Commands to Reproduce Key Results

The exact local paths may need adjustment depending on server setup.

### 14.1 Full Minival B4096 Evaluation

```bash
cd /mnt/nvme1/Jungmin

RUN="WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1"

python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt data/annotations/lvis_v1_minival.json \
  --proposal "Uniform-B4096=$RUN/minival_full_b4096_u09375_v1_UniformOnly-128_part00000_custom_amg.jsonl" \
  --proposal "WGSM-u0.9375-B4096=$RUN/minival_full_b4096_u09375_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl" \
  --expect-images 5000 \
  --expect-gt 50672 \
  --expect-proposal-images Uniform-B4096=4809 \
  --expect-proposal-images WGSM-u0.9375-B4096=4809 \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$RUN/recall_full_bbox_area"
```

### 14.2 B512 Prefix Evaluation Example

For mid-run evaluation, first create matched prefix JSONL files for both variants, then run:

```bash
cd /mnt/nvme1/Jungmin

PFX="/tmp/wgsm_b512_prefix_eval/prefix"
OUT="/tmp/wgsm_b512_prefix_eval/out_bbox_selectedgt"

python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt data/annotations/lvis_v1_minival.json \
  --proposal "Uniform-B512=$PFX/Uniform-B512_prefix1500.jsonl" \
  --proposal "WGSM-u0.9375-B512=$PFX/WGSM-u0.9375-B512_prefix1500.jsonl" \
  --evaluation-image-ids-from "$PFX/Uniform-B512_prefix1500.jsonl" \
  --expect-proposal-images Uniform-B512=1500 \
  --expect-proposal-images WGSM-u0.9375-B512=1500 \
  --proposal-count-scope selected_gt \
  --size-area-source bbox \
  --output-dir "$OUT"
```

Important:

For partial-prefix evaluation, always use `--evaluation-image-ids-from` so the GT denominator is restricted to the evaluated prefix.

---

## 15. Final Result Summary

### Production baseline reproduction

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 586,207 | 70.14% | 48.64% | 86.72% | 96.55% |

### Full Minival B4096

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 66.86% | 45.83% | 82.90% | 93.05% |
| WGSM-u0.9375-B4096 | 542,997 | 66.97% | 45.91% | 83.01% | 93.23% |

Final interpretation:

```text
WGSM-u0.9375 is nearly tied with Uniform at full-Minival B4096, with a very small positive trend.
```

### B512 mid-run signal

At the latest 1,500-image prefix:

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform-B512 | 87,971 | 52.68% | 20.26% | 76.14% | 94.23% |
| WGSM-u0.9375-B512 | 88,154 | 53.02% | 21.28% | 75.88% | 93.89% |

Current interpretation:

```text
B512 shows a clearer small-object improvement signal than B4096, but the final full-Minival B512 result is still needed.
```

---

## 16. Recommended Next Steps

1. Finish the full-Minival B512 run.
2. Evaluate B512 with bbox-area and annotation-area buckets.
3. Compare final B512 results against the existing full-Minival B4096 result.
4. If B512 small-object gain remains, report it as a lower-budget effect.
5. Keep B4096 as the production-like final comparison.
6. Do not claim a large full-Minival B4096 improvement.

The most defensible final story is:

```text
WGSM does not substantially improve high-budget B4096 full-Minival recall.
However, conservative wavelet-guided prompting reveals a small-object correction effect in lower-budget settings,
and the diagnostic results explain why aggressive wavelet prompting fails.
```

---

## 17. Detailed Experiment Result and Compute-log Index

A separate detailed compute/result log has been prepared here:

```text
/home/ljm/Documents/Codex/2026-07-28/create-a-scheduled-task-called-weekday/outputs/EXPERIMENT_RESULTS_AND_COMPUTE_LOGS_2026-08-06.md
```

Purpose of this file:

```text
Use EXPERIMENT_RESULTS_AND_COMPUTE_LOGS_2026-08-06.md when Seher, a supervisor,
or a future maintainer needs to audit the experimental evidence behind the final claims.
This handoff document explains the codebase and research flow; the compute-log document
is the detailed evidence ledger for what was actually run and how expensive each run was.
```

In practice, refer to that file for four tasks:

1. Reconstructing the exact experiment lineage from pilot runs to full-minival runs.
2. Checking whether a reported recall number came from bbox-area or annotation-area evaluation.
3. Verifying proposal-count fairness, point budgets, and per-image proposal density.
4. Estimating computation cost from JSON-recorded SAM seconds, sec/image, batch size, and image count.

That document is intended as the audit-style companion to this handoff. It records:

- run directories and summary JSON paths;
- recall CSV paths;
- selected image counts;
- point budgets;
- prompt batch sizes;
- input point counts;
- output proposal counts;
- proposals per image;
- measured SAM seconds;
- measured SAM seconds per image;
- bbox-area Recall@0.50;
- annotation-area Recall@0.50 where available;
- known caveats for interrupted/resumed runs.

### 17.1 Most important compute/runtime records

| Experiment | Images | Budget | Variants | Batch size | Reliable runtime? | SAM time per variant | SAM sec/img |
|---|---:|---:|---:|---:|---|---:|---:|
| Production baseline reproduction | 5,000 generated / 4,809 evaluated | 4096 | 1 | 64 | yes | 41,624.70 sec | 8.325 |
| Held-out B4096 transfer | 500 | 4096 | 3 | 128 | yes | ~2,903 sec | ~5.807 |
| Full minival B4096 | 4,809 | 4096 | 2 | 128 | partial JSON only | ~19,860 sec through ~3,423 images | ~5.802 |
| 500-image B512 confirmatory | 500 | 512 | 4 | 64 | yes | ~521 sec | ~1.043 |
| Full minival B512 | 4,809 | 512 | 2 | 128 | yes | ~3,508 sec | ~0.729 |

The B4096 full-minival summary JSON is explicitly marked as partial/stale because the job was resumed and the final evaluation was completed manually. For that run, use final recall CSVs and completion markers as the authoritative result source.

### 17.2 Most important final result records

| Experiment | Method | Proposals | Overall | Small | Medium | Large |
|---|---|---:|---:|---:|---:|---:|
| Production baseline | Production-Uniform-AMG | 586,207 | 70.14% | 48.64% | 86.72% | 96.55% |
| Full B4096 | Uniform-B4096 | 538,003 | 66.86% | 45.83% | 82.90% | 93.05% |
| Full B4096 | WGSM-u0.9375-B4096 | 542,997 | 66.97% | 45.91% | 83.01% | 93.23% |
| Full B512 | UniformOnly-128 | 284,743 | 52.98% | 21.37% | 76.32% | 94.37% |
| Full B512 | Hybrid-M32-raw-u0.9375 | 285,729 | 53.10% | 21.91% | 76.01% | 94.17% |
| Held-out 500 B4096 | Uniform-B4096 | 58,094 | 70.53% | 48.28% | 87.10% | 95.88% |
| Held-out 500 B4096 | WGSM-u0.9375-B4096 | 58,926 | 71.24% | 49.36% | 87.63% | 95.98% |

### 17.3 Final interpretation to hand off

The safest concise research interpretation is:

```text
WGSM-u0.9375 is a conservative structural correction to uniform SAM prompting.
It shows its clearest benefit at B512, where full-minival small-object recall improves by +0.53%p
with only +0.35% more proposals. At B4096, the uniform grid is already dense enough that the
gain shrinks to near-parity: +0.09%p small recall and +0.11%p overall.
```

This should guide the final report:

- Present B512 as the budget-efficiency result.
- Present B4096 as the production-like saturation check.
- Avoid claiming a large high-budget win.
- Keep proposal counts next to all recall numbers.
- Mention that aggressive WGSM variants were diagnosed as suffering from redundancy and boundary-biased prompt placement.
