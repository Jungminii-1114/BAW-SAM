# BAW-SAM / WGSM

**Budget-Aware Wavelet-Guided SAM Prompting for Open-Ended Object Detection**

BAW-SAM, also referred to in the codebase as **WGSM** (Wavelet-Guided Sampling Module), is a research pipeline for improving how point prompts are allocated to SAM under a fixed prompt budget. The core idea is:

> Uniform SAM prompting gives strong global coverage, but small objects are still frequently missed. We therefore preserve most of the uniform grid and inject a small number of wavelet-guided prompts into structurally salient regions.

The project started from a broad open-ended object detection pipeline, but the current most important evaluation is the supervisor-compatible **class-agnostic SAM proposal recall** protocol:

- ignore labels and categories during matching;
- count a GT box as recovered if any SAM proposal overlaps it with IoU ≥ 0.50;
- report both proposal count and recall;
- compare methods under the same point budget, especially B4096.

The latest full-Minival result shows that conservative WGSM (`u=0.9375`) is nearly tied with Uniform at B4096 and gives a very small positive trend, but the stronger held-out subset gain does not scale into a large full-Minival improvement.

---

## 1. Problem motivation

SAM automatic mask generation usually relies on a uniform grid of prompt points. This is a strong and simple baseline because it covers the whole image evenly. However, it has a known weakness: small objects occupy very little image area, so a fixed uniform grid can easily miss their interiors.

The reproduced production baseline highlights this issue:

| Method | Proposals | Overall Recall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Production Uniform-AMG | 586,207 | 70.14% | 48.64% | 86.72% | 96.55% |

The problem is not primarily that rare categories are missing; rare recall is actually high. The bottleneck is localization of small objects.

This motivates the main question:

> Can we use class-agnostic structural cues to place some SAM prompts more efficiently, without sacrificing the global coverage of the uniform grid?

---

## 2. High-level idea

BAW-SAM uses multi-scale wavelet responses to identify image regions with strong structural evidence: local edges, thin structures, texture discontinuities, and small-object-like supports. These are not semantic detections. They are only **promptable regions**.

The key design lesson from our experiments is that wavelet guidance must be conservative. Aggressively replacing uniform prompts with wavelet-guided prompts tends to concentrate points near boundaries and redundant structures. This can hurt coverage. The most stable policy keeps most of the uniform grid and only allocates a small fraction of the prompt budget to structural regions.

Current best policy:

```text
WGSM-u0.9375
→ 93.75% uniform prompts
→  6.25% wavelet-guided prompts
```

This policy is not meant to replace Uniform. It is a low-risk correction layer on top of Uniform.

---

## 3. Pipeline overview

```text
RGB image
  ↓
Structural Response Extraction
  - SWT / multi-scale wavelet detail responses
  - thresholding
  - morphology
  - connected components
  - cross-scale association
  ↓
Wavelet-Guided Prompt Region Generation
  - structural support regions
  - H1/H2/H3 prompt hypotheses
  - candidate prompt provenance
  ↓
Budget Controller
  - preserve uniform coverage
  - allocate limited weighted budget to structural prompts
  - deduplicate / validate / backfill
  ↓
SAM Proposal Generation
  - class-agnostic masks
  - boxes and SAM scores
  - baseline-compatible proposal recall evaluation
  ↓
Optional Open-Ended Labeling Bridge
  - VLM labels class-agnostic proposals
  - text labels are mapped to benchmark categories
  - final open-ended detection evaluation
```

The proposal recall experiments stop at the SAM proposal stage. The VLM bridge belongs to the downstream open-ended detection pipeline and should not be mixed with proposal-recall numbers.

---

## 4. Method components

### 4.1 Structural Response Extraction

This stage converts raw pixels into class-agnostic structural supports.

Input:

```text
RGB image
```

Main operations:

1. Convert image to a luminance/grayscale-like representation.
2. Apply a stationary wavelet transform (SWT).
3. Compute per-scale detail response magnitudes.
4. Aggregate responses across scales.
5. Threshold the structural response.
6. Apply light morphology.
7. Extract connected components.
8. Associate related structures across scales.

Output:

```text
structural response map
binary structural support
connected structural regions
```

Important interpretation:

> Wavelet response is useful, but it is boundary-biased. Therefore we use it to discover candidate regions, not to replace all prompt points.

This distinction matters because SAM often produces more stable masks when point prompts lie inside objects rather than exactly on object boundaries.

### 4.2 Wavelet-Guided Prompt Region Generation

Each structural support region can produce multiple prompt hypotheses. A single wavelet response peak is not always the best SAM prompt location, because the peak may lie on a boundary, texture, or thin structure.

The pipeline therefore generates multiple candidate types:

- **H1**: interior-biased hypothesis;
- **H2**: boundary/response-driven hypothesis;
- **H3**: auxiliary structural/context hypothesis.

Recent diagnostics showed:

| Query source | Small-object query hit rate |
|---|---:|
| Uniform | 8.05% |
| WGSM-H1 | 24.14% |
| WGSM-H2 | 0.00% |
| WGSM-H3 | 13.31% |

Interpretation:

- H1 and H3 contain useful structural information.
- H2 is suspicious because it often lands too close to boundaries.
- The method loses net benefit when useful structural points become redundant or too boundary-focused.

### 4.3 Budget Controller

The budget controller decides how many prompts are assigned to Uniform coverage and how many are assigned to wavelet-guided structural regions.

Let:

```text
B = total prompt budget
u = uniform fraction
B_uniform = floor(uB)
B_wavelet = B - B_uniform
```

Then:

```text
final prompts = uniform prompts ∪ selected wavelet-guided prompts
```

The controller also:

- validates in-bound coordinates;
- deduplicates nearby prompts;
- tracks budget diagnostics;
- uses fallback/backfill to preserve the exact requested budget when possible.

Tracked diagnostics include:

```text
total_budget
uniform_budget
weighted_budget
final_shortfall
exact_budget_fallback_count
actual_active_region_count
candidate_count
```

Current lesson:

> Conservative budget allocation is more stable than aggressive wavelet replacement. The strongest current setting is `u=0.9375`.

### 4.4 SAM Proposal Generation and Post-processing

The final prompt set is passed to SAM to generate class-agnostic mask proposals. Each proposal is converted to a mask, bounding box, and score.

Two evaluation paths must be kept separate:

1. **Supervisor-compatible proposal recall**
   - class-agnostic;
   - no VLM;
   - no category-conditioned matching;
   - GT is recovered if any proposal has IoU ≥ 0.50;
   - report proposal count and recall.

2. **Downstream open-ended detection**
   - optional post-processing;
   - VLM labeling;
   - label normalization / CLIP-LVIS bridge;
   - LVIS-style AP/AR evaluation.

Do not compare AP numbers directly to proposal recall numbers.

### 4.5 Open-Ended Labeling and Evaluation Bridge

SAM proposals are class-agnostic. To convert them into open-ended detections, the pipeline can use a VLM to label candidate regions.

Conceptual flow:

```text
SAM proposal crop / red-box prompt
  ↓
VLM open-ended label
  ↓
label normalization
  ↓
LVIS vocabulary bridge
  ↓
benchmark-compatible detection record
```

This bridge is necessary because open-ended labels are free-form text, while LVIS evaluation expects category IDs.

Important:

> Final AP mixes localization quality and labeling correctness. Proposal recall is therefore reported separately to isolate the localization behavior of the prompting strategy.

---

## 5. Main results

### 5.1 Production baseline reproduction

We reproduced the supervisor’s production Uniform-AMG baseline exactly.

Run:

```text
WGSM/SAM evaluation/minival_proposal_protocol/production_uniform_amg_5000_v1
```

Result at score threshold 0.50:

| Method | Proposals | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Production-Uniform-AMG | 586,207 | 70.14% | 79.22% | 70.75% | 70.05% | 48.64% | 86.72% | 96.55% |

This validated the evaluation protocol.

### 5.2 B4096 held-out 500 transfer

Run:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival500_b4096_transfer_v1/run_b4096_500img_u0875_u09375_v1
```

Result at score threshold 0.50, bbox-area:

| Method | Proposals | Proposals / image | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 58,094 | 116.19 | 70.53% | 48.28% | 87.10% | 95.88% |
| WGSM-u0.875-B4096 | 59,086 | 118.17 | 70.84% | 48.74% | 87.37% | 95.88% |
| WGSM-u0.9375-B4096 | 58,926 | 117.85 | 71.24% | 49.36% | 87.63% | 95.98% |

Delta for `WGSM-u0.9375-B4096` vs Uniform:

| Metric | Delta |
|---|---:|
| Proposal count | +832 (+1.43%) |
| Overall Recall | +0.71%p |
| Small Recall | +1.08%p |
| Medium Recall | +0.53%p |
| Large Recall | +0.10%p |

Interpretation:

- This is the strongest completed positive subset result.
- However, it should not be used as the final full-Minival headline.

### 5.3 Full Minival B4096

Run:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival_full_b4096_u09375_v1
```

Result at score threshold 0.50, bbox-area:

| Method | Proposals | Proposals / image | Overall | Rare | Common | Frequent | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform-B4096 | 538,003 | 107.60 | 66.86% | 77.25% | 66.92% | 66.80% | 45.83% | 82.90% | 93.05% |
| WGSM-u0.9375-B4096 | 542,997 | 108.60 | 66.97% | 78.43% | 67.35% | 66.89% | 45.91% | 83.01% | 93.23% |

Delta:

| Metric | Delta |
|---|---:|
| Proposal count | +4,994 (+0.93%) |
| Overall Recall | +0.11%p |
| Small Recall | +0.09%p |
| Medium Recall | +0.11%p |
| Large Recall | +0.18%p |

Interpretation:

> Full Minival B4096 is positive but very small. WGSM-u0.9375 is essentially tied with Uniform, with a weak positive trend. The stronger held-out 500 gain does not scale into a large full-Minival improvement.

### 5.4 B512 full Minival

Run:

```text
WGSM/SAM evaluation/minival_proposal_protocol/minival4259_b512_u09375_final_v1
```

Result at score threshold 0.50, bbox-area:

| Method | Proposals | Overall | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|
| Uniform-B512 | 287,413 | 53.10% | 21.45% | 76.23% | 94.25% |
| WGSM-u0.9375-B512 | 288,219 | 53.22% | 21.96% | 75.94% | 94.07% |

Interpretation:

- Small recall improves slightly.
- Medium and large recall decrease slightly.
- The effect is small, but it helped motivate conservative `u0.9375`.

---

## 6. Final interpretation

The current evidence does not support a strong claim that WGSM substantially improves full-Minival B4096 recall. The final result is much more nuanced:

1. Aggressive wavelet guidance is unstable.
2. Conservative wavelet guidance (`u=0.9375`) is safe and nearly tied with Uniform.
3. It shows a very small positive trend on full Minival B4096.
4. A stronger positive signal appears on a 500-image held-out split, but this does not scale to a large full-Minival gain.
5. The main scientific contribution is therefore not just the final recall number, but the controlled diagnosis:
   - wavelet responses contain useful structural cues;
   - boundary-biased prompts can hurt SAM proposal recovery;
   - uniform coverage must be preserved;
   - future improvements should interiorize structural prompts and reduce redundancy.

Safe paper/report claim:

> Conservative wavelet-guided prompting is comparable to Uniform at full-Minival B4096 scale, with a very small positive trend. The method does not produce a large full-dataset gain in its current form, but the diagnostics reveal why aggressive structural prompting fails and how future budget-aware prompting should be improved.

---

## 7. Directory layout

```text
Jungmin/
├── README.md
│   └── this project-level overview
│
├── config.py
│   └── top-level configuration used by early pipeline modules
│
├── L-SWT Fusing Module/
│   ├── SWT.py
│   └── README.md
│   └── stationary wavelet transform / normalization components
│
├── WGSM/
│   ├── README.md
│   ├── EXPERIMENT_LOG.md
│   ├── budget_controller.py
│   ├── generate_minival_guided_amg_proposals.py
│   ├── evaluate_minival_proposal_recall.py
│   ├── evaluate_budget_controller_with_sam.py
│   ├── postprocess.py
│   ├── visualize_*.py
│   ├── reports/
│   └── SAM evaluation/
│
├── WGSM/reports/
│   ├── MINIVAL_B4096_TRANSFER_REPORT.md
│   └── MINIVAL_SUPPORTING_EXPERIMENTS_REPORT.md
│
├── WGSM/SAM evaluation/minival_proposal_protocol/
│   ├── production_uniform_amg_5000_v1/
│   ├── minival500_b4096_transfer_v1/
│   ├── minival_full_b4096_u09375_v1/
│   ├── minival4259_b512_u09375_final_v1/
│   ├── minival500_b512_uniform_fraction_confirmatory_v1/
│   └── diagnostic and ablation runs
│
├── Presentation Visualizations/
│   └── slide-ready figures and summary images
│
├── data/
│   ├── val2017/
│   └── annotations/
│
├── outputs/
│   └── local script outputs and scratch artifacts
│
└── Seher_code/SAM_OED-main/
    └── related reference codebase
```

---

## 8. Important files

### Core implementation

| File | Purpose |
|---|---|
| `WGSM/budget_controller.py` | Budget-aware allocation of uniform and wavelet-guided prompts |
| `WGSM/generate_minival_guided_amg_proposals.py` | Minival SAM proposal generation under controlled budgets |
| `WGSM/evaluate_minival_proposal_recall.py` | Class-agnostic proposal recall evaluator |
| `WGSM/evaluate_budget_controller_with_sam.py` | Earlier SAM budget-controller evaluation path |
| `WGSM/postprocess.py` | Downstream proposal filtering/postprocessing |

### Reports and logs

| File | Purpose |
|---|---|
| `WGSM/EXPERIMENT_LOG.md` | Main chronological experiment log |
| `WGSM/reports/MINIVAL_B4096_TRANSFER_REPORT.md` | B4096 held-out and full-Minival report |
| `WGSM/reports/MINIVAL_SUPPORTING_EXPERIMENTS_REPORT.md` | B512 and diagnostic supporting report |

### Main result CSVs

| File | Purpose |
|---|---|
| `production_uniform_amg_5000_v1/recall_bbox_area/minival_proposal_recall_by_threshold.csv` | Reproduced supervisor baseline |
| `minival500_b4096_transfer_v1/.../recall_bbox_area/minival_proposal_recall_by_threshold.csv` | B4096 held-out 500 result |
| `minival_full_b4096_u09375_v1/recall_full_bbox_area/minival_proposal_recall_by_threshold.csv` | Full Minival B4096 main result |
| `minival4259_b512_u09375_final_v1/recall_full_bbox_area/minival_proposal_recall_by_threshold.csv` | Full Minival B512 result |

---

## 9. Reproducing proposal recall evaluation

Evaluator syntax requires `NAME=PATH` for each proposal file.

Example for full Minival B4096:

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

Important:

- `--expect-images 5000` is used because the local `lvis_v1_minival.json` image manifest contains 5,000 image entries.
- `--expect-proposal-images ...=4809` is used because official evaluable Minival proposal rows are 4,809.
- `--expect-gt 50672` is the official GT box count.

---

## 10. Development notes

### Do not commit by accident

The repository contains many large generated artifacts. Do not use `git add .`.

Avoid committing:

```text
*.jsonl
*.before_truncate
*.before_dedup_*
*.log
*.pid
.queue.lock
__pycache__/
large visualization folders
```

Usually safe to commit:

```text
source code
README / reports
compact CSV summaries
small curated figures
experiment plans
```

### Current research direction

The next methodological direction is not to add more aggressive wavelet points. It is to make structural prompts safer:

- move boundary-biased points toward object interiors;
- reduce or redesign H2;
- improve region diversity;
- reduce redundant prompts;
- validate with paired bootstrap and held-out splits.

---

## 11. Citation-style summary

BAW-SAM is a budget-aware prompting framework that augments SAM’s uniform point grid with a small number of wavelet-guided structural prompts. It extracts class-agnostic multi-scale structural responses, converts them into promptable regions, and uses a budget controller to preserve uniform coverage while injecting conservative structural bias. On full LVIS Minival under B4096 proposal recall, WGSM-u0.9375 is nearly tied with Uniform and shows a very small positive trend, while diagnostics show that aggressive wavelet guidance fails due to boundary bias and redundant coverage.

