# BAW-SAM — Budget-Aware Wavelet-Guided SAM Prompting

A pipeline that takes a single image and automatically generates **point prompts** for
SAM (Segment Anything Model), guided by **wavelet response** (i.e., "where is there
structure?"). The goal is to pick the right locations and quantity of point prompts for
every meaningful structure in the image (text, object boundaries, textures, etc.) within
a fixed **budget**, without any manual clicking.

## Why build it this way (one-paragraph summary)

SAM produces one mask per point prompt. Without knowing in advance how many "structures
of interest" exist in an image or where they are, scattering points too densely wastes
budget, while scattering them too sparsely misses small structures. This pipeline
**first locates where structure is likely to exist using the wavelet transform**
(SWT → threshold → morphology → connected component), **checks whether the same
structure persists across levels (frequency bands)** (cross-scale association),
**generates candidate points per structure under several hypotheses** (interior /
boundary / context — H1/H2/H3), and finally **keeps only the most valuable points
within a fixed total budget** before handing them to SAM (budget controller). The name
"Budget-Aware" comes from that final budget-allocation stage.

## Full Pipeline

```text
Input image (grayscale)
                    |
                    v
+--------------------------------------+
| 1-2. SWT + Normalization             |   L-SWT Fusing Module/SWT.py
+-------------------+------------------+
                    |
                    v
+--------------------------------------+
| 3. Threshold                         |   WGSM/threshold.py
+-------------------+------------------+
                    |
                    v
+--------------------------------------+
| 4. Morphology                        |   WGSM/light_morphology.py
+-------------------+------------------+
                    |
                    v
+--------------------------------------+
| 5. Connected Component + Filter      |   WGSM/CC.py
+-------------------+------------------+
                    |
                    v
+--------------------------------------+
| 6. Cross-scale Association           |   WGSM/conservative_crossScale_association.py
+-------------------+------------------+
                    |
                    v
+--------------------------------------+
| 7. Sampling Region                   |   WGSM/sampling_region.py
+-------------------+------------------+
                    |
                    v
                    8-10. Candidate generation -- three hypotheses run in parallel
                    |                                     
                    v                                     
        +-----------+-------+-------------------+         
        v                   v                   v         
+----------------+  +----------------+  +----------------+
|  H1: interior  |  |  H2: boundary  |  |  H3: context   |
|     H1.py      |  |     H2.py      |  |     H3.py      |
+----------------+  +----------------+  +----------------+
        |                   |                   |         
        +-----------+-------+-------------------+         
                    |
                    v
+--------------------------------------------+
| 11. Jitter (in progress)                   |   WGSM/Jitter.py
+----------------------+---------------------+
                    |
                    v
+--------------------------------------------+
| 12. Region Score (planned)                 |   WGSM/Region_score.py
+----------------------+---------------------+
                    |
                    v
+--------------------------------------------+
| 13-14. Budget Controller (design only)     |   WGSM/budget_controller.py
+----------------------+---------------------+
                    |
                    v
+--------------------------------------------+
| 15-16. SAM + Postprocess (not started)     |
+----------------------+---------------------+
                    |
                    v
                    Final segmentation masks
```

For the up-to-date implementation status of each stage, see the
[status table in `WGSM/README.md`](WGSM/README.md#파이프라인-순서-및-상태) — this diagram
shows how data flows through the pipeline, not how far along each stage is.

## Three core design ideas

1. **Never casually mix levels (frequency bands).** SWT is an undecimated wavelet
   transform, so resolution doesn't shrink as the level increases — level 1 (fine
   structure) and level 3 (coarse structure) share the same coordinate system. Even so,
   each level is processed independently until a cross-level comparison is actually
   needed (stage 6, Cross-scale Association), because fine text strokes and coarse
   structures need different judgment criteria.
2. **Defer the "signal vs. noise" decision as long as possible.** None of CC, Filter, or
   Association ever finalizes "this structure can be discarded" (e.g., Association keeps
   a component with no cross-scale match as a singleton group instead of dropping it).
   The final call is made by Region Score + Budget Controller, under the actual budget
   constraint.
3. **Run multiple hypotheses on the same structure at once.** H1 (interior), H2
   (boundary), and H3 (context) each generate points under different assumptions — H1
   only fires when there's an actual enclosed hole, and skips automatically otherwise,
   letting H2/H3 carry that structure instead. Rather than picking one "correct"
   strategy up front, candidates from every hypothesis are pooled and filtered later
   (by Region Score / Budget Controller).

## Directory layout

```
Jungmin/
├── README.md                        ← this file (pipeline overview)
├── config.py                        ← central config for the whole pipeline (source of every XConfig)
├── L-SWT Fusing Module/              ← stages 1-2: SWT + Normalization
│   ├── SWT.py
│   └── README.md
├── WGSM/                             ← stages 3-19: threshold through budget controller
│   ├── *.py                          ← per-stage pipeline modules (see README.md's module reference)
│   ├── visualize_*.py                ← debug/verification visualization driver scripts
│   ├── *Visualization/               ← output images + findings summaries for those scripts
│   └── README.md
├── REPORT FOLDER/                    ← in-depth analysis reports (self-contained HTML)
├── Presentation Visualizations/       ← slide-ready summary images
├── data/                             ← experiment dataset (COCO val2017)
├── outputs/                          ← script run outputs (by date)
├── 연습장/ (scratch)                  ← scratch/experimental files, not part of the real modules
└── Seher_code/SAM_OED-main/           ← related reference codebase (independent of this pipeline)
```

## Where to look next

- **Pipeline progress, per-module design principles, config architecture**:
  [`WGSM/README.md`](WGSM/README.md) (Korean)
- **SWT / normalization implementation details**:
  [`L-SWT Fusing Module/README.md`](L-SWT%20Fusing%20Module/README.md) (Korean)
- **In-depth analysis on real images**: the HTML reports in
  [`REPORT FOLDER/`](REPORT%20FOLDER/) (Sampling Region output validation, Component
  Filter before/after comparison, etc.)
- **Per-stage visualization results and observed metrics**:
  `WGSM/*Visualization/README.md`
