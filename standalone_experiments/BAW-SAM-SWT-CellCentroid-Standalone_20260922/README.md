# Production SWT Cell-Centroid Shift Experiment

## 1. Objective

This package tests the following hypothesis under a controlled protocol:

> Can class-agnostic proposal recall be improved while preserving the exact 4,096-point budget and global grid coverage by conditionally moving each native SAM `64 x 64` grid point toward the SWT response-weighted centroid within its own cell?

| Arm | Prompt construction | Prompt count |
|---|---|---:|
| Production Uniform | Native SAM `64 x 64` cell-center grid | 4,096 |
| Production SWT Cell-Centroid | Conditionally shifts each native point toward the SWT weighted centroid inside the same cell | 4,096 |

The SAM checkpoint, AMG thresholds, NMS settings, image subset, and recall evaluator are identical across both arms.

Here, end-to-end means **image input -> SWT score map -> prompt displacement -> SAM proposal generation -> LVIS class-agnostic proposal-recall evaluation**. It does not include VLM labeling or detection AP/AR evaluation.

## 2. Method

At each SWT scale `l`, the response is defined as the sum of the absolute horizontal, vertical, and diagonal detail coefficients. Each scale is independently normalized using the P1-P99 percentile range, and the three normalized maps are averaged:

```text
R_l(x,y) = |H_l(x,y)| + |V_l(x,y)| + |D_l(x,y)|
S(x,y) = mean_l(normalize(R_l(x,y)))
```

Let `C_i` be the cell owned by native grid point `p_i`. Its response-weighted centroid is:

```text
q_i = sum_{(x,y) in C_i} S(x,y) [x,y] / sum_{(x,y) in C_i} S(x,y)
```

The point moves from `p_i` to `q_i` only when the displacement divided by the cell diagonal is at least `MIN_SHIFT`. The default is `0.20`.

`q_i` should be interpreted as a **cell-local structural-response centroid**, not a guaranteed object center. Every point remains inside its original cell and the final point count is always exactly 4,096.

## 3. Package Contents

```text
BAW-SAM-SWT-CellCentroid-Standalone_20260922/
├── README.md
├── MANIFEST.sha256
├── paths.env.example
├── requirements.txt
├── run_experiment.sh
└── src/
    ├── SWT.py
    ├── multiscale_response.py
    ├── production_cell_centroid_shift.py
    ├── generate_cell_centroid_proposals.py
    ├── evaluate_minival_proposal_recall.py
    ├── summarize_cell_centroid_results.py
    └── test_production_cell_centroid_shift.py
```

The package is standalone and does not require an existing BAW-SAM checkout. The dataset, SAM checkpoint, and Python environment are not included.

No particular home directory or repository location is assumed. The archive may be extracted anywhere with sufficient write permission and storage. The runner resolves its own package directory automatically.

## 4. Transfer and Extraction

Replace `USER`, `HOST`, and `REMOTE_DIR` with values appropriate for the target server:

```bash
scp BAW-SAM-SWT-CellCentroid-Standalone_20260922.tar.gz \
  USER@HOST:REMOTE_DIR/

ssh USER@HOST
cd REMOTE_DIR
tar -xzf BAW-SAM-SWT-CellCentroid-Standalone_20260922.tar.gz
cd BAW-SAM-SWT-CellCentroid-Standalone_20260922
```

Suitable locations include `/data/experiments`, `/workspace`, or any user-owned directory with enough storage.

## 5. Required Data

- Official `lvis_v1_minival.json` containing exactly 4,809 images and 50,672 annotations.
- COCO `val2017` images matching the `file_name` entries in the annotation file.
- The `sam2.1_l.pt` checkpoint used by the controlled protocol.

The data and model checkpoint are not bundled with this package.

## 6. Environment Setup

An existing environment containing Ultralytics SAM, PyTorch, OpenCV, and PyWavelets may be used. To create a new environment:

```bash
conda create -n swt-cell-centroid python=3.11 -y
conda activate swt-cell-centroid

# Select the PyTorch index URL that matches the server CUDA installation.
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Adjust the PyTorch index URL when the target server uses a different CUDA version.

## 7. Path Configuration

Create the local configuration file:

```bash
cp paths.env.example paths.env
```

Edit `paths.env` using the actual paths on the target server:

```bash
export PYTHON_BIN="python"
export LVIS_GT="/path/to/lvis_v1_minival.json"
export LVIS_IMAGES="/path/to/val2017"
export SAM_CHECKPOINT="/path/to/sam2.1_l.pt"
export OUTPUT_ROOT="/path/to/output_directory"
export PRODUCTION_UNIFORM_JSONL=""
export POINTS_BATCH_SIZE=64
```

All paths are configurable. `PYTHON_BIN` may be set to an absolute interpreter path, such as `/path/to/conda/env/bin/python`, when the environment is not activated beforehand.

If a completed Production Uniform full-minival JSONL already exists, assign it to `PRODUCTION_UNIFORM_JSONL`. The runner will reuse it and run only the Cell-Centroid arm. Leave the value empty to generate a paired Uniform baseline in the same run.

## 8. Preflight Verification

```bash
cd /path/to/BAW-SAM-SWT-CellCentroid-Standalone_20260922

python -m unittest src/test_production_cell_centroid_shift.py -v
python -m py_compile src/*.py
bash -n run_experiment.sh
```

All five unit tests should pass on the target server. One test verifies exact equality between the locally constructed `64 x 64` center grid and the native Ultralytics grid.

## 9. Recommended Execution Sequence

### 9.1 Five-image smoke test

```bash
bash run_experiment.sh 5
```

Verify that:

- every image reports `points=4096`;
- `moved=...` lies between 0 and 4096;
- each generated JSONL contains five lines;
- recall and movement-summary files are created;
- no CUDA OOM, NaN, or invariant error occurs.

### 9.2 Precommitted 500-image pilot

Use the default hypothesis configuration, `MIN_SHIFT=0.20` and `SCORE_POWER=1.0`:

```bash
nohup env MIN_SHIFT=0.20 SCORE_POWER=1.0 \
  bash run_experiment.sh 500 \
  > cell_centroid_500.log 2>&1 < /dev/null &

echo $! > cell_centroid_500.pid
tail -f cell_centroid_500.log
```

### 9.3 Full LVIS minival

After reviewing the pilot, freeze one threshold and run all 4,809 images:

```bash
nohup env MIN_SHIFT=0.20 SCORE_POWER=1.0 \
  bash run_experiment.sh 4809 \
  > cell_centroid_fullminival.log 2>&1 < /dev/null &

echo $! > cell_centroid_fullminival.pid
```

Do not select the threshold after observing full-minival results. If a `0.10/0.20/0.30` sensitivity check is needed, perform it only on the fixed pilot subset and select one value before the full run.

## 10. Stopping and Resuming

Send a normal termination signal after confirming the PID:

```bash
kill "$(cat cell_centroid_fullminival.pid)"
```

The generator writes, flushes, and synchronizes one JSONL record after every completed image. Rerunning the same command skips image IDs already present in the output.

If the process was forcibly terminated while writing a line and resume reports a JSON parse error, inspect only the final JSONL line. Do not delete the entire file or enable overwrite without first preserving the completed records.

## 11. Outputs

```text
OUTPUT_ROOT/shift_0.20_4809img/
├── production_swt_cell_centroid_shift0.20_v1_Production-Uniform-AMG.jsonl
├── production_swt_cell_centroid_shift0.20_v1_Production-SWT-CellCentroid-AMG.jsonl
├── production_swt_cell_centroid_shift0.20_v1.summary.json
├── movement_diagnostics/
│   ├── cell_centroid_movement_by_image.csv
│   └── cell_centroid_movement_summary.json
├── recall_bbox_area/
│   ├── minival_proposal_recall_by_threshold.csv
│   ├── minival_proposal_recall_details.json
│   └── minival_proposal_recall_curve.png
└── COMPLETED
```

### Proposal JSONL

Each line represents one image.

| Field | Description |
|---|---|
| `image` | Image ID, file name, height, and width |
| `variant` | Uniform or SWT Cell-Centroid method name |
| `input_point_count` | Must be exactly 4,096 |
| `output_proposal_count` | Number of proposals remaining after AMG filtering |
| `sam_sec` | SAM inference time for the image |
| `response_diagnostic` | Per-scale SWT response and P1-P99 normalization statistics |
| `cell_centroid_diagnostic` | Point movement, distance, and low-mass cell statistics |
| `annotations` | Class-agnostic bounding boxes and proposal scores |

### Movement Diagnostics

| Field | Interpretation |
|---|---|
| `moved_point_count` | Number of points moved out of 4,096 |
| `moved_fraction` | Per-image fraction of moved points |
| `retained_master_count` | Number of points kept at the native grid positions |
| `empty_or_low_mass_cell_count` | Cells retained because response mass was insufficient |
| `below_shift_threshold_count` | Cells retained because displacement was below the threshold |
| `mean/max_shift_pixels` | Pixel displacement among moved points |
| `mean/max_shift_cell_fraction` | Displacement divided by the cell diagonal |

### Recall CSV

The primary comparison is:

```text
Production-SWT-CellCentroid-B4096 - Production-Uniform-B4096
```

- `overall`: recall over all selected GT boxes;
- `rare/common/frequent`: LVIS frequency-group recall;
- `small/medium/large`: recall grouped by GT bounding-box area;
- `proposal_count`: proposals retained at score threshold 0.50.

The fixed evaluation settings are bounding-box IoU `>= 0.50`, proposal score `>= 0.50`, and bounding-box-area size buckets.

## 12. Hypothesis Decision Criteria

Evaluate the result in this order:

1. Does Overall recall exceed Production Uniform?
2. Is Small recall preserved or improved relative to the earlier fixed-256 replacement method?
3. Is the previous Rare-recall benefit preserved?
4. Is the moved-point fraction appropriately limited?

Equal Overall recall with a selective subgroup improvement is evidence of useful coverage redistribution. A decline in both Overall and Small recall indicates that even cell-local displacement does not preserve the benefit of the dense uniform grid.

## 13. Files to Return After the Experiment

Returning the complete output directory is preferred. At minimum, preserve:

```text
*_Production-SWT-CellCentroid-AMG.jsonl
*.summary.json
movement_diagnostics/cell_centroid_movement_by_image.csv
movement_diagnostics/cell_centroid_movement_summary.json
recall_bbox_area/minival_proposal_recall_by_threshold.csv
recall_bbox_area/minival_proposal_recall_details.json
recall_bbox_area/minival_proposal_recall_curve.png
the execution log
```

The reused Uniform JSONL does not need to be transferred again when it is already preserved elsewhere. If the runner generated a new paired Uniform baseline, return that JSONL as well.
