# BAW-SAM FFT Standalone Experiment


## Experiment Objective

The experiment compares the following two methods under matched conditions on the full LVIS minival split.

| Method | Prompt allocation |
|---|---:|
| Production Uniform | Native 64 x 64 grid = 4,096 prompts |
| Production + FFT-256 | 3,840 Production-grid prompts + 256 FFT-guided prompts |

Both methods share the same SAM 2.1 Large checkpoint, Ultralytics implementation, AMG filtering, NMS, crop configuration, and evaluation code. The FFT arm replaces only a fixed set of up to 256 method-independent master-grid slots.

## Directory Structure

```text
BAW-SAM-FFT-Standalone_20260819/
├── README.md
├── README_EN.md
├── requirements.txt
├── paths.env.example
├── run_fft_experiment.sh
└── BAW-SAM/                 # Only the source files required for this experiment
```

The package does not include datasets, model checkpoints, experiment outputs, visualizations, Git history, or caches.

## 1. Extract the Package

If you received the archived package, run:

```bash
tar -xzf BAW-SAM-FFT-Standalone_20260819.tar.gz
cd BAW-SAM-FFT-Standalone_20260819
```

If you received the uncompressed directory, simply enter it:

```bash
cd BAW-SAM-FFT-Standalone_20260819
```

## 2. Create or Activate the Environment

Python 3.11 is recommended. The previously validated environment used:

- Python 3.11.15
- torch 2.5.1+cu121
- torchvision 0.20.1+cu121
- ultralytics 8.4.118

Example installation for CUDA 12.1:

```bash
conda create -n wgsm-fft python=3.11 -y
conda activate wgsm-fft

pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

If a CUDA-compatible torch and torchvision are already installed on the target server, activate that environment and run only:

```bash
pip install -r requirements.txt
```

Verify CUDA access after installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Configure Server Paths

Create the local path configuration file:

```bash
cp paths.env.example paths.env
vi paths.env
```

Edit the following four paths:

```bash
export LVIS_GT="/server/path/to/lvis_v1_minival.json"
export LVIS_IMAGES="/server/path/to/val2017"
export SAM_CHECKPOINT="/server/path/to/sam2.1_l.pt"
export FFT_OUTPUT_ROOT="/large/output/disk/production_fft256_experiment"
```

Path requirements:

- `LVIS_GT` must contain 4,809 images and 50,672 annotations.
- Every `$LVIS_IMAGES/<GT file_name>` path must exist directly.
- `SAM_CHECKPOINT` must point to the SAM 2.1 Large checkpoint.
- `FFT_OUTPUT_ROOT` should be located on a disk with sufficient free space, preferably outside the source directory.

Valid symbolic links may be used instead of direct absolute paths.

## 4. Validate the Installation and Data

```bash
conda activate wgsm-fft
bash run_fft_experiment.sh check
```

The check validates CUDA access, Python and package versions, LVIS GT counts, all image paths, checkpoint size, Python compilation, the FFT unit test, and the Production nested-grid integration.

## 5. Run the Five-Image Smoke Test

```bash
bash run_fft_experiment.sh smoke
```

Outputs are written to:

```text
$FFT_OUTPUT_ROOT/smoke_5img/
```

Proceed to the full experiment only after confirming that both JSONL files contain five records and the evaluation CSV has been generated.

## 6. Run the Full LVIS Minival Experiment

Create the log directory first:

```bash
source paths.env
mkdir -p "$FFT_OUTPUT_ROOT/full_4809img"
```

Start the experiment so that it continues after the SSH connection closes:

```bash
nohup bash run_fft_experiment.sh full \
  > "$FFT_OUTPUT_ROOT/full_4809img/run.log" 2>&1 < /dev/null &

echo $! > "$FFT_OUTPUT_ROOT/full_4809img/run.pid"
disown
```

Monitor progress with:

```bash
tail -f "$FFT_OUTPUT_ROOT/full_4809img/run.log"
```

Additional status checks:

```bash
bash run_fft_experiment.sh status full
ps -p "$(cat "$FFT_OUTPUT_ROOT/full_4809img/run.pid")" \
  -o pid,etime,stat,pcpu,pmem,cmd
nvidia-smi
```

Pressing `Ctrl+C` while running only `tail -f` stops the log viewer and does not stop the experiment.

## 7. Resume After an Interruption

The generator appends and flushes one JSONL record per image. Re-running the same command with the same output path skips image IDs that have already been recorded.

```bash
nohup bash run_fft_experiment.sh full \
  >> "$FFT_OUTPUT_ROOT/full_4809img/run.log" 2>&1 < /dev/null &
```

Do not add `--overwrite`. If a forced termination corrupts the final JSONL line, back up the file first and remove only the incomplete last line before resuming.

## 8. Expected Outputs

The following core files are produced after successful completion:

```text
Production-Uniform-AMG...custom_amg.jsonl
Hybrid-FFT-Energy-u0.9375...custom_amg.jsonl
evaluation/recall_bbox_area/minival_proposal_recall_by_threshold.csv
evaluation/recall_bbox_area/minival_proposal_recall_details.json
evaluation/recall_bbox_area/minival_proposal_recall_curve.png
COMPLETED
```

The evaluation reports Overall, Rare/Common/Frequent, Small/Medium/Large recall, and proposal counts at IoU >= 0.50.

## 9. Estimated Runtime and Storage

| GPU | Recommended `POINTS_BATCH_SIZE` | Estimated time for two full-minival arms |
|---|---:|---:|
| NVIDIA A100 40 GB | 64 | Approximately 22-35 hours |
| NVIDIA RTX 4090 24 GB | 16 or 32 | Approximately 30-50 hours |

The RTX 4090 has less VRAM than the A100 40 GB and may run out of memory with `POINTS_BATCH_SIZE=64`. Set `POINTS_BATCH_SIZE=16` in `paths.env` and complete the five-image smoke test first. Increase it to 32 only if sufficient GPU memory remains available. Actual runtime depends on batch size, server I/O, concurrent GPU load, and thermal throttling. CPU-based evaluation runs after proposal generation and requires additional time.

Reserve at least 12 GiB of free disk space for the two JSONL outputs and evaluation artifacts. At least 20 GiB is recommended if intermediate files or additional backups will also be retained.

## 10. Reproducibility Configuration

- Total prompt budget: 4,096
- Production grid: native 64 x 64 grid
- FFT replacement: up to 256 fixed slots
- Crop layers: 0
- Predicted-IoU threshold: 0.50
- Stability threshold: 0.75
- Within-crop NMS: 0.70
- Inter-crop NMS: 0.70
- FFT low-frequency radius ratio: 0.10
- FFT spatial NMS radius: 8 px
- FFT border margin: 8 px
- Ultralytics: 8.4.118
