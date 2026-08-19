# BAW-SAM FFT Standalone Experiment

이 폴더 하나만 전달하면 됩니다. 기존 BAW-SAM 설치를 가정하지 않으며, 데이터와 SAM checkpoint만 사수 서버의 경로로 연결합니다.

## 실험 목적

Full LVIS minival에서 다음 두 방법을 동일 조건으로 비교합니다.

| Method | Prompt allocation |
|---|---:|
| Production Uniform | native 64×64 grid = 4,096 |
| Production + FFT-256 | Production grid 3,840 + FFT prompts 256 |

두 방법은 SAM 2.1 Large, Ultralytics, AMG filtering, NMS, crop setting 및 평가 코드를 공유합니다. FFT arm은 method-independent한 고정 256개 master-grid 슬롯만 교체합니다.

## 폴더 구성

```text
BAW-SAM-FFT-Standalone_20260819/
├── README.md
├── requirements.txt
├── paths.env.example
├── run_fft_experiment.sh
└── BAW-SAM/                 # 실행에 필요한 소스만 포함
```

데이터, checkpoint, 실험 결과, 시각화, Git history 및 캐시는 포함하지 않습니다.

## 1. 압축 해제

```bash
tar -xzf BAW-SAM-FFT-Standalone_20260819.tar.gz
cd BAW-SAM-FFT-Standalone_20260819
```

## 2. 가상환경

권장 환경은 Python 3.11입니다. 기존 검증 환경은 다음과 같습니다.

- Python 3.11.15
- torch 2.5.1+cu121
- torchvision 0.20.1+cu121
- ultralytics 8.4.118

CUDA 12.1 예시:

```bash
conda create -n wgsm-fft python=3.11 -y
conda activate wgsm-fft

pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

사수 서버에 CUDA-compatible torch/torchvision이 이미 설치되어 있다면 해당 환경을 활성화하고 `pip install -r requirements.txt`만 실행해도 됩니다. 설치 후 반드시 다음을 확인합니다.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. 서버 경로 지정

```bash
cp paths.env.example paths.env
vi paths.env
```

다음 네 경로만 수정합니다.

```bash
export LVIS_GT="/server/path/to/lvis_v1_minival.json"
export LVIS_IMAGES="/server/path/to/val2017"
export SAM_CHECKPOINT="/server/path/to/sam2.1_l.pt"
export FFT_OUTPUT_ROOT="/large/output/disk/production_fft256_experiment"
```

경로 계약:

- `LVIS_GT`: 4,809 images / 50,672 annotations
- `$LVIS_IMAGES/<GT file_name>`이 직접 존재해야 함
- `SAM_CHECKPOINT`: SAM 2.1 Large
- 출력은 소스 외부의 여유 공간이 큰 디스크 권장

절대경로 대신 올바른 symlink를 지정해도 됩니다.

## 4. 설치 및 데이터 검사

```bash
conda activate wgsm-fft
bash run_fft_experiment.sh check
```

이 명령은 CUDA, Python/package 버전, GT 개수, 전체 이미지 경로, checkpoint 크기, Python compile, FFT unit test 및 Production nested-grid integration을 검사합니다.

## 5. 5-image smoke test

```bash
bash run_fft_experiment.sh smoke
```

출력 위치:

```text
$FFT_OUTPUT_ROOT/smoke_5img/
```

두 JSONL이 각각 5줄이고 evaluation CSV가 생성되면 full run으로 넘어갑니다.

## 6. Full LVIS minival 실행

먼저 로그 경로를 생성합니다.

```bash
source paths.env
mkdir -p "$FFT_OUTPUT_ROOT/full_4809img"
```

SSH 종료 후에도 실행되도록 시작합니다.

```bash
nohup bash run_fft_experiment.sh full \
  > "$FFT_OUTPUT_ROOT/full_4809img/run.log" 2>&1 < /dev/null &

echo $! > "$FFT_OUTPUT_ROOT/full_4809img/run.pid"
disown
```

진행 확인:

```bash
tail -f "$FFT_OUTPUT_ROOT/full_4809img/run.log"
```

```bash
bash run_fft_experiment.sh status full
ps -p "$(cat "$FFT_OUTPUT_ROOT/full_4809img/run.pid")" \
  -o pid,etime,stat,pcpu,pmem,cmd
nvidia-smi
```

`tail -f`만 `Ctrl+C`로 종료하는 것은 실험에 영향을 주지 않습니다.

## 7. 중단 후 재시작

생성기는 이미지별 JSONL을 append하고 flush합니다. 같은 명령과 출력 경로로 재실행하면 이미 기록된 image ID를 건너뜁니다.

```bash
nohup bash run_fft_experiment.sh full \
  >> "$FFT_OUTPUT_ROOT/full_4809img/run.log" 2>&1 < /dev/null &
```

`--overwrite`를 추가하면 안 됩니다. 강제 종료로 마지막 JSONL 한 줄이 손상된 경우에는 먼저 파일을 백업한 뒤 불완전한 마지막 줄만 제거해야 합니다.

## 8. 결과

완료 시 다음 핵심 파일이 생성됩니다.

```text
Production-Uniform-AMG...custom_amg.jsonl
Hybrid-FFT-Energy-u0.9375...custom_amg.jsonl
evaluation/recall_bbox_area/minival_proposal_recall_by_threshold.csv
evaluation/recall_bbox_area/minival_proposal_recall_details.json
evaluation/recall_bbox_area/minival_proposal_recall_curve.png
COMPLETED
```

평가 항목은 IoU ≥ 0.50에서 Overall, Rare/Common/Frequent, Small/Medium/Large 및 proposal count입니다.

## 9. 예상 시간과 공간

| GPU | 권장 `POINTS_BATCH_SIZE` | 두 arm Full minival 예상 시간 |
|---|---:|---:|
| NVIDIA A100 40 GB | 64 | 약 22–35시간 |
| NVIDIA RTX 4090 24 GB | 16 또는 32 | 약 30–50시간 |

RTX 4090은 A100 40 GB보다 VRAM이 작으므로 `POINTS_BATCH_SIZE=64`에서 메모리 부족이 발생할 수 있습니다. 먼저 `paths.env`에서 `POINTS_BATCH_SIZE=16`으로 설정하여 5-image smoke test를 수행하고, GPU 여유가 충분한 경우에만 32로 높이는 것을 권장합니다. 실제 시간은 batch size, 서버 I/O, GPU 점유 상태 및 thermal throttling에 따라 달라지며, proposal 생성 후 CPU 평가 시간이 추가됩니다.

두 방법의 JSONL과 평가 산출물을 위해 최소 12 GiB의 빈 디스크 공간을 확보하십시오. 중간 파일이나 추가 백업을 함께 보관하려면 20 GiB 이상을 권장합니다.

## 10. 재현성 설정

- total budget: 4,096
- Production grid: native 64×64
- FFT replacement: 최대 256 fixed slots
- crop layers: 0
- predicted-IoU threshold: 0.50
- stability threshold: 0.75
- within-crop NMS: 0.70
- inter-crop NMS: 0.70
- FFT low-frequency radius ratio: 0.10
- FFT spatial NMS radius: 8 px
- FFT border margin: 8 px
- Ultralytics: 8.4.118
