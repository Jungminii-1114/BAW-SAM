# LVIS Minival Proposal-Only Protocol

이 문서는 production uniform-grid SAM baseline과 WGSM을 동일한 minival
class-agnostic Recall 정의로 비교하기 위한 실행 계약이다.

## 확인된 production baseline

```text
production input images = 5,000 COCO val2017
official LVIS GT images = 4,809
GT boxes              = 50,672
SAM checkpoint        = sam2.1_l.pt
points_stride         = 64
points_batch_size     = 64
crop_n_layers         = 0
pred_iou_thresh       = 0.50
stability_thresh      = 0.75
gen_nms_thresh        = 0.70
external postprocess  = none
GPU0 proposals        = 289,765
GPU1 proposals        = 296,442
total proposals       = 586,207
```

`no post-processing`은 WGSM `postprocess.py`나 `filter_proposals.py`를 추가로
호출하지 않는다는 뜻이다. SAM generator 내부의 stability/NMS 설정은 production과
동일하게 유지한다.

접근 가능한 official minival GT는
`/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json`에 있으며 4,809 images / 50,672
annotations이다. Production은 COCO val2017 5,000장에서 proposal을 생성했으므로 GT가
없는 191장도 총 proposal count에는 포함된다. 공정한 same-image 비교에서는 official
4,809장에 속한 proposal만 count한다.

로컬에서 5,000장 manifest로 재구성한 보조 GT의 검증된 분포는 다음과 같다.

```text
images                         5,000
annotations                   50,672
zero-GT images                   248
frequency: rare/common/frequent 255 / 3,029 / 47,388
size(annotation area): S/M/L  30,700 / 13,780 / 6,192
```

특히 production 표의 rare Recall `79.22%`는 `202 / 255 = 79.2157%`와 정확히
대응하므로, 이 minival subset과 LVIS frequency 정의가 사수 평가 계약과 맞는다는
강한 확인이다.

## 1. Required files

```bash
cd /mnt/nvme1/Jungmin

find /home/seher /mnt/nvme1 \
  \( -name "lvis_v1_minival.json" \
  -o -name "sam_raw_gpu0.json" \
  -o -name "sam_raw_gpu1.json" \) \
  2>/dev/null
```

아래 명령에서 세 경로를 실제 검색 결과로 바꾼다.

```bash
MINIVAL_ANN=/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json
SAM_RAW_GPU0=/path/to/sam_raw_gpu0.json
SAM_RAW_GPU1=/path/to/sam_raw_gpu1.json
```

official `lvis_v1_minival.json`을 쓸 수 없을 때에만 현재 보유한 LVIS val annotation과 COCO
`val2017` 5,000장으로 동일 subset을 생성한다. LVIS val manifest에 없는 무주석 COCO
이미지는 디스크에서 ID와 크기를 읽어 image record만 보존한다. 스크립트는 **5,000
images / 50,672 annotations가 정확히 나오지 않으면 저장을 거부**한다.

```bash
cd /mnt/nvme1/Jungmin

python3 WGSM/build_lvis_minival_from_val2017.py \
  --lvis-val data/annotations/lvis_v1_val.json \
  --img-dir data/val2017 \
  --output data/annotations/lvis_v1_minival.json

MINIVAL_ANN=/mnt/nvme1/Jungmin/data/annotations/lvis_v1_minival.json
```

## 2. Reproduce the production headline first

기존 두 GPU 결과를 다시 추론하지 않고 직접 평가한다.

```bash
cd /mnt/nvme1/Jungmin

python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$MINIVAL_ANN" \
  --proposal Production-Uniform-AMG="$SAM_RAW_GPU0" \
  --proposal Production-Uniform-AMG="$SAM_RAW_GPU1" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposals Production-Uniform-AMG=586207 \
  --expect-proposal-images Production-Uniform-AMG=5000 \
  --proposal-count-scope loaded \
  --proposal-image-denominator 5000 \
  --output-dir "WGSM/SAM evaluation/minival_proposal_protocol/production_reproduction"
```

우선 다음 headline이 재현돼야 evaluator가 승인된다.

```text
score >= 0.50
proposals = 586,207
overall Recall ~= 70.14%
small Recall ~= 48.64%
```

기존 raw GPU JSON에 접근할 수 없으므로 전체 baseline을 직접 재생성할 때에는 다음
resume-safe 단일 GPU runner를 사용한다.

```bash
cd /mnt/nvme1/Jungmin
bash WGSM/run_production_minival_full_reproduction.sh
```

이 runner는 5,000장 생성, official 4,809-image GT 평가, 기존 headline과의 delta
출력까지 연속 수행한다.

## 3. Primary 50-image three-method pilot

동일한 official minival 첫 50장에서 production(4,096 input points),
UniformOnly-128, Hybrid-M32-raw-u0.75를 생성·평가하고 image/threshold 계약까지 자동
검증한다.

```bash
cd /mnt/nvme1/Jungmin
bash WGSM/run_minival50_three_method_pilot.sh
```

중단되면 같은 명령을 다시 실행하면 완료 image ID를 건너뛴다. 새 결과 폴더가
필요하면 `bash WGSM/run_minival50_three_method_pilot.sh 50 minival50_three_method_v2`
처럼 두 번째 인자에 run name을 지정한다.

## 4. Five-image custom-AMG API smoke test

`custom_amg`는 WGSM/FPS-uniform 좌표를 normalized `point_grids`로 전달한다.
WGSM Postprocess는 호출하지 않는다.

```bash
cd /mnt/nvme1/Jungmin

python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$MINIVAL_ANN" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.75 \
  --total-budget 128 \
  --mode custom_amg \
  --max-images 5 \
  --save-query-provenance \
  --overwrite \
  --run-name minival_smoke5 \
  --output-dir "WGSM/SAM evaluation/minival_proposal_protocol/smoke5_custom_amg"
```

Ultralytics build가 custom `point_grids`를 받지 못한다는 명시적 오류를 출력할
경우에만 다음 directional fallback을 실행한다.

```bash
python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$MINIVAL_ANN" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.75 \
  --total-budget 128 \
  --mode point_prompt \
  --max-images 5 \
  --save-query-provenance \
  --overwrite \
  --run-name minival_smoke5 \
  --output-dir "WGSM/SAM evaluation/minival_proposal_protocol/smoke5_point_prompt"
```

`point_prompt` 결과는 API/좌표/evaluator smoke test일 뿐 production-AMG와의 최종
controlled result로 사용하지 않는다.

## 5. Evaluate the five-image output

```bash
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$MINIVAL_ANN" \
  --proposal UniformOnly-128="WGSM/SAM evaluation/minival_proposal_protocol/smoke5_custom_amg/minival_smoke5_UniformOnly-128_part00000_custom_amg.jsonl" \
  --proposal Hybrid-M32-raw-u0.75="WGSM/SAM evaluation/minival_proposal_protocol/smoke5_custom_amg/minival_smoke5_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl" \
  --start-index 0 \
  --max-images 5 \
  --output-dir "WGSM/SAM evaluation/minival_proposal_protocol/smoke5_custom_amg/recall"
```

이 결과는 생성기가 처리한 것과 동일한 file-name 정렬 기준의 첫 5장 GT만 분모로
사용한다. 단, 5장 Recall은 proposal count, score, JSON schema, 좌표계와 실행 안정성
확인용이며 정식 성능으로 해석하지 않는다. 정식 Recall은 official 4,809장 전체에서만
해석한다.

## 6. Full minival, one GPU

50장 파일럿이 통과하면 계산을 절약하기 위해 production과 최종 후보
`Hybrid-M32-raw-u0.75`만 official 4,809장에서 실행한다. 현재 머신은 RTX 4090 한
장이므로 단일 프로세스로 실행한다. JSONL은 이미지 단위 append이므로 중단 후 동일
명령을 다시 실행하면 완료 image ID를 건너뛴다.

```bash
cd /mnt/nvme1/Jungmin

CUDA_VISIBLE_DEVICES=0 python3 WGSM/generate_minival_guided_amg_proposals.py \
  --gt "$MINIVAL_ANN" \
  --img-dir data/val2017 \
  --checkpoint sam2.1_l.pt \
  --include-production-baseline \
  --points-stride 64 \
  --variants Hybrid-M32-raw-u0.75 \
  --total-budget 128 \
  --mode custom_amg \
  --start-index 0 \
  --max-images 4809 \
  --run-name minival_full \
  --output-dir "WGSM/SAM evaluation/minival_proposal_protocol/full_custom_amg" \
  2>&1 | tee "WGSM/SAM evaluation/minival_proposal_protocol/full_custom_amg.log"
```

## 7. Final same-image comparison

```bash
python3 WGSM/evaluate_minival_proposal_recall.py \
  --gt "$MINIVAL_ANN" \
  --proposal Production-Uniform-AMG="WGSM/SAM evaluation/minival_proposal_protocol/full_custom_amg/minival_full_Production-Uniform-AMG_part00000_custom_amg.jsonl" \
  --proposal Hybrid-M32-raw-u0.75="WGSM/SAM evaluation/minival_proposal_protocol/full_custom_amg/minival_full_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl" \
  --expect-images 4809 \
  --expect-gt 50672 \
  --expect-proposal-images Production-Uniform-AMG=4809 \
  --expect-proposal-images Hybrid-M32-raw-u0.75=4809 \
  --proposal-count-scope selected_gt \
  --proposal-image-denominator 4809 \
  --output-dir "WGSM/SAM evaluation/minival_proposal_protocol/final_comparison"
```

생성 파일:

```text
minival_proposal_recall_by_threshold.csv
minival_proposal_recall_details.json
minival_proposal_recall_curve.png
```

## Interpretation contract

Primary result:

```text
class-agnostic bbox Recall@IoU 0.50 vs number of proposals
```

이 결과에는 VLM, CLIP mapping, official category-conditioned AP/AR를 섞지 않는다.
Phase 17–21 결과는 downstream evidence로 별도 표에 유지한다.

Small/medium/large는 기본적으로 LVIS annotation `area`를 사용한다. production 표의
구현이 명시적으로 GT bbox 면적을 썼고 small 수치가 재현되지 않을 때에만
`--size-area-source bbox`를 추가해 두 정의를 나란히 기록한다.

또한 production `points_stride=64`는 축당 64개, 즉 full-image layer에서 4,096개의
입력 prompt를 뜻한다. WGSM 실험은 `total_budget=128`이므로 primary curve는 **출력
proposal 수 대비 Recall** 비교이며, 입력 prompt compute까지 동일한 실험이라고
표현하지 않는다. 필요하면 후속 실험에서 양쪽 input point budget도 동일하게 맞춘다.
