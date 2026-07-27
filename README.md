# BAW-SAM — Budget-Aware Wavelet-Guided SAM Prompting

이미지 한 장을 받아서, **wavelet response(어디가 "구조"인지)** 를 기반으로 SAM(Segment Anything
Model)에 넣을 **point prompt들을 자동으로 만들어내는** 파이프라인. 사람이 일일이 클릭하지 않고도,
이미지 안의 유의미한 구조(글자, 물체 경계, 텍스처 등)마다 적절한 위치·개수의 point prompt를
예산(budget) 안에서 뽑아내는 것이 목표.

## 왜 이렇게 만드는가 (한 문단 요약)

SAM은 point prompt 하나당 mask 하나를 만든다. 이미지 안의 "관심 구조"가 몇 개인지, 어디 있는지
미리 모르는 상태에서 point를 무작정 촘촘히 뿌리면 낭비가 크고, 너무 적게 뿌리면 작은 구조를
놓친다. 이 파이프라인은 **wavelet transform으로 "구조가 있을 법한 위치"를 먼저 찾고**
(SWT → threshold → morphology → connected component), **레벨(주파수 대역)을 가로질러 같은
구조인지 확인한 뒤**(cross-scale association), **각 구조마다 여러 가설(내부/경계/문맥)로 후보
point를 만들고**(H1/H2/H3), **정해진 총 예산(total budget) 안에서 가장 가치 있는 point들만
추려서** SAM에 넘긴다(budget controller). "Budget-Aware"라는 이름은 이 마지막 예산 배분 단계에서
왔다.

## 전체 파이프라인

```mermaid
flowchart TD
    A["이미지 입력\n(grayscale)"] --> B["1-2. SWT + Normalization\nL-SWT Fusing Module/SWT.py"]
    B -->|"레벨별 M̃_l ∈ [0,1]\n(레벨끼리 안 섞임)"| C["3. Threshold\nWGSM/threshold.py"]
    C -->|"B_l (binary map)"| D["4. Morphology\nWGSM/light_morphology.py"]
    D -->|"B_l^clean"| E["5. Connected Component\n+ Filter\nWGSM/CC.py"]
    E -->|"레벨별 component 목록"| F["6. Cross-scale Association\nWGSM/conservative_crossScale_association.py"]
    F -->|"그룹 G_k\n(레벨을 가로지르는 구조)"| G["7. Sampling Region\nWGSM/sampling_region.py"]
    G -->|"group support Π_k^base\n+ tight/medium/context 영역"| H{"8-10. Candidate 생성\n(3가지 가설을 동시에)"}
    H --> H1["H1: 내부\n(닫힌 구멍의 중심)"]
    H --> H2["H2: 경계\n(윤곽선 바로 안/밖)"]
    H --> H3["H3: 문맥\n(주변부 sparse grid)"]
    H1 --> I["11. Jitter\nWGSM/Jitter.py (예정)"]
    H2 --> I
    H3 --> I
    I -->|"후보 주변에 소량\n무작위 재샘플"| J["12. Region Score\nWGSM/Region_score.py (예정)"]
    J -->|"후보별 점수 s_k"| K["13-14. Budget Controller\nWGSM/budget_controller.py (설계만)"]
    K -->|"total_budget개로\n확정된 point 목록"| L["15-16. SAM + Postprocess\n(시작 전)"]
    L --> M["최종 segmentation mask"]
```

각 단계가 실제로 어디까지 구현됐는지는 [`WGSM/README.md`의 상태 표](WGSM/README.md#파이프라인-순서-및-상태)가
가장 최신 기준이다 (이 다이어그램은 "구조가 어떻게 흐르는지"를 보여주는 용도이지, 진행 상황
표시가 목적이 아님).

## 핵심 아이디어 3가지

1. **레벨(주파수 대역)을 함부로 섞지 않는다.** SWT는 레벨이 올라가도 해상도가 줄지 않는
   undecimated wavelet transform이라, 레벨 1(미세한 구조)과 레벨 3(굵은 구조)이 같은 좌표계를
   공유한다. 그래도 각 레벨은 "레벨을 가로지르는 비교"가 필요해지기 전까지(6. Cross-scale
   Association) 독립적으로 처리된다 — 미세한 텍스트 획과 굵은 구조가 서로 다른 판단 기준을
   가져야 하기 때문.
2. **"신호냐 노이즈냐" 판단을 최대한 뒤로 미룬다.** CC/Filter/Association 어느 단계도 "이 구조는
   버려도 된다"를 최종 확정하지 않는다 (예: association에서 cross-scale match가 없어도 버리지
   않고 singleton 그룹으로 유지). 최종 판단은 Region Score + Budget Controller가 예산 제약
   안에서 내린다.
3. **한 구조에 여러 가설을 동시에 태운다.** H1(내부)/H2(경계)/H3(문맥) 세 가지가 서로 다른
   전제로 point를 만든다 — H1은 "닫힌 구멍이 있어야" 작동하고, 없으면 자동으로 skip하고
   H2/H3만 참여한다. 하나의 정답 전략을 고르는 대신, 여러 가설의 후보를 모아놓고 다음 단계
   (Region Score/Budget Controller)에서 걸러낸다.

## 디렉터리 구조

```
Jungmin/
├── README.md                        ← 이 파일 (전체 파이프라인 개요)
├── config.py                        ← 전체 파이프라인 중앙 config (모든 XConfig의 원본)
├── L-SWT Fusing Module/              ← 1-2단계: SWT + Normalization
│   ├── SWT.py
│   └── README.md
├── WGSM/                             ← 3-19단계: threshold부터 budget controller까지
│   ├── *.py                          ← 파이프라인 단계별 모듈 (README.md의 "모듈별 파일 설명" 참고)
│   ├── visualize_*.py                ← 디버그/검증용 시각화 드라이버 스크립트
│   ├── *Visualization/               ← 위 스크립트들의 출력 이미지 + 결과 요약 README
│   └── README.md
├── REPORT FOLDER/                    ← 심층 분석 리포트 (HTML, 자체 완결형)
├── Presentation Visualizations/       ← 발표/슬라이드용 정리 이미지
├── data/                             ← 실험용 데이터셋 (COCO val2017)
├── outputs/                          ← 스크립트 실행 결과물 (날짜별)
├── 연습장/                            ← 스크래치/실험용 파일 (정식 모듈 아님)
└── Seher_code/SAM_OED-main/           ← 관련 참고 코드베이스 (이 파이프라인과 독립적)
```

## 더 자세히 보려면

- **파이프라인 진행 상황, 모듈별 설계 원칙, config 아키텍처**: [`WGSM/README.md`](WGSM/README.md)
- **SWT/정규화 세부 구현**: [`L-SWT Fusing Module/README.md`](L-SWT%20Fusing%20Module/README.md)
- **실제 이미지로 검증한 심층 분석**: [`REPORT FOLDER/`](REPORT%20FOLDER/)의 HTML 리포트들
  (Sampling Region 출력 검증, Component Filter 전/후 비교 등)
- **개별 단계 시각화 결과 + 관찰 수치**: `WGSM/*Visualization/README.md`
