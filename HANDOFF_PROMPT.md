# BAW-SAM 프로젝트 — 세션 인수인계 프롬프트

이 문서는 새 대화 세션을 시작할 때 그대로 붙여넣어서 지금까지의 작업을 이어가기 위한 것이다.
저장 위치: `/mnt/nvme1/Jungmin/HANDOFF_PROMPT.md` (repo 최상위).

---

## 0. 프로젝트가 풀려는 문제 (왜 이 파이프라인을 이렇게 설계했는가)

**BAW-SAM = Budget-Aware Wavelet-Guided SAM Prompting.**

SAM(Segment Anything Model)은 point prompt 하나당 mask 하나를 만든다. 문제는, 이미지 하나에
"의미 있는 구조"(물체, 텍스트, 텍스처 경계 등)가 몇 개 있는지, 어디 있는지를 사전에 모른다는 것.
그래서 순수 uniform grid 방식으로 point를 무작정 뿌리면:
- 너무 촘촘하면: SAM 추론 비용(=point 개수에 선형 비례)이 낭비된다.
- 너무 성기면: 작은 구조를 놓친다.

이 **bottleneck**을 깨기 위해 제안한 해결책이 이 파이프라인이다:

1. **Wavelet 응답(SWT)으로 "구조가 있을 법한 위치"를 먼저 찾는다** (SWT → threshold →
   morphology → connected component).
2. **같은 구조가 여러 frequency band(level)에 걸쳐 일관되게 나타나는지 확인한다**
   (cross-scale association) — 우연한 노이즈가 아니라 진짜 구조라는 근거를 확보하는 단계.
3. **구조 하나당 여러 가설로 candidate point를 동시에 생성한다** (H1=내부/H2=경계/H3=문맥).
   하나의 "정답 전략"을 미리 고르지 않고, 여러 가설의 후보를 모아서 나중에 거른다.
4. **고정된 총 예산(budget) 안에서 가장 가치 있는 점들만 남긴다** (Region Score → Budget
   Controller). "Budget-Aware"라는 이름이 바로 이 마지막 단계에서 온다.

### 3대 설계 원칙 (README.md에 명시된 원문 요지)
1. **레벨(frequency band)을 섣불리 섞지 않는다.** SWT는 undecimated wavelet transform이라
   레벨이 올라가도 해상도가 줄지 않고, level 1(미세 구조)과 level 3(거친 구조)이 같은 좌표계를
   공유한다. 그래도 각 레벨은 cross-scale association(6단계) 전까지는 독립적으로 처리한다 —
   미세한 텍스트 획과 거친 구조는 판단 기준이 다르기 때문.
2. **"신호냐 노이즈냐" 판단을 최대한 늦춘다.** CC/Filter/Association 어디에서도 "이 구조는
   버려도 된다"고 최종 판정하지 않는다 (예: Association은 cross-scale match가 없는 컴포넌트도
   singleton group으로 살려둔다). 최종 판단은 실제 budget 제약 아래서 Region Score + Budget
   Controller가 내린다.
3. **하나의 구조에 대해 여러 가설을 동시에 굴린다.** H1(내부)/H2(경계)/H3(문맥)이 각자 다른
   가정으로 점을 만든다 — 예를 들어 H1은 실제로 닫힌 구멍(enclosed hole)이 있을 때만 발동하고,
   없으면 자동으로 건너뛰어서 H2/H3가 그 구조를 대신 커버하게 한다. 미리 하나의 "정답 전략"을
   고르지 않고, 모든 가설의 후보를 모아뒀다가 나중에(Region Score/Budget Controller에서) 거른다.

---

## 1. 저장소 구조

```
Jungmin/
├── README.md                        ← 최상위 개요 (영어, ASCII 파이프라인 다이어그램)
├── config.py                        ← 전체 파이프라인 중앙 config (모든 XConfig의 근원)
├── main_execution.py                ← 예전 실험 스크립트 (SAM 2.1 + uniform grid, 지금 파이프라인과 별개, 참고용)
├── L-SWT Fusing Module/              ← 1-2단계: SWT + Normalization
│   ├── SWT.py
│   └── README.md
├── WGSM/                             ← 3-19단계: threshold ~ budget controller
│   ├── threshold.py / light_morphology.py / CC.py
│   ├── conservative_crossScale_association.py / sampling_region.py
│   ├── H1.py / H2.py / H3.py / Jitter.py
│   ├── Region_score.py (빈 파일) / budget_controller.py (설계+stub)
│   ├── visualize_*.py                ← 디버그 시각화 스크립트 7개
│   ├── *Visualization/                ← 시각화 산출물 + README
│   └── README.md                     ← 모듈별 상세 설명, 설계 원칙, 미해결 이슈 (한국어)
├── REPORT FOLDER/
│   └── BAW-SAM_Implementation_Report.md   ← 논문 형식, 모든 구현 모듈의 LaTeX 수식 유도 (785줄)
├── Presentation Visualizations/       ← 발표용 시각화 PNG
├── data/                              ← COCO val2017
├── outputs/, 연습장/                   ← 실험/스크래치
└── Seher_code/SAM_OED-main/            ← 공동연구자 Seher의 독립 코드베이스 (아래 4.3 참고)
```

---

## 2. 파이프라인 단계별 현황

| # | 단계 | 파일 | 상태 |
|---|------|------|------|
| 1-2 | SWT + Normalization | `L-SWT Fusing Module/SWT.py` | ✅ 완료 |
| 3 | Threshold (ABSOLUTE/QUANTILE/OTSU) | `WGSM/threshold.py` | ✅ 완료 |
| 4 (8.1) | Morphology (5 모드) | `WGSM/light_morphology.py` | ✅ 완료 |
| 5 (8.3) | CC + Component Filter | `WGSM/CC.py` | ✅ 완료 |
| 6 (9) | Cross-scale Association | `WGSM/conservative_crossScale_association.py` | ✅ 완료 |
| 7 (10) | Sampling Region (tight/medium/context) | `WGSM/sampling_region.py` | ✅ 완료 |
| 12/13/14 | H1 / H2 / H3 candidate 생성 | `WGSM/H1.py` / `H2.py` / `H3.py` | ✅ 완료, 실제 이미지로 시각화 검증 완료 (`WGSM/visualize_h123.py`) |
| — | **Base Pool 조립** (H1+H2+H3 → Jitter → RegionCandidatePool) | 아직 이름 붙은 파일 없음 | ❌ **미착수, 지금 이 세션 마지막에 논의 중이던 것** — 4.2절 참고 |
| 16 | Jitter (seed 선별 + deterministic jitter + region-local dedup) | `WGSM/Jitter.py` | ✅ 구현 완료, 기능 검증(결정론성/빈 입력) 완료. 단, **미해결 설계 이슈 1건** (4.1절 참고) |
| 17 | Region Score (s_k 계산) | `WGSM/Region_score.py` | ❌ 0줄, 설계도 아직 없음 |
| 18/19 | Budget Controller (weighted/uniform 분리, region quota 배분, quality-diversity 선택, uniform branch, global dedup+backfill) | `WGSM/budget_controller.py` | 🟡 상세 설계 docstring 완료(216줄), 실제 로직은 전부 `pass` stub (14개 메서드 중 7개) |
| 24/25 | SAM 연동 | — | ❌ 미착수 |
| 26/27 | Postprocess (mask 필터링/중복 제거) | — | ❌ 미착수 |

각 완료 모듈의 정확한 클래스/함수 시그니처, config 스키마, LaTeX 수식은 새 세션에서 직접
`WGSM/README.md`와 `REPORT FOLDER/BAW-SAM_Implementation_Report.md`를 읽어서 확인할 것 —
여기 다시 옮겨적지 않는다 (내용이 자주 바뀌므로 이 문서에 박제하면 금방 stale해진다).

---

## 3. 반복적으로 나온 설계 패턴 / 버그 함정 (새 세션이 또 밟지 않도록)

- **config fallback 패턴**: 모든 모듈이 `try: from config import XConfig / except: <동일 스키마 로컬
  fallback>` 형태. `config.py`를 고칠 땐 항상 실제 모듈의 스키마를 먼저 확인하고 그것에 맞춰라
  (반대 방향 아님).
- **`BoxXYXY`는 튜플이 아니다.** `x1, y1, x2, y2 = bbox`처럼 언패킹하면 실패한다. 항상
  `bbox.x1, bbox.y1, bbox.x2, bbox.y2`로 접근해야 한다. 이 버그가 H1.py, H3.py, Jitter.py에서
  **반복적으로** 발생했었다 — 새 코드에서도 조심.
- **결정론적 RNG 시딩**: Python 내장 `hash()`는 문자열에 대해 프로세스마다 랜덤(`PYTHONHASHSEED`)
  이므로 절대 쓰지 않는다. 대신 `zlib.crc32(key.encode())`로 안정적인 해시를 만들고,
  `np.random.default_rng((config.random_seed, seed_hash))` 튜플 시딩 패턴을 쓴다. (H3의 dedup,
  Jitter의 `_jitter_seed`에서 이미 이 패턴 사용 중.)
- **H1/H2/H3/Jitter 모든 candidate가 공유하는 7-필드 계약**: `(x, y, quality, source_stage,
  region_id, group_id, metadata)`. 새 모듈을 추가할 때도 이 계약을 유지해야 Budget Controller
  쪽 연결이 매끄럽다.
- **헤드리스 서버 plotting**: 절대 `plt.show()` 쓰지 않는다. 항상 `fig.savefig(...)`.
- **한글 폰트**: 이 시스템은 matplotlib에 `Noto Sans CJK KR`이 아니라 `Noto Sans CJK JP`
  이름으로만 등록돼 있다 (같은 `.ttc` 파일이라 한글 글리프는 그대로 지원됨). 새 시각화 스크립트를
  만들 때 `plt.rcParams["font.family"] = "Noto Sans CJK JP"` + `axes.unicode_minus = False`를
  빠뜨리지 말 것.
- **git push 시 SSH 문제**: 이 환경의 Bash 셸은 실행 중인 `ssh-agent`의 `SSH_AUTH_SOCK`을
  자동으로 상속하지 않을 수 있다. push가 `Permission denied (publickey)`로 실패하면
  `find /tmp -maxdepth 3 -type s -name "agent.*"`로 소켓을 찾고
  `SSH_AUTH_SOCK=<path> ssh-add -l`로 맞는 키가 로드된 소켓을 찾아서 그 값으로 push한다.

---

## 4. 지금 미해결/미결정인 것 (다음 세션에서 반드시 다시 짚어야 함)

### 4.1 Jitter의 sigma vs dedup radius 문제 (기록만 되어 있고 미결정)

작은 region(예: 4px짜리 물체)에서 jitter 사본이 seed와 함께 `local_dedup_radius_px` 이내로
뭉쳐서 dedup에 전부 흡수되어 버리는 문제를 발견했다 (`deduped_count=4/4` 관측). 원인은
`sigma_px = clamp(sigma_scale_factor * region_diagonal, sigma_min_px, sigma_max_px)`가
작은 region에도 `sigma_min_px`(기본 1.0px)만큼은 흔들리는데, dedup 반경(`local_dedup_radius_px`,
기본 3px)이 그보다 훨씬 커서 흔든 결과가 거의 항상 dedup 반경 안에 떨어지기 때문
(Rayleigh 분포로 $P(r<R) = 1 - e^{-R^2/2\sigma^2}$).

이 과정에서 나왔던 근본적인 질문: **"4px짜리 물체를 3px씩이나 흔드는 게 애초에 의미가 있을까?"**

옵션 A~E(각각의 장단점 포함)와 발견 과정 전체가 `WGSM/README.md`의 `### 11. Jitter` 절 아래
"미해결 이슈" 블록에 기록되어 있음 — **아직 어떤 옵션도 선택되지 않았다.** 다음 세션에서 이걸
다시 열어서 결정할 것.

### 4.2 Base Pool 조립 문제 (바로 이 세션 마지막에 논의 중이던 것 — 아직 어디에도 기록 안 됨)

H1+H2+H3의 결과를 합쳐서 Jitter를 거친 뒤, Region Score + Budget Controller가 먹을 수 있는
형태(`budget_controller.RegionCandidatePool`)로 다시 조립하는 글루 코드가 필요한데 아직
설계도, 파일도 없다. 확인된 조립 순서:

```
h1.candidates + h2.candidates + h3.candidates   (단순 리스트 이어붙이기)
        → JitterBuilder.build(all_candidates, regions)   (region별 seed 선별 + jitter + dedup)
        → JitterResult.candidates를 region_id로 groupby
        → RegionCandidate(x, y, quality, source_stage)로 변환
        → Region_score.py가 계산한 s_k를 붙여서 RegionCandidatePool(region_id, score, candidates) 생성
        → budget_controller.allocate()의 입력
```

**다음 세션에서 결정해야 할 것들 (그대로 옮김):**
1. **region_id 타입 불일치**: `sampling_region.py`의 `region_id`는 `str`인데
   `budget_controller.py`의 `RegionCandidatePool.region_id`는 `int`로 선언돼 있다
   (`WGSM/budget_controller.py:128`). 통일 필요 — `str`로 맞추는 게 유력해 보이지만 미확정.
2. **candidate 개수가 Jitter cap 때문에 크게 줄어듦**: `provisional_seed_cap_per_group`(기본 10)
   때문에 H1+H2+H3 원본 합이 아무리 많아도 region당 seed는 최대 10개 + jitter 사본 몇 개로
   줄어든다. Region Score가 이 "이미 한 번 추려진 pool"을 보고 점수를 매기는 게 의도된 흐름인지
   확인 필요.
3. **`RegionCandidate`에 `group_id`/`metadata`가 없음**: Budget Controller diagnostic에서
   backfill point의 출처(어느 tier/어느 jitter seed)를 추적하려면 스키마 확장이 필요할 수 있음.
4. **이 조립 글루 코드를 어디에 둘지**: 별도 파일(`base_pool.py`)로 뺄지, `Region_score.py`의
   `build()` 안에서 "pool 조립 + score 부착"을 한번에 처리할지, 아니면 파이프라인을 실제로 돌리는
   runner 스크립트에만 인라인으로 둘지 — 아직 정해진 게 없다.

### 4.3 Seher_code/SAM_OED-main/SAM_box_proposal.py 통합 여부

공동연구자 Seher의 별도 코드베이스에 이 파이프라인을 끼워넣을지 논의했었다. 중요한 정정사항:
**uniform grid 방식을 완전히 대체하는 게 아니라, Budget Controller가 weighted/uniform 비율
(`BudgetConfig.uniform_fraction`)로 "조절"하는 것** — 그러니 uniform grid 로직 자체를 지울
필요는 없다 (사용자가 명시적으로 정정한 부분). 다만 **`SAM_box_proposal.py`가 공동연구자 소유
파일이라 직접 수정해도 되는지는 아직 확인되지 않았다** — 이 질문에 대한 답을 아직 못 받았음,
다음 세션에서 사용자에게 다시 물어볼 것.

---

## 5. 예상 남은 작업량

이전에 추정한 값: 남은 파이프라인(Region Score 구현, Budget Controller 실제 로직, SAM 연동,
Postprocess) 완성까지 **대략 5~7일** (지금까지의 진행 속도 기준). Base Pool 조립 문제와 Jitter
이슈 결정이 선행되어야 Region Score/Budget Controller 구현에 들어갈 수 있다.

---

## 6. 협업 스타일 / 반드시 지킬 규칙

- **코드부터 짜지 않는다.** 새 모듈은 항상 Q&A로 설계를 먼저 상의한 뒤에 구현한다 (H1/H2/H3/
  Jitter 전부 이 방식으로 진행됨).
- **불필요한 주석을 임의로 추가하거나 삭제하지 않는다.** (Jitter.py 작업 때 명시적으로 요청받은
  제약이지만, 일반 원칙으로 확장해서 지키는 게 안전하다.)
- **문제/이슈를 조용히 해결하지 말 것.** 발견 과정, 스스로 던진 의문, 검토한 선택지들을 전부
  README에 기록하고, 사용자가 명시적으로 결정하기 전까지는 미해결로 남겨둔다 (Jitter 이슈가 그
  예시).
- **git commit/push는 명시적으로 요청받았을 때만.** 커밋 시 특정 파일만 골라서 add (`-A` 금지),
  아직 확정 안 된 파일(예: 지난번의 Jitter.py)은 명시적으로 제외 요청이 있으면 반드시 지킨다.
- **README/보고서 업데이트도 명시적 요청 기반**으로 진행해왔다 (README 갱신, 논문형 보고서 작성
  등 전부 사용자가 먼저 요청함).

---

## 7. 더 자세한 내용이 필요하면 여기를 읽을 것

- `README.md` — 최상위 개요, 파이프라인 다이어그램 (영어)
- `WGSM/README.md` — 모듈별 상세 설명, 설계 원칙, 알려진 이슈 (한국어) — **4.1의 전체 기록이 여기 있음**
- `L-SWT Fusing Module/README.md` — SWT/정규화 구현 상세
- `REPORT FOLDER/BAW-SAM_Implementation_Report.md` — 모든 구현 모듈의 LaTeX 수식 유도 (논문 형식)
- `WGSM/*Visualization/` — 각 단계별 실제 이미지 검증 결과
- `git log` — 커밋 히스토리 (커밋 메시지가 "왜"를 담고 있음)
