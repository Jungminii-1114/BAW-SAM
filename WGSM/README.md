# WGSM Pipeline

Wavelet 응답(SWT) → threshold → morphology → connected component → cross-scale
association → sampling region → H1/H2/H3 candidate → jitter → region score →
budget controller 순으로 이어지는, SAM에 넣을 point prompt를 만들어내는 파이프라인.
("Budget-Aware WGSM"의 budget-aware 부분이 budget controller.)

## 파이프라인 순서 및 상태

| # | 단계 | 파일 | 상태 |
|---|---|---|---|
| 1 | SWT | `SWT.py` (`/mnt/nvme1/Jungmin/L-SWT Fusing Module/`) | ✅ 완료 |
| 2 | Normalization | `SWT.py` 내장 (`PercentileNormDiagnostic`) | ✅ 완료 |
| 3 | Morphology | `light_morphology.py` | ✅ 완료 |
| 4 | CC + Component Filter | `CC.py` | 🚧 CC 추출은 완료·검증됨, Filter(component cap/border-touch 정책)는 미구현 |
| 5 | Cross-scale Association | `conservative_crossScale_association.py` | 🚧 설계 중 (dataclass 위주로 진행, 실제 매칭 로직 미완성) |
| 6 | Sampling Region | `sampling_region.py` | ⬜ 빈 파일 |
| 7 | H1 candidate 생성 | `H1.py` | ⬜ 빈 파일 |
| 8 | H2 candidate 생성 | `H2.py` | ⬜ 빈 파일 |
| 9 | H3 candidate 생성 | `H3.py` | ⬜ 빈 파일 |
| 10 | Jitter | `Jitter.py` | ⬜ 빈 파일 |
| 11 | Region Score | `Region_score.py` | ⬜ 빈 파일 |
| 12 | Budget Controller | `budget_controller.py` | 🚧 설계(docstring, dataclass, 메서드 시그니처)만 완료, 전부 `pass` stub |
| 13 | Quality-Diversity 내부 선택 | `budget_controller.py`의 `_select_within_region` | ⬜ stub만 존재 |
| 14 | Uniform Branch | `budget_controller.py`의 `_build_uniform_branch` | ⬜ stub만 존재 |
| 15 | SAM | 없음 | ⬜ 시작 전 |
| 16 | Postprocess | 없음 | ⬜ 시작 전 |

시각화/디버그용 스크립트: `visualize_morphology.py`, `visualize_morphology_grid.py`,
`visualize_cc.py` (전부 `main()` 있는 드라이버 스크립트 — 핵심 모듈들은 `main()` 없이
Config/Builder 클래스만 노출하는 라이브러리 패턴).

## 단계별 핵심 설계 원칙

### 3. Morphology
- `NONE`, `ISOLATED_ONLY`, `CLOSING`, `ISOLATED_THEN_CLOSING`, `OPEN_THEN_CLOSE` 5개 모드를
  실제 이미지로 비교 실험함.
- **`CLOSING` 계열은 배경 텍스처 노이즈를 거대한 blob으로 병합**하고, **`OPEN_THEN_CLOSE`는
  실제 1px 신호를 대량 삭제**하는 문제를 확인함 (opening의 erosion이 1px 구조에 구조적으로 치명적).
- 결론: **`ISOLATED_ONLY`가 가장 안전**. 코드 주석에 "recommended"로 표시된
  `ISOLATED_THEN_CLOSING`/`OPEN_THEN_CLOSE`는 실측상 오히려 최악이었음 (주석 업데이트 필요할 수 있음).

### 4. CC (Connected Component)
- 레벨 하나 안에서만 동작. 다른 레벨은 전혀 모름.
- `validation_status`(ELIGIBLE/INVALID)는 **구조적 유효성만** 검사 (area==0, bbox 범위 밖,
  support/stats 불일치, finite response 없음). "작다/response 약하다"는 이유로 INVALID 처리하지 않음
  — 그 판단은 다음 단계들 몫.
- bbox는 `(x1, y1, x2, y2)` (xyxy)로 저장 (`_xywh_to_xyxy`로 변환).
- `compactness`(circularity)는 area가 작을수록(특히 <10px) 픽셀 양자화 때문에 신뢰도가 떨어짐
  (이론상 불가능한 값인 1.0 초과가 실측에서 나옴) — 작은 component 판단에 단독으로 쓰기 위험.

### 5. Cross-scale Association
- **입력**: `dict[int, CCLevelResult]` (레벨별로 독립적인 component 리스트, 서로 관계 정보 없음).
- **매칭 범위**: 인접 레벨(1-2, 2-3)만. 같은 레벨 내 fragment 재결합은 core 범위 밖.
- **2단계 그래프**: candidate(many-to-many, 느슨한 기준) → primary(conservative one-to-one,
  `use_mutual_best`로 승격). 별도 threshold 두 벌 대신 threshold 하나 + mutual-best 조건으로 처리.
- **출력**: G_k(그룹 — 인접 레벨 primary chain이 레벨을 가로질러 이어진 것) + group-to-group
  relation(parent-child/ambiguous, membership 확장 안 함) + 진단 통계.
- **제외 기준**: `integrity==VALID` AND `post-CC filtering 통과` AND `association_eligible`.
  정책적으로 제외된 건 `INVALID`가 아니라 `valid_but_filtered`로 구분.
- **원칙**: cross-scale match가 없다고 버리지 않음 (단일 레벨짜리 singleton G_k로 유지).
  association도 최종 signal/noise 확정을 하지 않음 — 그건 Region Score/Budget Controller 몫.
- Π_k^base(실제 픽셀 단위 영역)와 candidate sampling region(R_k)은 이 단계 책임이 아니라
  Sampling Region(6번) 몫.

### 12. Budget Controller
- 입력: region마다의 candidate pool + score. 출력: `total_budget` 개로 맞춘 최종 SAM query point.
- Weighted/Uniform 분리 → region별 quota 배분 → region 내부 선택(quality-diversity) →
  uniform branch → 전역 dedup/backfill 순서로 설계돼 있음 (문서만, 구현 없음).

## 알려진 이슈 / 다음에 다시 볼 것
- CC의 "Component Filter" 절반(component cap, border-touch 정책)이 아직 없음.
- Association의 실제 매칭 로직(`_make_association`)이 비어있고, 초안에 타입/로직 버그가 여러 개
  발견됐었음 (dataclass를 인스턴스 대신 클래스로 접근, tuple에 append, 정의 전 변수 참조 등).
- Threshold의 quantile을 단순히 올리면 노이즈가 줄어드는 대신 **오히려 실제 구조가 여러 조각으로
  쪼개져 component 수가 늘어나는** 역설을 확인함 — 노이즈 문제는 threshold 튜닝이 아니라
  association/scoring에서 풀어야 함.
- 파일 간 pairwise 비교(예: cross-scale IoU)는 벡터화 연산(`torchvision.ops.box_iou` 등)이면
  현재 규모(수천 개 component)에서 충분히 빠름 (2.4M쌍 기준 ~15ms) — 별도 spatial indexing 불필요.
