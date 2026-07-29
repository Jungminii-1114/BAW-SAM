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
| 4 | CC + Component Filter | `CC.py` | ✅ CC 추출 완료·검증됨. Filter(`ComponentFilterBuilder`: min_area/response 문턱 + component cap)도 구현·실 이미지 전/후 비교 검증됨. border-touch 정책은 `drop_border_touching` config만 존재, 기본 False로 비활성 |
| 5 | Cross-scale Association | `conservative_crossScale_association.py` | ✅ 완료 — candidate(many-to-many) → primary(mutual-best) 2단계 + union-find 그룹화 구현·`visualize_association.py`로 검증 |
| 6 | Sampling Region | `sampling_region.py` | ✅ 완료 — `GroupSupport`(member support를 union bbox 기준 전역 좌표로 병합), tight/medium/context `RegionBox`(margin 확장 + 이미지 경계 클리핑), representative/response-weight point 계산 구현 |
| 7 | H1 candidate 생성 | `H1.py` | ✅ 완료 — `ClosedSupportAnalyzer`(4-connectivity 배경 flood-fill로 진짜 닫힌 구멍만 판정) + distance-transform local maxima로 interior point 생성. 외부 리뷰로 eligibility 미사용 config·위상 폐쇄성 문제 발견·수정함(아래 "외부 리뷰로 발견된 정합성 문제" 참고) |
| 8 | H2 candidate 생성 | `H2.py` | ✅ 완료 — contour anchor 기반 q_plus/q_minus 대칭 boundary-offset point pair 생성. 경계 normal을 tangent 기반으로 재계산하도록 수정함(외부 리뷰) |
| 9 | H3 candidate 생성 | `H3.py` | ✅ 완료 — tight/medium/context grid(`nested_box`/`ring` 두 모드) + holistic representative point, 우선순위 기반 greedy dedup + tier cap 구현. provenance 덮어쓰기 버그 수정함(외부 리뷰) |
| 10 | Jitter | `Jitter.py` | ✅ 완료 — 가설별 최소 예약 + quality(+spacing) seed 선택, region 크기 비례 sigma로 결정론적 jitter 생성·dedup, optional 증강/clipping/metadata 보존까지 재설계함(외부 리뷰). 작은 region 무력화 이슈는 "E+"(명시적 skip)로 해결함(11절 참고) |
| 11 | Region Score | `Region_score.py` | ✅ 완료 — s_k = epsilon + 5개 정규화 feature 가중합. `Base Pool 조립`(`main_execution.build_region_candidate_pools`)에도 연결됨 |
| 12 | Budget Controller | `budget_controller.py` | 🚧 구현 중 — 절차 1/2(weighted-uniform 분리, region quota 배분)는 작성·리뷰 완료. 절차 3/4(quality-diversity 선택, uniform branch)는 작성 중(버그 다수 발견·일부 수정). 절차 5·`allocate()`는 아직 `pass`. **현재 SyntaxError로 파일 자체가 import 안 되는 상태**(12절 참고) |
| 13 | Quality-Diversity 내부 선택 | `budget_controller.py`의 `_select_within_region` | 🚧 작성 중 — greedy 알고리즘 구조는 리뷰 완료, 코드 자체엔 미완성 부분 남음 |
| 14 | Uniform Branch | `budget_controller.py`의 `_build_uniform_branch` | 🚧 작성 중 — 촘촘한 격자 생성까지는 있으나 already_selected 필터링/다운샘플/`FinalQuery` 변환 미완성 |
| 15 | SAM | 없음 | ⬜ 시작 전 |
| 16 | Postprocess | 없음 | ⬜ 시작 전 |

시각화/디버그용 스크립트: `visualize_morphology.py`, `visualize_morphology_grid.py`,
`visualize_cc.py`, `visualize_association.py`, `visualize_sampling_region.py` (전부 `main()`
있는 드라이버 스크립트 — 핵심 모듈들은 `main()` 없이 Config/Builder 클래스만 노출하는
라이브러리 패턴).

## Config 아키텍처

`config.py`(`/mnt/nvme1/Jungmin/`, WGSM 폴더 상위)가 전체 파이프라인의 중앙 config 소스다.
각 모듈(`light_morphology.py`, `CC.py`, `conservative_crossScale_association.py`,
`threshold.py`, `sampling_region.py`, `H1.py`, `H2.py`, `H3.py`)은 전부 다음 패턴을 쓴다:

```python
try:
    from config import XConfig
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    @dataclass
    class XConfig:
        ...  # config.py와 필드가 100% 동일한 fallback
```

`config.py`가 import path에 없어도(지금까지의 실제 실행 환경) fallback으로 정상 동작하고,
경로가 연결되면 중앙 config를 그대로 쓴다. **주의**: 한 번 grep으로 확인한 결과 `config.py`의
옛 스키마(특히 Morphology/ComponentFilter/Association/Threshold 4개)는 프로젝트 어디에서도
실제로 읽힌 적이 없었다(`WGSMConfig()` 자체도 생성된 적 없음) — 즉 "중앙 config가 진실이고
모듈이 거기 맞춰야 한다"가 아니라, **실제로 동작·검증된 모듈 스키마가 진실이고 `config.py`는
그걸 그대로 반영해야 하는 쪽**이었다. 새 모듈을 config와 연결할 때도 이 방향을 기본으로 삼는다.

## 모듈별 파일 설명

파이프라인 단계와 파일이 항상 1:1은 아니라서(예: `budget_controller.py` 하나가 12~14번 3단계를
전부 포함), 실제 `.py` 파일 기준으로 뭐가 들어있는지 정리한다.

### `threshold.py` (7번 후반 — Binarization)
- `ThresholdMethods`(enum): `ABSOLUTE`/`QUANTILE`/`OTSU`
- `ThresholdConfig`: 레벨별 `tau_by_level`/`quantile_by_level` dict + 공통 기본값
  (`default_tau`, `default_quantile`), `otsu_num_bins`, 결과가 너무 적거나 많이 뽑히면 경고할
  `warn_min_selected_ratio`/`warn_max_selected_ratio`
- `ThresholdBuilder`: `M_tilde_l`(SWT.py의 정규화된 response)을 받아 모드에 따라 `B_l`(binary
  support map)로 이진화. `ThresholdDiagnostic`으로 실제 threshold 값, foreground 비율, 정상/degenerate
  여부를 레벨마다 기록.

### `light_morphology.py` (8.1 — Morphology)
- `MorphologyMethods`(enum): `NONE`/`ISOLATED_ONLY`/`CLOSING`/`ISOLATED_THEN_CLOSING`/`OPEN_THEN_CLOSE`
  (`OPENING` 단독 모드는 주석 처리되어 없음 — erosion이 1px 신호를 지울 위험 때문)
- `MorphologyConfig`: `mode`, `kernel_shape`(cv2 상수), `kernel_size`, `isolated_min_area`
- `MorphologyBuilder`: `B_l` 위에서 선택된 mode로 노이즈 제거. 실측 결론(아래 "단계별 핵심 설계
  원칙" 참고)은 `ISOLATED_ONLY`가 가장 안전.

### `CC.py` (8.3 — Connected Component + Filter)
- `ValidationStatus`(enum): `ELIGIBLE`/`INVALID` — 구조적 유효성만 구분, signal/noise 판단 아님
- `ConnectedComponentConfig`/`ComponentFilterConfig`: 각각 CC8 추출 설정과 post-filter 설정
  (min area/response 문턱, `max_components_per_level` cap, `drop_border_touching`)
- `ComponentRecord`: component 하나의 전체 feature — `support`(bbox-local mask), `bbox`(전역
  xyxy), `contour`, geometric/response-weighted centroid, response 통계, `border_touch`,
  `compactness`, `validation_status`
- `ConnectedComponentBuilder`: `cv2.connectedComponentsWithStats(connectivity=8)`로 레벨 하나 안에서
  component를 뽑고 `ComponentRecord`로 feature화
- `ComponentFilterBuilder`: `ELIGIBLE` component 중 정책적으로 약한 것(area/response 문턱 미달,
  cap 초과)을 추가로 제외. `validation_status`는 건드리지 않음

### `conservative_crossScale_association.py` (9 — Cross-scale Association)
- `RelationType`(enum): `PRIMARY`/`PARENT_CHILD`/`AMBIGUOUS`
- `AssociationConfig`: IoU/centroid-distance/area-ratio 임계값, `score_weights`(iou/coverage/
  centroid/response 가중치), `use_mutual_best`, parent-child containment 임계값
- `CandiadateEdge`/`GroupChain`/`GroupRelation`: 각각 component 쌍 후보 edge, union-find로 묶인
  cross-scale 그룹, 그룹-그룹 간 관계
- `CrossScaleAssociationBuilder`: 인접 레벨(1-2, 2-3)만 매칭 → candidate(느슨한 기준) → primary
  (mutual-best 승격) → union-find로 그룹화 → 그룹 간 parent-child/ambiguous 관계 추출

### `sampling_region.py` (10 — Sampling Region)
- `RegionTier`(enum): `TIGHT`/`MEDIUM`/`CONTEXT`, `BoxXYXY`(frozen dataclass — 좌표 4개)
- `SamplingRegionConfig`: tier별 margin 비율, `min_margin_px`/`max_margin_px`
- `GroupSupport`: group의 member component support를 union bbox 기준 전역 좌표로 합친 실제
  pixel-level 지원 영역(Π_k^base) + area/response 통계
- `SamplingRegionRecord`: region 하나의 최종 산출물 — `base_support`, tight/medium/context
  `RegionBox`, `representative_point`/`response_weight_point`, parent/child/ambiguous group id
- `SamplingRegionBuilder`: association 결과의 각 group마다 `GroupSupport` 구성 → margin 확장 +
  이미지 경계 클리핑으로 3-tier `RegionBox` 생성 → 대표 좌표 계산

### `H1.py` / `H2.py` / `H3.py` (12/13/14 — Candidate 생성)
세 파일 다 `H{N}PointCandidate(x, y, quality, source_stage, region_id, group_id, metadata)`로
shape을 통일. 각 hypothesis의 세부 로직은 아래 "단계별 핵심 설계 원칙" 7-9절 참고.
- `H1.py`: `ClosedSupportAnalyzer` + `H1InteriorCandidateBuilder` — 닫힌(구멍 있는) support에서만
  distance-transform local maxima로 interior point 생성. "닫혀 있다"는 판정은 4-connectivity
  배경 flood-fill 기반(아래 "외부 리뷰로 발견된 정합성 문제" 참고)
- `H2.py`: `H2BoundaryOffsetCandidateBuilder` — contour anchor에서 대칭 q_plus/q_minus offset pair
- `H3.py`: `H3RegionGridCandidateBuilder` — tight/medium/context grid + holistic representative point

### `Jitter.py` (16 — 구현 완료)
`JitterBuilder` — H1+H2+H3 후보 중 가설(source_stage)별 최소 개수를 먼저 예약하고 남는 자리를
quality(+spacing)로 채워 `provisional_seed_cap_per_group`개까지 seed를 추린 뒤, region 크기에
비례한 `sigma_px`만큼 seed마다 결정론적으로(seed별 안정적 해시 시드) jitter 사본을 만들고(단,
`enabled=False`거나 region이 너무 작으면 이 증강만 건너뜀 — "E+", 아래 참고) 이미지 경계로
clip한 뒤 dedup. 원본 H1/H2/H3 metadata는 그대로 보존하고 `"jitter"` 키 아래에만 새 정보를
추가함. 세부 로직·수식은 "단계별 핵심 설계 원칙" 11절, 재설계 배경은 "외부 리뷰로 발견된 정합성
문제" 참고. **작은 region에서 jitter가 자기 자신의 dedup에 걸려 무력화되던 이슈는 명시적 skip
("E+")으로 해결함** (11절 하단).

### `Region_score.py` (17 — 구현 완료)
`RegionScoreBuilder` — region마다 `s_k = epsilon + w1*response_strength + w2*cross_scale_support
+ w3*capped_log_area + w4*closedness + w5*compactness`(기본 가중치 0.35/0.30/0.20/0.10/0.05,
합=1.0)를 계산. `closedness`/`compactness`는 원래 하나의 `closedness_or_compactness` feature로
설계돼 있었으나, 서로 다른 두 신호(진짜 위상적 구멍 vs 단순 모양 컴팩트함)를 하나의 가중치로
섞으면 안 된다고 판단해 분리함 — `response_mean`/`cross_scale_support`가 섞였던 것과 같은 함정.
`closedness`는 H1의 `H1RegionDiagnostic`(`interior_area`/`filled_area`)을 그대로 재사용해서
flood-fill을 중복 계산하지 않고, `interior_area==0`이면 자연히 0이 됨. `compactness`는
fallback이 아니라 모든 region에서 항상 독립적으로 계산(support_mask 외곽선 기반
4·π·area/perimeter², CC.py와 같은 정의). `RegionScoreResult.as_dict()`로
`budget_controller.RegionCandidatePool.score`에 바로 연결 가능. 세부 근거는 아래 "단계별 핵심
설계 원칙" 17절 참고.

### `budget_controller.py` (18/19 — 구현 중)
Weighted/Uniform 분리(`_split_weighted_uniform`) → largest-remainder 정수 배분
(`_largest_remainder`) → region별 quota 배분·capacity 상한·재분배(`_allocate_region_quotas`) →
region 내부 quality-diversity 선택(`_select_within_region`) → uniform branch 구성
(`_build_uniform_branch`) → 전역 dedup/backfill(`_global_dedup_and_backfill`) →
`allocate()`(전체 오케스트레이션). 절차 1/2는 작성 후 리뷰를 거쳐 여러 버그(캐스팅 실수, 0-division
미방어, `total_budget` 불변식 깨짐 등)를 찾아 수정함. 절차 3/4는 작성 중이며 아직 미완성 부분이
있고, **`_select_within_region` 안에 `함수(x) = ...` 형태로 대입하는 잘못된 줄이 남아있어 지금은
`budget_controller.py`를 import하는 순간 `SyntaxError`가 남** — 다음 세션에서 제일 먼저 고쳐야
할 것. 절차 5·`allocate()`는 아직 손 안 댐. 세부 설계는 아래 "단계별 핵심 설계 원칙" 12절 참고.

### 시각화 드라이버 (`visualize_*.py`)
`main()`이 있는 유일한 파일들. `visualize_morphology.py`/`visualize_morphology_grid.py`/
`visualize_cc.py`/`visualize_association.py`/`visualize_sampling_region.py` — 각 폴더의
`README.md`(예: `CC Visualization/README.md`)에 재생성 커맨드와 관찰 수치가 정리되어 있음.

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
- **group_id는 정렬된 순서로만 매김**: `_build_groups`가 component id `set`을 그냥 순회하면
  Python의 set 순회 순서가 `PYTHONHASHSEED`에 따라 프로세스마다 달라질 수 있어서, 같은 이미지도
  실행마다 `group_id`("G00000" 등)가 바뀔 수 있었다. Jitter의 crc32 seed key가
  `region_id|group_id|...`를 포함하므로 이게 흔들리면 crc32로 고정한 재현성이 무의미해진다 —
  component id를 정렬해서 union-find를 돌리고, 그룹도 내용(정렬된 member id 튜플)으로 정렬한 뒤
  인덱스를 매기도록 수정함 (외부 리뷰로 발견, 서로 다른 `PYTHONHASHSEED`로 두 번 실행해 결과를
  해시 비교해서 검증).
- **빈 레벨 가드**: 어느 레벨의 eligible component가 0개면 `torch.tensor([])`의 shape가
  `(0,)`(`(0,4)`가 아님)라 `box_iou`가 `IndexError`로 죽는다 (밋밋한 이미지·저레벨 degenerate·
  공격적인 threshold/filter 설정에서 실제로 발생 가능). 레벨 쌍 중 하나라도 비어있으면 그 쌍은
  skip하도록 가드를 추가함.

### 6. Sampling Region
- `ComponentRecord.support`는 bbox-local 좌표라, group으로 묶인 member들을 그대로 겹칠 수 없음
  (좌표 원점이 member마다 다름). member bbox들의 union bbox를 새 좌표계로 잡고, 각 member의
  `bbox` offset만큼 로컬 support를 그 위에 붙여 OR로 합친 게 `GroupSupport.support_mask`.
  전역 이미지 크기(H, W) 캔버스를 쓰지 않는 이유: group 실제 크기 대비 이미지 전체는 대부분
  빈 배경이라, per-group 전체 캔버스는 메모리·연산 낭비가 큼 (수백 배 차이).
- tight/medium/context 3개 `RegionBox`는 `base_support.bbox`를 margin만큼 확장 → 이미지 경계로
  클리핑해서 만듦. margin_px는 `margin_ratio * max(w, h)`를 `min_margin_px`/`max_margin_px`로
  clamp한 값.
- `representative_point`(area-weighted centroid)와 `response_weight_point`(response_sum-weighted
  centroid)는 group member들의 `geometric_centroid`/`response_weighted_centroid`를 각각
  area/response_sum으로 가중평균해서 계산 (H3의 holistic point가 이 값을 그대로 재사용).
- **`response_mean`은 area-weighted 평균으로 계산**: `area`는 member mask의 union(겹치는 픽셀은
  1번만 카운트)인데 예전엔 `response_sum`을 member별로 그냥 다 더해서, 겹치는 픽셀이 여러 레벨에
  걸쳐 여러 번 더해지는 문제가 있었다 — `response_mean`이 1을 넘을 수 있고 "response 강도"와
  "cross-scale 지속성"이 뒤섞였음. `RegionScoreConfig`가 이미 `weight_response_strength`/
  `weight_cross_scale_support`로 이 둘을 분리해뒀으므로, `response_mean`을 이미 [0,1]인 member별
  `response_mean`의 area 가중평균으로 바꿔서 항상 [0,1] 안에 있게 함 (외부 리뷰로 발견·수정).

### 7-9. H1 / H2 / H3 candidate 생성
- 세 모듈 다 `H{N}PointCandidate(x, y, quality, source_stage, region_id, group_id, metadata)`로
  shape을 통일 — 다운스트림(Jitter/Region Score)이 hypothesis 종류를 안 가리고 균일하게 다룰
  수 있어야 하기 때문. (H3에서 `source_stage`가 `score_stage`로 오타났던 적 있음, 수정됨.)
- **H1(interior)**: `ClosedSupportAnalyzer`가 배경(`~support`)을 4-connectivity로 flood-fill해서
  "canvas 경계와 이어지지 않는 배경 = 진짜 갇힌 구멍"을 찾고(foreground가 CC8=8-connectivity라
  배경은 4-connectivity로 봐야 Jordan curve 의미에서 일관됨), 그 구멍을 메운 걸 `interior_area`로
  판단. (예전엔 `findContours`+`drawContours(FILLED)`로 판단했는데, 픽셀 단위 컨투어 근사가 작은
  틈을 다리처럼 이어서 실제로 안 닫힌 구조를 닫힌 것처럼 채우는 false positive가 있었음 — "외부
  리뷰로 발견된 정합성 문제" 참고.) `require_closed_support=True`(기본)면 구멍이 없거나
  `min_interior_area_px`/`min_interior_max_distance_px`에 못 미치는 region은 H1을 skip하고
  H2/H3로 넘어감. 통과하면 distance transform의 local maxima를 interior point 후보로 쓰고,
  region bbox가 이미지 경계에 닿아 있으면(`border_touch`) `border_touch_penalty`만큼 quality를
  깎음.
- **H2(boundary offset)**: support의 외곽 contour를 따라 `anchor_min_spacing_px` 간격으로 anchor를
  뽑고, 각 anchor에서 local boundary normal 방향으로 `offset_px`만큼 뗀 q_plus/q_minus 대칭 쌍을
  만듦. normal은 이웃 contour 점으로 추정한 tangent를 90도 회전해서 만들고, support mask로
  안/밖을 확인해 바깥쪽이 `+` 방향이 되도록 정렬함 (예전엔 anchor-centroid 벡터를 normal로 썼는데,
  원형/볼록 대칭 물체에서만 실제 경계 normal과 비슷하고 오목/길쭉한 구조에서는 크게 어긋나는
  문제가 있었음 — "외부 리뷰로 발견된 정합성 문제" 참고). q_plus/q_minus는 기하학적 방향 표시일
  뿐 SAM positive/negative 라벨이 아님 — 둘 다 singleton positive로 SAM에 들어감.
- **H3(context grid + holistic)**: tight/medium/context 각 tier bbox에 `grid_spacing_*_px` 간격
  격자를 깔되, `sampling_mode="ring"`(기본)이면 한 단계 안쪽 tier가 이미 커버한 영역은 빼고
  바깥 테두리 띠만 채움(중복 방지). 여기에 `representative_point`/`response_weight_point`를
  holistic 후보로 추가. 합친 뒤 `min_candidate_spacing_px`보다 가까운 점은 greedy dedup으로
  제거하는데, **우선순위(holistic > tight > medium > context) 순서로 입력을 넣어야** dedup에서
  더 중요한 점이 먼저 자리를 차지함 (순서 반대로 하면 대표점이 근처 grid 점한테 밀려서 사라짐).
  이 우선순위를 기록하는 provenance dict도 `setdefault`로 넣어야 함 — 그냥 대입하면 좌표가 겹칠 때
  나중(낮은 우선순위) tier가 덮어써서 tier/quality가 잘못 매겨질 수 있었음(외부 리뷰로 발견·수정).

### 11. Jitter
- **동작**: region의 H1+H2+H3 후보 중, 실제로 존재하는 가설(source_stage)마다 quality 상위
  `min_seeds_per_hypothesis`개(기본 2)를 먼저 예약하고 남는 자리를 quality(+`seed_selection_mode`
  에 따라 spacing 고려)로 채워 `provisional_seed_cap_per_group`개(기본 10)까지 seed를 확정 →
  `sigma_px = clamp(sigma_scale_factor * diagonal(base_support.bbox), sigma_min_px,
  sigma_max_px)`로 region 크기에 비례한 흔들림 폭 계산 → `enabled=True`일 때만 seed마다
  `zlib.crc32`로 만든 안정적 해시를 시드로 쓰는 독립 RNG(`np.random.default_rng((random_seed,
  seed_hash))`)로 `jitter_count_per_seed`개의 정규분포 오프셋을 생성하고 이미지 경계로 clip →
  원본 seed가 사본보다 먼저 오도록 순서를 유지한 채 결합 → `local_dedup_radius_px`로 greedy dedup.
  최종 candidate의 metadata는 원본 H1/H2/H3 metadata를 그대로 물려받고 `"jitter"` 키 아래에만
  이 단계 정보(`seed_id`/`is_seed`/`jitter_index`/`sigma_px`)를 추가함.
- **가설별 최소 예약이 필요한 이유**: H1(distance-transform 연속값)/H2(centroid 대비 radial
  ratio)/H3(tier별 고정 상수 0.3/0.5/0.8/1.0)는 quality 스케일이 서로 달라서, quality 하나로만
  top-K를 뽑으면 스케일이 구조적으로 낮은 가설이 통째로 밀려날 수 있음 — 모든 가설에 같은 예산을
  주자는 게 아니라 스케일 차이만으로 사라지지 않게 하자는 것 (외부 리뷰로 발견, 실측으로 효과
  확인 — "외부 리뷰로 발견된 정합성 문제" 참고).
- `enabled=False`는 jitter 증강(흔들기)만 끄고, seed 선택+dedup은 그대로 수행함 — "Optional
  Bounded Jitter"의 optional이 provisional seed pool 전체를 가리키는 게 아니기 때문
  (예전엔 `enabled=False`가 pool 전체를 비웠음, 외부 리뷰로 발견·수정).
- 파이썬 내장 `hash()` 대신 `zlib.crc32`를 쓴 이유: `hash()`는 문자열에 대해 프로세스마다 값이
  달라지는 해시 무작위화(`PYTHONHASHSEED`)가 적용되어, 같은 코드를 다른 실행에서 돌리면 "결정론적"이라는
  이름이 무색하게 다른 jitter 결과가 나올 수 있음. 같은 이유로 seed 식별자도 `id(seed)`(CPython
  메모리 주소, 프로세스마다 바뀜) 대신 `region_id|group_id|source_stage|x|y` 기반 안정적 문자열
  키를 씀.

**해결된 이슈 — 작은 region에서 jitter가 dedup에 의해 무력화됨 ("E+" 채택)**

- **발견 경위**: `Jitter.py` 구현 완료 후 mock 데이터로 `build()`를 실제로 돌려 검증하는 과정에서,
  `jittered_count=4`(seed 2개 × jitter 2개)인데 `deduped_count=4` — 즉 **새로 만든 jitter 사본이
  전부 dedup으로 제거되고 원본 seed만 남는** 현상을 발견함.
- **원인 (수식)**: jitter 오프셋 $(dx,dy) \sim \mathcal{N}(0,\sigma^2)$일 때, 그 점이 반경 $R$(=
  `local_dedup_radius_px`) 안에 들어와 제거될 확률은 Rayleigh 분포로:
  $$P(r < R) = 1 - e^{-R^2 / 2\sigma^2}$$
  - 큰 region(대각선 200px → $\sigma \approx 8$px, $R=3$px 기본값): $P \approx 6.8\%$ → 93%는
    생존, 문제 없음.
  - 작은 region(`sigma_min_px`=1.0px 바닥에 눌린 경우, $R=3$px): $P(r<3) = 1-e^{-4.5} \approx
    98.9\%$ → 거의 전부 제거됨.
  - `REPORT FOLDER/sampling_region_report.html`에서 확인한 실제 데이터의 **median area가 4px**라,
    이 "작은 region" 케이스가 우리 데이터에서 오히려 다수파임 — 드문 edge case가 아니라 실전에서
    자주 부딪히는 문제.
- **재해석 질문 (아직 결론 안 남)**: "4px짜리 물체를 3px씩이나 흔드는 게 애초에 의미가 있는가?"
  대각선이 2.8px인 물체에 sigma가 3px에 가까우면, jitter가 오히려 물체 밖(배경)으로 튕겨나갈
  위험이 더 크다. 즉 "작은 물체에서 jitter가 사라지는 것"이 버그가 아니라 **물체 크기 대비 합리적인
  동작일 수도 있다**는 반론이 있음 — 이 해석에 따라 아래 선택지의 무게가 달라짐.
- **검토한 선택지**:
  - **A. `sigma_min_px`를 dedup 반경보다 확실히 크게 올림** (예: $\sigma_{\min} \ge 2R$). 코드
    변경 없이 config 값만 조정. 단점: 작은 물체가 그만큼 더 쉽게 물체 밖으로 튕겨나감 — 문제를
    없애는 게 아니라 다른 문제로 옮기는 것에 가까움.
  - **B. 같은 seed 출신 사본끼리는 dedup을 면제**(다른 seed와 충돌할 때만 제거). 근본 원인을 직접
    겨냥한 가장 "정확한" 해법. 단점: `_dedupe_points`가 지금은 좌표만 보는 순수 함수인데, 어느
    점이 어느 seed 소속인지 같이 알아야 해서 시그니처/구현 비용이 제일 큼 (H3와 공유하던 단순
    구현을 못 씀).
  - **C. dedup 반경을 `sigma_px`에 연동** (`effective_radius = min(local_dedup_radius_px, sigma_px
    * k)`). Region마다 자동으로 조정되어 사람이 매번 재튜닝할 필요 없음. 단점:
    `local_dedup_radius_px`의 원래 의미("이보다 가까우면 무조건 제거하는 절대 하한")가 상황별로
    달라지는 상대적 개념으로 바뀜.
  - **D. Config validation으로 `sigma_min_px > local_dedup_radius_px`를 강제**. 완전한 해결은
    아님(그 경계에서도 위 수식대로 39% 정도는 여전히 제거됨) — 다만 구조적으로 jitter를 전면
    무력화시키는 명백한 설정 실수만이라도 생성자 단계에서 차단. 구현 제일 쉬움.
  - **E. 그냥 둔다** — 위 재해석 질문을 그대로 받아들여서, 작은 region에서 jitter가 사실상 no-op이
    되는 걸 "물체 크기 대비 합리적인 동작"으로 문서화하고 끝냄. 코드 변경 없음.
  - 잠정 의견은 D+E 조합(명백한 설정 실수만 막고 나머지는 자연스러운 동작으로 수용)이었으나,
    2차 외부 리뷰에서 이 조합 자체의 문제가 지적됨(아래).

- **2차 외부 리뷰로 드러난 추가 문제 3가지**:
  1. **D와 E는 서로 모순됨** — E는 "작은 region에서 jitter가 no-op이 되는 게 합리적"이라고
     인정하는 건데, D는 그 상황(`sigma_min_px`가 dedup 반경보다 작은 것)을 config validation으로
     막아버려서 사실상 A 방향(작은 물체를 더 멀리 흔들도록 강제)으로 밀어버림.
  2. **현재 E는 사실 깨끗한 no-op이 아니다** — dedup은 "이미 있는 점과 가까우면 제거"하는
     방식이라, 살아남는 jitter 사본은 정의상 seed에서 `local_dedup_radius_px`보다 **멀리 튄
     확률분포의 꼬리(outlier)**뿐이다. 즉 작은 region에서 지금 벌어지는 일은 "jitter를 안 한다"가
     아니라 "대부분 제거되지만 가끔 제일 위험한(=물체 밖으로 나갔을 가능성이 큰) 사본만 살아남는다"에
     가깝다.
  3. **B/C는 Jitter 내부만 고쳐도 Budget Controller의 global dedup(`global_dedup_radius_px`,
     기본값도 우연히 3px로 동일)에서 다시 제거될 수 있어 효과가 무의미해질 수 있다** — local
     dedup만 보고 A~E를 검토했는데, 실제 최종 결과는 Jitter 이후 Budget Controller가 한 번 더
     거르는 global dedup까지 통과해야 확정되므로, Jitter 내부 로직만으로는 문제를 완전히 못
     풀 수 있음.

- **채택한 해법 — "E+" (확률적 dedup에 맡기지 말고 명시적으로 skip)**: 작은 region에서 jitter가
  우연히 위험한 outlier만 살아남게 두는 대신, `region_diagonal <= min_diagonal_dedup_multiple *
  local_dedup_radius_px`(기본 배수 2.0, provisional)면 그 region은 jitter 증강 자체를 아예
  건너뛴다(seed는 그대로 통과). `JitterConfig.min_diagonal_dedup_multiple`을 추가하고,
  `JitterRegionDiagnostic`에 `augmentation_skipped_reason`(`None`/`"jitter_disabled"`/
  `"region_too_small_for_jitter"`) 필드를 추가해서 원인을 구분해 남김. 이 김에 origin dict의
  provenance도 `setdefault`로 고침(H3에서 고쳤던 것과 같은 종류의 좌표 충돌 버그가 Jitter에도
  남아있었음 — 좌표가 겹치면 dedup 생존 우선순위(먼저 온 것)와 metadata(나중에 쓴 것)가 어긋날
  수 있었음).
  - **실측 검증** (`000000000139.jpg`, region 503개): `region_too_small_for_jitter`로 명시적
    skip된 region 221개, 정상적으로 흔든 region 282개. "너무 작다고 skip됐는데 jitter가 실제로
    생성된" 모순 케이스는 0개.
  - `min_diagonal_dedup_multiple=2.0`은 여전히 provisional — 여러 이미지의 실제 diagonal 분포를
    다시 집계해서 재조정할 여지가 있음 (아직 안 함, "median area=4px" 근거였던 기존 리포트가
    이미지 한 장짜리 분석이라는 지적도 있었음).

### 17. Region Score
- **4개가 아니라 5개 feature**: `s_k = epsilon + w1*response_strength + w2*cross_scale_support
  + w3*capped_log_area + w4*closedness + w5*compactness`. 원래 `config.py`엔
  `weight_closedness_or_compactness` 하나로 설계돼 있었는데, 이 둘을 하나로 묶으면 "H1이 찾은
  진짜 위상적 구멍"과 "그냥 모양이 둥글둥글한 정도"라는 서로 다른 근거를 같은 가중치로 섞게 됨
  — 그래서 `weight_closedness`(기본 0.10)/`weight_compactness`(기본 0.05)로 분리함.
  `compactness`가 `closedness`보다 가중치가 낮은 이유: CC.py가 이미 경고한 대로 작은 영역에서
  픽셀 양자화 때문에 이론상 불가능한 1.0 초과 값이 나올 수 있어(노이즈가 있는 신호), 위상적으로
  엄밀한 `closedness`보다 덜 믿기로 함.
- **`closedness`는 H1과 계산을 공유**: H1의 `H1RegionDiagnostic`이 이미 flood-fill로 계산해둔
  `interior_area`/`filled_area`를 그대로 받아서 `interior_area/filled_area`로 씀. H1이 닫힌
  구조를 못 찾은 region(`interior_area==0`, 또는 H1이 비활성화라 diagnostic 자체가 없는 경우)은
  공식 자체가 자연히 0이 되어 별도 분기가 필요 없음.
- **`compactness`는 fallback이 아니라 항상 계산**: closedness가 0이어도 compactness는
  독립적으로(support_mask 외곽선 기반) 항상 계산됨 — "있으면 A 없으면 B로 대체"가 아니라 둘 다
  자기 가중치를 갖고 항상 기여하는 구조. 실측(`000000000139.jpg`, 503 region)으로 확인:
  `closedness>0`인 region 61개(H1이 어떤 형태로든 구멍을 찾은 곳), `compactness>0`인 region은
  503개 전부.
- **`cross_scale_support`가 s_k를 가장 크게 가른다**: singleton region(437/503, 레벨 1개)은 이
  항이 무조건 0이라 s_k가 좁은 구간(실측 mean 0.225, std 0.048)에 몰리고, multilevel region
  (66/503)은 이 항이 0.5~1.0이라 s_k가 훨씬 높고 넓게 퍼짐(mean 0.463, std 0.108). 시각화
  컬러맵이 이 다수(singleton)를 다 "보라색"으로 뭉뚱그려 보여주는 것도 이 실제 분포 차이 때문
  — 컬러맵 착시일 뿐 점수 계산 자체의 문제는 아님을 확인함.
- **`RegionScoreBuilder.build()`는 `Region_score.py`가 아니라 호출부가 `H1Result.diagnostics`를
  넘겨줘야 함** — `RegionScoreConfig`가 H1의 내부 스키마를 몰라도 되게, 그리고 flood-fill을
  중복 계산 안 하게 하려는 의도적 설계.

### 12. Budget Controller
- 입력: region마다의 candidate pool + score. 출력: `total_budget` 개로 맞춘 최종 SAM query point.
- Weighted/Uniform 분리 → region별 quota 배분 → region 내부 선택(quality-diversity) →
  uniform branch → 전역 dedup/backfill 순서로 설계돼 있음.
- **지금까지 작성/리뷰된 내용**:
  - `_split_weighted_uniform`: `total_budget` 파라미터를 안 쓰고 `self.budget_config.total_budget`을
    쓰던 것, `min_uniform_reserve` 보정 시 `weighted_budget`을 안 깎아서 총합이 `total_budget`을
    넘던 것을 수정함.
  - `_largest_remainder`: `self` 누락(정적 메서드로 처리해야 함), `list(s)`(float를 list로
    변환하려다 에러)를 `math.floor(s)`로 수정, `s_k` 합이 0일 때 균등 분배 fallback 추가.
  - `_allocate_region_quotas`: region별 `capacity_cap`(=`len(pool.candidates)`)과
    `config_cap`(=`max_quota_per_region`)을 `RegionCandidatePool` 클래스 자체가 아니라
    인스턴스별로 구하도록 수정. 상한에 걸린 region은 다음 라운드에서 빠지고, 남은 예산을 s_k
    비례로 재분배하는 라운드 루프로 구현함.
  - `_select_within_region`/`_build_uniform_branch`: 알고리즘 구조(quality-diversity greedy
    선택, dense lattice → already_selected 필터 → downsample)는 리뷰 완료했으나 코드 자체는
    아직 미완성(오타·미완성 대입문이 남아있어 `SyntaxError` 발생 중).
- **`RegionCandidatePool`에 `region_diagonal: float` 필드를 추가함** — `_select_within_region`의
  diversity 계산(`min(선택된 점들과의 거리) / region_diagonal`)에 region 크기가 필요한데,
  `RegionCandidatePool` 자체엔 원래 기하 정보가 없었음. `SamplingRegionRecord`를
  `_select_within_region`이 직접 받게 시그니처를 넓히는 대신(Budget Controller의 공개 입력 계약이
  넓어짐), `main_execution.build_region_candidate_pools()`가 이미 `SamplingRegionRecord`에
  접근 가능하므로 거기서 미리 계산해 채워 넣는 쪽을 택함.

#### `Hybrid-TopKRegion` (M=None 기본 동작의 정식 이름)

`_allocate_region_quotas`는 region score(`s_k`) 비례로 largest-remainder method를 써서
정수 quota를 배분한다. 그런데 region 개수(수백~천여 개)가 `weighted_budget`(기본
`total_budget * (1-uniform_fraction)` = 64)보다 훨씬 많으면, 이 배분은 사실상 **상위
64개 region에게 quota=1씩, 나머지 전부에게 quota=0**을 주는 것과 같아진다 (실측:
`region_quota` 히스토그램이 항상 정확히 `{0: N-64, 1: 64}` 모양). 즉 의도한 "Quality-
Diversity 다중 선택"이 아니라, 사실상 **"region score 상위 64개 region에서 각각 대표
후보 1개씩" 뽑는 정책**으로 degenerate된다. 이 정책을 `Hybrid-TopKRegion`이라고 부르고,
`BudgetConfig.max_active_regions=None`(기본값)일 때의 동작으로 명시한다.

```text
M=None is treated as Hybrid-TopKRegion:
with hundreds of regions and weighted_budget=64,
largest-remainder allocation degenerates into a {0,1} quota regime.
Thus the weighted branch behaves like selecting one candidate from each of
the top-scored regions, rather than performing full multi-point
Quality-Diversity selection within regions.
```

`BudgetConfig.max_active_regions`(M)를 `M < weighted_budget`으로 명시적으로 주면,
largest-remainder 배분 전에 score 상위 M개 region으로 active 후보를 미리 제한한다
(`_allocate_region_quotas`, `(-score, region_id)` 결정론적 tie-break). 그러면 각
region이 평균 `weighted_budget/M`개(M이 작을수록 여러 개)를 받게 되고, 그래야 QD의
diversity 항이 quota>=2인 region에서 실제로 작동한다. 기본값은 `None`(기존 동작 보존).

#### `stage_quality_normalization` (H1/H2/H3 quality 스케일 불일치 보정)

H1(distance-transform 연속값)/H2(centroid 대비 radial ratio)/H3(tier별 고정 상수
0.3/0.5/0.8/1.0)는 quality 스케일이 서로 달라서, `RAW`(기본값, 절대 quality를 그대로
비교)로 두면 절대값이 큰 H3가 weighted 선택의 상당 부분을 차지한다(실측 60~73%).
`QualityDiversityConfig.stage_quality_normalization`으로 이 문제를 다루는 세 가지
모드를 뒀다:

```text
StageQualityNormalization.RAW: H1/H2/H3 quality를 그대로 비교 (기본값).

StageQualityNormalization.RANK_PERCENTILE: 같은 source_stage 안에서만 quality를
내림차순 rank로 매겨 [0,1] percentile로 재매핑한다. n==1이면 1.0(그 stage의 유일한
후보를 죽이지 않음). 동점(quality가 정확히 같은) 후보는 average rank를 공유하도록
구현됐다 -- 초기 구현은 enumerate 순번을 그대로 써서, Jitter copy(원본 seed의 quality를
그대로 물려받아 항상 동점)와 H3의 tier-상수 동점 그룹이 리스트 순서 때문에 인위적으로
차별받는 버그가 있었다 (budget-controller-rank-percentile-tiefix 태그에서 수정, 아래
"validated 결과" 참고).

StageQualityNormalization.RANK_SHRINKAGE: RANK_PERCENTILE의 sparse-stage 보호를
완화하려 한 시도. confidence=n/(n+tau)가 stage 정체성이 아니라 region-local 후보 개수(n)
에만 반응하는 바람에 raw~rank_percentile 사이의 안전한 중간값이 아니라 이미지마다
불안정한 결과를 냈다 (일부 이미지에서는 오히려 raw보다 H3 dominance가 심해짐). tau
추가 튜닝 없이 실패 사례로 문서화하고 주요 비교에서 제외했다 (`WGSM/EXPERIMENT_LOG.md`
참고).
```

tie-break 버그 수정 후 재검증된 결과(5개 캐노니컬 이미지 평균, `WGSM/EXPERIMENT_LOG.md`에
전체 표): `RANK_PERCENTILE`은 quota=1 regime(`M=None`)에서는 H3 dominance를 거의
못 줄인다(47.6/64, raw 44.2/64와 비슷) — stage normalization만으로는 quota=1의 구조적
한계(한 region에서 후보 1개만 뽑으면 결국 그 region의 최고 순위 후보만 남는다)를 못
넘는다는 뜻이다. `max_active_regions`로 quota>=2 regime을 만들면(`M=32`: 35.8/64,
`M=24`: 33.2/64) 그제서야 뚜렷하게 낮아진다. 반면 H2는 모든 M에서 raw 대비 크게
높아지는데(6.2~19.0 vs raw 2.6~3.2), 이는 H2의 per-region 후보 수가 원래 적어서
rank 1등을 쉽게 차지하는 "sparse-stage bonus"로 추정되며 아직 해소되지 않은 별도
이슈다.

이 두 축(`max_active_regions`, `stage_quality_normalization`) 및 `uniform_fraction`을
조합한 7개 대표 variant(`UniformOnly-128`, `WeightedOnly-128-raw`,
`Hybrid-MNone/M32/M24-raw`, `Hybrid-M32/M24/MNone-rank_percentile`) 각각의 의미/역할/
해석은 `WGSM/VARIANTS.md`에 정리했다. snapshot 단계 비교 결과 수치와 재현 명령어는
`WGSM/EXPERIMENT_LOG.md`, 시각화 산출물은 `WGSM/Budget Controller Visualization/<M>_<norm>[_<u>]/`에
있다.

## 외부 리뷰로 발견된 정합성 문제 10건 — 재검증 결과

H1/H2/H3/Jitter/Association/Sampling Region 코드 전체를 놓고 외부 리뷰를 받아 10개 문제(위
각 절에 기록된 것들)를 확인하고 전부 수정했다. Base Pool/Region Score로 넘어가기 전에 먼저 처리한
이유: 이 중 다수가 Region Score가 그대로 가져다 쓸 feature(`response_mean`, `group_id` 안정성 등)
나 Jitter가 넘기는 pool 자체에 영향을 주기 때문에, 나중에 발견했으면 위에서 또 고쳐야 했다.

실제 이미지 5장(`000000000139/285/632/724/776.jpg`)으로 전체 파이프라인을 다시 돌려서 재검증함:
- **H1 후보가 크게 줄었다** (`000000000139.jpg` 기준 415→218개, eligible region 503개 중 26개).
  skip 사유 대부분(442/477)이 `no_filled_interior` — 예전 contour-fill 방식이 실제로는 안 닫힌
  구조까지 "닫힌 것처럼" 채워서 생긴 false positive가 걸러진 것으로 판단됨. 시각화로 봐도 남은
  H1 점들은 액자처럼 실제로 닫힌 구조에만 찍힘.
- **가설별 최소 예약(Jitter)의 효과가 숫자로 확인됨**: 이 수정 전후로 5개 이미지에 대해 seed 선택
  실험을 다시 돌려보니, capped region 전체에서 H2의 최종 대표 개수가 3341→6565로 거의 2배 늘고
  H3는 8759→8065로 줄었음 — "H3의 고정 quality 상수(0.8/1.0)가 H2를 top-K에서 밀어내던 문제"가
  실측으로 완화됐음을 확인.
- **`seed_selection_mode=quality_spaced`는 이 수정 이후에도 여전히 우세**: coverage(4x4 grid 기준)
  0.442→0.458, region별 승패 329:49(나머지는 동률) — 가설별 최소 예약 + `quality_spaced`를 같이
  쓰는 걸 기본으로 삼기로 함.
- **group_id 결정론성**: 서로 다른 `PYTHONHASHSEED`로 프로세스를 두 번 띄워 group_id + member 구성을
  해시 비교 — 완전히 동일함을 확인.
- **region/group 개수 자체는 그대로**(예: 503개 region, singleton 437/multilevel 66) — 이번
  수정들이 region 구조는 안 건드리고 그 안의 계산 로직만 고쳤다는 것도 확인함.
- clip/metadata 보존/`enabled=False` 동작/region_id 타입 등은 스모크 테스트 스크립트로 assertion
  검증함 (좌표가 항상 이미지 범위 안, `metadata["jitter"]["seed_id"]`가 문자열, 원본 H1/H2/H3
  metadata 키가 살아있음, `enabled=False`에서도 pool이 안 비고 전부 `is_seed=True`).

## 알려진 이슈 / 다음에 다시 볼 것
- Threshold의 quantile을 단순히 올리면 노이즈가 줄어드는 대신 **오히려 실제 구조가 여러 조각으로
  쪼개져 component 수가 늘어나는** 역설을 확인함 — 노이즈 문제는 threshold 튜닝이 아니라
  association/scoring에서 풀어야 함.
- 파일 간 pairwise 비교(예: cross-scale IoU)는 벡터화 연산(`torchvision.ops.box_iou` 등)이면
  현재 규모(수천 개 component)에서 충분히 빠름 (2.4M쌍 기준 ~15ms) — 별도 spatial indexing 불필요.
- ~~`H3.py`의 `_validate_config`에서 `grid_spacing_medium_px`만 `< 0`(0 허용)이고 tight/context는
  `<= 0`(0 거부)~~ — 수정함, 셋 다 `<= 0`으로 통일.
- ~~`Jitter.py`: 작은 region에서 jitter 사본이 dedup에 의해 무력화되는 이슈~~ — "E+"로 해결함
  (11절 하단 참고).
- **`budget_controller.py`가 지금 `SyntaxError`로 import 자체가 안 됨** — `_select_within_region`
  안에 `함수(x) = ...` 형태로 대입하는 잘못된 줄이 남아있음. 다음 세션에서 제일 먼저 고쳐야 함
  (12절 참고).
- **2차 외부 리뷰에서 합의된, 아직 미구현인 계획들**:
  - `main_execution.py`는 기존 uniform-grid baseline으로 동결하고, 새 파이프라인은 별도
    `run_baw_sam.py`에서 SWT→Postprocess까지 전체 실행 (`build_region_candidate_pools()`도
    거기로 옮기는 게 자연스러움 — 지금은 동결 예정인 `main_execution.py`에 있음).
  - `Seher_code/SAM_OED-main`과는 소스 병합이 아니라 **COCO proposal JSON을 통한 artifact-level
    연동**으로 결정 — 그 코드베이스를 직접 수정할 필요 자체가 없어져서, 지금까지 미확인이었던
    "그 파일을 고쳐도 되는가" 질문이 자연스럽게 해소됨.
  - SAM 연동 시 여러 점을 "독립적인 singleton prompt들"로 보내는지 "하나의 물체를 가리키는 다중
    힌트"로 보내는지가 SAM API 사용법에 따라 갈릴 수 있어, 실제 구현 전 2-point smoke test로
    먼저 확인 필요.
  - 평가는 AP가 아니라 고정 budget에서의 class-agnostic mask AR(Recall@[.5:.95] 평균)을 primary
    metric으로 — LVIS가 exhaustive annotation이 아니라서 proposal 방식엔 recall 중심 평가가 더
    적합하다는 근거. `points_stride=64`(실제로는 축당 64개, 4096 prompts)와 `total_budget=128`을
    그대로 비교하면 안 되고 실제 SAM decoder query 수 기준으로 맞춰야 함.
- 다음 작업 대상: `budget_controller.py`의 SyntaxError부터 고치고, 절차 3(`_select_within_region`)
  /4(`_build_uniform_branch`)/5(`_global_dedup_and_backfill`)/`allocate()` 순으로 마저 구현.
