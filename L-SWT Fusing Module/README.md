# L-SWT Fusing Module

Budget-Aware WGSM 파이프라인의 1~2단계(SWT + Normalization)를 담당하는 모듈. 입력 이미지 한 장에서
레벨별 wavelet response map을 만들고, 레벨마다 독립적으로 [0, 1] 정규화까지 끝낸 상태로
`WGSM/`의 threshold/morphology 단계에 넘겨준다.

## 파일

- `SWT.py` — 이 모듈의 전부. `main()`이나 CLI 없이 `SWT_generator` 클래스 하나만 노출하는
  라이브러리 패턴 (`WGSM/`의 Config/Builder 파일들과 동일한 스타일).

## `SWT.py` 안의 구성 요소

### `SWT_generator`
생성자 인자:
- `img_path: str` — 읽을 이미지 경로 (grayscale로 읽음, `cv2.IMREAD_GRAYSCALE`)
- `wavelet: str = 'haar'` — `pywt`에 넘기는 wavelet family
- `level: int = 3` — SWT 레벨 수
- `low_percentile/high_percentile: float = 1.0/99.0` — 정규화에 쓸 percentile 구간
- `normalizatoin_e: float = 1e-8` — 정규화 분모에 더하는 epsilon (0-division 방지). 인자명 자체에
  오타가 있음 (`normalizatoin_e`) — 내부적으로는 `self.normalization_e`로 바르게 저장되지만,
  **호출부에서 keyword argument로 넘길 때는 오타난 이름(`normalizatoin_e=`)을 그대로 써야 함**.
- `flat_span_threshold: float = 1e-6` — percentile span(=p_high - p_low)이 이보다 작으면 "거의
  평평한 response"로 보고 그 레벨 전체를 0으로 만듦. 이 검사가 없으면 아주 미세한 차이도
  [0,1]로 확대 정규화되면서 노이즈가 강한 구조처럼 보일 위험이 있음.

핵심 메서드:
- **`generate() -> dict[int, WaveletLevelData]`**: 파이프라인의 실제 진입점.
  1. 이미지를 grayscale로 읽고 `[0, 1]`로 스케일 (`/255.0`).
  2. `pywt.swt2`는 undecimated wavelet transform이라 `H, W`가 `2^level`의 배수여야 함 —
     `cv2.copyMakeBorder(..., borderType=cv2.BORDER_REFLECT)`로 아래/오른쪽에 반사 패딩.
  3. `pywt.swt2(img_padded, wavelet, level=self.level)`로 레벨별 `(cH, cV, cD)` detail
     coefficient를 뽑고, 원본 크기로 다시 크롭 (`[:h, :w]`).
  4. 레벨마다 `M_l = |cH| + |cV| + |cD|`(response map)를 계산.
  5. `_percentile_normalize`로 레벨마다 **독립적으로** `[0, 1]` 정규화 (`M̃_l`).
  6. `WaveletLevelData`로 레벨별로 묶어서, **`{1: ..., 2: ..., 3: ...}` 형태의 dict로 반환** —
     `M_1/M_2/M_3`을 하나의 map으로 합치지 않는다는 게 중요한 설계 계약. `WGSM/CC.py`의
     "레벨 하나 안에서만 동작, 레벨을 가로지르는 비교는 이 파일의 책임이 아니다"는 원칙이
     여기서부터 시작됨.
  - **레벨 인덱스 매핑 주의**: `pywt.swt2`가 반환하는 coefficient 리스트의 `coefficient_index`
    (0부터 시작, 가장 거친/coarse 레벨이 먼저 옴)를 `level_id = self.level - coefficient_index`로
    뒤집어서 사람이 읽는 레벨 번호(1=가장 미세한 구조, `level`=가장 거친 구조)로 바꿔줌. `pywt`
    라이브러리 자체의 순서 규칙에 의존하는 부분이라, `pywt` 버전이 바뀌면 이 매핑도 재검증 필요.

- **`_percentile_normalize(response, level) -> (sanitized_response, normalized_response, diagnostic)`**:
  1. `np.isfinite`로 NaN/Inf 픽셀을 걸러내고 개수를 기록. **전부** 비유한값이면 그 레벨은
     즉시 all-zero로 degenerate 처리.
  2. 유한한 값들만으로 `low_percentile`/`high_percentile` 지점의 실제 값(`p_low`, `p_high`)을 계산.
  3. NaN/Inf였던 픽셀은 `p_low`로 대체(`sanitized_response`) — 정규화 후 자동으로 0이 됨.
  4. `percentile_span = p_high - p_low`가 `max(normalization_e, flat_span_threshold)`보다 작으면
     "거의 평평함"으로 보고 all-zero + degenerate 처리.
  5. 그 외의 정상 케이스는 `(sanitized - p_low) / (span + epsilon)`으로 정규화 후 `[0,1]`로 clip.
  - 모든 경로에서 `PercentileNormDiagnostic`을 같이 반환 — "response map이 왜 0으로 나왔는지"를
    사후에 추적할 수 있게 함 (CC.py 등 다른 모듈들의 diagnostic 패턴과 일관).

### `WaveletLevelData` (dataclass)
레벨 하나의 전체 산출물을 담는 그릇:
- `level: int`
- `cH, cV, cD: np.ndarray` — raw detail coefficient 3종 (horizontal/vertical/diagonal)
- `response_map: np.ndarray` — `M_l` (NaN/Inf sanitize까지만 된 상태, `[0,1]` 정규화 전)
- `normalized_response: np.ndarray` — `M̃_l`, `[0, 1]` 범위. **이 값이 `WGSM/threshold.py`
  `ThresholdBuilder.build()`의 `M_tilde_l` 입력이자, `WGSM/CC.py`가 weighted centroid/response
  통계를 계산할 때 쓰는 바로 그 response map**.
- `normalized_diagnostic: PercentileNormDiagnostic` — 위 정규화 진단 정보
- `binary_map`, `cleaned_binary_map: Optional[np.ndarray] = None` — 필드는 선언돼 있지만
  `SWT.py` 안에서 채워지는 곳이 없음. Threshold/Morphology는 실제로는 `WGSM/threshold.py`,
  `WGSM/light_morphology.py`가 **별도 모듈로 분리되어 있고** `WaveletLevelData`를 직접 참조하지
  않음 (그 모듈들은 `normalized_response` 배열 자체와 `ThresholdConfig`/`MorphologyConfig`만
  받아서 동작) — 즉 이 두 필드는 현재 미사용 상태.

### `PercentileNormDiagnostic` (dataclass)
`level`, `low_p`/`high_p`(설정값), `p_low`/`p_high`(실제 계산된 값), `percentile_span`,
`invalid_value_count`, `degenerate: bool`, `reason: Optional[str]`. `reason`은
`"no_finite_response_values"` 또는 `"percentile_span_too_small"` 중 하나.

## 파이프라인에서의 위치

```
이미지 파일 (grayscale)
    │
    ▼
SWT_generator.generate()
    │  - 레벨별 SWT coefficient (cH, cV, cD)
    │  - M_l = |cH|+|cV|+|cD|
    │  - 레벨별 독립 percentile 정규화 → M̃_l ∈ [0,1]
    ▼
dict[level, WaveletLevelData]   ──▶  WGSM/threshold.py (M̃_l을 threshold_mode로 이진화 → B_l)
                                 ──▶  WGSM/CC.py (M̃_l을 response weight로 weighted centroid/통계 계산)
```

`SWT.py`와 `WGSM/` 사이에는 직접 import 연결이 없다 — `SWT_generator.generate()`가 만든
`normalized_response`(레벨별 `np.ndarray`)를 호출부가 그대로 꺼내서 `WGSM/threshold.py`의
`ThresholdBuilder.build(binary_support_map=..., response_map=normalized_response, ...)` 호출에
넘겨주는 식으로, **배열 값만 공유하는 느슨한 결합**이다.

## 알려진 이슈 / 다음에 볼 것

- 디버그용 `print(...)`와 주석 처리된 `#breakpoint()`가 `generate()`/`_percentile_normalize()`
  안에 다수 남아 있음 (`SWT.py:166,233~277` 등). 실제 파이프라인에 편입시키기 전에 정리 필요.
- `normalizatoin_e`(생성자 파라미터명 오타)와 `config.py`의 `NormalizationConfig.normalization_epsilon`
  이름이 다름 — 아직 이 모듈은 `config.py`와 연결돼 있지 않음 (`WGSM/` 모듈들처럼
  `try: from config import ... except: ...` 패턴이 없음). `WaveletCueConfig`/`NormalizationConfig`와
  실제로 엮으려면 `WGSM/README.md`의 "Config 아키텍처" 절과 같은 방향(모듈의 실제 파라미터를
  기준으로 config.py를 맞추는 방향)으로 진행하는 게 일관적임.
- `WaveletLevelData.binary_map`/`cleaned_binary_map` 필드는 현재 아무도 채우지 않는 죽은 필드 —
  실제 threshold/morphology 결과는 `WGSM/` 쪽에서 별도 배열로 관리됨. 필드를 지우거나, 정말
  이 dataclass에 결과를 합치고 싶다면 `WGSM/threshold.py`/`light_morphology.py`가 이 값을 채워
  넣도록 연결이 필요함.