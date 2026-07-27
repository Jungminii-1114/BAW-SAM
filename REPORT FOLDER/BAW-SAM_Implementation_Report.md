# BAW-SAM 파이프라인 구현 상세 기술 문서

**목적**: 이 문서는 `Budget-Aware Wavelet-Guided SAM Prompting (BAW-SAM)` 파이프라인의 현재까지
구현된 모든 모듈을, 실제 소스 코드(`L-SWT Fusing Module/SWT.py`, `WGSM/*.py`)에 기반하여
수식 수준까지 정확하게 기록하기 위한 개인 기술 아카이브다. 코드에 실제로 존재하는 로직만
서술하며, 아직 구현되지 않은 부분은 명시적으로 "설계만 존재" 또는 "미구현"으로 표기한다.

**표기법**:
- $I \in [0,1]^{H\times W}$: 정규화된 grayscale 입력 이미지
- $l \in \{1, \dots, L\}$: SWT 레벨 인덱스 ($l=1$이 가장 미세한 구조, $l=L$이 가장 굵은 구조)
- $M_l, \tilde M_l \in \mathbb{R}_{\ge 0}^{H \times W}$: 레벨 $l$의 raw / 정규화된 wavelet response map
- $B_l \in \{0,1\}^{H\times W}$: 레벨 $l$의 이진화된 support map
- $\mathbb{1}[\cdot]$: indicator function

---

## Part I. L-SWT Fusing Module

### I-1. `SWT_generator` — Stationary Wavelet Transform

**파일**: `L-SWT Fusing Module/SWT.py`

**입력 전처리**

원본 이미지를 grayscale로 읽고 $[0,1]$로 스케일한다:

$$
I = \frac{I_{\text{raw}}}{255}, \qquad I \in [0,1]^{H \times W}
$$

SWT(stationary/undecimated wavelet transform)는 downsampling이 없는 대신, 레벨 수 $L$에 대해
$H, W$가 $2^L$의 배수여야 한다는 제약이 있다. 이를 만족시키기 위해 반사 패딩(reflection padding)을
적용한다:

$$
H' = \left\lceil \frac{H}{2^L} \right\rceil \cdot 2^L, \qquad
W' = \left\lceil \frac{W}{2^L} \right\rceil \cdot 2^L
$$

$$
\text{pad}_h = H' - H, \qquad \text{pad}_w = W' - W
$$

$$
I_{\text{pad}} = \text{ReflectPad}(I,\ \text{bottom}=\text{pad}_h,\ \text{right}=\text{pad}_w) \in [0,1]^{H' \times W'}
$$

**SWT 분해**

`pywt.swt2`(à trous 알고리즘 기반 2D stationary wavelet transform)를 적용하여, 레벨마다
detail coefficient 3종(horizontal $cH$, vertical $cV$, diagonal $cD$)을 얻는다:

$$
\{(cH_k, cV_k, cD_k)\}_{k=0}^{L-1} = \text{SWT2}(I_{\text{pad}},\ \text{wavelet},\ \text{level}=L)
$$

`pywt.swt2`가 반환하는 계수 인덱스 $k$(0부터 시작, 가장 거친 레벨이 먼저 옴)는 사람이 읽는
레벨 번호로 다음과 같이 재매핑된다:

$$
l = L - k
$$

각 계수는 원본 크기로 다시 크롭된다: $cH_l = cH_k[:H, :W]$ (이하 $cV_l, cD_l$ 동일).

**Response map**

레벨 $l$의 wavelet response는 detail coefficient 3종의 절댓값 합으로 정의된다:

$$
M_l = |cH_l| + |cV_l| + |cD_l| \ \in \mathbb{R}_{\ge 0}^{H \times W}
$$

**설계 계약**: $M_1, M_2, \dots, M_L$은 하나의 map으로 합쳐지지 않고, `dict[int, WaveletLevelData]`
형태로 레벨별로 독립적으로 유지된다. 레벨을 가로지르는 비교는 이 모듈의 책임이 아니다
(`WGSM/conservative_crossScale_association.py`의 책임 — Part II-4 참고).

---

### I-2. Percentile Normalization

**함수**: `SWT_generator._percentile_normalize`

레벨 하나의 raw response map $M_l$을 독립적으로 $[0,1]$ 정규화하여 $\tilde M_l$을 만든다.

**1) 유한값 검사**

$$
F = \{(i,j) : M_l(i,j) \text{ is finite}\}
$$

$F = \emptyset$이면 (NaN/Inf만 있는 경우) 즉시 degenerate 처리:

$$
M_l^{\text{sanitized}} = \mathbf{0}, \qquad \tilde M_l = \mathbf{0}, \qquad \text{reason} = \texttt{"no\_finite\_response\_values"}
$$

**2) Percentile 계산**

유한값 집합 $M_l|_F$에 대해 하위/상위 percentile ($q_{\text{low}}=1$, $q_{\text{high}}=99$가 기본값)
을 선형 보간(`method="linear"`)으로 계산한다:

$$
p_{\text{low}} = \text{Percentile}_{q_{\text{low}}}(M_l|_F), \qquad
p_{\text{high}} = \text{Percentile}_{q_{\text{high}}}(M_l|_F)
$$

$$
\text{span} = p_{\text{high}} - p_{\text{low}}
$$

비유한값은 $p_{\text{low}}$로 대체한다 (정규화 후 자동으로 0이 되게 하기 위함):

$$
M_l^{\text{sanitized}}(i,j) = \begin{cases} M_l(i,j) & (i,j) \in F \\ p_{\text{low}} & (i,j) \notin F \end{cases}
$$

**3) Degenerate(평평함) 검사**

$$
\text{span}_{\min} = \max(\epsilon_{\text{norm}},\ \tau_{\text{flat}})
$$

($\epsilon_{\text{norm}} = \texttt{normalization\_e} = 10^{-8}$, $\tau_{\text{flat}} = \texttt{flat\_span\_threshold} = 10^{-6}$가 기본값)

$$
\text{span} \le \text{span}_{\min} \implies \tilde M_l = \mathbf{0}, \quad \text{reason} = \texttt{"percentile\_span\_too\_small"}
$$

이 검사가 없으면, 매우 미세한 percentile 차이도 $[0,1]$로 확대 정규화되면서 사실상 노이즈에
불과한 response가 강한 구조처럼 보이는 문제가 생긴다.

**4) 정규화**

$$
\tilde M_l(i,j) = \text{clip}\left( \frac{M_l^{\text{sanitized}}(i,j) - p_{\text{low}}}{\text{span} + \epsilon_{\text{norm}}},\ 0,\ 1 \right)
$$

모든 경로에서 `PercentileNormDiagnostic`($p_{\text{low}}, p_{\text{high}}, \text{span}$, 비유한값
개수, degenerate 여부/사유)이 함께 기록된다.

---

## Part II. WGSM (Wavelet-Guided Sampling Module)

### II-1. `threshold.py` — Binarization

**파일**: `WGSM/threshold.py`, 클래스: `ThresholdBuilder`

레벨 $l$의 $\tilde M_l$을 세 가지 모드 중 하나로 이진화하여 $B_l$을 만든다.

**Mode: `ABSOLUTE`**

$$
\tau_l = \texttt{tau\_by\_level.get}(l,\ \texttt{default\_tau}=0.35)
$$

$$
B_l(i,j) = \mathbb{1}\left[ \tilde M_l(i,j) > \tau_l \right]
$$

**Mode: `QUANTILE`**

$$
q_l = \texttt{quantile\_by\_level.get}(l,\ \texttt{default\_quantile}=0.9)
$$

$$
\tau_l^{\text{eff}} = \text{Quantile}_{q_l}\left( \tilde M_l \right) \quad \text{(이미지 전체 픽셀 기준)}
$$

$$
B_l(i,j) = \mathbb{1}\left[ \tilde M_l(i,j) > \tau_l^{\text{eff}} \right]
$$

**Mode: `OTSU`** (자체 구현, `cv2.threshold`의 Otsu가 아니라 히스토그램 기반 재구현)

$[0,1]$ 범위를 $K = \texttt{otsu\_num\_bins}$(기본 256)개 bin으로 나눈 히스토그램 $n_1, \dots, n_K$와
bin 중심 $c_1, \dots, c_K$에 대해:

$$
w_0(k) = \sum_{i=1}^{k} n_i, \qquad w_1(k) = N - w_0(k), \qquad N = \sum_i n_i
$$

$$
\mu_0(k) = \frac{\sum_{i=1}^{k} n_i c_i}{w_0(k)}, \qquad
\mu_1(k) = \frac{\sum_{i=1}^{K} n_i c_i - \sum_{i=1}^{k} n_i c_i}{w_1(k)}
$$

($w_0(k)=0$ 또는 $w_1(k)=0$이면 해당 $\mu$는 0으로 마스킹)

Between-class variance:

$$
\sigma_B^2(k) = w_0(k)\, w_1(k)\, \big(\mu_0(k) - \mu_1(k)\big)^2
$$

$$
k^* = \arg\max_k \sigma_B^2(k), \qquad \tau_l^{\text{eff}} = c_{k^*}
$$

$$
B_l(i,j) = \mathbb{1}\left[ \tilde M_l(i,j) > \tau_l^{\text{eff}} \right]
$$

**진단(diagnostic)**: 세 모드 공통으로

$$
\text{foreground\_count} = \sum_{i,j} B_l(i,j), \qquad
\text{selected\_ratio} = \frac{\text{foreground\_count}}{H \times W}
$$

$\text{selected\_ratio} = 0$이면 degenerate(`"empty_after_threshold"`); `warn_min_selected_ratio`
미만이거나 `warn_max_selected_ratio` 초과면 degenerate는 아니지만 경고 사유가 기록된다.

---

### II-2. `light_morphology.py` — Morphology

**파일**: `WGSM/light_morphology.py`, 클래스: `MorphologyBuilder`

구조화 요소(structuring element) $K$는 `cv2.getStructuringElement(kernel\_shape, (k,k))`로 생성되며
기본값은 $3\times 3$ 사각형(`cv2.MORPH_RECT`)이다. 5개 모드 $\mu \in \{\texttt{NONE}, \texttt{ISOLATED\_ONLY}, \texttt{CLOSING}, \texttt{ISOLATED\_THEN\_CLOSING}, \texttt{OPEN\_THEN\_CLOSE}\}$
가 있다 (raw `OPENING` 단독 모드는 주석 처리되어 제외됨 — erosion이 1px 신호를 지울 위험 때문).

**`NONE`**: $B_l^{\text{clean}} = B_l$ (항등)

**`ISOLATED_ONLY`**: CC8 연결성분 $\{C_1, \dots, C_n\}$을 뽑아, 면적이 임계값 이하인 성분을 제거:

$$
B_l^{\text{clean}} = \bigcup_{i:\ |C_i| > \texttt{isolated\_min\_area}} C_i
$$

(기본값 `isolated_min_area=1`이므로, 면적이 정확히 1인 고립 픽셀만 제거되고 그 이상은 유지됨)

**`CLOSING`**: 표준 morphological closing (dilation 후 erosion):

$$
B_l^{\text{clean}} = (B_l \oplus K) \ominus K
$$

**`OPEN_THEN_CLOSE`**: opening(erosion 후 dilation) 다음 closing:

$$
B_l^{\text{opened}} = (B_l \ominus K) \oplus K, \qquad
B_l^{\text{clean}} = (B_l^{\text{opened}} \oplus K) \ominus K
$$

**`ISOLATED_THEN_CLOSING`**: isolated-pixel 제거 후 closing:

$$
B_l^{\text{iso}} = \bigcup_{i:\ |C_i| > \texttt{isolated\_min\_area}} C_i, \qquad
B_l^{\text{clean}} = (B_l^{\text{iso}} \oplus K) \ominus K
$$

**진단**: $\text{pixel\_count} = \sum_{i,j} \mathbb{1}[B_l(i,j) \ne B_l^{\text{clean}}(i,j)]$ (변경된 픽셀 수).

**실측 결론** (`WGSM/Morphology Visualization/README.md` 참고): `ISOLATED_ONLY`가 유일하게 안전한
선택지 (전경의 1~5%만 제거, 병합 없음). `CLOSING` 계열은 배경 텍스처 노이즈를 거대한 blob으로
병합하고(레벨당 최대 58.8% 픽셀 추가), `OPEN_THEN_CLOSE`는 erosion 단계가 실제 1px 신호를
구조적으로 파괴함(레벨 1에서 92.3% 삭제).

---

### II-3. `CC.py` — Connected Component + Filter

**파일**: `WGSM/CC.py`, 클래스: `ConnectedComponentBuilder`, `ComponentFilterBuilder`

#### II-3.1 Connected Component 추출

`cv2.connectedComponentsWithStats(B_l^{\text{clean}}, \text{connectivity}=8)`로 8-연결
component를 추출한다. Component $c$마다:

**Bounding box**: `cv2.CC_STAT_LEFT/TOP/WIDTH/HEIGHT`로부터 $(x,y,w,h)$를 얻고, xyxy로 변환:

$$
\text{bbox}(c) = (x_1, y_1, x_2, y_2) = (x,\ y,\ x+w,\ y+h)
$$

**ROI-local support mask**:

$$
S_c = \texttt{labels}[y_1{:}y_2,\ x_1{:}x_2] = \text{label\_id}(c)
$$

**기하 중심(geometric centroid)**: `cv2`가 기본 제공하는 unweighted centroid $(\bar x_c, \bar y_c)$
(component 픽셀 좌표의 산술 평균).

**Response 통계**: $S_c$ 위의 response 값 $\{ \tilde M_l(i,j) : (i,j) \in S_c,\ \text{finite}\}$에
대해:

$$
\text{response\_mean}(c) = \frac{1}{|S_c|} \sum_{(i,j) \in S_c} \tilde M_l(i,j), \qquad
\text{response\_max}(c) = \max_{(i,j) \in S_c} \tilde M_l(i,j)
$$

$$
\text{response\_sum}(c) = \sum_{(i,j) \in S_c} \tilde M_l(i,j)
$$

($\text{sum}$을 별도로 남기는 이유: $\text{mean}$과 달리 additive라서, group 단위로 component를
합칠 때 $\text{sum}$들은 그냥 더하면 되고 $\text{mean}$은 area-weighted로 재계산해야 하기 때문.)

**Response-weighted centroid**: response 값을 weight로 쓴 가중 중심:

$$
\bar x_c^{\,w} = x_1 + \frac{\sum_{(i,j) \in S_c} x_{\text{local}} \cdot \tilde M_l(i,j)}{\sum_{(i,j) \in S_c} \tilde M_l(i,j)}, \qquad
\bar y_c^{\,w} = y_1 + \frac{\sum_{(i,j) \in S_c} y_{\text{local}} \cdot \tilde M_l(i,j)}{\sum_{(i,j) \in S_c} \tilde M_l(i,j)}
$$

(weight 합이 0이거나 무효면 geometric centroid로 fallback, `reject`하지 않고 사유만 기록)

**Compactness** (원형도, circularity):

$$
\text{compactness}(c) = \frac{4\pi \cdot \text{Area}(c)}{P(c)^2}
$$

$P(c)$는 `cv2.findContours`(외곽선, `RETR_EXTERNAL`)로 얻은 둘레. $\text{Area}(c) \le 1$인 경우
perimeter가 0에 가까워 정의되지 않으므로 $\text{compactness}=0$으로 특별 처리한다.

**Border touch**: $\mathbb{1}[x_1=0 \lor y_1=0 \lor x_2=W \lor y_2=H]$

**구조적 유효성 검사** (`ValidationStatus`): 다음 중 하나라도 해당하면 `INVALID` (그 외는 `ELIGIBLE`):

$$
\text{Area}(c) = 0 \quad \lor \quad \text{bbox 범위 밖} \quad \lor \quad |S_c| \ne \text{Area}(c) \quad \lor \quad \text{유한 response 없음}
$$

("작다"/"response 약하다"는 이유로는 INVALID 처리하지 않음 — signal/noise 판단은 다음 단계 몫.)

#### II-3.2 Component Filter

`ELIGIBLE` component 중, 정책적으로 약한 것을 추가로 제외한다 (`validation_status`는 건드리지 않음):

$$
\text{min\_area}_l = \texttt{min\_area\_by\_level.get}(l,\ \texttt{default\_min\_area})
$$

(이하 $\text{min\_mean\_response}_l$, $\text{min\_summed\_response}_l$ 동일한 패턴)

Component $c$는 다음 중 하나라도 해당하면 필터링됨:

$$
\text{Area}(c) < \text{min\_area}_l \ \lor\ \text{response\_mean}(c) < \text{min\_mean\_response}_l \ \lor\ \text{response\_sum}(c) < \text{min\_summed\_response}_l \ \lor\ (\texttt{drop\_border\_touching} \land \text{border\_touch}(c))
$$

**Cap**: 생존자 수가 $\texttt{max\_components\_per\_level}$을 초과하면, $\text{response\_sum}$
내림차순으로 정렬 후 상위 cap개만 유지 (나머지는 `cap`으로 인해 필터링됨으로 기록):

$$
\text{Survivors}^{\text{final}} = \text{Top-}k\big(\text{Survivors},\ \text{key}=\text{response\_sum},\ k=\texttt{max\_components\_per\_level}\big)
$$

**실측 결과** (`REPORT FOLDER/component_filter_compare_report.html`, 이미지 `000000000139.jpg`,
`min_area=4.0`): 노이즈성 component 389개(레벨별 226/112/51) 제거, singleton 비율
$91.6\% \to 86.9\%$, all-tier-margin-floored 비율 $74.4\% \to 55.1\%$. parent-child/ambiguous
관계 6쌍은 필터 전후로 area/level 조합이 완전히 동일하게 보존됨 (신호 손상 없음의 근거).

---

### II-4. `conservative_crossScale_association.py` — Cross-scale Association

**파일**: `WGSM/conservative_crossScale_association.py`, 클래스: `CrossScaleAssociationBuilder`

**입력**: 인접한 두 레벨 $a, b$ ($|a-b|=1$)의 `ELIGIBLE` component 집합 $\mathcal{A} = \{A_1,\dots,A_{N_a}\}$,
$\mathcal{B} = \{B_1,\dots,B_{N_b}\}$. 같은 레벨 내 매칭이나 레벨 2 이상 차이는 다루지 않음.

#### II-4.1 Pairwise 지표 (모든 $A_i \times B_j$ 쌍에 대해 벡터화 계산)

**IoU** (표준 axis-aligned box IoU, `torchvision.ops.box_iou`):

$$
\text{IoU}(A_i, B_j) = \frac{|\text{bbox}(A_i) \cap \text{bbox}(B_j)|}{|\text{bbox}(A_i) \cup \text{bbox}(B_j)|}
$$

**Containment** (양방향):

$$
\text{cont}_{A \to B}(i,j) = \frac{|\text{bbox}(A_i) \cap \text{bbox}(B_j)|}{|\text{bbox}(A_i)|}, \qquad
\text{cont}_{B \to A}(i,j) = \frac{|\text{bbox}(A_i) \cap \text{bbox}(B_j)|}{|\text{bbox}(B_j)|}
$$

**Symmetric coverage**: $\text{cov}(i,j) = \min\big(\text{cont}_{A \to B}(i,j),\ \text{cont}_{B \to A}(i,j)\big)$

**Centroid distance** (raw pixel 거리, 정규화하지 않음):

$$
d(i,j) = \sqrt{(\bar x_{A_i} - \bar x_{B_j})^2 + (\bar y_{A_i} - \bar y_{B_j})^2}
$$

**Centroid similarity**:

$$
\text{sim}_d(i,j) = 1 - \min\left(\frac{d(i,j)}{\texttt{centroids\_distance\_threshold}},\ 1\right)
$$

**Area ratio**: $r(i,j) = \dfrac{\text{Area}(A_i)}{\text{Area}(B_j) + \epsilon}$

**Response similarity**: $\text{sim}_r(i,j) = 1 - \min\big(|\text{response\_mean}(A_i) - \text{response\_mean}(B_j)|,\ 1\big)$

#### II-4.2 Candidate gate

$$
\text{candidate}(i,j) = \mathbb{1}\Big[
  \text{IoU}(i,j) \ge \tau_{\text{iou}}
  \ \land\ d(i,j) \le \tau_d
  \ \land\ r_{\min} \le r(i,j) \le r_{\max}
  \ \land\ \text{sim}_r(i,j) \ge \tau_{\text{resp}}
\Big]
$$

#### II-4.3 Score

$$
\text{score}(i,j) = w_{\text{iou}} \cdot \text{IoU}(i,j) + w_{\text{cov}} \cdot \text{cov}(i,j) + w_{d} \cdot \text{sim}_d(i,j) + w_{r} \cdot \text{sim}_r(i,j)
$$

기본 가중치(실제 사용 값, `AssociationConfig.score_weights = (0.4, 0.25, 0.15, 0.2)`):
$w_{\text{iou}}=0.4,\ w_{\text{cov}}=0.25,\ w_d=0.15,\ w_r=0.2$ (합 $=1.0$).

#### II-4.4 Primary edge 승격 — Mutual-best matching

$$
\text{primary}(i,j) = \mathbb{1}\Big[\ j = \arg\max_{j'} \text{score}(i,j') \ \land\ i = \arg\max_{i'} \text{score}(i',j)\ \Big]
$$

즉 $A_i$ 입장에서 가장 점수 높은 상대가 $B_j$이고, 동시에 $B_j$ 입장에서도 가장 점수 높은
상대가 $A_i$일 때만 primary로 승격 (candidate는 many-to-many, primary는 conservative
one-to-one).

#### II-4.5 그룹화 (Union-Find)

Primary edge로 연결된 component들을 union-find로 묶어 그룹 $G_k$를 만든다. 매칭되는 상대가
없는 component는 그 자체로 singleton $G_k$가 된다 (제거하지 않음 — 이 파이프라인의 핵심 원칙,
Part 0 참고).

#### II-4.6 그룹 간 관계 (Parent-child / Ambiguous)

서로 다른 그룹 $G_k, G_{k'}$을 잇는 candidate edge들 중 점수가 가장 높은 것 $(i^*, j^*)$을
대표로 삼아:

$$
\text{relation}(G_k, G_{k'}) = \begin{cases}
\text{PARENT\_CHILD}\ (G_{k'} \to G_k) & \text{cont}_{A \to B}(i^*,j^*) \ge \tau_{\text{parent}} \\
\text{PARENT\_CHILD}\ (G_k \to G_{k'}) & \text{cont}_{B \to A}(i^*,j^*) \ge \tau_{\text{parent}} \\
\text{AMBIGUOUS} & \text{그 외}
\end{cases}
$$

(membership은 확장하지 않음 — 관계만 별도로 기록.)

**실측** (`REPORT FOLDER/sampling_region_report.html`, `000000000139.jpg`): singleton 91.6%,
multilevel 8.4% (levels 조합 $(1,2)$: 5.9%, $(1,2,3)$: 1.7%, $(2,3)$: 0.8%). 이는 association의
보수적 설계(인접 레벨만, mutual-best) 자체의 특성으로, Component Filter 적용 후에도 86.9%로만
소폭 감소함 — 노이즈보다 설계 자체의 영향이 큼을 실측으로 확인.

---

### II-5. `sampling_region.py` — Sampling Region

**파일**: `WGSM/sampling_region.py`, 클래스: `SamplingRegionBuilder`

#### II-5.1 Group Support ($\Pi_k^{\text{base}}$) 구성

그룹 $G_k$의 각 member component $c \in G_k$는 서로 다른 bbox(전역 좌표)를 가진 **로컬 좌표계**
지원 영역 $S_c$를 갖는다. 이를 하나의 좌표계로 합치기 위해 union bbox를 계산한다:

$$
x_1^{\text{union}} = \min_{c \in G_k} x_1(c), \quad y_1^{\text{union}} = \min_{c \in G_k} y_1(c)
$$
$$
x_2^{\text{union}} = \max_{c \in G_k} x_2(c), \quad y_2^{\text{union}} = \max_{c \in G_k} y_2(c)
$$

Union bbox 크기의 캔버스(전체 이미지 크기가 아님 — 메모리/연산 절약)를 만들고, 각 member를
전역 offset만큼 이동시켜 OR로 합성한다:

$$
\Pi_k^{\text{base}}\big[y - y_1^{\text{union}} : \dots,\ x - x_1^{\text{union}} : \dots\big] \mathrel{|{=}} S_c \qquad \forall c \in G_k
$$

$$
\text{area}(\Pi_k^{\text{base}}) = \sum \Pi_k^{\text{base}}, \qquad
\text{response\_sum}(G_k) = \sum_{c \in G_k} \text{response\_sum}(c) \quad (\text{additive})
$$

$$
\text{response\_mean}(G_k) = \frac{\text{response\_sum}(G_k)}{\text{area}(\Pi_k^{\text{base}})}
$$

#### II-5.2 Tight / Medium / Context Region Box

기준 크기: $d_k = \max(w_k, h_k)$ ($w_k, h_k$는 $\Pi_k^{\text{base}}$의 bbox 너비/높이).

Tier $t \in \{\text{tight}, \text{medium}, \text{context}\}$마다 margin ratio $\rho_t$
(기본값 $\rho_{\text{tight}}=0.05,\ \rho_{\text{medium}}=0.15,\ \rho_{\text{context}}=0.30$):

$$
m_t = \text{clip}\big(\rho_t \cdot d_k,\ \texttt{min\_margin\_px},\ \texttt{max\_margin\_px}\big)
$$

$$
\text{bbox}_t = \big(x_1 - m_t,\ y_1 - m_t,\ x_2 + m_t,\ y_2 + m_t\big) \ \cap\ \big([0,W] \times [0,H]\big)
$$

(이미지 경계로 클리핑되었는지 여부(`clipped`)도 함께 기록됨.)

#### II-5.3 대표 좌표

**Area-weighted representative point** (member의 geometric centroid를 area로 가중평균):

$$
\bar{\mathbf{p}}^{\text{rep}}_k = \frac{\sum_{c \in G_k} \mathbf{c}_c \cdot \text{Area}(c)}{\sum_{c \in G_k} \text{Area}(c)}
$$

**Response-weighted point** (response-weighted centroid를 response\_sum으로 가중평균):

$$
\bar{\mathbf{p}}^{\text{resp}}_k = \frac{\sum_{c \in G_k} \mathbf{c}^{w}_c \cdot \text{response\_sum}(c)}{\sum_{c \in G_k} \text{response\_sum}(c)}
$$

**실측** (`000000000139.jpg`, 884개 group): area $\in [2, 15492]$(median 4), tight/medium/context
margin이 각각 96.2%/86.0%/74.4% 비율로 $\texttt{min\_margin\_px}=2.0\text{px}$ 하한에 clamp됨
— median area가 4px로 매우 작아 3-tier 구분이 무의미해지는 문제를 발견함 (Component Filter로
일부 개선, II-3.2 참고).

---

### II-6. `H1.py` — Interior Hypothesis (닫힌 구조 내부)

**파일**: `WGSM/H1.py`, 클래스: `ClosedSupportAnalyzer`, `H1InteriorCandidateBuilder`

#### II-6.1 Closed Support 분석

Group support $\Pi_k^{\text{base}}$의 외곽 윤곽선만으로 "닫혔다고 가정했을 때"의 형태를 만든다:

$$
\text{filled} = \text{FillContours}\big(\text{FindContours}(\Pi_k^{\text{base}},\ \text{RETR\_EXTERNAL})\big)
$$

$$
\text{filled\_area} = \sum \text{filled}, \qquad
\text{interior\_area} = \max\big(0,\ \text{filled\_area} - \text{area}(\Pi_k^{\text{base}})\big)
$$

$\text{interior\_area} > 0$은 "실제로 둘러싸인 빈 구멍이 있었는가"를 면적 차이로 검출한 것이다
(예: "o", "8"처럼 구멍이 있는 형태 vs 속이 꽉 찬 blob이나 열린 획).

**Distance transform**:

$$
D = \text{DistanceTransform}(\text{filled},\ \texttt{DIST\_L2}), \qquad D_{\max} = \max D
$$

**자격 판정**:

$$
\text{eligible} = \mathbb{1}[D_{\max} > 0] \ \land\ \big(\lnot\texttt{require\_closed\_support} \ \lor\ \text{interior\_area} > 0\big)
$$

(기본값 `require_closed_support=True`이므로, 구멍이 없는 solid blob·열린 획은 H1을 skip하고
H2/H3로만 처리됨.)

#### II-6.2 후보점 생성

**Local maxima**: 반경 $r = \lceil \texttt{local\_max\_min\_distance\_px} \rceil$, 커널 크기
$2r+1$의 dilation을 이용한 non-maximum suppression:

$$
\text{LocalMax} = \{(i,j) : D(i,j) = \text{Dilate}(D, K_{2r+1})(i,j) \ \land\ D(i,j) > 0\}
$$

**임계값 적용**: $D(i,j) \ge D_{\max} \cdot \texttt{local\_max\_threshold\_ratio}$인 점만 유지.

**순위 및 cap**: $-D(i,j)$ 기준 오름차순(즉 $D$ 내림차순) 정렬 후 위치 tie-break, 상위
$\texttt{candidate\_cap\_per\_group}$개만 유지.

**Quality**:

$$
\text{quality}(i,j) = \text{clip}\left(\frac{D(i,j)}{D_{\max}},\ 0,\ 1\right)
$$

**전역 좌표 변환**: $x = x_1 + i_{\text{local}}$, $y = y_1 + j_{\text{local}}$ ($x_1,y_1$은
$\Pi_k^{\text{base}}$ bbox의 좌상단).

---

### II-7. `H2.py` — Boundary-offset Hypothesis (경계 대칭쌍)

**파일**: `WGSM/H2.py`, 클래스: `H2BoundaryOffsetCandidateBuilder`

**Contour 추출 및 평활화**: `FindContours`(외곽선, `RETR_EXTERNAL`, `CHAIN_APPROX_NONE`)로
얻은 contour를 arc length 내림차순 정렬 후, 원형 가우시안 커널(반경 $\lceil 2\sigma \rceil$,
$\sigma = \texttt{contour\_smoothing\_sigma\_px}$)로 순환 컨볼루션 평활화:

$$
K(t) = \exp\!\left(-\frac{t^2}{2\sigma^2}\right) \Big/ \sum_t \exp\!\left(-\frac{t^2}{2\sigma^2}\right), \qquad t \in [-r, r]
$$

**Anchor 샘플링**: contour를 따라 누적 arc length가 $\texttt{anchor\_min\_spacing\_px}$ 이상
벌어질 때마다 anchor 점을 채택 (탐욕적 순회).

**법선 방향(normal)**: anchor에서 component 중심을 향한 반대 방향(radial):

$$
\mathbf{n} = \frac{\mathbf{a} - \mathbf{c}}{\lVert \mathbf{a} - \mathbf{c} \rVert}
$$

($\mathbf{a}$=anchor, $\mathbf{c}$=support 픽셀 중심; $\mathbf{a} \approx \mathbf{c}$인 퇴화
경우는 contour 접선의 수직 방향으로 fallback.)

**Offset 크기**: bbox 대각선 $d = \sqrt{w^2+h^2}$에 비례:

$$
\delta = \text{clip}\big(\texttt{offset\_scale\_factor} \cdot d,\ \texttt{offset\_min\_px},\ \texttt{offset\_max\_px}\big)
$$

**대칭 쌍 생성**:

$$
\mathbf{q}^+ = \mathbf{a} + \delta \cdot \mathbf{n}, \qquad \mathbf{q}^- = \mathbf{a} - \delta \cdot \mathbf{n}
$$

(둘 다 이미지 경계로 clip됨. $q^+/q^-$는 기하학적 방향 표기일 뿐, SAM positive/negative
라벨이 아니다 — 둘 다 singleton positive prompt로 사용된다.)

**Quality**: anchor의 중심 대비 상대 거리(대각선으로 정규화):

$$
\text{quality} = \text{clip}\left(\frac{\lVert \mathbf{a} - \mathbf{c} \rVert}{d},\ 0,\ 1\right)
$$

**Cap**: 최대 $\lfloor \texttt{candidate\_cap\_per\_group} / 2 \rfloor$ 쌍.

---

### II-8. `H3.py` — Context Grid + Holistic Hypothesis

**파일**: `WGSM/H3.py`, 클래스: `H3RegionGridCandidateBuilder`

#### II-8.1 Tier별 격자 생성

각 tier(tight/medium/context)의 bbox $(x_1,y_1,x_2,y_2)$와 간격 $s_t$
($s_{\text{tight}}=12,\ s_{\text{medium}}=24,\ s_{\text{context}}=40$ px 기본값)에 대해:

$$
\mathcal{X} = \{x_1, x_1+s_t, x_1+2s_t, \dots\} \cap [x_1,x_2), \qquad \mathcal{Y} \text{ 동일}
$$

$$
\text{Grid}_t = \mathcal{X} \times \mathcal{Y}
$$

**Mode `ring`** (기본값): 한 단계 안쪽 tier의 bbox(inner bbox) $B_{\text{inner}}$에 속하는 점을
제외 (중복 방지 — 안쪽 tier가 이미 그 영역을 담당):

$$
\text{Grid}_t^{\text{ring}} = \text{Grid}_t \setminus \{(x,y) : (x,y) \in B_{\text{inner}}\}
$$

(tight tier는 $B_{\text{inner}} = \emptyset$이므로 전체를 채움 — "통짜" 채움.)

**Mode `nested_box`**: 제외 없이 tier bbox 전체를 채움 ($\text{Grid}_t^{\text{ring}} = \text{Grid}_t$
와 동일).

#### II-8.2 Tier별 Cap

초과 시 group의 대표 좌표 $\bar{\mathbf{p}}^{\text{rep}}_k$에 가까운 점부터 유지:

$$
\text{Grid}_t^{\text{capped}} = \text{Top-}k\Big(\text{Grid}_t^{\text{ring}},\ \text{key}=-\lVert (x,y) - \bar{\mathbf{p}}^{\text{rep}}_k \rVert^2,\ k=\texttt{candidate\_cap\_per\_region\_tier}\Big)
$$

#### II-8.3 Holistic Representative

Group 단위로 이미 계산된 두 대표 좌표($\bar{\mathbf{p}}^{\text{rep}}_k$, $\bar{\mathbf{p}}^{\text{resp}}_k$,
Part II-5.3)를 그대로 후보점으로 편입 (`holistic_representative_cap`으로 상한, 기본 6이지만
현재 소스가 2개뿐이라 사실상 non-binding).

#### II-8.4 결합 및 Dedup

우선순위 순서(holistic > tight > medium > context)로 결합 후, 탐욕적(greedy) dedup:

$$
\text{Selected} = \emptyset; \quad \forall \mathbf{p} \in \text{Combined (우선순위 순)}: \quad
\text{Selected} \mathrel{{+}{=}} \mathbf{p} \iff \min_{\mathbf{s} \in \text{Selected}} \lVert \mathbf{p} - \mathbf{s} \rVert \ge \texttt{min\_candidate\_spacing\_px}
$$

(먼저 온 점이 자리를 차지 — holistic을 맨 앞에 둠으로써 대표점이 근처 grid 점에게 자리를
뺏기지 않도록 함.)

**Quality**: tier별 provisional 상수 ($\text{tight}=0.8,\ \text{medium}=0.5,\ \text{context}=0.3$),
holistic $=1.0$ (H1/H2와 달리 기하학적 근거가 아닌 잠정값).

---

### II-9. `Jitter.py` — Bounded Provisional Seed + Deterministic Jitter (구현 중)

**파일**: `WGSM/Jitter.py`, 클래스: `JitterBuilder` (설계 확정, 구현 진행 중)

#### II-9.1 Provisional Seed 선택

H1+H2+H3가 만든 후보 집합 $\mathcal{C}_k$ (group $k$ 기준)에서, quality 내림차순 상위
$\texttt{provisional\_seed\_cap\_per\_group}$(기본 10)개만 seed로 채택:

$$
\text{Seeds}_k = \text{Top-}n\big(\mathcal{C}_k,\ \text{key}=\text{quality},\ n=10\big)
$$

#### II-9.2 Jitter 폭 계산

Group 크기(기준 좌표계는 $\Pi_k^{\text{base}}$의 bbox 대각선, H2와 동일한 기준):

$$
d_k = \sqrt{w_k^2 + h_k^2}
$$

$$
\sigma_k = \text{clip}\big(\texttt{sigma\_scale\_factor} \cdot d_k,\ \texttt{sigma\_min\_px},\ \texttt{sigma\_max\_px}\big)
$$

(기본값 $\texttt{sigma\_scale\_factor}=0.04$, $\sigma \in [1.0, 12.0]$px.)

#### II-9.3 Seed별 결정론적 Jitter

각 seed $\mathbf{s} = (x_s, y_s)$마다, seed 고유 id를 시드로 한 **독립적인** RNG로
$\texttt{jitter\_count\_per\_seed}$(기본 2)개의 오프셋을 생성:

$$
\text{rng}_{\mathbf{s}} = \text{Generator}\big(\text{hash}(\texttt{random\_seed},\ \text{seed\_id})\big)
$$

$$
(\delta x, \delta y) \sim \mathcal{N}(0, \sigma_k^2) \times \mathcal{N}(0, \sigma_k^2), \qquad
\mathbf{s}' = (x_s + \delta x,\ y_s + \delta y)
$$

(seed마다 독립적인 하위 시드를 쓰는 이유: 처리 순서나 다른 seed의 존재 여부와 무관하게 항상
동일한 결과를 재현하기 위함 — "deterministic"의 실제 의미.)

#### II-9.4 결합 및 Dedup

원본 seed와 jitter 사본을 "원본 우선" 순서로 결합 후, H3와 동일한 탐욕적 dedup을
$\texttt{local\_dedup\_radius\_px}$(기본 3.0px)로 적용.

> **알려진 설계 이슈 (미해결)**: 기본값 기준 $\sigma_k$(약 1~3px, group 크기에 따라 다름)가
> $\texttt{local\_dedup\_radius\_px}$(3.0px)와 같은 자릿수여서, 생성된 jitter 사본 대부분이
> 자기 자신의 원본 seed와 dedup 반경 이내로 붙어 그대로 제거될 위험이 있다 — jitter의 실질적
> 효과가 사라질 수 있는 지점으로, 구현 완료 전 반드시 재검토 필요.

#### II-9.5 (미구현) 진단 및 최종 wrap

`JitterRegionDiagnostic`(입력/seed/jitter/dedup/최종 개수, $\sigma_k$ 기록)과
`JitterPointCandidate`(H1/H2/H3와 동일 shape + `is_seed`/`jitter_index`/`sigma_px` metadata)로
감싸는 부분은 설계는 확정되었으나 코드 구현은 진행 중.

---

### II-10. 미구현 단계 (설계만 존재)

- **`Region_score.py`** (Section 17): $s_k = \epsilon + \sum_i w_i \cdot \hat f_i(k)$ 형태 —
  정규화된 response strength, cross-scale support, capped log-area($\log(1+\text{area})$를
  `log_area_cap`으로 clip), closedness/compactness 4개 feature의 가중합으로 설계되어 있으나
  코드는 없음.
- **`budget_controller.py`** (Section 18-19): Weighted/Uniform 분리 → region별 quota 배분 →
  region 내부 quality-diversity 선택(`_select_within_region`) → uniform branch
  (`_build_uniform_branch`) → 전역 dedup/backfill 순서로 dataclass·메서드 시그니처만 존재,
  로직은 전부 `pass` stub.
- **SAM 연동 / Postprocess** (Section 24-27): 시작 전.

---

## 부록: 표기 대응표

| 수식 기호 | 코드 상 이름 | 위치 |
|---|---|---|
| $\tilde M_l$ | `normalized_response` | `SWT.py` `WaveletLevelData` |
| $B_l$ | `binary_map` (반환값) | `threshold.py` `ThresholdBuilder.build` |
| $B_l^{\text{clean}}$ | `cleaned` / `binary_output` | `light_morphology.py` `MorphologyBuilder.build` |
| $\Pi_k^{\text{base}}$ | `GroupSupport.support_mask` | `sampling_region.py` |
| $d_k$ | `reference_size` (Sampling Region), `_box_diagonal` (H2) | 각 파일 |
| $\bar{\mathbf{p}}^{\text{rep}}_k$ | `representative_point` | `sampling_region.py` |
| $\bar{\mathbf{p}}^{\text{resp}}_k$ | `response_weight_point` | `sampling_region.py` |
