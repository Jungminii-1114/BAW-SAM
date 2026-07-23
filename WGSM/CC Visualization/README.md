# CC (Connected Component) Visualization 결과 보고서

`visualize_cc.py`로 생성. `000000001000.jpg`를 quantile threshold + `isolated_only` morphology로 정리한 뒤
`CC.py`(CC8)로 뽑은 component들을 레벨별(L01~L03)로 시각화. 왼쪽: `B_l^clean` 위에 bbox(초록=ELIGIBLE,
빨강=INVALID)와 geometric centroid(cyan 점). 오른쪽: area(log) vs compactness(4·π·area / perimeter²) 산점도,
색=response_mean, 빨간 테두리=border_touch.

재생성:
```
python visualize_cc.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg \
    --threshold-mode quantile --morphology-mode isolated_only --outdir "CC Visualization"
```

## 관찰 수치

| level | components | eligible | invalid | area(px) 범위 |
|---|---|---|---|---|
| L01 | 1822 | 1822 | 0 | ~2 ~ 3000+ |
| L03 | 752 | 752 | 0 | ~2 ~ 1000+ |

- 이 샘플 이미지에서는 `validation_status`가 전부 `ELIGIBLE` — 구조적 무효 조건(area==0, bbox 범위 밖,
  support/stats 불일치, finite response 없음)이 하나도 트리거되지 않음.
- **area-compactness 산점도가 CC.py 설계 문서의 우려를 실측으로 재확인**: area가 작을수록(특히 <10px)
  compactness가 급격히 커지고, 이론상 원(circle)의 최댓값인 1.0을 초과하는 값(최대 ~6까지)이 다수 관측됨.
  픽셀 양자화 때문에 작은 component의 compactness는 형태 판단 지표로 단독 사용하기 위험함을 뒷받침.
- area가 커질수록(수백~수천 px) compactness는 0에 가깝게 수렴 — 얇고 긴 엣지성 component(도로/그물망 등
  선형 구조)일수록 낮은 compactness를 보이는 경향과 일치.