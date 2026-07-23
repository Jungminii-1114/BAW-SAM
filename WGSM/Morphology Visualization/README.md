# Morphology Visualization 결과 보고서

`visualize_morphology_grid.py`로 생성. 이미지 `000000001000.jpg`에 대해 threshold 모드(`absolute`/`otsu`/`quantile`) x
morphology 모드(`none`/`isolated_only`/`closing`/`isolated_then_closing`/`open_then_close`) 조합을 전부 순회하며,
레벨 1~3에 대해 `M̃_l`(정규화 wavelet response) / `B_l`(threshold 직후) / `B_l^clean`(morphology 이후, red=removed·blue=added
오버레이) 3열 grid를 threshold 모드별 폴더(`absolute/`, `otsu/`, `quantile/`)에 저장.

재생성:
```
python visualize_morphology_grid.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg --outdir "Morphology Visualization"
```

## quantile 기준 관찰 수치 (removed/added, B_l 대비 %)

| 모드 | level 1 | level 2 | level 3 |
|---|---|---|---|
| `none` | 0% / 0% | 0% / 0% | 0% / 0% |
| `isolated_only` | 2.5% / 0% | 4.8% / 0% | 0.9% / 0% |
| `closing` | 0% / **58.8%** | 0% / **42.9%** | 0% / **15.0%** |
| `open_then_close` | **92.3%** / 0.2% | **80.2%** / 0.4% | 27.7% / 4.1% |

## 결론

- **`isolated_only`가 가장 안전**: 전체 foreground 픽셀의 1~5% 정도만 제거하고, 아무것도 추가(병합)하지 않음.
- **`closing` 계열은 위험**: level당 최대 58.8%에 달하는 픽셀을 새로 채워 넣는데, 오버레이(파란색)를 보면 배경 텍스처
  노이즈(나뭇잎 등)가 거대한 blob으로 뭉쳐지는 것을 육안으로 확인할 수 있음.
- **`open_then_close`는 더 위험**: level 1에서 foreground의 92.3%가 삭제됨. opening의 erosion 단계가 1px 두께의
  실제 신호(엣지)를 구조적으로 파괴하기 때문 — 노이즈뿐 아니라 신호까지 같이 지운다.
- 코드 주석상 "recommended"로 표시돼 있던 `isolated_then_closing`/`open_then_close`는 실측 결과 오히려 최악의
  선택지였음. `light_morphology.py`의 주석 업데이트가 필요할 수 있음 (`WGSM/README.md` 참고).