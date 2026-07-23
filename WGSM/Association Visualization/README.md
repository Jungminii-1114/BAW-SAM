# Cross-scale Association Visualization 결과 보고서

`visualize_association.py`로 생성. `000000001000.jpg`를 quantile threshold + `isolated_only` morphology로
정리 → CC8 추출 → `conservative_crossScale_association.py`의 `CrossScaleAssociationBuilder`로 레벨 1-2, 2-3
인접 레벨 간 component association 수행.

재생성 (기본 config):
```
python visualize_association.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg \
    --threshold-mode quantile --morphology-mode isolated_only --outdir "Association Visualization"
```

## 이미지별 설명

- **`primary_edges.png`**: 레벨별 component centroid(빨강=L1, 초록=L2, 시안=L3)를 검정 배경에 흩뿌리고,
  `is_parimary=True`인 edge만 노란 선으로 연결. `primary=484`, `candidate_edges=538`, `groups=3396`.
- **`group_relations.png`**: 멤버가 2개 이상인 multilevel group(흰 점, 395개)의 centroid끼리
  parent-child(주황 실선, 20개)/ambiguous(자홍 점선, 33개) 관계를 표시.
- **`primary_edges_on_original.png`**: `primary_edges.png`와 동일한 edge를 원본 이미지 위에 겹쳐서, "사람
  영역(signal)"과 "배경 영역(noise)"에서의 밀도 차이를 눈으로 비교할 수 있게 함.
- **`exp1_score_only.png` / `exp2_gate_090.png`**: `AssociationConfig`에서 response_similarity를
  (1) score 구성 요소로만 쓰고 게이트는 걸지 않은 경우(`gate=0.0`)와 (2) `min_response_similarity=0.90`로
  하드 게이트를 건 경우를 비교한 일회성 실험. 현재 커밋된 `visualize_association.py`에는 이 두 실험을 그대로
  재생성하는 옵션이 없음 (config를 바꿔가며 임시로 돌린 결과) — 필요하면 `AssociationConfig`에
  `min_response_similarity` 게이트 파라미터를 추가해야 함.

## 관찰 수치

| 실험 | primary edges | multilevel groups |
|---|---|---|
| Exp1: response_similarity in SCORE only (gate=0.0) | 484 | 395 |
| Exp2: response_similarity in GATE (min=0.90) | 399 | 327 |

- 0.90 게이트 적용 시 primary edge -17.6%(484→399), multilevel group -17.2%(395→327) 감소.
- **`primary_edges_on_original.png`을 보면, 게이트 유무와 무관하게 배경(나무/펜스) 영역에 여전히 매우 조밀한
  점/edge 클러스터가 남아있고, 인물 영역과 뚜렷이 구분되지 않음.** 즉 response_similarity 게이팅만으로는
  "신호(사람) vs 노이즈(배경 텍스처)"를 걸러내지 못함.
- 이는 `WGSM/README.md`의 설계 원칙과 일치: association 단계는 최종 signal/noise 판정을 하지 않으며
  (cross-scale match가 없어도 버리지 않고 singleton group으로 유지), 그 판정은 다음 단계인
  Region Score / Budget Controller의 책임으로 남겨져 있음.