"""
[Input] 
Components by level: CC8이 뽑아놓은 component 리스트 3개 [각 Component는 자기 자신의 정보만 있음. 다른 것들과의 관계 정보 X]
    ㄴ level 1: C_1, 1, C_1, 2 .... 
    ㄴ level 2: C_2, 1, C_2, 2 ....
    ㄴ level 3: C_3, 1, C_3, 2. ....
Association config

[Output]
Cross Scale Group G_k
primary association edges
parent-child edges
ambiguous edges
accepted / rejected edge diagnostics

"""

import cv2
import copy 
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Optional
import torch
from torchvision.ops import box_iou

from CC import CCLevelResult, ComponentRecord, ValidationStatus

class RelationType(str, Enum):
    PRIMARY = "primary"
    PARENT_CHILD = "parent_child"
    AMBIGUOUS = "ambiguous"

try:
    from config import AssociationConfig
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    @dataclass
    class AssociationConfig:
        """
        candidate/primary 용 thrsehold를 따로 안 두고, `identity_iou_threshold`를 통과하면 candidate,
        그 중 `use_mutual_best`까지 통과하면 primary로 승격시키는 구조
        """
        maximum_level_gap: int = 1                  # 인접 레벨만 매칭하기로 했으니 사실상 1로 고정하기
        identity_iou_threshold: float = 0.15        # IoU criterio for judging canddiate
        centroids_distance_threshold: float = 40.0  # distance criteria for judging candidate

        area_ratio_min: float = 0.2                 # 두 Component 크기가 너무 다르면 후보에서 배체
        area_ratio_max: float = 5.0

        # IoU/Containment/centroid_distance/response 종합 점수 가중치 (iou, coverage, centroid, response), 합=1.0
        score_weights: tuple[float, ...] = (0.4, 0.25, 0.15, 0.2)
        use_mutual_best: bool = True                # primary 승격 조건: 서로서로가 최선일 떄만
        parent_containment_threshold: float = 0.8   # group-to-group에서 parent-child로 볼 containment 기준
        maximum_parents: int = 1                    # 그룹 하나가 가질 수 있는 parent-child 관계상한
        maximum_children: int = 5

        epsilon: float = 1e-6                       # Preventing 0-division
        strict_validation: bool = False             # 내부 정합성 체크 추가 실행 여부
        min_response_similarity: float = 0.0        # response_mean 유사도 게이트 (빠른 실험용)


@dataclass
class CandiadateEdge:
    edge_id: str
    component_id_a: str
    component_id_b: str

    level_a: int
    level_b: int

    iou: float
    containment_a_in_b: float
    containment_b_in_a: float

    centroid_distance: float
    area_ratio: float

    score: float
    is_parimary: bool

    area_similarity: float

@dataclass
class GroupChain:
    group_id: str
    member_component_ids: tuple[str, ...]
    levels: tuple[int, ...]
    primary_edge_ids: tuple[str, ...]

@dataclass
class GroupRelation:
    relation_id: str
    relatoin_type: RelationType
    source_group_id: str
    target_group_id: str
    source_component_edge_ids: tuple[str, ...]
    
    score: float
    directed: bool
    metadata: Optional[dict] = None

@dataclass
class AssociationDiagnostic:
    input_component_count_by_level: dict[int, int]
    eligible_component_count_by_level: dict[int, int]
    invalid_components_ids: tuple[str, ...]                 # CC8에서 데이터 자체가 INVALID인 것들
    filtered_components_ids: tuple[str, ...]                # ELIGIBLE, 정책적으로 초과, 나중에 추가될 수 있는 Association 입력에서 제외된 것들 (min area/response 등, component cap 초과 등..)
    
    candidate_pair_count: int
    prefilter_rejection_count: int
    hard_gate_rejection_count: int
    rejection_count_by_reason: dict[str, int]
    compatible_edge_count: int
    primary_edge_count: int
    secondary_edge_count: int
    parent_child_relation_count: int
    ambiguous_relation_count: int
    singleton_group_count: int
    multilevel_group_count: int

@dataclass
class AssociationResult:
    groups: list[GroupChain]
    group_relations: list[GroupRelation]
    candidate_edges: list[CandiadateEdge]
    diagnostic: AssociationDiagnostic

class CrossScaleAssociationBuilder:
    def __init__(self, config: AssociationConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config, AssociationConfig):
            raise ValueError(f"configuratoin must be a AssociatoinConfig. we got {self.config}")

    def _check_components(self, level_results: dict[int, CCLevelResult]) -> AssociationDiagnostic:
        input_count_by_level: dict[int, int] = {}
        eligible_count_by_level: dict[int, int] = {}
        invalid_ids: list[str] = []
        clean_components: dict[int, list[ComponentRecord]] = {}
        
        for level, level_result in level_results.items():
            input_count_by_level[level] = len(level_result.components)
            eligible_list: list[ComponentRecord] = []
            for component in level_result.components:
                if component.validation_status == ValidationStatus.INVALID:
                    invalid_ids.append(component.component_id)
                else:
                    eligible_list.append(component)
            eligible_count_by_level[level] = len(eligible_list)
            clean_components[level] = eligible_list

        return clean_components, input_count_by_level, eligible_count_by_level, tuple(invalid_ids)
        # INVALID 객체는 지우고 ELIGIBLE 객체만 남겨서 반환해주도록 한다.
        # 해당 객체는 build -> build_candidates_edges로 순환        

    def _build_candidates_edges(self, comps_a: list[ComponentRecord], comps_b: list[ComponentRecord], level_a: int, level_b: int) -> tuple[list[CandiadateEdge], dict[str, int]]:
        # Make tensor an each bbox 
        tensor_boxA = torch.tensor([c.bbox for c in comps_a], dtype=torch.float32)
        tensor_boxB = torch.tensor([c.bbox for c in comps_b], dtype=torch.float32)

        iou = box_iou(tensor_boxA, tensor_boxB)

        x1 = torch.maximum(tensor_boxA[:, 0:1], tensor_boxB[:, 0].unsqueeze(0))  # (Na, Nb)
        y1 = torch.maximum(tensor_boxA[:, 1:2], tensor_boxB[:, 1].unsqueeze(0))
        x2 = torch.minimum(tensor_boxA[:, 2:3], tensor_boxB[:, 2].unsqueeze(0))
        y2 = torch.minimum(tensor_boxA[:, 3:4], tensor_boxB[:, 3].unsqueeze(0))
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)   # (Na, Nb)

        area_a = ((tensor_boxA[:, 2] - tensor_boxA[:, 0]) * (tensor_boxA[:, 3] - tensor_boxA[:, 1])).unsqueeze(1)  # (Na, 1)
        area_b = ((tensor_boxB[:, 2] - tensor_boxB[:, 0]) * (tensor_boxB[:, 3] - tensor_boxB[:, 1])).unsqueeze(0)  # (1, Nb)

        containment_a_in_b = inter / area_a
        containment_b_in_a = inter / area_b

        containment_matrix = (containment_a_in_b, containment_b_in_a)

        """
        dx = fine.centroid[0] - coarse.centroid[0]
        dy = fine.centroid[1] - coarse.centroid[1]

        pixel_distnace = sqrt(dx**2 + dy**2)
        image_diagonal = sqrt(width ** 2 + height ** 2)
        centroid_distance = pixel_distance / max(iamge_diagonal, eps)

        score = (weight_mask_iou * mask_iou + weight_symmetric_coverage
          * symmetric_coverage + weight_area_similarity * area_similairty
            + weight_centroid * centroid_similarity)

        """
        cx_a = torch.tensor([c.geometric_centroid[0] for c in comps_a])             # (Na,)
        cy_a = torch.tensor([c.geometric_centroid[1] for c in comps_a])
        cx_b = torch.tensor([c.geometric_centroid[0] for c in comps_b])             # (Nb, )
        cy_b = torch.tensor([c.geometric_centroid[1] for c in comps_b])

        centroid_distance = torch.sqrt((cx_a.unsqueeze(1) - cx_b.unsqueeze(0)) ** 2 + (cy_a.unsqueeze(1) - cy_b.unsqueeze(0)) ** 2)  #(Na, Nb)
        area_ratio = area_a / (area_b + self.config.epsilon)   # (Na, Nb)

        # response_mean은 M_tilde_l 정규화 값(0~1)의 평균이라, 절대차를 그대로 1에서 빼면 유사도가 됨.
        # candidate_mask 게이트에도 반영해서, 노이즈/실제 신호가 response 강도로 갈리는지 실험해본다.
        response_a = torch.tensor([c.response_mean for c in comps_a], dtype=torch.float32).unsqueeze(1)  # (Na,1)
        response_b = torch.tensor([c.response_mean for c in comps_b], dtype=torch.float32).unsqueeze(0)  # (1,Nb)
        response_similarity = 1.0 - torch.abs(response_a - response_b).clamp(max=1.0)  # (Na, Nb)

        candidate_mask = (
            (iou >= self.config.identity_iou_threshold)
            & (centroid_distance <= self.config.centroids_distance_threshold)
            & (area_ratio >= self.config.area_ratio_min)
            & (area_ratio <= self.config.area_ratio_max)
            & (response_similarity >= self.config.min_response_similarity)
        )  # (Na, Nb) bool

        # 어떤 기준 때문에 후보에서 떨어졌는지 사유별로 집계한다.
        # 기준 4개가 AND로 묶여 있어서 하나의 pair가 여러 사유에 동시에 걸릴 수 있음
        # (배타적 집계가 아님 -> 사유별 합이 전체 rejected pair 수보다 클 수 있음).
        # threshold를 어느 방향으로 움직여야 하는지 감이 아니라 데이터로 보기 위한 진단용 집계.
        rejected = ~candidate_mask
        reason_counts = {
            "iou_below_threshold": int((rejected & (iou < self.config.identity_iou_threshold)).sum().item()),
            "centroid_distance_exceeded": int((rejected & (centroid_distance > self.config.centroids_distance_threshold)).sum().item()),
            "area_ratio_out_of_range": int((rejected & ((area_ratio < self.config.area_ratio_min) | (area_ratio > self.config.area_ratio_max))).sum().item()),
            "response_similarity_below_gate": int((rejected & (response_similarity < self.config.min_response_similarity)).sum().item()),
        }

        symmetric_coverage = torch.minimum(containment_a_in_b, containment_b_in_a)

        centroid_similarity = 1.0 - (centroid_distance / self.config.centroids_distance_threshold).clamp(max=1.0)
        area_similarity = torch.min(area_a, area_b) / (torch.max(area_a, area_b) + self.config.epsilon)

        w_iou, w_coverage, w_centroid, w_response = self.config.score_weights
        score = (w_iou * iou + w_coverage * symmetric_coverage + w_centroid * centroid_similarity
                 + w_response * response_similarity)
        
        # is_primary_candidate = (
        #     symmetric_coverage >= self.config.min_symmetric_coverage 
        #     & iou >= self.config.min_iou
        #     & area_similarity >= self.config.min_area_similarity
        #     & centroid_distance <= self.config.max_centroid_distance
        # )
        
        # primary_score_v1 = (
        #     0.55 * symmetric_coverage + 
        #     0.30 * iou +
        #     0.10 * area_similarity + 
        #     0.05 * centroid_similarity
        # )

        # primary_score_v2 = (
        #     0.65 * symmetric_coverage + 
        #     0.35 * iou
        # )

        edges: list[CandiadateEdge] = []
        rows, cols = torch.nonzero(candidate_mask, as_tuple=True)
        for i, j in zip(rows.tolist(), cols.tolist()):
            comp_a, comp_b = comps_a[i], comps_b[j]
            edges.append(CandiadateEdge(
                edge_id=f"E-{comp_a.component_id}-{comp_b.component_id}",
                component_id_a=comp_a.component_id,
                component_id_b=comp_b.component_id,
                level_a=level_a,
                level_b=level_b,
                iou=float(iou[i, j]),
                containment_a_in_b=float(containment_a_in_b[i, j]),
                containment_b_in_a=float(containment_b_in_a[i, j]),
                centroid_distance=float(centroid_distance[i, j]),
                area_ratio=float(area_ratio[i, j]),
                score=float(score[i, j]),                                  # score_weights로 계산 — 별도로 정리 필요
                is_parimary=False,                          # primary 승격은 다음 단계 몫
                area_similarity=float(area_similarity[i, j]),
            ))

        return edges, reason_counts

    def _promote_primary_edges(self, edges: list[CandiadateEdge]) -> list[CandiadateEdge]:
        best_for_a: dict[str, CandiadateEdge] = {}
        for e in edges:
            if e.component_id_a not in best_for_a or e.score > best_for_a[e.component_id_a].score:
                best_for_a[e.component_id_a] = e

        best_for_b: dict[str, CandiadateEdge] = {}
        for e in edges:
            if e.component_id_b not in best_for_b or e.score > best_for_b[e.component_id_b].score:
                best_for_b[e.component_id_b] = e

        for e in edges:
            if best_for_a[e.component_id_a] is e and best_for_b[e.component_id_b] is e:
                e.is_parimary = True

        return edges
    
    def _build_groups(self, primary_edges: list[CandiadateEdge], all_component_ids: set[str],
                   component_level: dict[str, int]) -> list[GroupChain]:
        # all_component_ids는 set이라 순회 순서가 PYTHONHASHSEED에 따라 프로세스마다 달라질 수
        # 있다 (Jitter에서 hash() 대신 crc32를 쓴 것과 같은 이유). 여기서 순서가 흔들리면
        # group_id("G00000" 등)가 프로세스마다 바뀌고, 그 group_id는 Jitter의 crc32 seed key에
        # 그대로 들어가므로 crc32로 고정한 재현성이 통째로 무의미해진다. 그래서 정렬된 순서로만
        # 순회하고, 최종 group_id 인덱스도 그룹의 실제 내용(정렬된 member id)으로 정렬해서 매긴다.
        sorted_component_ids = sorted(all_component_ids)

        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)          # 처음 보는 애는 자기 자신이 root
            while parent[x] != x:               # 자기 자신을 가리키는 뿌리가 아닐 때만 수행
                parent[x] = parent[parent[x]]  # path compression (다음 find를 더 빠르게)
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            root_x, root_y = find(x), find(y)
            if root_x != root_y:
                parent[root_x] = root_y

        for cid in sorted_component_ids:
            find(cid)                        # 전부 등록 (singleton도 root로 존재해야 함)

        for e in primary_edges:
            union(e.component_id_a, e.component_id_b)

        groups_by_root: dict[str, list[str]] = {}
        for cid in sorted_component_ids:
            groups_by_root.setdefault(find(cid), []).append(cid)

        # root 자체도 set 순회에서 나온 임의의 문자열이라 root 기준 순서는 안정적이지 않다.
        # 그룹의 실제 내용(정렬된 member id 튜플)으로 정렬해야 프로세스와 무관하게 항상 같은
        # 순서, 같은 group_id가 나온다.
        member_lists_sorted = sorted(groups_by_root.values(), key=lambda ids: tuple(sorted(ids)))

        groups: list[GroupChain] = []
        for idx, member_ids in enumerate(member_lists_sorted):
            member_ids_sorted = sorted(member_ids, key=lambda cid: (component_level[cid], cid))
            groups.append(GroupChain(
                group_id=f"G{idx:05d}",
                member_component_ids=tuple(member_ids_sorted),
                levels=tuple(component_level[cid] for cid in member_ids_sorted),
                primary_edge_ids=tuple(
                    e.edge_id for e in primary_edges
                    if e.component_id_a in member_ids_sorted or e.component_id_b in member_ids_sorted
                ),
            ))
        return groups



    def build(self, level_results: dict[int, CCLevelResult]) -> AssociationResult:
        clean_components, input_count_by_level, eligible_count_by_level, invalid_ids = self._check_components(level_results)

        levels = sorted(clean_components.keys())
        all_candidate_edges: list[CandiadateEdge] = []
        total_candidate_pairs = 0
        rejection_count_by_reason: dict[str, int] = {}

        for level_a, level_b in zip(levels[:-1], levels[1:]):
            comps_a = clean_components[level_a]   # 이미 ELIGIBLE만 걸러진 리스트
            comps_b = clean_components[level_b]
            total_candidate_pairs += len(comps_a) * len(comps_b)

            if not comps_a or not comps_b:
                # 둘 중 하나라도 비어있으면 pair 자체가 0개이니 후보 edge도 0개다.
                # torch.tensor([])의 shape가 (0,)라서(=(0,4)가 아님) box_iou가 그대로
                # IndexError를 낸다 -- 밋밋한 이미지/저레벨 degenerate/공격적인 threshold-filter
                # 설정에서 실제로 발생할 수 있는 경우라 반드시 가드해야 한다.
                continue

            edges, reason_counts = self._build_candidates_edges(comps_a, comps_b, level_a, level_b)
            for reason, count in reason_counts.items():
                rejection_count_by_reason[reason] = rejection_count_by_reason.get(reason, 0) + count
            edges = self._promote_primary_edges(edges)
            all_candidate_edges.extend(edges)

        all_component_ids: set[str] = set()
        component_level : dict[str, int] = {}

        for level in levels:
            for component in clean_components[level]:
                all_component_ids.add(component.component_id)
                component_level[component.component_id] = level

        primary_edges = [e for e in all_candidate_edges if e.is_parimary]
        groups = self._build_groups(primary_edges, all_component_ids, component_level)

        component_to_group: dict[str, str] = {}
        for group in groups:
            for cid in group.member_component_ids:
                component_to_group[cid] = group.group_id

        # 서로 다른 그룹을 잇는 candidate edge만 골라서, 그룹 쌍(group_x, group_y)별로 모은다.
        # (양 끝이 같은 그룹이면 이미 primary chain으로 합쳐진 것이니 관계로 만들 필요 없음)
        edges_by_group_pair: dict[tuple[str, str], list[CandiadateEdge]] = {}
        for e in all_candidate_edges:
            group_a = component_to_group[e.component_id_a]
            group_b = component_to_group[e.component_id_b]
            if group_a == group_b:
                continue
            pair_key = tuple(sorted((group_a, group_b)))
            edges_by_group_pair.setdefault(pair_key, []).append(e)

        group_relations: list[GroupRelation] = []
        for idx, ((group_x, group_y), pair_edges) in enumerate(edges_by_group_pair.items()):
            # 같은 그룹 쌍을 잇는 edge가 여러 개면, score가 제일 높은 걸 대표 근거로 쓴다.
            best_edge = max(pair_edges, key=lambda e: e.score)

            if best_edge.containment_a_in_b >= self.config.parent_containment_threshold:
                # a가 b 안에 대부분 포함 -> b쪽 그룹이 parent, a쪽 그룹이 child
                source_group, target_group = component_to_group[best_edge.component_id_b], component_to_group[best_edge.component_id_a]
                relation_type, directed = RelationType.PARENT_CHILD, True
            elif best_edge.containment_b_in_a >= self.config.parent_containment_threshold:
                source_group, target_group = component_to_group[best_edge.component_id_a], component_to_group[best_edge.component_id_b]
                relation_type, directed = RelationType.PARENT_CHILD, True
            else:
                source_group, target_group = group_x, group_y
                relation_type, directed = RelationType.AMBIGUOUS, False

            group_relations.append(GroupRelation(
                relation_id=f"R{idx:05d}",
                relatoin_type=relation_type,
                source_group_id=source_group,
                target_group_id=target_group,
                source_component_edge_ids=tuple(e.edge_id for e in pair_edges),
                score=float(best_edge.score),
                directed=directed,
            ))
        
        parent_child_count = sum(1 for r in group_relations if r.relatoin_type == RelationType.PARENT_CHILD)
        ambiguous_count = sum(1 for r in group_relations if r.relatoin_type == RelationType.AMBIGUOUS)
        singleton_count = sum(1 for g in groups if len(g.member_component_ids) == 1)
        multilevel_count = sum(1 for g in groups if len(g.member_component_ids) > 1)

        diagnostic = AssociationDiagnostic(
            input_component_count_by_level=input_count_by_level,
            eligible_component_count_by_level=eligible_count_by_level,
            invalid_components_ids=invalid_ids,
            filtered_components_ids=(),   # Post-CC filtering 아직 미구현이라 항상 빈 값

            candidate_pair_count=total_candidate_pairs,
            prefilter_rejection_count=0,  # 별도 prefilter 단계 없음 (전부 하나의 hard gate로 처리)
            hard_gate_rejection_count=total_candidate_pairs - len(all_candidate_edges),
            # 사유별 집계는 배타적이지 않음 -- 한 pair가 여러 기준에 동시에 걸릴 수 있어서
            # 값의 합이 hard_gate_rejection_count보다 클 수 있음 (자세한 내용은 _build_candidates_edges 참고)
            rejection_count_by_reason=rejection_count_by_reason,
            compatible_edge_count=len(all_candidate_edges),
            primary_edge_count=len(primary_edges),
            secondary_edge_count=len(all_candidate_edges) - len(primary_edges),
            parent_child_relation_count=parent_child_count,
            ambiguous_relation_count=ambiguous_count,
            singleton_group_count=singleton_count,
            multilevel_group_count=multilevel_count,
        )

        return AssociationResult(
            groups=groups,
            group_relations=group_relations,
            candidate_edges=all_candidate_edges,
            diagnostic=diagnostic,
        )