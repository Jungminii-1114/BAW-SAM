"""
[Input] 
Components by level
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
import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class AssociationConfig:
    maximum_level_gap: int
    identity_iou_threshold: float
    centroids_distance_threshold: float
    
    area_ratio_min: float
    area_ratio_max: float

    score_weights: tuple[float]
    use_mutual_best: bool
    parent_containment_threshold: float
    maximum_parents: int
    maximum_children: int

    epsilon: float
    strict_validation: bool

@dataclass
class CandiateEdge:
    pass

@dataclass
class GroupChain:
    pass

@dataclass
class GroupRelation:
    relation_id: str
    relation_type: float # 수정 필요 
    source_group_id: str
    target_group_id: str
    source_component_edge_ids: tuple[str]
    
    score: float
    directed: bool
    metadata: Optional[dict] = None

@dataclass
class AssociationResult:
    pass

@dataclass
class AssociatoinDiagnostic:
    input_component_count_by_level: int
    eligible_component_count_by_level: int
    invalid_components_ids: tuple[str]
    filtered_components_ids: tuple[str]
    
    candidate_pair_count: int
    prefilter_rejection_count: int
    hard_gate_rejectoin_count: int
    rejection_count_by_reason: int
    compatible_edge_count: int
    primary_edge_count: int
    secondary_edge_count: int
    parent_child_relation_count: int
    ambiguous_relation_count: int
    singleton_group_count: int
    multilevel_group_count: int
    


class CrossScaleAssociationBuilder:
    def __init__(self, config: AssociationConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config, AssociationConfig):
            raise ValueError(f"configuratoin must be a AssociatoinConfig. we got {self.config}")

    def _make_associatoin(self, ):
        pass