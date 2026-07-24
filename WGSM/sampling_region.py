import numpy as np
from enum import Enum

from dataclasses import dataclass

from conservative_crossScale_association import RelationType, AssociationResult
from CC import CCLevelResult

@dataclass
class SamplingRegionConfig: 
    """
    This is the configuratoin class that configures the entire sampling region class
    """

@dataclass
class RegionTier(str, Enum):
    TIGHT = "tight"
    MEDIUM = "medium"
    CONTEXT = "context"

@dataclass(frozen=True)
class BoxXYXY:
    x1: int
    x2: int
    
    y1: int
    y2: int

@dataclass
class RegoinBox:
    tire: RegionTier
    bbox: BoxXYXY
    margin_px: float
    margin_ratio: float

@dataclass
class SamplingRegion:
    region_id: str
    group_id: str
    
    support                         # bbox + local mask combination or other representation

    bbox: BoxXYXY
    area
    response_mean: float
    response_sum: float
    levels: tuple[int, ...]

@dataclass
class GroupSupport:
    group_id: str
    member_components_ids: tuple[str, ...]

    bbox: BoxXYXY
    support_mask: np.ndarray
    area: int

    levels: tuple[int, ...]
    source_component_count: int

@dataclass
class SamplingRegionResult:
    regions: list[SamplingRegion]
    group_relations: RelationType

class SamplingRegionBuilder:
    def __init__(self, ):
        pass

    def _validate_config(self) -> None:
        pass

    def _check_copmonents(self, ) -> None:
        pass

    def build(self, level_results: dict[int, CCLevelResult], association_result: AssociationResult, img_shpae: tuple[int, int]) -> SamplingRegionResult:
        pass