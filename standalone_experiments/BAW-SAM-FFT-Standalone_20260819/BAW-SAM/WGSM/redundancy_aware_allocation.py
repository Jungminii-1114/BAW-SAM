"""Controlled region-overlap penalty for WGSM budget allocation.

The intervention changes only region scores before the existing largest-
remainder quota allocator. Candidate coordinates, qualities, uniform fraction,
total budget, QD selection, SAM, and postprocessing remain frozen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from budget_controller import FinalQuery, RegionCandidatePool


@dataclass(frozen=True)
class RedundancyPolicy:
    name: str
    overlap_threshold: float = 0.50
    minimum_score_factor: float = 0.25
    penalty_power: float = 1.0

    def validate(self) -> None:
        if not self.name:
            raise ValueError("policy name must be non-empty")
        if not 0.0 <= self.overlap_threshold < 1.0:
            raise ValueError("overlap_threshold must be in [0, 1)")
        if not 0.0 < self.minimum_score_factor <= 1.0:
            raise ValueError("minimum_score_factor must be in (0, 1]")
        if self.penalty_power <= 0.0:
            raise ValueError("penalty_power must be positive")


SUPPORT_IOU_SOFT_V1 = RedundancyPolicy(name="support_iou_soft_v1")
# Association already suppresses large overlaps (observed max support IoU
# 0.314 in the smoke set).  V2 therefore uses the original continuously
# overlap-proportional idea: score_factor = max(0.50, 1 - IoU).  The 0.50 floor
# keeps the small 32-point weighted branch conservative.
SUPPORT_IOU_CONTINUOUS_V2 = RedundancyPolicy(
    name="support_iou_continuous_v2",
    overlap_threshold=0.0,
    minimum_score_factor=0.50,
)
DEFAULT_POLICIES = (SUPPORT_IOU_SOFT_V1, SUPPORT_IOU_CONTINUOUS_V2)
POLICIES_BY_NAME: Mapping[str, RedundancyPolicy] = {
    policy.name: policy for policy in DEFAULT_POLICIES
}


@dataclass(frozen=True)
class _Support:
    region_id: str
    x1: int
    y1: int
    x2: int
    y2: int
    mask: np.ndarray
    area: int


def _bbox_xyxy(box) -> tuple[int, int, int, int]:
    if all(hasattr(box, key) for key in ("x1", "y1", "x2", "y2")):
        return int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return tuple(int(value) for value in box)
    raise TypeError(f"unsupported bbox: {box!r}")


def _supports(regions: Iterable) -> dict[str, _Support]:
    result: dict[str, _Support] = {}
    for region in regions:
        base = region.base_support
        mask = np.asarray(base.support_mask, dtype=bool)
        x1, y1, x2, y2 = _bbox_xyxy(base.bbox)
        if mask.shape != (max(0, y2 - y1), max(0, x2 - x1)):
            raise ValueError(
                f"support/bbox mismatch for {region.region_id!r}: "
                f"mask={mask.shape}, bbox={(x1, y1, x2, y2)}"
            )
        result[str(region.region_id)] = _Support(
            region_id=str(region.region_id),
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            mask=mask,
            area=int(mask.sum()),
        )
    return result


def support_iou(a: _Support, b: _Support) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    a_crop = a.mask[iy1 - a.y1 : iy2 - a.y1, ix1 - a.x1 : ix2 - a.x1]
    b_crop = b.mask[iy1 - b.y1 : iy2 - b.y1, ix1 - b.x1 : ix2 - b.x1]
    intersection = int(np.logical_and(a_crop, b_crop).sum())
    union = int(a.area + b.area - intersection)
    return float(intersection / union) if union > 0 else 0.0


def _score_factor(max_iou: float, policy: RedundancyPolicy) -> float:
    if max_iou <= policy.overlap_threshold:
        return 1.0
    normalized_novelty = (1.0 - max_iou) / (1.0 - policy.overlap_threshold)
    factor = normalized_novelty ** policy.penalty_power
    return float(max(policy.minimum_score_factor, min(1.0, factor)))


def annotate_redundancy_options(
    pools: Sequence[RegionCandidatePool],
    regions: Sequence,
    policies: Sequence[RedundancyPolicy] = DEFAULT_POLICIES,
) -> tuple[list[RegionCandidatePool], dict]:
    """Precompute alternative scores without changing shared pool scores."""

    supports = _supports(regions)
    for policy in policies:
        policy.validate()
    ranked = sorted(pools, key=lambda pool: (-float(pool.score), str(pool.region_id)))
    prior_supports: list[_Support] = []
    options_by_region: dict[str, dict] = {}

    for pool in ranked:
        region_id = str(pool.region_id)
        support = supports.get(region_id)
        max_iou = 0.0
        if support is not None and support.area > 0:
            max_iou = max(
                (support_iou(support, previous) for previous in prior_supports),
                default=0.0,
            )
            prior_supports.append(support)
        options = {}
        for policy in policies:
            factor = _score_factor(max_iou, policy)
            options[policy.name] = {
                "policy": policy.name,
                "original_score": float(pool.score),
                "effective_score": float(pool.score) * factor,
                "score_factor": factor,
                "max_higher_score_support_iou": float(max_iou),
                "penalized": bool(factor < 1.0 - 1e-12),
                "overlap_threshold": float(policy.overlap_threshold),
                "minimum_score_factor": float(policy.minimum_score_factor),
            }
        options_by_region[region_id] = options

    annotated = []
    for pool in pools:
        metadata = dict(pool.metadata or {})
        metadata["redundancy_options"] = options_by_region[str(pool.region_id)]
        annotated.append(replace(pool, metadata=metadata))

    diagnostics = {}
    for policy in policies:
        values = [options_by_region[str(pool.region_id)][policy.name] for pool in pools]
        penalized = [value for value in values if value["penalized"]]
        diagnostics[policy.name] = {
            "region_count": len(values),
            "penalized_region_count": len(penalized),
            "mean_score_factor": float(np.mean([v["score_factor"] for v in values]))
            if values
            else 1.0,
            "min_score_factor": min((v["score_factor"] for v in values), default=1.0),
            "max_support_iou": max(
                (v["max_higher_score_support_iou"] for v in values), default=0.0
            ),
        }
    return annotated, diagnostics


def materialize_redundancy_policy(
    pools: Sequence[RegionCandidatePool],
    policy_name: str | None,
) -> list[RegionCandidatePool]:
    if policy_name in (None, "", "none"):
        return list(pools)
    if policy_name not in POLICIES_BY_NAME:
        raise ValueError(
            f"unknown redundancy policy {policy_name!r}; "
            f"expected one of {sorted(POLICIES_BY_NAME)}"
        )

    materialized = []
    for pool in pools:
        option = (pool.metadata or {}).get("redundancy_options", {}).get(policy_name)
        if option is None:
            raise RuntimeError(
                f"region {pool.region_id!r} has no redundancy option for {policy_name!r}"
            )
        candidates = []
        for candidate in pool.candidates:
            metadata = dict(candidate.metadata or {})
            metadata["redundancy_allocation"] = dict(option)
            candidates.append(replace(candidate, metadata=metadata))
        materialized.append(
            replace(pool, score=float(option["effective_score"]), candidates=candidates)
        )
    return materialized


def summarize_selected_redundancy(final_queries: Sequence[FinalQuery]) -> dict:
    selected = [
        (query.metadata or {}).get("redundancy_allocation")
        for query in final_queries
        if (query.metadata or {}).get("redundancy_allocation") is not None
    ]
    return {
        "selected_query_count": len(selected),
        "penalized_selected_query_count": sum(item["penalized"] for item in selected),
        "selected_region_count": len(
            {
                query.region_id
                for query in final_queries
                if (query.metadata or {}).get("redundancy_allocation") is not None
            }
        ),
        "mean_selected_score_factor": float(
            np.mean([item["score_factor"] for item in selected])
        )
        if selected
        else 1.0,
        "min_selected_score_factor": min(
            (item["score_factor"] for item in selected), default=1.0
        ),
    }
