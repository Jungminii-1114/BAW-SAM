"""Controlled support-based interiorization for WGSM point candidates.

The Phase 23F audit showed a sharp increase in query hit rate immediately
inside the true object boundary.  Ground-truth masks are unavailable at
inference time, so this module uses the already-computed WGSM sampling-region
support as a class-agnostic proxy.  It does *not* alter the response map,
region score, quota, or point budget.

The intervention is deliberately variant-local:

1. ``annotate_interiorization_options`` precomputes alternative coordinates
   while preserving every original candidate coordinate.
2. BudgetController selects from the untouched shared pool.
3. ``materialize_selected_interiorization`` swaps coordinates only after
   selection, so paired variants retain exactly the same candidate identities.
3. Full provenance (original coordinate, before/after support depth, shift,
   and reason) remains attached to the selected FinalQuery.

Only H2 is corrected in the first controlled experiment.  H1 and H3 already
showed useful query efficiency and are therefore kept frozen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from budget_controller import FinalQuery, RegionCandidate, RegionCandidatePool


@dataclass(frozen=True)
class InteriorizationPolicy:
    """One preregistered support-depth intervention."""

    name: str
    target_depth_px: float
    stages: tuple[str, ...] = ("H2",)
    max_shift_px: float = 24.0
    min_depth_gain_px: float = 0.5

    def validate(self) -> None:
        if not self.name:
            raise ValueError("InteriorizationPolicy.name must be non-empty")
        if self.target_depth_px <= 0:
            raise ValueError("target_depth_px must be positive")
        if self.max_shift_px <= 0:
            raise ValueError("max_shift_px must be positive")
        if self.min_depth_gain_px < 0:
            raise ValueError("min_depth_gain_px must be nonnegative")
        if not self.stages:
            raise ValueError("stages must be non-empty")


H2_SUPPORT_D3 = InteriorizationPolicy(
    name="h2_support_d3",
    target_depth_px=3.0,
)

H2_SUPPORT_D5 = InteriorizationPolicy(
    name="h2_support_d5",
    target_depth_px=5.0,
)

DEFAULT_POLICIES: tuple[InteriorizationPolicy, ...] = (
    H2_SUPPORT_D3,
    H2_SUPPORT_D5,
)

POLICIES_BY_NAME: Mapping[str, InteriorizationPolicy] = {
    policy.name: policy for policy in DEFAULT_POLICIES
}


@dataclass(frozen=True)
class _SupportRecord:
    region_id: str
    x1: int
    y1: int
    mask: np.ndarray
    distance: np.ndarray


def _bbox_xyxy(box) -> tuple[int, int, int, int]:
    if all(hasattr(box, name) for name in ("x1", "y1", "x2", "y2")):
        return int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return tuple(int(value) for value in box)
    raise TypeError(f"Unsupported support bbox: {box!r}")


def _build_support_cache(regions: Iterable) -> dict[str, _SupportRecord]:
    cache: dict[str, _SupportRecord] = {}
    for region in regions:
        region_id = str(region.region_id)
        support = region.base_support
        mask = np.asarray(support.support_mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError(
                f"Support mask for {region_id!r} must be 2-D, got {mask.shape}"
            )
        x1, y1, x2, y2 = _bbox_xyxy(support.bbox)
        expected = (max(0, y2 - y1), max(0, x2 - x1))
        if mask.shape != expected:
            raise ValueError(
                f"Support/bbox mismatch for {region_id!r}: "
                f"mask={mask.shape}, bbox_shape={expected}"
            )
        try:
            from scipy import ndimage as ndi

            distance = ndi.distance_transform_edt(mask).astype(np.float32)
        except ImportError:  # pragma: no cover - server environment has scipy.
            import cv2

            distance = cv2.distanceTransform(
                mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            ).astype(np.float32)
        cache[region_id] = _SupportRecord(
            region_id=region_id,
            x1=x1,
            y1=y1,
            mask=mask,
            distance=distance,
        )
    return cache


def _depth_at(record: _SupportRecord, x: float, y: float) -> float:
    local_x = int(round(float(x) - record.x1))
    local_y = int(round(float(y) - record.y1))
    height, width = record.mask.shape
    if not (0 <= local_x < width and 0 <= local_y < height):
        return 0.0
    if not record.mask[local_y, local_x]:
        return 0.0
    return float(record.distance[local_y, local_x])


def _compute_option(
    candidate: RegionCandidate,
    record: _SupportRecord,
    policy: InteriorizationPolicy,
) -> dict:
    """Find the nearest support pixel that reaches the requested depth.

    The nearest feasible pixel is preferred over the global distance peak so
    the candidate keeps its local structural meaning.  If the support is too
    thin to reach the requested depth, the deepest reachable pixel within the
    bounded search window is used, provided it improves depth.
    """

    original_x = float(candidate.x)
    original_y = float(candidate.y)
    before_depth = _depth_at(record, original_x, original_y)
    base = {
        "available": True,
        "applied": False,
        "reason": "already_deep_enough",
        "original_x": original_x,
        "original_y": original_y,
        "corrected_x": original_x,
        "corrected_y": original_y,
        "before_support_depth_px": before_depth,
        "after_support_depth_px": before_depth,
        "target_support_depth_px": float(policy.target_depth_px),
        "shift_px": 0.0,
        "region_id": record.region_id,
    }
    if before_depth >= policy.target_depth_px:
        return base
    if not record.mask.any():
        return {**base, "available": False, "reason": "empty_support"}

    local_x = original_x - record.x1
    local_y = original_y - record.y1
    height, width = record.mask.shape
    radius = float(policy.max_shift_px)
    x_lo = max(0, int(np.floor(local_x - radius)))
    x_hi = min(width, int(np.ceil(local_x + radius)) + 1)
    y_lo = max(0, int(np.floor(local_y - radius)))
    y_hi = min(height, int(np.ceil(local_y + radius)) + 1)
    if x_lo >= x_hi or y_lo >= y_hi:
        return {**base, "available": False, "reason": "support_outside_search_window"}

    window_mask = record.mask[y_lo:y_hi, x_lo:x_hi]
    window_distance = record.distance[y_lo:y_hi, x_lo:x_hi]
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    shift_sq = (xx.astype(float) - local_x) ** 2 + (yy.astype(float) - local_y) ** 2
    within_shift = shift_sq <= radius**2 + 1e-6
    support_valid = window_mask & within_shift
    if not support_valid.any():
        return {**base, "available": False, "reason": "no_support_within_max_shift"}

    target_valid = support_valid & (window_distance >= policy.target_depth_px)
    if target_valid.any():
        valid = target_valid
        reason = "nearest_target_depth"
        # Distance is the primary objective. A tiny negative depth term makes
        # ties deterministic in favor of the safer interior point.
        objective = shift_sq - 1e-4 * window_distance
        objective[~valid] = np.inf
        rel_y, rel_x = np.unravel_index(np.argmin(objective), objective.shape)
    else:
        valid = support_valid
        reason = "deepest_reachable_support"
        max_depth = float(np.max(window_distance[valid]))
        deepest = valid & np.isclose(window_distance, max_depth, atol=1e-6)
        objective = shift_sq.copy()
        objective[~deepest] = np.inf
        rel_y, rel_x = np.unravel_index(np.argmin(objective), objective.shape)

    corrected_local_x = float(x_lo + rel_x)
    corrected_local_y = float(y_lo + rel_y)
    corrected_x = float(record.x1 + corrected_local_x)
    corrected_y = float(record.y1 + corrected_local_y)
    after_depth = _depth_at(record, corrected_x, corrected_y)
    shift_px = hypot(corrected_x - original_x, corrected_y - original_y)

    if after_depth < before_depth + policy.min_depth_gain_px:
        return {**base, "reason": "insufficient_depth_gain"}
    if shift_px > policy.max_shift_px + 1e-6:
        return {**base, "available": False, "reason": "max_shift_violation"}

    return {
        **base,
        "applied": shift_px > 1e-6,
        "reason": reason,
        "corrected_x": corrected_x,
        "corrected_y": corrected_y,
        "after_support_depth_px": after_depth,
        "shift_px": float(shift_px),
    }


def annotate_interiorization_options(
    pools: Sequence[RegionCandidatePool],
    regions: Sequence,
    policies: Sequence[InteriorizationPolicy] = DEFAULT_POLICIES,
) -> tuple[list[RegionCandidatePool], dict]:
    """Attach alternative coordinates without changing original candidates."""

    for policy in policies:
        policy.validate()
    policy_names = [policy.name for policy in policies]
    if len(policy_names) != len(set(policy_names)):
        raise ValueError("Interiorization policy names must be unique")

    supports = _build_support_cache(regions)
    counters = {
        policy.name: {
            "eligible": 0,
            "moved": 0,
            "unavailable": 0,
            "shift_sum_px": 0.0,
            "depth_gain_sum_px": 0.0,
        }
        for policy in policies
    }
    annotated_pools: list[RegionCandidatePool] = []

    for pool in pools:
        record = supports.get(str(pool.region_id))
        annotated_candidates: list[RegionCandidate] = []
        for candidate in pool.candidates:
            metadata = dict(candidate.metadata or {})
            options = dict(metadata.get("interiorization_options", {}))
            for policy in policies:
                if candidate.source_stage not in policy.stages:
                    continue
                counters[policy.name]["eligible"] += 1
                if record is None:
                    option = {
                        "available": False,
                        "applied": False,
                        "reason": "missing_region_support",
                        "original_x": float(candidate.x),
                        "original_y": float(candidate.y),
                        "corrected_x": float(candidate.x),
                        "corrected_y": float(candidate.y),
                        "before_support_depth_px": 0.0,
                        "after_support_depth_px": 0.0,
                        "target_support_depth_px": float(policy.target_depth_px),
                        "shift_px": 0.0,
                        "region_id": str(pool.region_id),
                    }
                else:
                    option = _compute_option(candidate, record, policy)
                options[policy.name] = option
                if not option["available"]:
                    counters[policy.name]["unavailable"] += 1
                if option["applied"]:
                    counters[policy.name]["moved"] += 1
                    counters[policy.name]["shift_sum_px"] += option["shift_px"]
                    counters[policy.name]["depth_gain_sum_px"] += (
                        option["after_support_depth_px"]
                        - option["before_support_depth_px"]
                    )
            metadata["interiorization_options"] = options
            annotated_candidates.append(replace(candidate, metadata=metadata))
        annotated_pools.append(replace(pool, candidates=annotated_candidates))

    diagnostics = {}
    for policy in policies:
        values = counters[policy.name]
        moved = int(values["moved"])
        diagnostics[policy.name] = {
            "eligible_candidate_count": int(values["eligible"]),
            "moved_candidate_count": moved,
            "unavailable_candidate_count": int(values["unavailable"]),
            "mean_shift_px": (
                float(values["shift_sum_px"] / moved) if moved else 0.0
            ),
            "mean_depth_gain_px": (
                float(values["depth_gain_sum_px"] / moved) if moved else 0.0
            ),
            "target_depth_px": float(policy.target_depth_px),
            "max_shift_px": float(policy.max_shift_px),
            "stages": list(policy.stages),
        }
    return annotated_pools, diagnostics


def materialize_interiorization_policy(
    pools: Sequence[RegionCandidatePool],
    policy_name: str | None,
) -> list[RegionCandidatePool]:
    """Return variant-local pools with one precomputed policy materialized."""

    if policy_name in (None, "", "none"):
        return list(pools)
    if policy_name not in POLICIES_BY_NAME:
        raise ValueError(
            f"Unknown interiorization policy {policy_name!r}; "
            f"expected one of {sorted(POLICIES_BY_NAME)}"
        )

    materialized: list[RegionCandidatePool] = []
    for pool in pools:
        candidates: list[RegionCandidate] = []
        for candidate in pool.candidates:
            if candidate.source_stage not in POLICIES_BY_NAME[policy_name].stages:
                candidates.append(candidate)
                continue
            metadata = dict(candidate.metadata or {})
            option = metadata.get("interiorization_options", {}).get(policy_name)
            if option is None:
                raise RuntimeError(
                    f"Candidate in region {pool.region_id!r} has no precomputed "
                    f"option for {policy_name!r}"
                )
            provenance = {**option, "policy": policy_name}
            metadata["interiorization"] = provenance
            candidates.append(
                replace(
                    candidate,
                    x=float(option["corrected_x"]),
                    y=float(option["corrected_y"]),
                    metadata=metadata,
                )
            )
        materialized.append(replace(pool, candidates=candidates))
    return materialized


def materialize_selected_interiorization(
    final_queries: Sequence[FinalQuery],
    policy_name: str | None,
) -> list[FinalQuery]:
    """Apply one precomputed option after selection.

    Applying the coordinate change after BudgetController allocation is
    essential for a causal comparison: corrected coordinates must not alter
    the diversity term and silently select a different H2 candidate.
    """

    if policy_name in (None, "", "none"):
        return list(final_queries)
    policy = POLICIES_BY_NAME.get(policy_name)
    if policy is None:
        raise ValueError(
            f"Unknown interiorization policy {policy_name!r}; "
            f"expected one of {sorted(POLICIES_BY_NAME)}"
        )

    materialized: list[FinalQuery] = []
    for query in final_queries:
        if query.source_stage not in policy.stages:
            materialized.append(query)
            continue
        metadata = dict(query.metadata or {})
        option = metadata.get("interiorization_options", {}).get(policy_name)
        if option is None:
            raise RuntimeError(
                f"Selected {query.source_stage} query in region "
                f"{query.region_id!r} has no option for {policy_name!r}"
            )
        metadata["interiorization"] = {**option, "policy": policy_name}
        materialized.append(
            replace(
                query,
                x=float(option["corrected_x"]),
                y=float(option["corrected_y"]),
                metadata=metadata,
            )
        )
    return materialized


def enforce_minimum_h2_queries(
    final_queries: Sequence[FinalQuery],
    pools: Sequence[RegionCandidatePool],
    minimum_h2: int,
    dedup_radius_px: float = 3.0,
) -> tuple[list[FinalQuery], dict]:
    """Deterministically expose H2 while preserving total point budget.

    The lowest-quality selected non-H2 weighted queries are replaced by the
    highest-quality feasible H2 candidates.  Uniform queries are never
    replaced.  The same operation is run before coordinate correction in both
    paired arms, guaranteeing an identical selected H2 set.
    """

    if minimum_h2 < 0:
        raise ValueError("minimum_h2 must be nonnegative")
    selected = list(final_queries)
    before = sum(query.source_stage == "H2" for query in selected)
    target = int(minimum_h2)
    if target == 0 or before >= target:
        return selected, {
            "target": target,
            "before": before,
            "after": before,
            "forced": 0,
        }

    victims = sorted(
        (
            index
            for index, query in enumerate(selected)
            if query.source_stage not in (None, "H2")
        ),
        key=lambda index: (
            selected[index].quality,
            selected[index].source_stage or "",
            selected[index].region_id or "",
            selected[index].y,
            selected[index].x,
            index,
        ),
    )
    h2_candidates = sorted(
        (
            (str(pool.region_id), candidate)
            for pool in pools
            for candidate in pool.candidates
            if candidate.source_stage == "H2"
        ),
        key=lambda item: (
            -item[1].quality,
            item[0],
            item[1].y,
            item[1].x,
        ),
    )

    forced = 0
    used_victims: set[int] = set()
    for region_id, candidate in h2_candidates:
        if before + forced >= target:
            break
        chosen_victim = None
        for victim_index in victims:
            if victim_index in used_victims:
                continue
            if any(
                index != victim_index
                and hypot(candidate.x - query.x, candidate.y - query.y)
                < dedup_radius_px
                for index, query in enumerate(selected)
            ):
                continue
            chosen_victim = victim_index
            break
        if chosen_victim is None:
            continue

        victim = selected[chosen_victim]
        metadata = dict(candidate.metadata or {})
        metadata["h2_min_forced"] = True
        metadata["h2_min_replaced_stage"] = victim.source_stage
        selected[chosen_victim] = replace(
            victim,
            x=float(candidate.x),
            y=float(candidate.y),
            source="weighted",
            region_id=region_id,
            quality=float(candidate.quality),
            source_stage="H2",
            metadata=metadata,
        )
        used_victims.add(chosen_victim)
        forced += 1

    after = sum(query.source_stage == "H2" for query in selected)
    if after < target:
        raise RuntimeError(
            f"Could not satisfy minimum H2 target: target={target}, "
            f"before={before}, after={after}"
        )
    return selected, {
        "target": target,
        "before": before,
        "after": after,
        "forced": forced,
    }


def summarize_selected_interiorization(
    final_queries: Sequence[FinalQuery],
) -> dict:
    """Summarize actually selected corrected queries, not the full pool."""

    selected = []
    for query in final_queries:
        metadata = query.metadata or {}
        provenance = metadata.get("interiorization")
        if provenance is not None:
            selected.append(provenance)
    moved = [item for item in selected if item.get("applied", False)]
    return {
        "selected_candidate_count": len(selected),
        "selected_moved_count": len(moved),
        "selected_unavailable_count": sum(
            not item.get("available", False) for item in selected
        ),
        "selected_mean_shift_px": (
            float(np.mean([item["shift_px"] for item in moved])) if moved else 0.0
        ),
        "selected_mean_depth_before_px": (
            float(np.mean([item["before_support_depth_px"] for item in moved]))
            if moved
            else 0.0
        ),
        "selected_mean_depth_after_px": (
            float(np.mean([item["after_support_depth_px"] for item in moved]))
            if moved
            else 0.0
        ),
    }
