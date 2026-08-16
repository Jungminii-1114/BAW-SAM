from __future__ import annotations

import unittest
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from interiorized_prompt import (
    H2_SUPPORT_D3,
    H2_SUPPORT_D5,
    annotate_interiorization_options,
    enforce_minimum_h2_queries,
    materialize_interiorization_policy,
    materialize_selected_interiorization,
    summarize_selected_interiorization,
)


@dataclass
class RegionCandidate:
    x: float
    y: float
    quality: float
    source_stage: str
    group_id: str
    metadata: dict


@dataclass
class RegionCandidatePool:
    region_id: str
    score: float
    candidates: list
    region_diagonal: float


@dataclass
class FinalQuery:
    x: float
    y: float
    source: str
    region_id: str
    quality: float
    source_stage: str
    metadata: dict


def make_region_and_pool():
    mask = np.zeros((15, 15), dtype=bool)
    mask[3:12, 3:12] = True
    bbox = SimpleNamespace(x1=10, y1=20, x2=25, y2=35)
    region = SimpleNamespace(
        region_id="R1",
        base_support=SimpleNamespace(support_mask=mask, bbox=bbox),
    )
    pool = RegionCandidatePool(
        region_id="R1",
        score=1.0,
        region_diagonal=21.0,
        candidates=[
            RegionCandidate(
                x=12.0,  # local x=2: immediately outside support
                y=27.0,
                quality=0.8,
                source_stage="H2",
                group_id="G1",
                metadata={"pair_id": "P1", "offset_role": "q_plus"},
            ),
            RegionCandidate(
                x=17.0,  # center of support: already sufficiently deep
                y=27.0,
                quality=0.9,
                source_stage="H2",
                group_id="G1",
                metadata={"pair_id": "P2", "offset_role": "q_minus"},
            ),
            RegionCandidate(
                x=11.0,
                y=27.0,
                quality=0.7,
                source_stage="H3",
                group_id="G1",
                metadata={"tier": "tight"},
            ),
        ],
    )
    return region, pool


class InteriorizedPromptTest(unittest.TestCase):
    def setUp(self):
        self.region, self.pool = make_region_and_pool()
        self.annotated, self.diagnostic = annotate_interiorization_options(
            [self.pool],
            [self.region],
            policies=(H2_SUPPORT_D3, H2_SUPPORT_D5),
        )

    def test_annotation_never_changes_shared_pool_coordinates(self):
        self.assertEqual(self.pool.candidates[0].x, 12.0)
        self.assertEqual(self.annotated[0].candidates[0].x, 12.0)
        self.assertNotIn("interiorization", self.annotated[0].candidates[0].metadata)
        self.assertEqual(self.diagnostic["h2_support_d3"]["eligible_candidate_count"], 2)

    def test_d3_moves_shallow_h2_inside_and_preserves_provenance(self):
        materialized = materialize_interiorization_policy(
            self.annotated, "h2_support_d3"
        )
        moved = materialized[0].candidates[0]
        provenance = moved.metadata["interiorization"]
        self.assertTrue(provenance["available"])
        self.assertTrue(provenance["applied"])
        self.assertEqual(provenance["original_x"], 12.0)
        self.assertGreaterEqual(provenance["after_support_depth_px"], 3.0)
        self.assertGreater(provenance["after_support_depth_px"], provenance["before_support_depth_px"])
        self.assertLessEqual(provenance["shift_px"], H2_SUPPORT_D3.max_shift_px)
        self.assertEqual(moved.metadata["pair_id"], "P1")

    def test_deep_h2_and_non_h2_are_not_moved(self):
        materialized = materialize_interiorization_policy(
            self.annotated, "h2_support_d3"
        )
        deep_h2 = materialized[0].candidates[1]
        h3 = materialized[0].candidates[2]
        self.assertEqual((deep_h2.x, deep_h2.y), (17.0, 27.0))
        self.assertFalse(deep_h2.metadata["interiorization"]["applied"])
        self.assertEqual((h3.x, h3.y), (11.0, 27.0))
        self.assertNotIn("interiorization", h3.metadata)

    def test_d5_is_at_least_as_deep_as_d3(self):
        d3 = materialize_interiorization_policy(self.annotated, "h2_support_d3")[0].candidates[0]
        d5 = materialize_interiorization_policy(self.annotated, "h2_support_d5")[0].candidates[0]
        p3 = d3.metadata["interiorization"]
        p5 = d5.metadata["interiorization"]
        self.assertGreaterEqual(
            p5["after_support_depth_px"], p3["after_support_depth_px"]
        )
        self.assertGreaterEqual(p5["shift_px"], p3["shift_px"])

    def test_selected_query_summary_counts_only_materialized_candidates(self):
        materialized = materialize_interiorization_policy(
            self.annotated, "h2_support_d3"
        )[0].candidates
        queries = [
            FinalQuery(
                x=candidate.x,
                y=candidate.y,
                source="weighted",
                region_id="R1",
                quality=candidate.quality,
                source_stage=candidate.source_stage,
                metadata=candidate.metadata,
            )
            for candidate in materialized
        ]
        summary = summarize_selected_interiorization(queries)
        self.assertEqual(summary["selected_candidate_count"], 2)
        self.assertEqual(summary["selected_moved_count"], 1)
        self.assertGreater(summary["selected_mean_depth_after_px"], 0.0)

    def test_unknown_policy_fails_fast(self):
        with self.assertRaises(ValueError):
            materialize_interiorization_policy(self.annotated, "unknown")

    def test_h2_minimum_preserves_budget_and_uniform_safety_net(self):
        queries = [
            FinalQuery(40, 40, "weighted", "R1", 0.1, "H1", {}),
            FinalQuery(50, 50, "weighted", "R1", 0.2, "H3", {}),
            FinalQuery(60, 60, "uniform", None, 0.0, None, {}),
        ]
        exposed, diagnostic = enforce_minimum_h2_queries(
            queries, self.annotated, minimum_h2=2, dedup_radius_px=0.1
        )
        self.assertEqual(len(exposed), len(queries))
        self.assertEqual(sum(q.source_stage == "H2" for q in exposed), 2)
        self.assertEqual(sum(q.source == "uniform" for q in exposed), 1)
        self.assertEqual(diagnostic["forced"], 2)

    def test_selected_materialization_keeps_candidate_identity_fixed(self):
        queries = [
            FinalQuery(40, 40, "weighted", "R1", 0.1, "H1", {}),
            FinalQuery(50, 50, "weighted", "R1", 0.2, "H3", {}),
        ]
        exposed, _ = enforce_minimum_h2_queries(
            queries, self.annotated, minimum_h2=2, dedup_radius_px=0.1
        )
        d3 = materialize_selected_interiorization(exposed, "h2_support_d3")
        d5 = materialize_selected_interiorization(exposed, "h2_support_d5")
        self.assertEqual(
            [q.metadata["pair_id"] for q in d3],
            [q.metadata["pair_id"] for q in d5],
        )
        self.assertEqual(
            [(q.x, q.y) for q in exposed],
            [(17.0, 27.0), (12.0, 27.0)],
        )
        self.assertNotEqual(
            [(q.x, q.y) for q in d3],
            [(q.x, q.y) for q in exposed],
        )


if __name__ == "__main__":
    unittest.main()
