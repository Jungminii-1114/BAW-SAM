from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from redundancy_aware_allocation import (
    annotate_redundancy_options,
    materialize_redundancy_policy,
    summarize_selected_redundancy,
)


@dataclass
class Candidate:
    x: float
    y: float
    quality: float
    source_stage: str = "H3"
    metadata: dict = field(default_factory=dict)


@dataclass
class Pool:
    region_id: str
    score: float
    candidates: list
    region_diagonal: float = 10.0
    metadata: dict = field(default_factory=dict)


@dataclass
class Query:
    x: float
    y: float
    source: str
    region_id: str | None
    quality: float
    source_stage: str | None
    metadata: dict


def region(region_id, bbox, mask):
    x1, y1, x2, y2 = bbox
    return SimpleNamespace(
        region_id=region_id,
        base_support=SimpleNamespace(
            bbox=SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2),
            support_mask=np.asarray(mask, dtype=bool),
        ),
    )


class RedundancyAwareAllocationTest(unittest.TestCase):
    def setUp(self):
        full = np.ones((4, 4), dtype=bool)
        self.regions = [
            region("A", (0, 0, 4, 4), full),
            region("B", (0, 0, 4, 4), full),
            region("C", (10, 10, 14, 14), full),
        ]
        self.pools = [
            Pool("A", 1.0, [Candidate(1, 1, 0.9)]),
            Pool("B", 0.8, [Candidate(2, 2, 0.8)]),
            Pool("C", 0.7, [Candidate(12, 12, 0.7)]),
        ]

    def test_annotation_preserves_shared_scores(self):
        annotated, diagnostic = annotate_redundancy_options(
            self.pools, self.regions
        )
        self.assertEqual([pool.score for pool in self.pools], [1.0, 0.8, 0.7])
        self.assertEqual([pool.score for pool in annotated], [1.0, 0.8, 0.7])
        self.assertEqual(
            diagnostic["support_iou_soft_v1"]["penalized_region_count"], 1
        )

    def test_only_overlapping_later_region_is_penalized(self):
        annotated, _ = annotate_redundancy_options(self.pools, self.regions)
        materialized = materialize_redundancy_policy(
            annotated, "support_iou_soft_v1"
        )
        scores = {pool.region_id: pool.score for pool in materialized}
        self.assertEqual(scores["A"], 1.0)
        self.assertAlmostEqual(scores["B"], 0.8 * 0.25)
        self.assertEqual(scores["C"], 0.7)
        option = materialized[1].candidates[0].metadata["redundancy_allocation"]
        self.assertTrue(option["penalized"])
        self.assertEqual(option["max_higher_score_support_iou"], 1.0)

    def test_selected_summary_counts_penalized_queries(self):
        annotated, _ = annotate_redundancy_options(self.pools, self.regions)
        materialized = materialize_redundancy_policy(
            annotated, "support_iou_soft_v1"
        )
        queries = [
            Query(
                candidate.x,
                candidate.y,
                "weighted",
                pool.region_id,
                candidate.quality,
                candidate.source_stage,
                candidate.metadata,
            )
            for pool in materialized
            for candidate in pool.candidates
        ]
        summary = summarize_selected_redundancy(queries)
        self.assertEqual(summary["selected_query_count"], 3)
        self.assertEqual(summary["penalized_selected_query_count"], 1)
        self.assertEqual(summary["selected_region_count"], 3)

    def test_continuous_policy_penalizes_partial_overlap(self):
        partial = np.zeros((4, 4), dtype=bool)
        partial[:, :2] = True
        regions = [
            region("A", (0, 0, 4, 4), np.ones((4, 4), dtype=bool)),
            region("B", (0, 0, 4, 4), partial),
        ]
        pools = [
            Pool("A", 1.0, [Candidate(1, 1, 0.9)]),
            Pool("B", 0.8, [Candidate(2, 2, 0.8)]),
        ]
        annotated, _ = annotate_redundancy_options(pools, regions)
        materialized = materialize_redundancy_policy(
            annotated, "support_iou_continuous_v2"
        )
        # IoU=0.5 -> factor=0.5 under the continuous policy.
        self.assertAlmostEqual(materialized[1].score, 0.8 * 0.5)

    def test_unknown_policy_fails_fast(self):
        annotated, _ = annotate_redundancy_options(self.pools, self.regions)
        with self.assertRaises(ValueError):
            materialize_redundancy_policy(annotated, "unknown")


if __name__ == "__main__":
    unittest.main()
