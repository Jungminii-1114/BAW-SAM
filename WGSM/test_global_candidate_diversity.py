from __future__ import annotations

import unittest
import sys
import types
from dataclasses import dataclass
from enum import Enum

# The test exercises BudgetController selection only; avoid importing the
# OpenCV-backed region-score implementation in lightweight test environments.
if "Region_score" not in sys.modules:
    region_score_stub = types.ModuleType("Region_score")
    region_score_stub.RegionScoreResult = object
    region_score_stub.RegionScoreRecord = object
    sys.modules["Region_score"] = region_score_stub

config_stub = types.ModuleType("config")


class StageQualityNormalization(str, Enum):
    RAW = "raw"
    RANK_PERCENTILE = "rank_percentile"
    RANK_SHRINKAGE = "rank_shrinkage"


@dataclass
class BudgetConfig:
    total_budget: int = 128
    uniform_fraction: float = 0.5
    min_uniform_reserve: int = 0
    max_quota_per_region: int | None = None
    global_dedup_radius_px: float = 3.0
    max_active_regions: int | None = None


@dataclass
class QualityDiversityConfig:
    alpha: float = 0.65
    deterministic_tie_break: bool = True
    stage_quality_normalization: StageQualityNormalization = StageQualityNormalization.RAW
    stage_rank_shrinkage_tau: float = 4.0
    global_diversity_across_regions: bool = False


@dataclass
class UniformBranchConfig:
    border_margin_px: float = 8.0
    dense_lattice_oversample: float = 4.0


config_stub.BudgetConfig = BudgetConfig
config_stub.QualityDiversityConfig = QualityDiversityConfig
config_stub.UniformBranchConfig = UniformBranchConfig
config_stub.StageQualityNormalization = StageQualityNormalization
sys.modules["config"] = config_stub

from budget_controller import (
    BudgetController,
    FinalQuery,
    RegionCandidate,
    RegionCandidatePool,
)


def candidate(x: float, quality: float) -> RegionCandidate:
    return RegionCandidate(
        x=x,
        y=0.0,
        quality=quality,
        source_stage="H3",
        group_id="g",
        metadata={},
    )


class GlobalCandidateDiversityTest(unittest.TestCase):
    def controller(self, enabled: bool) -> BudgetController:
        return BudgetController(
            BudgetConfig(total_budget=2, uniform_fraction=0.0),
            QualityDiversityConfig(
                alpha=0.65,
                global_diversity_across_regions=enabled,
            ),
            UniformBranchConfig(),
        )

    def test_global_context_changes_second_region_choice(self):
        pool = RegionCandidatePool(
            region_id="r2",
            score=1.0,
            candidates=[candidate(1.0, 1.0), candidate(20.0, 0.9)],
            region_diagonal=20.0,
        )
        prior = [FinalQuery(0.0, 0.0, "weighted", "r1", 1.0, "H3", {})]

        local, _ = self.controller(False)._select_within_region(
            pool, 1, prior_global=prior, global_distance_scale=20.0
        )
        global_selected, _ = self.controller(True)._select_within_region(
            pool, 1, prior_global=prior, global_distance_scale=20.0
        )

        self.assertEqual(local[0].x, 1.0)
        self.assertEqual(global_selected[0].x, 20.0)
        diagnostic = global_selected[0].metadata["global_candidate_diversity"]
        self.assertEqual(diagnostic["nearest_prior_weighted_px"], 20.0)

    def test_disabled_mode_preserves_original_selection(self):
        pool = RegionCandidatePool(
            region_id="r",
            score=1.0,
            candidates=[candidate(2.0, 0.9), candidate(10.0, 0.8)],
            region_diagonal=10.0,
        )
        baseline, _ = self.controller(False)._select_within_region(pool, 1)
        explicit_disabled, _ = self.controller(False)._select_within_region(
            pool,
            1,
            prior_global=[FinalQuery(2.0, 0.0, "weighted", "x", 1.0, "H3", {})],
            global_distance_scale=10.0,
        )
        self.assertEqual((baseline[0].x, baseline[0].y), (2.0, 0.0))
        self.assertEqual(
            (explicit_disabled[0].x, explicit_disabled[0].y), (2.0, 0.0)
        )
        self.assertNotIn("global_candidate_diversity", baseline[0].metadata)


if __name__ == "__main__":
    unittest.main()
