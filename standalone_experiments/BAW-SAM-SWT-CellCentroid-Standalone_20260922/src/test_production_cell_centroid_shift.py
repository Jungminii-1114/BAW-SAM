from __future__ import annotations

import unittest
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from production_cell_centroid_shift import (
    CellCentroidShiftConfig,
    build_production_center_grid,
    build_production_cell_centroid_grid,
    fuse_normalized_response_maps,
)


class ProductionCellCentroidShiftTest(unittest.TestCase):
    def test_center_grid_matches_ultralytics_when_available(self) -> None:
        try:
            from ultralytics.models.sam.amg import build_all_layer_point_grids
        except ImportError:
            self.skipTest("ultralytics is not installed in the local test environment")
        native = np.asarray(build_all_layer_point_grids(64, 0, 1)[0])
        np.testing.assert_allclose(
            build_production_center_grid(64), native, rtol=0.0, atol=1e-15
        )

    def test_fusion_is_equal_scale_mean(self) -> None:
        maps = {
            1: np.zeros((4, 4), np.float32),
            2: np.full((4, 4), 0.5, np.float32),
            3: np.ones((4, 4), np.float32),
        }
        fused = fuse_normalized_response_maps(maps)
        np.testing.assert_allclose(fused, 0.5)

    def test_uniform_response_retains_master_grid(self) -> None:
        maps = {level: np.ones((128, 128), np.float32) for level in (1, 2, 3)}
        grid, diagnostic = build_production_cell_centroid_grid(
            maps,
            config=CellCentroidShiftConfig(
                points_stride=64,
                min_shift_cell_fraction=0.01,
            ),
        )
        master = build_production_center_grid(64)
        np.testing.assert_allclose(grid, master)
        self.assertEqual(diagnostic["moved_point_count"], 0)

    def test_local_peak_moves_only_its_cell_point(self) -> None:
        response = np.zeros((128, 128), np.float32)
        # Cell (row=0, col=0) spans pixels [0:2, 0:2].  Put all mass in
        # its bottom-right pixel so its point moves within the same cell.
        response[1, 1] = 1.0
        maps = {level: response.copy() for level in (1, 2, 3)}
        grid, diagnostic = build_production_cell_centroid_grid(
            maps,
            config=CellCentroidShiftConfig(
                points_stride=64,
                min_shift_cell_fraction=0.10,
            ),
        )
        master = build_production_center_grid(64)
        self.assertEqual(diagnostic["moved_point_count"], 1)
        np.testing.assert_allclose(grid[0], [1.5 / 128.0, 1.5 / 128.0])
        np.testing.assert_allclose(grid[1:], master[1:])

    def test_zero_response_retains_exact_budget(self) -> None:
        maps = {level: np.zeros((127, 191), np.float32) for level in (1, 2, 3)}
        grid, diagnostic = build_production_cell_centroid_grid(maps)
        self.assertEqual(grid.shape, (4096, 2))
        self.assertEqual(np.unique(grid, axis=0).shape[0], 4096)
        self.assertEqual(diagnostic["empty_or_low_mass_cell_count"], 4096)


if __name__ == "__main__":
    unittest.main()
