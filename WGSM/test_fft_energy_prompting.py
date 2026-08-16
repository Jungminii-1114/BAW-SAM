import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from fft_energy_prompting import FFTEnergyConfig, allocate_fft_hybrid_queries, build_fft_candidate_pool, fft_high_frequency_energy, select_fft_energy_candidates


class FFTEnergyPromptingTest(unittest.TestCase):
    def test_constant_image_is_finite_and_degenerate(self):
        energy, cutoff = fft_high_frequency_energy(np.full((48, 64), 0.4, dtype=np.float32))
        self.assertTrue(np.isfinite(energy).all())
        self.assertEqual(float(energy.max()), 0.0)
        self.assertAlmostEqual(cutoff, 4.8)

    def test_checkerboard_has_high_frequency_energy(self):
        yy, xx = np.indices((64, 64))
        energy, _ = fft_high_frequency_energy(((xx + yy) % 2).astype(np.float32))
        self.assertGreater(float(energy.max()), 0.99)

    def test_selection_exact_unique_deterministic_in_bounds(self):
        energy = np.random.default_rng(17).random((80, 120), dtype=np.float32)
        cfg = FFTEnergyConfig(nms_radius_px=6, border_margin_px=8)
        first, _ = select_fft_energy_candidates(energy, 32, cfg)
        second, _ = select_fft_energy_candidates(energy, 32, cfg)
        a = [(c.x, c.y) for c in first]
        b = [(c.x, c.y) for c in second]
        self.assertEqual(len(a), 32)
        self.assertEqual(len(set(a)), 32)
        self.assertEqual(a, b)
        self.assertTrue(all(8 <= x < 112 and 8 <= y < 72 for x, y in a))

    def test_small_image_relaxes_nms_and_keeps_budget(self):
        cfg = FFTEnergyConfig(nms_radius_px=20, border_margin_px=1)
        candidates, diagnostic = select_fft_energy_candidates(np.ones((12, 12), np.float32), 20, cfg)
        self.assertEqual(len(candidates), 20)
        self.assertEqual(len({(c.x, c.y) for c in candidates}), 20)
        self.assertGreater(diagnostic["relaxed_nms_count"], 0)

    def test_full_b512_allocation_is_32_fft_plus_480_uniform(self):
        image = np.zeros((96, 144, 3), dtype=np.uint8)
        cv2.rectangle(image, (20, 20), (70, 75), (255, 255, 255), -1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.png"
            self.assertTrue(cv2.imwrite(str(path), image))
            queries, diagnostic, fft_diag = allocate_fft_hybrid_queries(str(path), image.shape[:2], 512, 0.9375)
        points = np.asarray([[q.x, q.y] for q in queries], dtype=np.float32)
        self.assertEqual(points.shape, (512, 2))
        self.assertTrue(np.all((points[:, 0] >= 0) & (points[:, 0] < image.shape[1])))
        self.assertTrue(np.all((points[:, 1] >= 0) & (points[:, 1] < image.shape[0])))
        self.assertEqual(sum(q.source_stage == "FFT" for q in queries), 32)
        self.assertEqual(sum(q.source == "uniform" for q in queries), 480)
        self.assertEqual(diagnostic.weighted_budget, 32)
        self.assertEqual(diagnostic.uniform_budget, 480)
        self.assertEqual(fft_diag["selected_candidates"], 32)

    def test_pool_retains_fft_provenance(self):
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        image[:, 30:, 2] = 255
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bgr.png"
            cv2.imwrite(str(path), image)
            pools, diagnostic = build_fft_candidate_pool(path, 8)
        self.assertEqual(len(pools[0].candidates), 8)
        self.assertTrue(all(c.source_stage == "FFT" for c in pools[0].candidates))
        self.assertEqual(diagnostic.selected_candidates, 8)


if __name__ == "__main__":
    unittest.main()
