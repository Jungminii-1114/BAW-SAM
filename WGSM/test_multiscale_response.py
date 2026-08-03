"""Regression tests for the frozen Phase 22 response contract."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
SWT_DIR = os.path.join(ROOT, "L-SWT Fusing Module")
for path in (SWT_DIR, THIS_DIR, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from multiscale_response import (
    MultiScaleResponseBuilder,
    MultiScaleResponseConfig,
    ResponseOperator,
)


class MultiScaleResponseTest(unittest.TestCase):
    @staticmethod
    def _pywt_available() -> bool:
        try:
            import pywt  # noqa: F401
            return True
        except ModuleNotFoundError:
            return False

    def _write_image(self, image: np.ndarray) -> str:
        handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        handle.close()
        if not cv2.imwrite(handle.name, image):
            raise RuntimeError("failed to write temporary image")
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))
        return handle.name

    def _assert_contract(self, result: dict, shape: tuple[int, int]) -> None:
        self.assertEqual(tuple(result), (1, 2, 3))
        for level, item in result.items():
            self.assertEqual(item.level, level)
            self.assertEqual(item.response_map.shape, shape)
            self.assertEqual(item.normalized_response.shape, shape)
            self.assertEqual(item.normalized_response.dtype, np.float32)
            self.assertTrue(np.isfinite(item.normalized_response).all())
            self.assertGreaterEqual(float(item.normalized_response.min()), 0.0)
            self.assertLessEqual(float(item.normalized_response.max()), 1.0)

    def test_shape_range_and_fixed_scale_order(self) -> None:
        image = np.zeros((61, 83), dtype=np.uint8)
        cv2.rectangle(image, (12, 9), (48, 42), 180, -1)
        cv2.circle(image, (63, 45), 8, 255, 2)
        path = self._write_image(image)

        operators = list(ResponseOperator)
        if not self._pywt_available():
            operators.remove(ResponseOperator.SWT_HAAR_L3)
        for operator in operators:
            with self.subTest(operator=operator.value):
                result = MultiScaleResponseBuilder(
                    MultiScaleResponseConfig(operator=operator)
                ).build(path)
                self._assert_contract(result, image.shape)
                if operator != ResponseOperator.SWT_HAAR_L3:
                    self.assertEqual(
                        tuple(result[level].scale_sigma for level in result),
                        (1.0, 2.0, 4.0),
                    )

    def test_flat_image_guard(self) -> None:
        path = self._write_image(np.full((57, 79), 127, dtype=np.uint8))
        operators = list(ResponseOperator)
        if not self._pywt_available():
            operators.remove(ResponseOperator.SWT_HAAR_L3)
        for operator in operators:
            with self.subTest(operator=operator.value):
                result = MultiScaleResponseBuilder(
                    MultiScaleResponseConfig(operator=operator)
                ).build(path)
                for item in result.values():
                    self.assertTrue(item.normalized_diagnostic.degenerate)
                    self.assertTrue(np.all(item.normalized_response == 0.0))

    def test_swt_adapter_is_bitwise_frozen(self) -> None:
        if not self._pywt_available():
            self.skipTest("PyWavelets is not installed in this environment")
        from SWT import SWT_generator

        rng = np.random.default_rng(22)
        image = rng.integers(0, 256, size=(63, 85), dtype=np.uint8)
        path = self._write_image(image)
        direct = SWT_generator(
            img_path=path,
            wavelet="haar",
            level=3,
            low_percentile=1.0,
            high_percentile=99.0,
            normalizatoin_e=1e-8,
            flat_span_threshold=1e-6,
        ).generate()
        adapted = MultiScaleResponseBuilder(
            MultiScaleResponseConfig(operator=ResponseOperator.SWT_HAAR_L3)
        ).build(path)
        for level in (1, 2, 3):
            self.assertTrue(
                np.array_equal(
                    direct[level].normalized_response,
                    adapted[level].normalized_response,
                )
            )


if __name__ == "__main__":
    unittest.main()
