"""Common multi-scale response contract for the Phase 22 necessity ablation.

Only the response operator changes.  Normalization, level count, image
coordinates, and every downstream WGSM stage remain shared.  Gaussian-Sobel
and Gaussian-LoG are deliberately multi-scale (sigma=1,2,4), so this is not a
confounded comparison between multi-scale SWT and a single-scale gradient.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np


class ResponseOperator(str, Enum):
    SWT_HAAR_L3 = "swt_haar_l3"
    GAUSSIAN_SOBEL_L3 = "gaussian_sobel_l3"
    GAUSSIAN_LOG_L3 = "gaussian_log_l3"


@dataclass(frozen=True)
class ResponseNormalizationDiagnostic:
    level: int
    low_percentile: float
    high_percentile: float
    p_low: float
    p_high: float
    percentile_span: float
    invalid_value_count: int
    degenerate: bool
    reason: Optional[str]


@dataclass(frozen=True)
class ResponseLevelData:
    level: int
    scale_sigma: Optional[float]
    response_map: np.ndarray
    normalized_response: np.ndarray
    normalized_diagnostic: ResponseNormalizationDiagnostic


@dataclass(frozen=True)
class MultiScaleResponseConfig:
    operator: ResponseOperator = ResponseOperator.SWT_HAAR_L3
    sigmas: tuple[float, float, float] = (1.0, 2.0, 4.0)
    low_percentile: float = 1.0
    high_percentile: float = 99.0
    normalization_epsilon: float = 1e-8
    flat_span_threshold: float = 1e-6

    def validate(self) -> None:
        if not isinstance(self.operator, ResponseOperator):
            raise TypeError(f"operator must be ResponseOperator, got {self.operator!r}")
        if len(self.sigmas) != 3 or any(s <= 0 for s in self.sigmas):
            raise ValueError("sigmas must contain exactly three positive values")
        if tuple(sorted(self.sigmas)) != self.sigmas:
            raise ValueError("sigmas must be monotonically increasing")
        if not 0.0 <= self.low_percentile < self.high_percentile <= 100.0:
            raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
        if self.normalization_epsilon <= 0:
            raise ValueError("normalization_epsilon must be positive")
        if self.flat_span_threshold < 0:
            raise ValueError("flat_span_threshold must be non-negative")


class MultiScaleResponseBuilder:
    """Build three HxW normalized response maps under one frozen contract."""

    def __init__(self, config: MultiScaleResponseConfig):
        config.validate()
        self.config = config

    def build(self, image_path: str) -> dict[int, ResponseLevelData]:
        if self.config.operator == ResponseOperator.SWT_HAAR_L3:
            return self._build_swt(image_path)

        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image_path)
        gray = gray.astype(np.float32) / 255.0

        results: dict[int, ResponseLevelData] = {}
        for level, sigma in enumerate(self.config.sigmas, start=1):
            blurred = cv2.GaussianBlur(
                gray,
                ksize=(0, 0),
                sigmaX=float(sigma),
                sigmaY=float(sigma),
                borderType=cv2.BORDER_REFLECT,
            )
            if self.config.operator == ResponseOperator.GAUSSIAN_SOBEL_L3:
                gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
                gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
                raw = cv2.magnitude(gx, gy)
            elif self.config.operator == ResponseOperator.GAUSSIAN_LOG_L3:
                raw = np.abs(
                    cv2.Laplacian(
                        blurred,
                        cv2.CV_32F,
                        ksize=3,
                        borderType=cv2.BORDER_REFLECT,
                    )
                )
            else:  # guarded by enum/config validation
                raise AssertionError(self.config.operator)

            sanitized, normalized, diagnostic = self._percentile_normalize(raw, level)
            results[level] = ResponseLevelData(
                level=level,
                scale_sigma=float(sigma),
                response_map=sanitized,
                normalized_response=normalized,
                normalized_diagnostic=diagnostic,
            )

        self._validate_contract(results, gray.shape)
        return results

    def _build_swt(self, image_path: str) -> dict[int, ResponseLevelData]:
        # Keep gradient alternatives usable in environments where PyWavelets is
        # not installed; SWT's dependency is required only for this operator.
        from SWT import SWT_generator

        # Preserve the frozen SWT-Haar-L3 baseline exactly, including its
        # normalization epsilon.  The Gaussian alternatives use the same
        # percentile/flat-span formula implemented below.
        source = SWT_generator(
            img_path=image_path,
            wavelet="haar",
            level=3,
            low_percentile=self.config.low_percentile,
            high_percentile=self.config.high_percentile,
            normalizatoin_e=self.config.normalization_epsilon,
            flat_span_threshold=self.config.flat_span_threshold,
        ).generate()

        results: dict[int, ResponseLevelData] = {}
        for level, item in source.items():
            d = item.normalized_diagnostic
            results[level] = ResponseLevelData(
                level=level,
                scale_sigma=None,
                response_map=np.asarray(item.response_map, dtype=np.float32),
                normalized_response=np.asarray(item.normalized_response, dtype=np.float32),
                normalized_diagnostic=ResponseNormalizationDiagnostic(
                    level=level,
                    low_percentile=float(d.low_p),
                    high_percentile=float(d.high_p),
                    p_low=float(d.p_low),
                    p_high=float(d.p_high),
                    percentile_span=float(d.percentile_span),
                    invalid_value_count=int(d.invalid_value_count),
                    degenerate=bool(d.degenerate),
                    reason=d.reason,
                ),
            )

        shape = next(iter(results.values())).normalized_response.shape
        self._validate_contract(results, shape)
        return results

    def _percentile_normalize(
        self, response: np.ndarray, level: int
    ) -> tuple[np.ndarray, np.ndarray, ResponseNormalizationDiagnostic]:
        response = np.asarray(response, dtype=np.float32)
        finite = np.isfinite(response)
        invalid_count = int((~finite).sum())
        if not finite.any():
            zeros = np.zeros_like(response, dtype=np.float32)
            return zeros, zeros.copy(), ResponseNormalizationDiagnostic(
                level, self.config.low_percentile, self.config.high_percentile,
                0.0, 0.0, 0.0, invalid_count, True, "no_finite_response_values"
            )

        percentile_args = (
            response[finite],
            [self.config.low_percentile, self.config.high_percentile],
        )
        try:
            p_low, p_high = np.percentile(*percentile_args, method="linear")
        except TypeError:  # NumPy < 1.22 used the name ``interpolation``.
            p_low, p_high = np.percentile(*percentile_args, interpolation="linear")
        p_low, p_high = float(p_low), float(p_high)
        span = p_high - p_low
        sanitized = np.where(finite, response, p_low).astype(np.float32)
        minimum_span = max(
            self.config.normalization_epsilon,
            self.config.flat_span_threshold,
        )
        if span <= minimum_span:
            normalized = np.zeros_like(sanitized, dtype=np.float32)
            diagnostic = ResponseNormalizationDiagnostic(
                level, self.config.low_percentile, self.config.high_percentile,
                p_low, p_high, span, invalid_count, True, "percentile_span_too_small"
            )
            return sanitized, normalized, diagnostic

        normalized = (sanitized - p_low) / (span + self.config.normalization_epsilon)
        normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
        diagnostic = ResponseNormalizationDiagnostic(
            level, self.config.low_percentile, self.config.high_percentile,
            p_low, p_high, span, invalid_count, False, None
        )
        return sanitized, normalized, diagnostic

    @staticmethod
    def _validate_contract(results: dict[int, ResponseLevelData], image_shape: tuple[int, int]) -> None:
        if tuple(results) != (1, 2, 3):
            raise AssertionError(f"response levels must be (1,2,3), got {tuple(results)}")
        for level, item in results.items():
            response = item.normalized_response
            if item.level != level or response.shape != image_shape:
                raise AssertionError(
                    f"level {level} violates shape/identity contract: {response.shape} vs {image_shape}"
                )
            if response.dtype != np.float32:
                raise AssertionError(f"level {level} dtype must be float32")
            if not np.isfinite(response).all():
                raise AssertionError(f"level {level} contains non-finite values")
            if np.any(response < 0.0) or np.any(response > 1.0):
                raise AssertionError(f"level {level} is outside [0,1]")


def response_diagnostics_as_dict(
    level_data: dict[int, ResponseLevelData], operator: ResponseOperator
) -> dict:
    return {
        "operator": operator.value,
        "level_count": len(level_data),
        "levels": {
            str(level): {
                "scale_sigma": item.scale_sigma,
                "response_min": float(item.response_map.min()),
                "response_max": float(item.response_map.max()),
                "normalized_min": float(item.normalized_response.min()),
                "normalized_max": float(item.normalized_response.max()),
                "normalized_mean": float(item.normalized_response.mean()),
                "normalization": asdict(item.normalized_diagnostic),
            }
            for level, item in level_data.items()
        },
    }
