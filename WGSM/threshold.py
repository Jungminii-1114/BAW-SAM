from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from typing import Dict, Optional

try:
    from config import ThresholdMethods, ThresholdConfig
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    class ThresholdMethods(str, Enum):
        ABSOLUTE = "absolute"
        QUANTILE = "quantile"
        OTSU = "otsu"

    @dataclass
    class ThresholdConfig:
        """ 한 SWT level에 적용할 threshold configuratoin settings"""
        mode: ThresholdMethods = ThresholdMethods.ABSOLUTE

        default_tau: float = 0.35
        tau_by_level: Dict[int, float] = field(default_factory=dict)

        default_quantile: float = 0.9
        quantile_by_level: Dict[int, float] = field(default_factory=dict)

        otsu_num_bins: int = 256

        warn_min_selected_ratio: float = 0.0
        warn_max_selected_ratio: float = 0.9

@dataclass
class ThresholdDiagnostic:
    level: int
    mode: str

    threshold_value: float

    foreground_count: int
    selected_ratio: float
    degenerate: bool
    reason: Optional[str]

class ThresholdBuilder(object):
    def __init__(self, config: ThresholdConfig):
        self.config = config

        self._validate_config()
        
    def _validate_config(self) -> None:
        if not isinstance(self.config.mode, ThresholdMethods):
            raise ValueError(f"mode must be a ThresholdMethods member, got {self.config.mode!r}")
        

    def build(self, normalized_response: np.ndarray, level: int) -> tuple[np.ndarray, ThresholdDiagnostic]:
        if self.config.mode == ThresholdMethods.ABSOLUTE:
            return self._build_absolute(normalized_response, level)
        elif self.config.mode == ThresholdMethods.QUANTILE:
            return self._build_quantile(normalized_response, level)
        elif self.config.mode == ThresholdMethods.OTSU:
            return self._build_otsu(normalized_response, level)
        else:
            raise ValueError(f"Unhandled mode: {self.config.mode}")

    def _make_diagnostic(self, binary_map: np.ndarray, threshold_value: float, level: int) -> ThresholdDiagnostic:
        #foreground_count = binary_map > threshold_value
        foreground_count = int(binary_map.sum())

        #selected_ratio = float(foreground_count.sum()) / binary_map.size
        selected_ratio = float(foreground_count) / binary_map.size


        if selected_ratio == 0.0:
            degenerate, reason = True, "empty_after_threshold"
        elif selected_ratio < self.config.warn_min_selected_ratio:
            degenerate, reason = False, "below_warn_min_ratio"
        elif selected_ratio > self.config.warn_max_selected_ratio:
            degenerate, reason = False, "above_warn_max_ratio"
        else:
            degenerate, reason = False, None

        return ThresholdDiagnostic(
            level = level,
            mode = self.config.mode.value,
            threshold_value=threshold_value,
            foreground_count=foreground_count,
            selected_ratio = selected_ratio,
            degenerate=degenerate,
            reason=reason
        ) 

    def _otsu_threshold(self, values: np.ndarray, num_bins: int) -> float:
        """[0, 1] 범위 values에 대하여 num_bins 히스토그램 기준으로 otsu cutoff를 [0,1] 스케일로 반환."""
        hist, bin_edges = np.histogram(values, bins=num_bins, range=(0.0, 1.0))
        hist = hist.astype(np.float64)

        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        total = hist.sum()

        # 누적 weight/mean (class 0 = 왼쪽, class 1 = 오른쪽)
        weight0 = np.cumsum(hist)
        weight1 = total - weight0

        # 0으로 나누는 걸 피하려고 아주 작은 epsilon 대신 마스킹 사용
        cum_sum = np.cumsum(hist * bin_centers)
        mean0 = np.divide(cum_sum, weight0, out=np.zeros_like(cum_sum), where=weight0 > 0)
        mean1 = np.divide(cum_sum[-1] - cum_sum, weight1, out=np.zeros_like(cum_sum), where=weight1 > 0)

        between_class_variance = weight0 * weight1 * (mean0 - mean1) ** 2

        best_bin = int(np.argmax(between_class_variance))
        return float(bin_centers[best_bin])
    
    def _build_absolute(self, normalized_response: np.ndarray, level: int):
        tau = self.config.tau_by_level.get(level, self.config.default_tau)

        binary_map = normalized_response > tau

        return binary_map, self._make_diagnostic(binary_map, tau, level)


    def _build_quantile(self, normalized_response: np.ndarray, level: int) -> tuple[np.ndarray, ThresholdDiagnostic]:
        quantile = self.config.quantile_by_level.get(level, self.config.default_quantile)

        tau_effective = np.quantile(normalized_response, quantile) # quantile에 따른 분위수 계산
        binary_map = normalized_response > tau_effective
        
        #return binary_map, self._make_diagnostic(binary_map, quantile, level)
        return binary_map, self._make_diagnostic(binary_map, tau_effective, level) #둘 중 무엇을 넘겨줘야할지 잘 모르겠음

    # def _build_otsu(self, normalized_response: np.ndarray, level: int) -> tuple[np.ndaray, ThresholdDiagnostic]:
    #     if normalized_response.ndim != 2:
    #         raise ValueError(f"normalized_response must be a 2-D array, but we got shape {normalized_response.shape}")
        
    #     image = (np.clip(normalized_response, 0.0, 1.0) * 255).astype(np.uint8)

    #     ret, otsu_val = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    #     tau_effective = ret / 255.0
    #     binary_map = otsu_val > 0
    #     return binary_map, self._make_diagnostic(binary_map, tau_effective, level)
    
    def _build_otsu(self, normalized_response: np.ndarray, level: int):
        if normalized_response.ndim != 2:
            raise ValueError(f"normalized_response must be a 2-D array, but we got shape {normalized_response.shape}")

        tau_effective = self._otsu_threshold(normalized_response, self.config.otsu_num_bins)
        binary_map = normalized_response > tau_effective
        return binary_map, self._make_diagnostic(binary_map, tau_effective, level)
