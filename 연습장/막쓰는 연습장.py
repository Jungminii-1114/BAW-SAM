from dataclasses import dataclass, field, replace
from enum import Enum

import os
import cv2
import numpy as np
import pywt
import matplotlib.pyplot as plt
from typing import Dict, Optional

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
    
    default_quantile: float=0.9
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
    foreground_fraction: float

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
        raise ValueError(f"Unsupported mode: {self.config.mode!r}")

    def _make_diagnostic(self, binary_map: np.ndarray, threshold_value: float, level: int) -> ThresholdDiagnostic:
        foreground_count = int(binary_map.sum())
        foreground_fraction = foreground_count / binary_map.size

        if foreground_fraction == 0.0:
            degenerate, reason = True, "empty_after_threshold"
        elif foreground_fraction < self.config.warn_min_selected_ratio:
            degenerate, reason = False, "below_warn_min_ratio"
        elif foreground_fraction > self.config.warn_max_selected_ratio:
            degenerate, reason = False, "above_warn_max_ratio"
        else:
            degenerate, reason = False, None

        return ThresholdDiagnostic(
            level=level,
            mode=self.config.mode.value,
            threshold_value=threshold_value,
            foreground_count=foreground_count,
            foreground_fraction=foreground_fraction,
            degenerate=degenerate,
            reason=reason,
        )

    def _build_absolute(self, normalized_response: np.ndarray, level: int):
        tau = self.config.tau_by_level.get(level, self.config.default_tau)
        binary_map = normalized_response > tau
        return binary_map, self._make_diagnostic(binary_map, tau, level)

    def _build_quantile(self, normalized_response: np.ndarray, level: int):
        quantile = self.config.quantile_by_level.get(level, self.config.default_quantile)
        tau_effective = float(np.quantile(normalized_response, quantile))  # quantile에 따른 분위수 계산
        binary_map = normalized_response > tau_effective
        return binary_map, self._make_diagnostic(binary_map, tau_effective, level)

    def _build_otsu(self, normalized_response: np.ndarray, level: int):
        img8 = (np.clip(normalized_response, 0.0, 1.0) * 255).astype(np.uint8)
        otsu_val, binary_map_u8 = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tau_effective = otsu_val / 255.0
        binary_map = binary_map_u8 > 0
        return binary_map, self._make_diagnostic(binary_map, tau_effective, level)


def _compute_swt_response_by_level(image: np.ndarray, max_level: int) -> Dict[int, np.ndarray]:
    """SWT 계수를 한 번 계산해서 level별 정규화된 response map(|cH|+|cV|+|cD|)을 만든다."""
    h, w = image.shape
    factor = 2 ** max_level
    new_h = int(np.ceil(h / factor) * factor)
    new_w = int(np.ceil(w / factor) * factor)
    padded = cv2.copyMakeBorder(image, 0, new_h - h, 0, new_w - w, borderType=cv2.BORDER_REFLECT)

    coeffs = pywt.swt2(padded, "haar", max_level)  # coeffs[0] = level max_level(가장 coarse) ... coeffs[-1] = level 1(가장 fine)

    response_by_level: Dict[int, np.ndarray] = {}
    for i, (_, (cH, cV, cD)) in enumerate(coeffs):
        level = max_level - i
        response = np.abs(cH) + np.abs(cV) + np.abs(cD)
        response = response[:h, :w]
        response = response - response.min()
        response = response / (response.max() + 1e-8)
        response_by_level[level] = response.astype(np.float32)

    return response_by_level


def main():
    sample_image = "000000001000.jpg"
    image_path = "/mnt/nvme1/Jungmin/data/val2017"
    sample_image_path = os.path.join(image_path, sample_image)

    original_image = cv2.imread(sample_image_path, cv2.IMREAD_GRAYSCALE)

    max_level = 3
    response_by_level = _compute_swt_response_by_level(original_image, max_level)
    levels = sorted(response_by_level.keys())

    base_config = ThresholdConfig(default_tau=0.35, default_quantile=0.9)
    modes = [ThresholdMethods.ABSOLUTE, ThresholdMethods.QUANTILE, ThresholdMethods.OTSU]

    fig, axes = plt.subplots(len(levels), 1 + len(modes), figsize=(4 * (1 + len(modes)), 4 * len(levels)))
    if len(levels) == 1:
        axes = axes[None, :]

    for row, level in enumerate(levels):
        response = response_by_level[level]

        ax = axes[row, 0]
        ax.imshow(response, cmap="gray")
        ax.set_title(f"Level {level} response")
        ax.set_xticks([])
        ax.set_yticks([])

        for col, mode in enumerate(modes, start=1):
            builder = ThresholdBuilder(replace(base_config, mode=mode))
            binary_map, diagnostic = builder.build(response, level)

            ax = axes[row, col]
            ax.imshow(binary_map, cmap="gray")
            title = f"{mode.value}\ntau={diagnostic.threshold_value:.3f}, fg={diagnostic.foreground_fraction:.2%}"
            if diagnostic.degenerate:
                title += "\n(degenerate)"
            ax.set_title(title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    # plt.show()는 원격에서 사용 불가
    out_path = "/mnt/nvme1/Jungmin/연습장/threshold_vis.png"
    plt.savefig(out_path, dpi=150)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
