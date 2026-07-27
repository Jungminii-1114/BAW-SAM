"""
    Threshold 직후, CC 이전에 수행한다.
    목적:
        - isolated one-pixel response 제거 
        - 아주 작은 contour gap 보완
        - salt-and-pepper artifact 완화

    초기 구현에서는 no-op을 default로 두어도 된다.
     
    지원할 수 있는 mode:
        - none
        - opening -> 후보에서 제외
        - Isolated only
        - closing
        - opening then closing
        - isolated-pixel removal : Opening 대신 이거 사용하기

    모든 파라미터는 config: "kernel shape", "kerenl size", "iterations", "operation oder"

    피해야 할 것:
        - 큰 dilation
        - 여러 iteration의 강한 closing
        - 서로 다른 구조를 연결하는 aggressive morphology

    Tiny Object 지우는 걱정:
        - Opening 대신 isolated-pixel removal 우선으로 사용하기 
        - 커널을 최소한으로: 3x3, iteration 1회로 제한. 커널이 커질수록 지워지는 최소 크기도 커짐
        - Opening을 아예 생략하고 CC 이후 area filter로 대체하기 
        - Changed pixel count 로깅 활용하기

    Raw B_l, cleaned B_l, changed pixel count는 반드시 저장하기! 

    https://velog.io/@jungizz_/%EC%98%81%EC%83%81%EC%B2%98%EB%A6%AC-7.-Morphological-Image-Processing
"""
from dataclasses import dataclass

import cv2
import numpy as np
from enum import Enum

try:
    from config import MorphologyMethods, MorphologyConfig
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    class MorphologyMethods(str, Enum):
        NONE = "none"                       # ablation baseline
        ISOLATED_ONLY = "isolated_only"
        #OPENING = "opening"                 # Not-recommended: opening은 erosion이 먼저 들어가는데, wavelet detail은 erosion에 의해 신호가 지워질 위험이 큼
        CLOSING = "closing"
        ISOLATED_THEN_CLOSING = "isolated_then_closing"  # Recommended default 1
        OPEN_THEN_CLOSE = "open_then_close"              # Recommended 2

    @dataclass
    class MorphologyConfig:
        mode: MorphologyMethods = MorphologyMethods.NONE
        kernel_shape: int = cv2.MORPH_RECT
        kernel_size: int = 3
        isolated_min_area: int = 1



@dataclass
class MorphologyDiagnostic:
    level: int
    mode: str

    kernel_size: int
    pixel_count: int

class MorphologyBuilder(object):
    """Morphology 단계에서는 thresholding이 끝난 binary support map B_l을 입력으로 받는다."""
    def __init__(self, config: MorphologyConfig):
        self.config = config
        self.kernel = cv2.getStructuringElement(self.config.kernel_shape, (self.config.kernel_size, self.config.kernel_size))

        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config.mode, MorphologyMethods):
            raise ValueError(f"Mode must be a Morphology memeber, but got {self.config.mode}")

    def build(self, binary_support_map: np.ndarray, level: int) -> tuple[np.ndarray, MorphologyDiagnostic]:
        if self.config.mode == MorphologyMethods.NONE:
            return self._make_none(binary_support_map, level=level)
        elif self.config.mode == MorphologyMethods.CLOSING:
            return self._make_closing(binary_support_map, level=level)
        elif self.config.mode == MorphologyMethods.ISOLATED_THEN_CLOSING:
            return self._make_isolated_then_closing(binary_support_map, level=level)
        elif self.config.mode == MorphologyMethods.OPEN_THEN_CLOSE:
            return self._make_open_then_close(binary_support_map, level=level)
        elif self.config.mode == MorphologyMethods.ISOLATED_ONLY:
            return self._make_isolate_only(binary_support_map, level)
        else:
            raise ValueError(f"Unhandled mode: {self.config.mode}")

    def _make_diagnostic(self, binary_support_map: np.ndarray, binary_output: np.ndarray, level: int) -> MorphologyDiagnostic:
        pixel_count = int(np.sum(binary_support_map != binary_output))

        return MorphologyDiagnostic(
            level=level,
            mode=self.config.mode.value,
            kernel_size=self.kernel.shape[0],
            pixel_count=pixel_count
        )

    def _make_none(self, binary_support_map: np.ndarray, level):
        cleaned = binary_support_map.copy()

        diagnostic = MorphologyDiagnostic(
            level=level,
            mode=self.config.mode.value,
            kernel_size=0,      # 실제로 커널을 안 썼으니 0 (다른 모드처럼 self.kernel 크기를 넣으면 오해 소지)
            pixel_count=0,      # 바뀐 픽셀 수 0
        )
        return cleaned, diagnostic
    
    def _make_isolate_only(self, binary_suuport_map: np.ndarray, level):
        as_uint8 = binary_suuport_map.astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(as_uint8, connectivity=8)
        isolated_removed = np.zeros_like(as_uint8)
        
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] > self.config.isolated_min_area:
                isolated_removed[labels==label_id] = 1

        binary_output = isolated_removed.astype(bool)
        
        return binary_output, self._make_diagnostic(binary_suuport_map, binary_output, level)


    def _make_open_then_close(self, binary_support_map: np.ndarray, level):
        as_uint8 = binary_support_map.astype(np.uint8)   # 값은 그대로 0/1
        opened_image = cv2.morphologyEx(as_uint8, cv2.MORPH_OPEN, self.kernel)
        output = cv2.morphologyEx(opened_image, cv2.MORPH_CLOSE, self.kernel)

        binary_output = output.astype(bool)        
        
        return binary_output, self._make_diagnostic(binary_support_map, binary_output, level)

    def _make_closing(self, binary_support_map: np.ndarray, level):
        as_uint8 = binary_support_map.astype(np.uint8)
        output = cv2.morphologyEx(as_uint8, cv2.MORPH_CLOSE, self.kernel)

        binary_output = output.astype(bool)

        return binary_output, self._make_diagnostic(binary_support_map, binary_output, level)

    def _make_isolated_then_closing(self, binary_support_map: np.ndarray, level):
        if not np.all((binary_support_map == 0) | (binary_support_map == 1)):
            raise ValueError("binary map must contain only 0 and 1.")
        
        as_uint8 = binary_support_map.astype(np.uint8)  # bool → 0/1

        # 1단계: isolated pixel removal
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(as_uint8, connectivity=8)
        isolated_removed = np.zeros_like(as_uint8)
        for label_id in range(1, num_labels):          # 0번은 배경이라 반드시 skip
            if stats[label_id, cv2.CC_STAT_AREA] > self.config.isolated_min_area:    # 1픽셀 초과만 유지 (threshold는 config로 빼도 됨)
                isolated_removed[labels == label_id] = 1

        # 2단계: closed operation
        closed = cv2.morphologyEx(isolated_removed, cv2.MORPH_CLOSE, self.kernel)

        binary_result = closed.astype(bool)

        return binary_result, self._make_diagnostic(binary_support_map, binary_result, level)



"""
반환할 때 다시 bool 로 돌려야 함. 주의하기 
그래야지 CC8에서 혼동이 없음
"""