from dataclasses import dataclass
from typing import Dict, Optional

import os
import cv2
import numpy as np
import pywt

@dataclass
class PercentileNormDiagnostic:

    """
    low_p: 1.0
    high_p: 99.0

    위 값으로 설정하면 아래에서 1%지점과 99%지점의 값을 구하라고 설정

    p_low: 0.002
    p_high: 0.730
    이 예를 들어 Wavelet값으로 나왔다고 할 때 해당 위치에서 얻은 실제 값임.
    """
    level: int

    low_p: float
    high_p: float

    p_low: float
    p_high: float
    percentile_span: float

    invalid_value_count: int
    degenerate: bool
    reason: Optional[str]



@dataclass
class WaveletLevelData:
    level: int

    cH: np.ndarray
    cV: np.ndarray
    cD: np.ndarray

    # M_l = |cH_l| + |cV_l| + |cD_l|
    response_map: np.ndarray
    normalized_response: np.ndarray
    normalized_diagnostic: PercentileNormDiagnostic

    binary_map: Optional[np.ndarray] = None
    cleaned_binary_map: Optional[np.ndarray] = None


    

class SWT_generator(object):
    def __init__(
        self,
        img_path: str,
        wavelet: str = 'haar',
        level: int = 3,
        low_percentile: float = 1.0,
        high_percentile: float = 99.0,
        normalizatoin_e: float = 1e-8,
        flat_span_threshold: float = 1e-6,
        verbose: bool = False,
    ):
        """
        Span description

        p_low:  0.0020000
        p_high: 0.0020003
        이면, span: 0.0000003 = 3e-7

        flat_span_threshold = 1e-6이라고 가정할 때, 
        3e-7 < 1e-6 이므로 거의 평평한 response라고 판단하여 전체 norm map을 0으로 설정

        이 검사가 없으면 매우 작은 차이를 0~1 확대해석해서 강한 구조처럼 보일 수 있음
        즉, 너무 평평한 response 를 제거하는 품질 기준인 것임.

        
        @@ [Ablation Study] @@
        - Baseline: flat_span_threshold None
        - 
        """
        
        self.img_path = img_path
        self.wavelet = wavelet
        self.level = level

        self.low_percentile = low_percentile
        self.high_percentile = high_percentile

        self.normalization_e = normalizatoin_e
        self.flat_span_threshold = flat_span_threshold
        self.verbose = verbose

        self._validate_config()

    def _validate_config(self) -> None:
        if self.level < 1:
            raise ValueError("Level must be greater than or equal to 1.")
        
        if not 0.0 <= self.low_percentile < self.high_percentile <= 100.0:
            raise ValueError(
                "Percentiles must satisfy"
                "0 <= low_percentile < high_percentile <= 100"
            )
        
        if self.normalization_e <= 0:
            raise ValueError("Normalization_epsilon (normalizatoin_e) must be positive number.")
        
        if self.flat_span_threshold < 0:
            raise ValueError("flat_span_threshold must be nonnegative number")

    
    def _percentile_normalize(self, response: np.ndarray, level: int = 3) -> tuple[np.ndarray, np.ndarray, PercentileNormDiagnostic]:
        """
        Percentile Normalize on one single SWT level's M_l independently.

        return val:
            sanitized_response
                raw M_l
            
            normalized_rseponse
                [0, 1] \tilde M_l

            diagnostic:
                percentile range, invalid count, degenerate reason
                예를 들어 Response Map이 0으로 반환되면 원인은 여러가지일 수 있으니, diagnostic으로 로그 함께 기록
        """
        response = np.asarray(response, dtype=np.float32)

        # 픽셀 유효성 검사: 정상적 이미지라면 없겠지만, NaN, +-Inf 검사해서 검출
        finite_mask = np.isfinite(response)
        invalid_value_count = int((~finite_mask).sum())

        if not finite_mask.any(): # 배열 안에 정상적인 값이 하나라도 없으면
            sanitized_response = np.zeros_like(response, dtype=np.float32)
            normalized_response = np.zeros_like(response, dtype=np.float32)

            diagnostic = PercentileNormDiagnostic(
                level=level,
                low_p = self.low_percentile,
                high_p = self.high_percentile,
                p_low = 0.0,
                p_high = 0.0,
                percentile_span = 0.0,
                invalid_value_count = invalid_value_count,
                degenerate=True,
                reason = "no_finite_response_values"
            )
            return sanitized_response, normalized_response, diagnostic
            # Raw M_l, \tilde M_l, 

        minimum_valid_span = max(self.normalization_e, self.flat_span_threshold)

        if self.flat_span_threshold is not None:
            minimum_valid_span = max(minimum_valid_span, self.flat_span_threshold)

        finite_values = response[finite_mask]

        # np.percentile(data, 50): data에서 50번째 백분위수(중앙값) 구하기, Method(interpolation)은 일반적으로 Linear 사용
        p_low, p_high = np.percentile(
            finite_values,
            [self.low_percentile, self.high_percentile],
            method="linear"
        )

        # NaN/Inf 위치는 p_low로 대체한다.
        # 따라서 normalization 이후 해당 위치는 0이 된다.
        p_low = float(p_low)
        p_high = float(p_high)
        percentile_span = p_high - p_low

        #breakpoint()
        print(f"")

        sanitized_response = np.where(
            finite_mask,
            response,
            p_low
        ).astype(np.float32)

        #minimum_valid_span = max(self.normalization_e, self.flat_span_threshold)

        if percentile_span <= minimum_valid_span:
            normalized_response = np.zeros_like(sanitized_response, dtype=np.float32)

            diagnostic = PercentileNormDiagnostic(
                level=level, 

                low_p = self.low_percentile, 
                high_p= self.high_percentile, 

                p_low=p_low, 
                p_high=p_high, 
                percentile_span=percentile_span, 

                invalid_value_count=invalid_value_count, 
                degenerate=True, 
                reason="percentile_span_too_small",
            )
            return sanitized_response, normalized_response, diagnostic

        normalized_response = (sanitized_response - p_low) / (percentile_span + self.normalization_e)
        
        # np.clip을 이용해서 [0, 1]범위 제한
        normalized_response = np.clip(normalized_response, 0.0, 1.0).astype(np.float32)
        diagnostic = PercentileNormDiagnostic(
            level = level,
            low_p=self.low_percentile,
            high_p=self.high_percentile,
            p_low=p_low,
            p_high=p_high,
            percentile_span=percentile_span,
            invalid_value_count=invalid_value_count,
            degenerate=False,
            reason=None
        )
        return sanitized_response, normalized_response, diagnostic      


    def generate(self):
        """
        Level별 SWT response를 생성한다.

        중요한 반환 계약:
            {
                1: WaveletLevelData(...),
                2: WaveletLevelData(...),
                3: WaveletLevelData(...),
            }

        M_1, M_2, M_3을 하나의 response로 합치지 않는다.
        """
        img = cv2.imread(self.img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise FileNotFoundError(f"[ERROR] {self.img_path}")
        
        img = img.astype(np.float32) / 255.0
        
        if self.verbose:
            print(f"image shape: {img.shape}, img.dtype: {img.dtype}")

        h, w = img.shape
        factor = 2 ** self.level
        new_h = int(np.ceil(h / factor) * factor)
        new_w = int(np.ceil(w / factor) * factor)
        
        if self.verbose:
            print(f"new_h: {new_h}, new_w: {new_w}")

        pad_h = new_h - h
        pad_w = new_w - w

        if self.verbose:
            print(f"pad_h: {pad_h}, pad_w: {pad_w}")

        img_padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_REFLECT)
        
        if self.verbose:
            print(f"img_padded.shape: {img_padded.shape}")

        coeffs_swt = pywt.swt2(img_padded, self.wavelet, level=self.level)
        
        if self.verbose:
            print(f"len(coeffs_swt): {len(coeffs_swt)}, self.level: {self.level}. They must be the same value.")
            print(f"cH shape들을 한번에 확인합니다: {[c[1][0].shape for c in coeffs_swt]}")

        level_results : Dict[int, WaveletLevelData] = {}

        for coefficient_index, (_, (cH, cV, cD)) in enumerate(coeffs_swt):
            level_id = self.level - coefficient_index

            cH = np.asarray(cH[:h, :w], dtype=np.float32)
            cV = np.asarray(cV[:h, :w], dtype=np.float32)
            cD = np.asarray(cD[:h, :w], dtype=np.float32)

            if self.verbose:
                print(f"cH's shape: {cH.shape}, cV's shape: {cV.shape}, cD's shape: {cD.shape}")

            # M_l
            response = np.abs(cH) + np.abs(cV) + np.abs(cD)

            if self.verbose:
                print(f"respose map M_l's shape: {response.shape}\nResponse.min(): {response.min()}, Response.max(): {response.max()}")


            # M_l마다 독립적으로 percentile normalization한다.
            response, normalized, diagnostic = self._percentile_normalize(
                response=response,
                level=level_id,
            )

            # 필수 invariants
            assert response.shape == (h, w)
            assert normalized.shape == (h, w)
            assert np.all(response >= 0)
            assert np.all(np.isfinite(normalized))
            assert np.all((normalized >= 0) & (normalized <= 1))

            level_results[level_id] = WaveletLevelData(
                level=level_id,
                cH=cH,
                cV=cV,
                cD=cD,
                response_map=response,
                normalized_response=normalized,
                normalized_diagnostic=diagnostic,

            )

        # 호출자가 항상 level 1 → L 순서로 접근할 수 있도록 정렬한다.
        return {
            level_id: level_results[level_id]
            for level_id in sorted(level_results)
        }
