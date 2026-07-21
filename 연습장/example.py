"""
본 연습은 CC: Connected Component 알고리즘 구현 및 Thresholding 구현이다.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

### Thresholding 

def build_fixed_budget_queries(
    img_bgr: np.ndarray,
    img_path: str,
    total_budget: int,
    uniform_fraction: float,
):
    h, w = img_bgr.shape[:2]

    # ---------------------------------------------------------
    # 1. Upstream budget controller
    # ---------------------------------------------------------
    uniform_target = int(np.floor(uniform_fraction * total_budget))
    wavelet_target = total_budget - uniform_target

    # ---------------------------------------------------------
    # 2. Level-wise SWT cue extraction
    #
    # 반환:
    # {
    #     1: WaveletLevelData(M_1, M̃_1, diagnostic, ...),
    #     2: WaveletLevelData(M_2, M̃_2, diagnostic, ...),
    #     3: WaveletLevelData(M_3, M̃_3, diagnostic, ...),
    # }
    # ---------------------------------------------------------
    wavelet_levels = SWTGenerator(
        img_path=img_path,
        wavelet="haar",
        level=3,
    ).generate()

    # ---------------------------------------------------------
    # 3. WGSM
    #
    # 내부에서 다음을 수행:
    # binary support → CC8 → association → H1/H2/H3
    # → allocation → selection → global dedup/refill
    #
    # WGSM은 total_budget이나 lambda를 결정하지 않는다.
    # 외부에서 계산한 wavelet_target만 받는다.
    # ---------------------------------------------------------
    wavelet_result = wgsm.generate(
        wavelet_levels=wavelet_levels,
        image_shape=(h, w),
        wavelet_budget=wavelet_target,
    )

    q_w = wavelet_result.queries

    # ---------------------------------------------------------
    # 4. Wavelet capacity가 부족하면 uniform이 deficit을 흡수한다.
    # ---------------------------------------------------------
    effective_uniform_budget = total_budget - len(q_w)

    q_u = uniform_sampler.generate(
        image_shape=(h, w),
        budget=effective_uniform_budget,

        # Uniform–wavelet 충돌 시 wavelet point를 유지하고
        # uniform candidate를 다른 위치로 refill한다.
        exclusion_points=[q.xy_original for q in q_w],
    )

    # ---------------------------------------------------------
    # 5. 최종 fixed-budget query pool
    # ---------------------------------------------------------
    query_result = query_pool_builder.build(
        wavelet_queries=q_w,
        uniform_queries=q_u,
        target_budget=total_budget,
    )

    return query_result




## CC: Connected components 알고리즘 구현

retval, labels, stats, centroids = cv2.connectedComponentsWithStats(B_l.astype(np.uint8), connectivity=8)






# =======================================================

from dataclasses import dataclass
from enum import Enum 
from typing import Optional

class ThresholdMode(str, Enum)