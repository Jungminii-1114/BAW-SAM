"""
1단계 quality filter
  pred_scores < pred_iou_thresh(0.5)인 mask 제거
  (stability_thresh는 0번 항목 결정에 따라 스킵하거나 나중에)

2단계 size filter
  area < min_mask_area_px(16) 이거나
  area > image_area * max_mask_area_ratio(0.98) 인 mask 제거

3단계 duplicate/containment 정리 (제일 중요, NMS 비슷한 greedy 로직)
  살아남은 mask를 pred_score 내림차순 정렬
  각 후보를 "이미 keep된 mask들"과 비교:
    iou = intersection/union
    area_similarity = min(area_a,area_b)/max(area_a,area_b)
    containment = intersection/min(area_a,area_b)  # 작은 쪽이 큰 쪽에 얼마나 포함되는지

    if iou > duplicate_iou_thresh(0.92) and area_similarity > duplicate_area_similarity_thresh(0.92):
        진짜 중복 -> 후보 버림 (더 낮은 점수 쪽이니까)
    elif containment > containment_preservation_thresh(0.85) and area_similarity가 낮음:
        "큰 물체 안의 작은 물체" 케이스 -> 둘 다 유지
    else:
        서로 무관 -> 둘 다 유지

"""

"""

1단계 (quality filter)
  score < pred_iou_thresh(0.5)인 mask 제거
  -- SAM 자신이 "이 mask 별로 자신 없다"고 매긴 것들 걸러냄

2단계 (size filter)  
  area < min_mask_area_px(16) 이거나
  area > 이미지 전체 면적 * max_mask_area_ratio(0.98) 인 mask 제거
  -- 너무 작아서 의미 없거나, 너무 커서 "이미지 전체를 그냥 통째로 잡은" mask 제거

3단계 (duplicate/containment 정리)
  남은 mask를 score 높은 순으로 정렬해서 하나씩 훑으며:
    이미 살아남은 mask랑 IoU도 높고 크기도 비슷하면(진짜 같은 물체 재탐지) -> 버림
    IoU는 높은데 크기가 많이 다르면(큰 물체 안의 작은 물체, 예: 캐비닛 vs 손잡이) -> 둘 다 유지
    둘 다 아니면 -> 그냥 유지


"""

import numpy as np
import os

from dataclasses import dataclass, asdict
from typing import Optional

try:
    from config import PostprocessConfig
except Exception:
    @dataclass
    class PostprocessConfig:
        pred_iou_thresh: float = 0.5
        stability_thresh: float = 0.0  # 현재 미사용
        min_mask_area_px: int = 16
        max_mask_area_ratio: float = 0.98
        duplicate_iou_thresh: float = 0.92
        duplicate_area_similarity_thresh: float = 0.92
        containment_preservation_thresh: float = 0.85

        """
        Diagnostic에 남겨야 할 것.
        "stability_filter_applied": False,
        "stability_filter_reason": "not_available_in_ultralytics_point_prompt_results"
        """




@dataclass(frozen=True)
class PostprocessDiagnostics:
    masks_before: int
    masks_after: int

    removed_by_quality_count: int
    removed_by_size_count: int
    removed_by_duplicate_count: int
    kept_via_containment_count: int

    duplicate_iou_098_count_before: int
    duplicate_iou_098_count_after: int

    score_min_before: Optional[float]
    score_mean_before: Optional[float]
    score_max_before: Optional[float]

    score_min_after: Optional[float]
    score_mean_after: Optional[float]
    score_max_after: Optional[float]

    area_min_before: Optional[int]
    area_mean_before: Optional[float]
    area_max_before: Optional[int]

    area_min_after: Optional[int]
    area_mean_after: Optional[float]
    area_max_after: Optional[int]

    quality_threshold: float
    min_mask_area_px: int
    max_mask_area_ratio: float
    duplicate_iou_thresh: float
    duplicate_area_similarity_thresh: float
    containment_preservation_thresh: float

    stability_filter_applied: bool = False
    stability_filter_reason: str = (
        "stability_thresh is not used because ultralytics point-prompt SAM "
        "does not expose stability scores through the high-level Results API."
    )

@dataclass(frozen=True)
class PostprocessResult:
    """
    .apply()의 최종 반환 타입
    """
    masks: np.ndarray
    scores: np.ndarray
    kept_indices: np.ndarray
    removed_by_quality: np.ndarray
    removed_by_size: np.ndarray
    removed_by_duplicate: np.ndarray
    kept_via_containment: np.ndarray
    diagnostics: PostprocessDiagnostics


def postprocess_masks(
    masks: np.ndarray,
    scores: np.ndarray | None,
    image_shape: tuple[int, int],
    config: PostprocessConfig,
) -> PostprocessResult:
    
    return Postprocessor(config).apply(masks, scores, image_shape)

@dataclass(frozen=True)
class FilterResult:
    keep_indices: np.ndarray
    removed_indices: np.ndarray
    diagnostics: dict

@dataclass(frozen=True)
class DuplicateFilterResult:
    keep_indices: np.ndarray
    removed_indices: np.ndarray
    kept_via_containment: np.ndarray

class Postprocessor:
    """
    masks: np.ndarray       # (N, H, W) bool -- run_sam_predict()가 반환한 그 masks
    scores: np.ndarray      # (N,) float -- run_sam_predict()가 이번에 새로 반환할 pred_scores
    img_shape: tuple[int, int]  # (H, W) -- max_mask_area_ratio 계산에 필요 (area 비율이라 절대 픽셀 수만으론 안 됨)
    config: PostprocessConfig  # pred_iou_thresh, min_mask_area_px, max_mask_area_ratio,
                                # duplicate_iou_thresh, duplicate_area_similarity_thresh,
                                # containment_preservation_thresh (stability_thresh는 안 씀, 지난 턴 참고)
    """

    def __init__(self, config: PostprocessConfig):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not (0.0 <= self.config.pred_iou_thresh <= 1.0):
            raise ValueError("pred_iou_thresh must be in [0, 1]")

        if self.config.min_mask_area_px < 0:
            raise ValueError("min_mask_area_px must be >= 0")

        if not (0.0 < self.config.max_mask_area_ratio <= 1.0):
            raise ValueError("max_mask_area_ratio must be in (0, 1]")

        if not (0.0 <= self.config.duplicate_iou_thresh <= 1.0):
            raise ValueError("duplicate_iou_thresh must be in [0, 1]")

    def _mask_areas(self, masks) -> np.ndarray:
        """
         각 mask의 픽셀 면적(sum). size filter, duplicate 단계, diagnostics에서 전부 재사용되니까
        따로 빼두는 게 맞음 -- 안 그러면 같은 계산을 세 군데서 중복함.
        """
        masks_bool = masks > 0.5
        return masks_bool.reshape(masks_bool.shape[0], -1).sum(axis=1)

    def _quality_filter(self, masks: np.ndarray, scores: np.ndarray, config: PostprocessConfig) -> FilterResult:
        """scores >= pred_iou_thresh 인지 아닌지 boolean array로 반환 (1단계)"""
        n = masks.shape[0]

        if scores.shape[0] != n:
            raise ValueError(f"Scores length mismatch: masks={n}, socres={scores.shape[0]}")
        
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores contains non-finite values")
        
        keep_mask = scores >= config.pred_iou_thresh

        keep_indices = np.flatnonzero(keep_mask)
        removed_indices = np.flatnonzero(~keep_mask)
        
        diagnostics = {
            "quality_threshold": float(config.pred_iou_thresh),
            "quality_filter_applied": True,
            "stability_filter_applied": False,
            "stability_filter_reason": (
                "stability_thresh is not used because ultralytics point-prompt SAM "
                "does not expose stability scores through the high-level Results API."
            ),
            "quality_before_count": int(n),
            "quality_after_count": int(keep_indices.size),
            "removed_by_quality_count": int(removed_indices.size),
            "score_min": float(scores.min()) if n else None,
            "score_mean": float(scores.mean()) if n else None,
            "score_max": float(scores.max()) if n else None,
        }
        return FilterResult(
            keep_indices=keep_indices,
            removed_indices=removed_indices,
            diagnostics=diagnostics,
        )



    def _size_filter(self, masks: np.ndarray, candidate_indices: np.ndarray, img_shape: tuple[int ,int], config: PostprocessConfig) -> FilterResult:
        """min_mask_area_px <= area <= 이미지면적*max_mask_area_ratio 인지 boolean array (2단계)"""

        if masks.ndim != 3:
            raise ValueError(f"masks must have shape (N, H, W), got {masks.shape}")
        h, w = img_shape
        image_area = h * w

        if masks.shape[1:] != (h, w):
            raise ValueError(f"mask shape mismatch: masks={masks.shape[1:]}, img_shape={(h, w)}")
        
        masks_bool = masks > 0.5
        areas = masks_bool.reshape(masks_bool.shape[0], -1).sum(axis=1)
        
        min_area = config.min_mask_area_px
        max_area = image_area * config.max_mask_area_ratio

        keep_local = (areas >= min_area) & (areas <= max_area)

        keep_indices = candidate_indices[keep_local]
        removed_indices = candidate_indices[~keep_local]

        diagnostics = {
            "size_filter_applied": True,
            "size_before_count": int(masks.shape[0]),
            "size_after_count": int(keep_indices.size),
            "removed_by_size_count": int(removed_indices.size),
            "min_mask_area_px": int(min_area),
            "max_mask_area_ratio": float(config.max_mask_area_ratio),
            "max_mask_area_px": float(max_area),
            "area_min_before": int(areas.min()) if areas.size else None,
            "area_mean_before": float(areas.mean()) if areas.size else None,
            "area_max_before": int(areas.max()) if areas.size else None,
        }
        
        return FilterResult(keep_indices=keep_indices, removed_indices=removed_indices, diagnostics=diagnostics)


    def _duplicate_filter(self, masks: np.ndarray, scores: np.ndarray, candidate_indices: np.ndarray, config: PostprocessConfig,) -> DuplicateFilterResult:
        areas = self._mask_areas(masks)

        kept_local, removed_dup_local, containment_local = self._greedy_duplicate_resolve(
            masks=masks,
            scores=scores,
            areas=areas,
            config=config,
        )

        return DuplicateFilterResult(
            keep_indices=candidate_indices[kept_local],
            removed_indices=candidate_indices[removed_dup_local],
            kept_via_containment=candidate_indices[containment_local],
        )

    def _pairwise_overlap_stats(self, mask_a: np.ndarray, mask_b: np.ndarray, area_a: int, area_b: int) -> tuple[float, float, float]:
        intersection = int(np.logical_and(mask_a, mask_b).sum())
        union = int(area_a + area_b - intersection)

        iou = intersection / union if union > 0 else 0.0

        max_area = max(area_a, area_b)
        min_area = min(area_a, area_b)

        area_similarity = min_area / max_area if max_area > 0 else 0.0
        containment = intersection / min_area if min_area > 0 else 0.0

        return iou, area_similarity, containment                                 


    def _greedy_duplicate_resolve(
        self,
        masks: np.ndarray,
        scores: np.ndarray,
        areas: np.ndarray,
        config: PostprocessConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Greedy duplicate removal over local candidate indices.

        Returns
        -------
        kept_local_indices:
            Local indices that survived duplicate filtering.
        removed_duplicate_local_indices:
            Local indices removed as true near-duplicates.
        kept_via_containment_local_indices:
            Local indices explicitly preserved because they looked like containment
            cases rather than true duplicates.
        """
        n = masks.shape[0]

        if n == 0:
            empty = np.array([], dtype=np.int64)
            return empty, empty, empty

        if scores.shape[0] != n:
            raise ValueError(f"scores length mismatch: masks={n}, scores={scores.shape[0]}")

        if areas.shape[0] != n:
            raise ValueError(f"areas length mismatch: masks={n}, areas={areas.shape[0]}")

        # 점수 높은 mask를 먼저 살리고, 이후 후보는 이미 keep된 mask들과 비교한다.
        order = np.argsort(-scores)

        kept: list[int] = []
        removed_by_duplicate: list[int] = []
        kept_via_containment: list[int] = []

        for idx in order:
            idx = int(idx)

            is_duplicate = False
            preserved_by_containment = False

            for kept_idx in kept:
                iou, area_similarity, containment = self._pairwise_overlap_stats(
                    masks[idx],
                    masks[kept_idx],
                    int(areas[idx]),
                    int(areas[kept_idx]),
                )

                # 거의 같은 위치 + 거의 같은 크기면 진짜 duplicate로 판단.
                if (
                    iou > config.duplicate_iou_thresh
                    and area_similarity > config.duplicate_area_similarity_thresh
                ):
                    is_duplicate = True
                    break

                # 한 mask가 다른 mask 안에 많이 들어가지만 크기가 많이 다르면,
                # "큰 물체 안의 작은 물체"일 수 있으므로 duplicate로 제거하지 않는다.
                if (
                    containment > config.containment_preservation_thresh
                    and area_similarity <= config.duplicate_area_similarity_thresh
                ):
                    preserved_by_containment = True

            if is_duplicate:
                removed_by_duplicate.append(idx)
            else:
                kept.append(idx)
                if preserved_by_containment:
                    kept_via_containment.append(idx)

        return (
            np.asarray(kept, dtype=np.int64),
            np.asarray(removed_by_duplicate, dtype=np.int64),
            np.asarray(kept_via_containment, dtype=np.int64),
        )
                
    
    def _count_duplicate_pairs(self, masks, iou_thresh=0.98) -> int:
        # This is a reporting-only O(N^2 * H * W) statistic; it does not
        # participate in the actual greedy duplicate filter above.  At B=512
        # it dominates evaluation time, so large-budget evaluation may disable
        # only this diagnostic while preserving proposals and recall exactly.
        if os.environ.get("WGSM_SKIP_DUP_PAIR_DIAGNOSTIC", "0") == "1":
            return -1
        areas = self._mask_areas(masks)
        count = 0

        for i in range(masks.shape[0]):
            for j in range(i + 1, masks.shape[0]):
                iou, _, _ = self._pairwise_overlap_stats(
                    masks[i], masks[j], int(areas[i]), int(areas[j])
                )
                if iou > iou_thresh:
                    count += 1

        return count


    def _validate_inputs(self, masks, scores, img_shape):
        if scores is None:
            raise ValueError("scores must not be None for postprocess quality filtering")

        masks = np.asarray(masks)
        scores = np.asarray(scores, dtype=np.float32)

        if masks.ndim != 3:
            raise ValueError(f"masks must have shape (N, H, W), got {masks.shape}")

        if scores.ndim != 1:
            raise ValueError(f"scores must have shape (N,), got {scores.shape}")

        if masks.shape[0] != scores.shape[0]:
            raise ValueError(f"masks/scores count mismatch: {masks.shape[0]} vs {scores.shape[0]}")

        h, w = img_shape
        if masks.shape[1:] != (h, w):
            raise ValueError(f"mask shape mismatch: {masks.shape[1:]} vs {(h, w)}")

        if not np.all(np.isfinite(scores)):
            raise ValueError("scores contains non-finite values")

        return masks > 0.5, scores
    


    @staticmethod
    def _safe_min(x):
        return float(np.min(x)) if len(x) else None

    @staticmethod
    def _safe_mean(x):
        return float(np.mean(x)) if len(x) else None

    @staticmethod
    def _safe_max(x):
        return float(np.max(x)) if len(x) else None

    @staticmethod
    def _safe_min_int(x):
        return int(np.min(x)) if len(x) else None

    @staticmethod
    def _safe_max_int(x):
        return int(np.max(x)) if len(x) else None

    def apply(self, masks: np.ndarray, scores: np.ndarray, img_shape: tuple[int, int]) -> PostprocessResult:
        masks_bool, scores = self._validate_inputs(masks=masks, scores=scores, img_shape=img_shape)
        areas = self._mask_areas(masks_bool)

        quality = self._quality_filter(masks_bool, scores, self.config)

        size = self._size_filter(masks=masks_bool[quality.keep_indices], candidate_indices=quality.keep_indices, img_shape=img_shape, config=self.config)
        
        duplicate = self._duplicate_filter(masks=masks_bool[size.keep_indices], scores=scores[size.keep_indices], candidate_indices = size.keep_indices, config=self.config)

        kept_indices = duplicate.keep_indices


            # Candidate_incides -> Keep_indices


        diagnostics = PostprocessDiagnostics(
            masks_before=int(masks_bool.shape[0]),
            masks_after=int(kept_indices.size),

            removed_by_quality_count=int(quality.removed_indices.size),
            removed_by_size_count=int(size.removed_indices.size),
            removed_by_duplicate_count=int(duplicate.removed_indices.size),
            kept_via_containment_count=int(duplicate.kept_via_containment.size),

            duplicate_iou_098_count_before=self._count_duplicate_pairs(masks_bool),
            duplicate_iou_098_count_after=self._count_duplicate_pairs(masks_bool[kept_indices]),

            score_min_before=self._safe_min(scores),
            score_mean_before=self._safe_mean(scores),
            score_max_before=self._safe_max(scores),

            score_min_after=self._safe_min(scores[kept_indices]),
            score_mean_after=self._safe_mean(scores[kept_indices]),
            score_max_after=self._safe_max(scores[kept_indices]),

            area_min_before=self._safe_min_int(areas),
            area_mean_before=self._safe_mean(areas),
            area_max_before=self._safe_max_int(areas),

            area_min_after=self._safe_min_int(areas[kept_indices]),
            area_mean_after=self._safe_mean(areas[kept_indices]),
            area_max_after=self._safe_max_int(areas[kept_indices]),

            quality_threshold=float(self.config.pred_iou_thresh),
            min_mask_area_px=int(self.config.min_mask_area_px),
            max_mask_area_ratio=float(self.config.max_mask_area_ratio),
            duplicate_iou_thresh=float(self.config.duplicate_iou_thresh),
            duplicate_area_similarity_thresh=float(self.config.duplicate_area_similarity_thresh),
            containment_preservation_thresh=float(self.config.containment_preservation_thresh),
        )
        return PostprocessResult(
            masks=masks_bool[kept_indices],
            scores=scores[kept_indices],
            kept_indices=kept_indices,
            removed_by_quality=quality.removed_indices,
            removed_by_size=size.removed_indices,
            removed_by_duplicate=duplicate.removed_indices,
            kept_via_containment= duplicate.kept_via_containment,
            diagnostics=diagnostics
        )
