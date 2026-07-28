"""
H2 candidate generation for Budget-Aware WGSM.

H2 creates paired boundary-offset singleton points.  The q_plus/q_minus names
encode geometric direction only; they are not SAM positive/negative labels.
Every returned point must be sent to SAM independently as a positive singleton.

Expected region contract, matching the planned sampling_region.py design:
    region.region_id: str
    region.group_id: str
    region.base_support.support_mask: np.ndarray  # bbox-local bool mask
    region.base_support.bbox: BoxXYXY | tuple[int, int, int, int]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

try:
    from config import H2Config
except Exception:  # pragma: no cover - keeps this file usable before repo wiring.
    @dataclass
    class H2Config:
        enabled: bool = True
        contour_smoothing_sigma_px: float = 1.0
        anchor_min_spacing_px: float = 6.0
        offset_scale_factor: float = 0.08
        offset_min_px: float = 2.0
        offset_max_px: float = 40.0
        candidate_cap_per_group: int = 24


@dataclass(frozen=True)
class H2PointCandidate:
    """One SAM singleton point candidate from the H2 boundary-offset hypothesis."""

    x: float
    y: float
    quality: float
    source_stage: str
    region_id: str
    group_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class H2PairCandidate:
    """A geometric pair; expand to two independent SAM singleton points."""

    pair_id: str
    q_plus: H2PointCandidate
    q_minus: H2PointCandidate
    anchor_x: float
    anchor_y: float
    normal_x: float
    normal_y: float
    offset_px: float


@dataclass(frozen=True)
class H2RegionDiagnostic:
    region_id: str
    group_id: str
    contour_count: int
    anchor_count: int
    pair_count: int
    singleton_count: int
    offset_px: float
    skipped: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class H2Result:
    candidates: list[H2PointCandidate]
    pairs: list[H2PairCandidate]
    diagnostics: list[H2RegionDiagnostic]


def _box_to_xyxy(box: Any) -> tuple[int, int, int, int]:
    if hasattr(box, "x1"):
        return int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if isinstance(box, tuple) and len(box) == 4:
        return tuple(int(v) for v in box)
    raise TypeError(f"Unsupported bbox type: {type(box)!r}")


def _get_region_ids(region: Any) -> tuple[str, str]:
    return str(getattr(region, "region_id")), str(getattr(region, "group_id"))


def _get_support_and_box(region: Any) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    base_support = getattr(region, "base_support")
    support_mask = np.asarray(getattr(base_support, "support_mask"), dtype=bool)
    bbox = _box_to_xyxy(getattr(base_support, "bbox"))
    return support_mask, bbox


def _clip_point(x: float, y: float, image_shape: tuple[int, int]) -> tuple[float, float]:
    height, width = image_shape
    return (
        float(np.clip(x, 0.0, max(width - 1, 0))),
        float(np.clip(y, 0.0, max(height - 1, 0))),
    )


def _box_diagonal(bbox: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    return float(np.hypot(max(0, x2 - x1), max(0, y2 - y1)))


class H2BoundaryOffsetCandidateBuilder:
    def __init__(self, config: H2Config):
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if self.config.contour_smoothing_sigma_px < 0:
            raise ValueError("contour_smoothing_sigma_px must be nonnegative.")
        if self.config.anchor_min_spacing_px <= 0:
            raise ValueError("anchor_min_spacing_px must be positive.")
        if self.config.offset_scale_factor < 0:
            raise ValueError("offset_scale_factor must be nonnegative.")
        if self.config.offset_min_px < 0 or self.config.offset_max_px < 0:
            raise ValueError("offset bounds must be nonnegative.")
        if self.config.offset_min_px > self.config.offset_max_px:
            raise ValueError("offset_min_px must be <= offset_max_px.")
        if self.config.candidate_cap_per_group < 0:
            raise ValueError("candidate_cap_per_group must be nonnegative.")

    def build(self, regions: list[Any], image_shape: tuple[int, int]) -> H2Result:
        if not self.config.enabled:
            return H2Result(candidates=[], pairs=[], diagnostics=[])

        all_candidates: list[H2PointCandidate] = []
        all_pairs: list[H2PairCandidate] = []
        diagnostics: list[H2RegionDiagnostic] = []

        for region in regions:
            candidates, pairs, diagnostic = self._build_for_region(region, image_shape)
            all_candidates.extend(candidates)
            all_pairs.extend(pairs)
            diagnostics.append(diagnostic)

        return H2Result(candidates=all_candidates, pairs=all_pairs, diagnostics=diagnostics)

    def _build_for_region(
        self,
        region: Any,
        image_shape: tuple[int, int],
    ) -> tuple[list[H2PointCandidate], list[H2PairCandidate], H2RegionDiagnostic]:
        region_id, group_id = _get_region_ids(region)
        support_mask, bbox = _get_support_and_box(region)
        x1, y1, _, _ = bbox

        if support_mask.ndim != 2:
            diagnostic = H2RegionDiagnostic(region_id, group_id, 0, 0, 0, 0, 0.0, True, "support_must_be_2d")
            return [], [], diagnostic

        if int(support_mask.sum()) == 0:
            diagnostic = H2RegionDiagnostic(region_id, group_id, 0, 0, 0, 0, 0.0, True, "empty_support")
            return [], [], diagnostic

        contours, _ = cv2.findContours(
            support_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        contours = [c.reshape(-1, 2).astype(np.float32) for c in contours if len(c) >= 2]
        if not contours or self.config.candidate_cap_per_group < 2:
            diagnostic = H2RegionDiagnostic(
                region_id, group_id, len(contours), 0, 0, 0, 0.0, True, "no_usable_contours"
            )
            return [], [], diagnostic

        contours.sort(key=lambda c: -cv2.arcLength(c.reshape(-1, 1, 2), closed=True))

        offset_px = float(
            np.clip(
                self.config.offset_scale_factor * _box_diagonal(bbox),
                self.config.offset_min_px,
                self.config.offset_max_px,
            )
        )
        max_pairs = self.config.candidate_cap_per_group // 2

        support_ys, support_xs = np.nonzero(support_mask)
        centroid = np.array([support_xs.mean(), support_ys.mean()], dtype=np.float32)

        candidates: list[H2PointCandidate] = []
        pairs: list[H2PairCandidate] = []
        anchor_total = 0

        for contour_idx, contour in enumerate(contours):
            if len(pairs) >= max_pairs:
                break

            contour = self._smooth_contour(contour)
            anchor_indices = self._sample_anchor_indices(contour, self.config.anchor_min_spacing_px)
            anchor_total += len(anchor_indices)

            for anchor_rank, idx in enumerate(anchor_indices):
                if len(pairs) >= max_pairs:
                    break

                anchor = contour[idx]
                normal = self._tangent_normal(contour, idx)
                normal = self._orient_normal_outward(anchor, normal, support_mask, offset_px)
                q_plus_xy = _clip_point(
                    x=float(x1 + anchor[0] + normal[0] * offset_px),
                    y=float(y1 + anchor[1] + normal[1] * offset_px),
                    image_shape=image_shape,
                )
                q_minus_xy = _clip_point(
                    x=float(x1 + anchor[0] - normal[0] * offset_px),
                    y=float(y1 + anchor[1] - normal[1] * offset_px),
                    image_shape=image_shape,
                )

                pair_id = f"H2-{region_id}-P{len(pairs):05d}"
                quality = self._quality_for_anchor(anchor, centroid, bbox)

                q_plus = H2PointCandidate(
                    x=q_plus_xy[0],
                    y=q_plus_xy[1],
                    quality=quality,
                    source_stage="H2",
                    region_id=region_id,
                    group_id=group_id,
                    metadata={
                        "pair_id": pair_id,
                        "offset_role": "q_plus",
                        "geometric_sign_only": True,
                        "singleton_positive": True,
                        "anchor_x": float(x1 + anchor[0]),
                        "anchor_y": float(y1 + anchor[1]),
                        "normal_x": float(normal[0]),
                        "normal_y": float(normal[1]),
                        "offset_px": offset_px,
                        "contour_idx": contour_idx,
                        "anchor_rank": anchor_rank,
                    },
                )
                q_minus = H2PointCandidate(
                    x=q_minus_xy[0],
                    y=q_minus_xy[1],
                    quality=quality,
                    source_stage="H2",
                    region_id=region_id,
                    group_id=group_id,
                    metadata={
                        "pair_id": pair_id,
                        "offset_role": "q_minus",
                        "geometric_sign_only": True,
                        "singleton_positive": True,
                        "anchor_x": float(x1 + anchor[0]),
                        "anchor_y": float(y1 + anchor[1]),
                        "normal_x": float(normal[0]),
                        "normal_y": float(normal[1]),
                        "offset_px": offset_px,
                        "contour_idx": contour_idx,
                        "anchor_rank": anchor_rank,
                    },
                )

                pairs.append(
                    H2PairCandidate(
                        pair_id=pair_id,
                        q_plus=q_plus,
                        q_minus=q_minus,
                        anchor_x=float(x1 + anchor[0]),
                        anchor_y=float(y1 + anchor[1]),
                        normal_x=float(normal[0]),
                        normal_y=float(normal[1]),
                        offset_px=offset_px,
                    )
                )
                candidates.extend([q_plus, q_minus])

        diagnostic = H2RegionDiagnostic(
            region_id=region_id,
            group_id=group_id,
            contour_count=len(contours),
            anchor_count=anchor_total,
            pair_count=len(pairs),
            singleton_count=len(candidates),
            offset_px=offset_px,
            skipped=False,
            reason=None,
        )
        return candidates, pairs, diagnostic

    def _smooth_contour(self, contour: np.ndarray) -> np.ndarray:
        sigma = float(self.config.contour_smoothing_sigma_px)
        if sigma <= 0.0 or contour.shape[0] < 5:
            return contour

        # Approximate a circular Gaussian smoother with a small odd window.
        radius = max(1, int(np.ceil(2.0 * sigma)))
        kernel_x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-(kernel_x ** 2) / max(2.0 * sigma ** 2, 1e-8))
        kernel = kernel / kernel.sum()

        padded = np.concatenate([contour[-radius:], contour, contour[:radius]], axis=0)
        smoothed_x = np.convolve(padded[:, 0], kernel, mode="valid")
        smoothed_y = np.convolve(padded[:, 1], kernel, mode="valid")
        return np.stack([smoothed_x, smoothed_y], axis=1).astype(np.float32)

    def _sample_anchor_indices(self, contour: np.ndarray, spacing_px: float) -> list[int]:
        if contour.shape[0] == 0:
            return []

        closed = np.vstack([contour, contour[0:1]])
        segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths[:-1])])

        selected: list[int] = []
        next_distance = 0.0
        for idx, distance in enumerate(cumulative):
            if distance + 1e-6 >= next_distance:
                selected.append(idx)
                next_distance = distance + spacing_px
        return selected

    def _tangent_normal(self, contour: np.ndarray, idx: int) -> np.ndarray:
        """이웃 contour 점(prev/next)으로 local tangent를 추정하고 90도 회전해서 normal을 만든다.
        centroid 방향(반경 방향)은 원형/볼록 대칭 물체에서만 실제 경계 normal과 비슷하고,
        오목/길쭉/비대칭/조각난 구조에서는 크게 어긋나서 q_plus/q_minus가 경계를 사이에 두고
        나뉘지 못할 수 있다 -- 그래서 실제 경계 접선 기반으로 계산한다."""
        n = len(contour)
        prev_pt = contour[(idx - 1) % n]
        next_pt = contour[(idx + 1) % n]
        tangent = next_pt - prev_pt
        tangent_norm = float(np.linalg.norm(tangent))
        if tangent_norm <= 1e-6:
            # 이웃 점들이 사실상 같은 좌표인 축퇴 케이스 -- 임의의 기본 방향
            return np.array([1.0, 0.0], dtype=np.float32)
        tangent = tangent / tangent_norm
        return np.array([-tangent[1], tangent[0]], dtype=np.float32)

    def _orient_normal_outward(
        self,
        anchor: np.ndarray,
        normal: np.ndarray,
        support_mask: np.ndarray,
        offset_px: float,
    ) -> np.ndarray:
        """normal의 부호(방향)를 support_mask로 확인해서 +normal이 항상 바깥(support 밖)을
        향하도록 정렬한다. tangent를 90도 회전하면 방향(부호)이 두 가지로 나올 수 있는데,
        전체 offset을 밀어보기 전에 절반 정도만 이동한 지점이 여전히 support 안이면 방향이
        뒤집힌 것이므로 반전한다."""
        h, w = support_mask.shape
        probe = anchor + normal * max(offset_px, 1.0) * 0.5
        px, py = int(round(float(probe[0]))), int(round(float(probe[1])))
        if 0 <= py < h and 0 <= px < w and support_mask[py, px]:
            return -normal
        return normal

    def _quality_for_anchor(
        self,
        anchor: np.ndarray,
        centroid: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> float:
        diag = max(_box_diagonal(bbox), 1e-8)
        radial_distance = float(np.linalg.norm(anchor - centroid))
        return float(np.clip(radial_distance / diag, 0.0, 1.0))
