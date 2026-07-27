"""
입력: H1+H2+H3 가 만든 candidate 들을 전부 합친 것 + `SamplingRegoinRecord` 리스트 (region 마다 sigma 계산에 필요한 크기 정보를 얻기 위함.)

흔드는 정도 (Sigma) 가 물체 크기에 따라 달라지는 이유
sigma_px = clamp(sigma_scale_factor * region_diagnostic, sigma_min_px, sigma_max_px)
- 물체가 크면: 몇 픽셀 정도 흔들려도 여전히 물체 안쪽일 확률이 높으니 좀 더 크게 흔들어도 안전
- 물체가 작으면: 조금만 세게 흔들어도 물체 밖으로 튕겨나갈 수 있으니 아주 살짝만 흔들기 

"""

from __future__ import annotations

import numpy as np
import math
import zlib


from typing import Optional, Any
from dataclasses import dataclass

from H1 import H1PointCandidate
from H2 import H2PointCandidate
from H3 import H3PointCandidate
from sampling_region import SamplingRegionRecord

try:
    from config import JitterConfig
except Exception:
    @dataclass
    class JitterConfig:
        """Section 16. Bounded provisional seeds + optional deterministic Jitter."""
        enabled: bool = True
        provisional_seed_cap_per_group: int = 10
        jitter_count_per_seed: int = 2
        sigma_scale_factor: float = 0.04  # gamma_sigma applied to region diagonal d_k
        sigma_min_px: float = 1.0
        sigma_max_px: float = 12.0
        random_seed: int = 0
        local_dedup_radius_px: float = 3.0

@dataclass(frozen=True)
class JitterPointCandidate:
    x: float
    y: float
    quality: float
    source_stage: str          # "H1"/"H2"/"H3" 원본 값을 그대로 물려받음 (Jitter가 새 stage를 만드는 게 아님)
    region_id: str
    group_id: str
    metadata: dict[str, Any]    # {"seed_id": ..., "is_seed": True/False, "jitter_index": None|int, "sigma_px": ...}

@dataclass(frozen=True)
class JitterRegionDiagnostic:
    region_id: str
    group_id: str
    input_candidate_count: int   # 이 region의 H1+H2+H3 합산 원본 개수
    seed_count: int              # provisional_seed_cap_per_group 적용 후
    jittered_count: int          # 새로 생성된 jitter 사본 개수 (dedup 전)
    deduped_count: int
    selected_count: int          # 최종 출력 개수
    sigma_px: float
    skipped: bool
    reason: Optional[str]

@dataclass(frozen=True)
class JitterResult:
    candidates: list[JitterPointCandidate]
    diagnostics: list[JitterRegionDiagnostic]

class JitterBuilder:
    def __init__(self, config: JitterConfig): 
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        if not isinstance(self.config.enabled, bool):
            raise ValueError(f"enalbed must be bool, got {type(self.config.enabled)}")
        if not isinstance(self.config.provisional_seed_cap_per_group, int):
            raise ValueError(f"provisional_seed_cap_per_group must be an 'int' type.")
        if self.config.provisional_seed_cap_per_group < 0:
            raise ValueError("provisional_seed_cap_per_group must be a non-negative number.")
        if not isinstance(self.config.jitter_count_per_seed, int):
            raise ValueError("jitter_count_per_seed must be an 'int' type.")
        if self.config.jitter_count_per_seed < 0:
            raise ValueError("jitter_count_per_seed must be a non-negative number.")
        
        for name in ["sigma_scale_factor", "sigma_min_px", "sigma_max_px", "local_dedup_radius_px"]:
            value = getattr(self.config, name)
            if not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric, but we got {type(value)}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, we got {value}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, we got {value}")
        if self.config.sigma_min_px > self.config.sigma_max_px:
            raise ValueError("sigma_min_px must be less or equal than sigma_max_px")
        if not isinstance(self.config.random_seed, int):
            raise ValueError("random seed must be an integer.")


    def _build_for_region(self, region: SamplingRegionRecord, candidates: list) -> tuple[list[JitterPointCandidate], JitterRegionDiagnostic]:
        # O-1) candidates가 비어있으면 즉시 skipped=True 진단 반환 (reason="no_input_candidates")
        # O-2) _select_seeds로 provisional_seed_cap_per_group개까지 seed 추리기
        # O-3) _region_diagonal(region)으로 이 region의 크기(대각선) 계산
        # O-4) sigma_px = clamp(sigma_scale_factor * diagonal, sigma_min_px, sigma_max_px)
        # O-5) 각 seed마다 _jitter_seed(seed, sigma_px) 호출해서 jitter_count_per_seed개 좌표 생성
        # O-6) "원본 seed 좌표들" + "새로 생성된 jitter 좌표들"을 합쳐서 _dedupe_points로 정리
        #    (우선순위: 원본 seed가 jitter 사본보다 먼저 오도록 순서 유지 -- H3에서 했던 것과
        #     같은 이유, 원본이 사본한테 자리를 뺏기면 안 됨)
        # O-7) dedup 살아남은 좌표마다 JitterPointCandidate로 wrap
        #    (원본 seed였는지 jitter 사본이었는지에 따라 metadata의 is_seed/jitter_index를 다르게 채움,
        #     source_stage/region_id/group_id/quality는 그 좌표가 유래한 원본 seed candidate에서 그대로 가져옴)
        # O-8) JitterRegionDiagnostic 계산해서 반환
        if not candidates:
            diagnostic = JitterRegionDiagnostic(
                region_id=region.region_id,
                group_id=region.group_id,
                input_candidate_count=0,
                seed_count=0,
                jittered_count=0,
                deduped_count=0,
                selected_count=0,
                sigma_px=0.0,
                skipped=True,
                reason="no_input_candidates",
            )
            return [], diagnostic

        seeds = self._select_seeds(candidates, self.config.provisional_seed_cap_per_group)
        origin: dict[tuple[float, float], dict] = {}

        diagonal = self._region_diagonal(region)
        sigma_px = float(np.clip(self.config.sigma_scale_factor * diagonal, self.config.sigma_min_px, self.config.sigma_max_px))
        # sigma_px = max(sigma_min_px, min(sigma_px, sigma_max_px))

        seed_points: list[tuple[float, float]] = []
        jitter_points: list[tuple[float, float]] = []
        for seed in seeds:
            seed_points.append((seed.x, seed.y))
            origin[(seed.x, seed.y)] = {"seed": seed, "is_seed": True, "jitter_index": None}
            for idx, (jx, jy) in enumerate(self._jitter_seed(seed, sigma_px=sigma_px)):
                jitter_points.append((jx, jy))
                origin[(jx, jy)] = {"seed": seed, "is_seed": False, "jitter_index": idx}

        combined = seed_points + jitter_points
        final_points = self._dedupe_points(combined, self.config.local_dedup_radius_px)

        result: list[JitterPointCandidate] = []
        for x, y in final_points:
            info = origin[(x, y)]
            seed = info["seed"]
            result.append(
                JitterPointCandidate(
                    x=x,
                    y=y,
                    quality=seed.quality,
                    source_stage=seed.source_stage,
                    region_id=seed.region_id,
                    group_id=seed.group_id,
                    metadata={
                        "seed_id": id(seed),
                        "is_seed": info["is_seed"],
                        "jitter_index": info["jitter_index"],
                        "sigma_px": sigma_px,
                    },
                )
            )

        diagnostic = JitterRegionDiagnostic(
            region_id=region.region_id,
            group_id=region.group_id,
            input_candidate_count=len(candidates),
            seed_count=len(seeds),
            jittered_count=len(jitter_points),
            deduped_count=len(combined) - len(final_points),
            selected_count=len(result),
            sigma_px=sigma_px,
            skipped=False,
            reason=None,
        )
        return result, diagnostic


    def _select_seeds(self, candidates: list, cap: int) -> list:
        # quality 내림차순 정렬 -> 상위 cap개만 남기기
        # (동점 처리 기준은 아직 미정 -- 필요하면 region_id/source_stage로 안정적인 tie-break 추가)
        if len(candidates) <= cap:
            return candidates           
        return sorted(candidates, key=lambda c:c.quality, reverse=True)[:cap]

    def _region_diagonal(self, region: SamplingRegionRecord) -> float:
        # region.base_support.bbox의 대각선 길이
        bbox = region.base_support.bbox
        x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
        return float(np.hypot(max(0, x2 - x1), max(0, y2 - y1)))

    def _jitter_seed(self, seed, sigma_px: float) -> list[tuple[float, float]]:
        # seed 고유 id(seed.metadata의 component_id/좌표 등)를 이용해
        # np.random.default_rng((self.config.random_seed, hash(seed_id)))로 이 seed 전용 RNG 생성
        #   -> 처리 순서/다른 seed 존재 여부와 무관하게 항상 같은 결과 (지난번 논의한 "방식 B")
        # rng.normal(0, sigma_px, size=(jitter_count_per_seed, 2))로 (dx, dy) 오프셋 생성
        # (seed.x + dx, seed.y + dy) 좌표 리스트로 반환
        seed_key = f"{seed.region_id}|{seed.group_id}|{seed.source_stage}|{seed.x}|{seed.y}"
        seed_hash = zlib.crc32(seed_key.encode())  # 프로세스마다 값이 바뀌는 built-in hash() 대신 안정적인 해시 사용
        rng = np.random.default_rng((self.config.random_seed, seed_hash))
        offsets = rng.normal(0.0, sigma_px, size=(self.config.jitter_count_per_seed, 2))
        return [(seed.x + dx, seed.y + dy) for dx, dy in offsets]

    def _dedupe_points(self, points: list[tuple[float, float]], min_spacing_px: float) -> list[tuple[float, float]]:
        selected: list[tuple[float, float]] = []
        for x, y in points:
            too_close = any(((x - sx) ** 2 + (y - sy) ** 2)**0.5 < min_spacing_px for sx, sy in selected)
            if not too_close:
                selected.append((x, y))
        return selected
        

    def build(self, candidates: list[H1PointCandidate | H2PointCandidate | H3PointCandidate], regions: list[SamplingRegionRecord], ) -> JitterResult:
        # region_id 기준으로 candidates를 그룹핑 -> region별 _build_for_region 호출
        if not self.config.enabled:
            return JitterResult(candidates=[], diagnostics=[])
        candidates_by_region: dict[str, list] = {}
        for candidate in candidates:
            candidates_by_region.setdefault(candidate.region_id, []).append(candidate)

        all_candidates: list[JitterPointCandidate] = []
        diagnostics: list[JitterRegionDiagnostic] = []

        for region in regions:
            region_candidates = candidates_by_region.get(region.region_id, [])
            jittered, diagnostic = self._build_for_region(region, region_candidates)
            all_candidates.extend(jittered)
            diagnostics.append(diagnostic)
        
        return JitterResult(candidates=all_candidates, diagnostics=diagnostics)
