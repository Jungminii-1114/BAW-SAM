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
from enum import Enum

from H1 import H1PointCandidate
from H2 import H2PointCandidate
from H3 import H3PointCandidate
from sampling_region import SamplingRegionRecord

try:
    from config import JitterConfig, SeedSelectionMode
except Exception:
    class SeedSelectionMode(str, Enum):
        QUALITY_ONLY = "quality_only"      # 순수 quality 내림차순 top-K (기존 동작)
        QUALITY_SPACED = "quality_spaced"  # quality 순서로 훑되, 이미 뽑힌 seed와 너무 가까우면 스킵

    @dataclass
    class JitterConfig:
        """Section 16. Bounded provisional seeds + optional deterministic Jitter."""
        enabled: bool = True
        provisional_seed_cap_per_group: int = 10
        min_seeds_per_hypothesis: int = 2
        seed_selection_mode: SeedSelectionMode = SeedSelectionMode.QUALITY_ONLY
        seed_min_spacing_px: float = 6.0
        jitter_count_per_seed: int = 2
        sigma_scale_factor: float = 0.04  # gamma_sigma applied to region diagonal d_k
        sigma_min_px: float = 1.0
        sigma_max_px: float = 12.0
        random_seed: int = 0
        local_dedup_radius_px: float = 3.0
        min_diagonal_dedup_multiple: float = 2.0

@dataclass(frozen=True)
class JitterPointCandidate:
    x: float
    y: float
    quality: float
    source_stage: str          # "H1"/"H2"/"H3" 원본 값을 그대로 물려받음 (Jitter가 새 stage를 만드는 게 아님)
    region_id: str
    group_id: str
    # 원본 H1/H2/H3 candidate의 metadata를 그대로 물려받고(distance rank, pair_id/normal,
    # tier 등이 안 사라짐), "jitter" 키 아래에만 이 단계에서 새로 생긴 정보를 추가한다:
    # metadata = {**원본 metadata, "jitter": {"seed_id": ..., "is_seed": ..., "jitter_index": ..., "sigma_px": ...}}
    metadata: dict[str, Any]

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
    # jitter 증강 자체가 이 region에서 건너뛰어졌는지와 그 이유. None이면 정상적으로 흔들었다는
    # 뜻. "jitter_disabled"(config 전역 off)와 "region_too_small_for_jitter"(E+, 아래 참고)를
    # 구분해서 남긴다 -- skipped(=candidates 자체가 없음)와는 다른 개념이라 별도 필드로 둔다.
    augmentation_skipped_reason: Optional[str] = None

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
        if not isinstance(self.config.min_seeds_per_hypothesis, int):
            raise ValueError("min_seeds_per_hypothesis must be an 'int' type.")
        if self.config.min_seeds_per_hypothesis < 0:
            raise ValueError("min_seeds_per_hypothesis must be a non-negative number.")
        if not isinstance(self.config.jitter_count_per_seed, int):
            raise ValueError("jitter_count_per_seed must be an 'int' type.")
        if self.config.jitter_count_per_seed < 0:
            raise ValueError("jitter_count_per_seed must be a non-negative number.")
        
        for name in ["sigma_scale_factor", "sigma_min_px", "sigma_max_px", "local_dedup_radius_px",
                     "seed_min_spacing_px", "min_diagonal_dedup_multiple"]:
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


    def _build_for_region(self, region: SamplingRegionRecord, candidates: list, image_shape: tuple[int, int]) -> tuple[list[JitterPointCandidate], JitterRegionDiagnostic]:
        # 1) candidates가 비어있으면 즉시 skipped=True 진단 반환 (reason="no_input_candidates")
        # 2) _select_seeds로 provisional_seed_cap_per_group개까지 seed 추리기 (가설별 최소 예약 포함)
        # 3) _region_diagonal(region)으로 이 region의 크기(대각선) 계산 -> sigma_px 산출
        # 4) enabled=True일 때만 각 seed마다 _jitter_seed(seed, sigma_px)로 jitter 사본 생성
        #    (enabled=False면 jitter_points가 그냥 빈 채로 남고, seed만 dedup을 거쳐 그대로 나간다
        #     -- "Optional Bounded Jitter"의 optional은 흔들기 자체를 가리키지, provisional seed
        #     pool 전체를 가리키지 않는다)
        # 5) "원본 seed 좌표들" + "새로 생성된 jitter 좌표들"을 합쳐서 _dedupe_points로 정리
        #    (우선순위: 원본 seed가 jitter 사본보다 먼저 오도록 순서 유지 -- H3에서 했던 것과
        #     같은 이유, 원본이 사본한테 자리를 뺏기면 안 됨)
        # 6) dedup 살아남은 좌표마다 JitterPointCandidate로 wrap, 원본 H1/H2/H3 metadata를
        #    그대로 물려받고 "jitter" 키 아래에만 이 단계 정보를 추가
        # 7) JitterRegionDiagnostic 계산해서 반환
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

        # E+: 확률적 dedup에 맡기지 않고, 이 region이 애초에 흔들 만한 크기인지 먼저 명시적으로
        # 판단한다. sigma_min_px 바닥에 눌린 작은 region은 jitter 사본이 거의 다
        # local_dedup_radius_px 안에 들어와 제거되는데(Rayleigh 분포), 그때 우연히 살아남는
        # 사본은 seed에서 유난히 멀리 튄(=물체 밖으로 나갔을 위험이 큰) outlier뿐이다. 그러니
        # "대부분 제거되지만 위험한 꼬리만 통과"하는 상태보다는, 아예 이 region에서는 증강을
        # 안 하는 쪽이 낫다고 보고 명시적으로 skip한다.
        min_diagonal_for_jitter = self.config.min_diagonal_dedup_multiple * self.config.local_dedup_radius_px
        augmentation_skipped_reason: Optional[str] = None
        apply_jitter = self.config.enabled
        if not self.config.enabled:
            augmentation_skipped_reason = "jitter_disabled"
        elif diagonal <= min_diagonal_for_jitter:
            apply_jitter = False
            augmentation_skipped_reason = "region_too_small_for_jitter"

        seed_points: list[tuple[float, float]] = []
        jitter_points: list[tuple[float, float]] = []
        for seed in seeds:
            seed_points.append((seed.x, seed.y))
            # setdefault: 좌표가 우연히 겹치면(예: clip으로 다른 seed의 jitter와 같은 자리로
            # 몰리는 경우) 먼저 온(=dedup에서 살아남을 우선순위가 높은) 쪽의 provenance를
            # 지켜야 한다. 그냥 대입하면 나중에 쓴 게 덮어써서 dedup 결과(먼저 온 게 생존)와
            # metadata(나중에 쓴 게 남음)가 서로 어긋날 수 있다 (H3의 origin dict와 같은 함정).
            origin.setdefault((seed.x, seed.y), {"seed": seed, "is_seed": True, "jitter_index": None})
            if not apply_jitter:
                continue
            for idx, (jx, jy) in enumerate(self._jitter_seed(seed, sigma_px=sigma_px)):
                jx, jy = self._clip_to_image(jx, jy, image_shape)
                jitter_points.append((jx, jy))
                origin.setdefault((jx, jy), {"seed": seed, "is_seed": False, "jitter_index": idx})

        combined = seed_points + jitter_points
        final_points = self._dedupe_points(combined, self.config.local_dedup_radius_px)

        result: list[JitterPointCandidate] = []
        for x, y in final_points:
            info = origin[(x, y)]
            seed = info["seed"]
            # id(seed)는 CPython 객체 메모리 주소라 프로세스마다 바뀐다 -- Jitter의 RNG seeding에
            # 쓰는 것과 같은 안정적인 키(region/group/stage/좌표)를 그대로 재사용한다.
            stable_seed_id = f"{seed.region_id}|{seed.group_id}|{seed.source_stage}|{seed.x}|{seed.y}"
            result.append(
                JitterPointCandidate(
                    x=x,
                    y=y,
                    quality=seed.quality,
                    source_stage=seed.source_stage,
                    region_id=seed.region_id,
                    group_id=seed.group_id,
                    metadata={
                        **seed.metadata,
                        "jitter": {
                            "seed_id": stable_seed_id,
                            "is_seed": info["is_seed"],
                            "jitter_index": info["jitter_index"],
                            "sigma_px": sigma_px,
                        },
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
            augmentation_skipped_reason=augmentation_skipped_reason,
        )
        return result, diagnostic

    def _clip_to_image(self, x: float, y: float, image_shape: tuple[int, int]) -> tuple[float, float]:
        h, w = image_shape
        return (
            float(np.clip(x, 0.0, max(w - 1, 0))),
            float(np.clip(y, 0.0, max(h - 1, 0))),
        )

    def _select_seeds(self, candidates: list, cap: int) -> list:
        # quality 내림차순 정렬만으로 top-K를 뽑으면 H1/H2/H3처럼 스케일이 다른 quality를 가진
        # 가설 중 하나가 통째로 밀려날 수 있어서, 가설별 최소 개수를 먼저 예약한 뒤 남는 자리만
        # quality(+spacing)로 채운다.
        if len(candidates) <= cap:
            return candidates

        reserved, reserved_ids = self._reserve_per_hypothesis(candidates, cap)
        remaining_cap = cap - len(reserved)
        if remaining_cap <= 0:
            return reserved[:cap]

        remaining_candidates = [c for c in candidates if id(c) not in reserved_ids]
        if self.config.seed_selection_mode == SeedSelectionMode.QUALITY_SPACED:
            fill = self._rank_quality_spaced(remaining_candidates, remaining_cap, already_selected=reserved)
        else:
            fill = sorted(remaining_candidates, key=lambda c: c.quality, reverse=True)[:remaining_cap]
        return reserved + fill

    def _reserve_per_hypothesis(self, candidates: list, cap: int) -> tuple[list, set]:
        """이 region에 실제로 존재하는 가설(source_stage)마다 quality 상위
        min_seeds_per_hypothesis개를 먼저 예약한다. H1(distance-transform 연속값),
        H2(centroid 대비 radial ratio), H3(tier별 고정 상수)는 quality 스케일이 서로 달라서,
        quality 하나로만 top-K를 뽑으면 스케일이 구조적으로 낮은 가설이 통째로 사라질 수 있다
        -- 모든 가설에 같은 예산을 주자는 게 아니라, 스케일 차이만으로 사라지지 않게 하자는 것.
        예약 총합이 cap을 넘으면(가설 3개 x min_seeds_per_hypothesis > cap인 극단적 경우)
        예약 후보들 사이에서 quality 순으로 다시 잘라 cap을 지킨다."""
        by_stage: dict[str, list] = {}
        for c in candidates:
            by_stage.setdefault(c.source_stage, []).append(c)

        reserved: list = []
        min_per_stage = self.config.min_seeds_per_hypothesis
        for stage in sorted(by_stage.keys()):  # 결정론적 순서
            stage_ranked = sorted(by_stage[stage], key=lambda c: c.quality, reverse=True)
            reserved.extend(stage_ranked[:min_per_stage])

        if len(reserved) > cap:
            reserved = sorted(reserved, key=lambda c: c.quality, reverse=True)[:cap]

        return reserved, {id(c) for c in reserved}

    def _rank_quality_spaced(self, candidates: list, cap: int, already_selected: Optional[list] = None) -> list:
        """quality 내림차순으로 훑되, 이미 뽑힌 점(already_selected 포함)과
        seed_min_spacing_px보다 가까우면 건너뛴다. quality만 보고 자르면 공간적으로 한쪽에
        몰린 seed만 남을 수 있어서(예: tight tier가 전부 상위 quality라 medium/context가
        통째로 밀려남), "이미 뽑힌 것과 너무 가깝지 않은 것 중 quality가 가장 높은 것"을
        greedy로 채운다."""
        ranked = sorted(candidates, key=lambda c: c.quality, reverse=True)
        anchors = [(s.x, s.y) for s in (already_selected or [])]
        selected: list = []
        for c in ranked:
            if len(selected) >= cap:
                break
            occupied = anchors + [(s.x, s.y) for s in selected]
            too_close = any(
                ((c.x - ax) ** 2 + (c.y - ay) ** 2) ** 0.5 < self.config.seed_min_spacing_px
                for ax, ay in occupied
            )
            if not too_close:
                selected.append(c)

        if len(selected) < cap:
            # spacing 제약 때문에 cap을 못 채웠으면, 아직 안 뽑힌 candidate 중 quality 순으로
            # 채운다 (spacing을 어기더라도 cap 자체를 못 채우고 seed가 줄어드는 것보다 낫다).
            selected_ids = {id(c) for c in selected}
            for c in ranked:
                if len(selected) >= cap:
                    break
                if id(c) not in selected_ids:
                    selected.append(c)

        return selected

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
        """
        local_dedup, Global dedup 중 local dedup 과정이다.
        한 region 안에서 seed points과 그 seed에서 생성된 Jitter copy들을 합친 뒤 너무 가까운 점을 제거하는 단계이다.
        """
        selected: list[tuple[float, float]] = []
        for x, y in points:
            too_close = any(((x - sx) ** 2 + (y - sy) ** 2)**0.5 < min_spacing_px for sx, sy in selected)
            if not too_close:
                selected.append((x, y))
        return selected
        

    def build(self, candidates: list[H1PointCandidate | H2PointCandidate | H3PointCandidate], regions: list[SamplingRegionRecord], image_shape: tuple[int, int]) -> JitterResult:
        # region_id 기준으로 candidates를 그룹핑 -> region별 _build_for_region 호출.
        # enabled=False여도 pool을 통째로 비우지 않는다 -- seed 선택 + dedup은 그대로 수행하고,
        # jitter 증강(흔들기)만 건너뛴다 (_build_for_region 참고).
        candidates_by_region: dict[str, list] = {}
        for candidate in candidates:
            candidates_by_region.setdefault(candidate.region_id, []).append(candidate)

        all_candidates: list[JitterPointCandidate] = []
        diagnostics: list[JitterRegionDiagnostic] = []

        for region in regions:
            region_candidates = candidates_by_region.get(region.region_id, [])
            jittered, diagnostic = self._build_for_region(region, region_candidates, image_shape)
            all_candidates.extend(jittered)
            diagnostics.append(diagnostic)

        return JitterResult(candidates=all_candidates, diagnostics=diagnostics)
