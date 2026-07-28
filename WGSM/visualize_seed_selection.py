"""Jitter seed_selection_mode(quality_only vs quality_spaced) 비교용 실험 스크립트.

배경: provisional_seed_cap_per_group(기본 10)이 실제로 발동하는 region(=H1+H2+H3 원본 후보가
cap을 넘는 region)에서, quality 단독 정렬(quality_only)이 공간적으로 한쪽에 몰린 seed만 남길
수 있다는 우려가 있었다. quality_spaced는 같은 quality 순서를 훑되 이미 뽑힌 seed와 너무
가까우면 건너뛰는 greedy 방식이다. 이 스크립트는 두 모드가 실제로 얼마나 다른 pool을
만드는지, cap이 발동하는 region들에 한정해서 정량적으로(coverage, spacing) + 시각적으로 비교한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_seed_selection.py \
        --images 000000000139.jpg 000000000285.jpg 000000000632.jpg 000000000724.jpg 000000000776.jpg \
        --outdir "Seed Selection Comparison Visualization"
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨

_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

_ROOT_DIR = _WGSM_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from SWT import SWT_generator
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods
from CC import ConnectedComponentBuilder, ConnectedComponentConfig, ComponentFilterBuilder, ComponentFilterConfig
from conservative_crossScale_association import CrossScaleAssociationBuilder, AssociationConfig
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig
from H1 import H1InteriorCandidateBuilder, H1Config
from H2 import H2BoundaryOffsetCandidateBuilder, H2Config
from H3 import H3RegionGridCandidateBuilder, H3Config
from Jitter import JitterBuilder, JitterConfig, SeedSelectionMode
from main_execution import build_region_candidate_pools

STAGE_COLORS = {"H1": "cyan", "H2": "magenta", "H3": "yellow"}
DATA_DIR = Path("/mnt/nvme1/Jungmin/data/val2017")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", nargs="+", default=[
        "000000000139.jpg", "000000000285.jpg", "000000000632.jpg",
        "000000000724.jpg", "000000000776.jpg",
    ])
    p.add_argument("--outdir", default="Seed Selection Comparison Visualization")
    p.add_argument("--grid-n", type=int, default=4, help="coverage occupancy grid, grid_n x grid_n")
    p.add_argument("--figure-regions", type=int, default=4,
                   help="예시 figure에 그릴 capped region 개수 (raw 후보 개수 상위 N개)")
    return p.parse_args()


def run_pipeline(image_path: str):
    swt = SWT_generator(img_path=image_path)
    level_data = swt.generate()

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods.QUANTILE))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods.ISOLATED_ONLY))
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())
    filter_builder = ComponentFilterBuilder(ComponentFilterConfig())

    level_results = {}
    for level in sorted(level_data.keys()):
        m_tilde = level_data[level].normalized_response
        binary_map, _ = threshold_builder.build(m_tilde, level)
        cleaned_map, _ = morphology_builder.build(binary_map, level)
        cc_result = cc_builder.build(cleaned_map, m_tilde, level)
        filtered_result, _ = filter_builder.build(cc_result)
        level_results[level] = filtered_result

    assoc = CrossScaleAssociationBuilder(AssociationConfig()).build(level_results)
    img_shape = level_data[sorted(level_data.keys())[0]].normalized_response.shape
    sr_result = SamplingRegionBuilder(SamplingRegionConfig()).build(level_results, assoc, img_shape)
    return sr_result.regions, img_shape


def grid_occupancy(points: list[tuple[float, float]], bbox: tuple[float, float, float, float], grid_n: int) -> float:
    x1, y1, x2, y2 = bbox
    w = max(x2 - x1, 1e-6)
    h = max(y2 - y1, 1e-6)
    cells = set()
    for x, y in points:
        cx = min(int((x - x1) / w * grid_n), grid_n - 1)
        cy = min(int((y - y1) / h * grid_n), grid_n - 1)
        cells.add((max(cx, 0), max(cy, 0)))
    return len(cells) / float(grid_n * grid_n)


def mean_nn_spacing(points: list[tuple[float, float]]) -> float | None:
    if len(points) < 2:
        return None
    dists = []
    for i, (x1, y1) in enumerate(points):
        nearest = min(
            math.hypot(x1 - x2, y1 - y2) for j, (x2, y2) in enumerate(points) if i != j
        )
        dists.append(nearest)
    return sum(dists) / len(dists)


def analyze_image(image_path: Path, grid_n: int):
    """이미지 하나에 대해 capped region(raw candidate 개수 > cap)만 골라 두 모드를 비교한다."""
    regions, img_shape = run_pipeline(str(image_path))

    h1 = H1InteriorCandidateBuilder(H1Config()).build(regions, img_shape)
    h2 = H2BoundaryOffsetCandidateBuilder(H2Config()).build(regions, img_shape)
    h3 = H3RegionGridCandidateBuilder(H3Config()).build(regions)
    region_scores = {r.region_id: 1.0 for r in regions}

    raw_by_region: dict[str, int] = Counter()
    for c in h1.candidates + h2.candidates + h3.candidates:
        raw_by_region[c.region_id] += 1

    cap = JitterConfig().provisional_seed_cap_per_group
    region_by_id = {r.region_id: r for r in regions}
    capped_region_ids = {rid for rid, cnt in raw_by_region.items() if cnt > cap}

    per_mode_pools = {}
    for mode in (SeedSelectionMode.QUALITY_ONLY, SeedSelectionMode.QUALITY_SPACED):
        jitter_builder = JitterBuilder(JitterConfig(seed_selection_mode=mode))
        pools = build_region_candidate_pools(regions, h1, h2, h3, jitter_builder, region_scores, img_shape)
        per_mode_pools[mode] = {p.region_id: p for p in pools}

    rows = []
    for rid in capped_region_ids:
        region = region_by_id[rid]
        bbox = (region.context.bbox.x1, region.context.bbox.y1, region.context.bbox.x2, region.context.bbox.y2)
        row = {"image": image_path.name, "region_id": rid, "raw_count": raw_by_region[rid]}
        for mode in (SeedSelectionMode.QUALITY_ONLY, SeedSelectionMode.QUALITY_SPACED):
            cands = per_mode_pools[mode][rid].candidates
            pts = [(c.x, c.y) for c in cands]
            stage_counts = Counter(c.source_stage for c in cands)
            row[f"{mode.value}_count"] = len(cands)
            row[f"{mode.value}_coverage"] = grid_occupancy(pts, bbox, grid_n)
            row[f"{mode.value}_spacing"] = mean_nn_spacing(pts)
            row[f"{mode.value}_stages"] = dict(stage_counts)
        rows.append(row)

    return rows, regions, region_by_id, h1, h2, h3, region_scores, img_shape


def render_comparison_figure(image_path: Path, rows: list[dict], region_by_id: dict,
                              h1, h2, h3, region_scores, img_shape, outdir: Path, n_regions: int):
    img_bgr = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    top_rows = sorted(rows, key=lambda r: -r["raw_count"])[:n_regions]
    if not top_rows:
        return None

    fig, axes = plt.subplots(len(top_rows), 2, figsize=(11, 5.2 * len(top_rows)), squeeze=False)

    for row_idx, row in enumerate(top_rows):
        region = region_by_id[row["region_id"]]
        bbox = region.context.bbox
        crop = img_rgb[bbox.y1:bbox.y2, bbox.x1:bbox.x2]

        for col_idx, mode in enumerate((SeedSelectionMode.QUALITY_ONLY, SeedSelectionMode.QUALITY_SPACED)):
            jitter_builder = JitterBuilder(JitterConfig(seed_selection_mode=mode))
            pools = build_region_candidate_pools([region], h1, h2, h3, jitter_builder, region_scores, img_shape)
            cands = pools[0].candidates

            ax = axes[row_idx][col_idx]
            ax.imshow(crop, extent=(bbox.x1, bbox.x2, bbox.y2, bbox.y1))
            for stage, color in STAGE_COLORS.items():
                xs = [c.x for c in cands if c.source_stage == stage]
                ys = [c.y for c in cands if c.source_stage == stage]
                ax.scatter(xs, ys, s=18, color=color, edgecolors="black", linewidths=0.4, label=stage)

            coverage = row[f"{mode.value}_coverage"]
            spacing = row[f"{mode.value}_spacing"]
            spacing_str = f"{spacing:.1f}px" if spacing is not None else "n/a"
            ax.set_title(
                f"{row['region_id']} (raw={row['raw_count']})  mode={mode.value}\n"
                f"selected={len(cands)}  coverage={coverage:.2f}  mean_nn_spacing={spacing_str}"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", fontsize=7, markerscale=1.2)

    fig.suptitle(f"{image_path.name}  |  quality_only vs quality_spaced (상위 {len(top_rows)}개 capped region)",
                 fontsize=13)
    fig.tight_layout()

    out_path = outdir / f"{image_path.stem}_seed_selection_compare.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for image_name in args.images:
        image_path = DATA_DIR / image_name
        print(f"\n[{image_name}]")
        rows, regions, region_by_id, h1, h2, h3, region_scores, img_shape = analyze_image(image_path, args.grid_n)
        print(f"  regions={len(regions)}  capped_regions={len(rows)} "
              f"(raw_candidates > cap={JitterConfig().provisional_seed_cap_per_group})")
        all_rows.extend(rows)

        fig_path = render_comparison_figure(image_path, rows, region_by_id, h1, h2, h3, region_scores,
                                             img_shape, outdir, args.figure_regions)
        if fig_path:
            print(f"  figure saved: {fig_path.resolve()}")

    # ---- 집계 ----
    print(f"\n=== 전체 집계 (capped region 총 {len(all_rows)}개, {len(args.images)}개 이미지) ===")
    for mode in (SeedSelectionMode.QUALITY_ONLY, SeedSelectionMode.QUALITY_SPACED):
        counts = [r[f"{mode.value}_count"] for r in all_rows]
        coverages = [r[f"{mode.value}_coverage"] for r in all_rows]
        spacings = [r[f"{mode.value}_spacing"] for r in all_rows if r[f"{mode.value}_spacing"] is not None]

        stage_totals = Counter()
        for r in all_rows:
            for stage, cnt in r[f"{mode.value}_stages"].items():
                stage_totals[stage] += cnt

        print(f"\n[{mode.value}]")
        print(f"  mean selected count : {sum(counts)/len(counts):.2f}")
        print(f"  mean coverage(grid {args.grid_n}x{args.grid_n}) : {sum(coverages)/len(coverages):.3f}")
        print(f"  mean nearest-neighbor spacing : {sum(spacings)/len(spacings):.2f}px  (n={len(spacings)})")
        print(f"  source_stage 분포 : {dict(stage_totals)}")

    # coverage가 더 높은 쪽이 몇 개 region에서 이겼는지
    spaced_wins = sum(
        1 for r in all_rows
        if r["quality_spaced_coverage"] > r["quality_only_coverage"]
    )
    only_wins = sum(
        1 for r in all_rows
        if r["quality_only_coverage"] > r["quality_spaced_coverage"]
    )
    ties = len(all_rows) - spaced_wins - only_wins
    print(f"\ncoverage 기준 region별 승패: quality_spaced 승={spaced_wins}  quality_only 승={only_wins}  동률={ties}")


if __name__ == "__main__":
    main()
