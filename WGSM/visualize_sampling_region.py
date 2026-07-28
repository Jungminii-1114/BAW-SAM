"""
Sampling Region 결과 확인용 debug visualization 스크립트.

group마다 만들어진 Pi_k^base(실제 pixel-level 지원 영역)와 tight/medium/context
3단계 candidate sampling region(R_k)을 원본 이미지 위에 겹쳐 그려서, margin이
실제로 그럴듯한 크기인지, group 병합이 이상하게 되지 않았는지, parent-child/
ambiguous 관계가 말이 되는지 눈으로 확인한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_sampling_region.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨

_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

from SWT import SWT_generator  # noqa: E402
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods  # noqa: E402
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods  # noqa: E402
from CC import (  # noqa: E402
    ConnectedComponentBuilder, ConnectedComponentConfig, CCLevelResult,
    ComponentFilterBuilder, ComponentFilterConfig,
)
from conservative_crossScale_association import (  # noqa: E402
    CrossScaleAssociationBuilder, AssociationConfig,
)
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig, RegionTier  # noqa: E402

TIER_COLORS = {RegionTier.TIGHT: "lime", RegionTier.MEDIUM: "yellow", RegionTier.CONTEXT: "red"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--threshold-mode", default="quantile", choices=[m.value for m in ThresholdMethods])
    p.add_argument("--morphology-mode", default="isolated_only", choices=[m.value for m in MorphologyMethods])
    p.add_argument("--response-gate", type=float, default=0.0,
                   help="AssociationConfig.min_response_similarity (0.0 = score only, no hard gate)")
    p.add_argument("--outdir", default=None,
                   help="지정 안 하면 --component-filter 여부에 따라 "
                        "'Sampling Region Visualization' 또는 "
                        "'Sampling Region After Filtering Visualization'으로 자동 분리")
    p.add_argument("--component-filter", action="store_true",
                   help="CC.py의 ComponentFilterBuilder(config.py 기본값)를 CC와 Association 사이에 끼워 넣는다")
    return p.parse_args()


def apply_component_filter(level_results: dict[int, CCLevelResult]) -> dict[int, CCLevelResult]:
    filter_builder = ComponentFilterBuilder(ComponentFilterConfig())
    filtered: dict[int, CCLevelResult] = {}
    for level, lr in level_results.items():
        filtered_lr, diag = filter_builder.build(lr)
        print(
            f"  [component filter] level {level}: eligible={diag.input_eligible_count} "
            f"kept={diag.kept_count} filtered={diag.filtered_count} "
            f"cap_applied={diag.cap_applied} reasons={diag.rejection_count_by_reason}"
        )
        filtered[level] = filtered_lr
    return filtered


def run_pipeline(image_path: str, threshold_mode: str, morphology_mode: str) -> dict[int, CCLevelResult]:
    swt = SWT_generator(img_path=image_path)
    level_data = swt.generate()

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods(threshold_mode)))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods(morphology_mode)))
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())

    level_results: dict[int, CCLevelResult] = {}
    for level in sorted(level_data.keys()):
        m_tilde = level_data[level].normalized_response
        binary_map, _ = threshold_builder.build(m_tilde, level)
        cleaned_map, _ = morphology_builder.build(binary_map, level)
        level_results[level] = cc_builder.build(cleaned_map, m_tilde, level)
    return level_results


def render_region_tiers(
    image_rgb: np.ndarray, sampling_result, image_name: str, outdir: Path,
    min_levels: int = 1, suffix: str = "",
) -> Path:
    """region의 tight/medium/context box를 원본 이미지 위에 겹쳐 그린다.

    min_levels>1이면 cross-scale 매칭이 안 된 singleton region은 그리지 않는다 --
    실제 이미지는 singleton이 압도적으로 많아서(Component Filter cap 미구현 상태라 노이즈성
    component까지 다 살아있음) 전부 그리면 알아볼 수 없기 때문에, 눈으로 margin 크기를
    판단할 때만 쓰는 별도 필터. 진단 수치(diagnostic)에는 영향 없음 -- 순수 표시 필터.
    """
    H, W = image_rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(11, 11 * H / W))
    ax.imshow(image_rgb)

    regions = [r for r in sampling_result.regions if len(r.base_support.levels) >= min_levels]

    for region in regions:
        for box, z in ((region.context, 1), (region.medium, 2), (region.tight, 3)):
            b = box.bbox
            rect = patches.Rectangle(
                (b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1,
                linewidth=1.2, edgecolor=TIER_COLORS[box.tier], facecolor="none", zorder=z,
                linestyle="--" if box.clipped else "-",
            )
            ax.add_patch(rect)
        rx, ry = region.representative_point
        ax.plot(rx, ry, marker="x", markersize=5, color="white", zorder=4)

    filter_note = "필터 없음, 전체 region" if min_levels <= 1 else f"multilevel만 (levels>={min_levels})"
    ax.set_title(
        f"{image_name}  |  표시된 region={len(regions)}/{len(sampling_result.regions)}  "
        f"({filter_note})\n"
        f"(초록=tight, 노랑=medium, 빨강=context, 점선=이미지 경계에 잘림, 흰 x=representative point)"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out = outdir / f"{Path(image_name).stem}_region_tiers{suffix}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def render_group_support(image_rgb: np.ndarray, sampling_result, image_name: str, outdir: Path, suffix: str = "") -> Path:
    """group의 Pi_k^base(합쳐진 pixel-level support)를 색깔별로 이미지 위에 오버레이하고,
    parent-child/ambiguous 관계를 representative_point끼리 선으로 잇는다."""
    H, W = image_rgb.shape[:2]
    overlay = np.zeros((H, W, 4), dtype=np.float64)

    cmap = plt.get_cmap("tab20")
    region_by_group = {r.group_id: r for r in sampling_result.regions}

    for idx, region in enumerate(sampling_result.regions):
        support = region.base_support
        color = np.array(cmap(idx % 20)[:3])
        x1, y1, x2, y2 = support.bbox.x1, support.bbox.y1, support.bbox.x2, support.bbox.y2
        mask = support.support_mask
        overlay[y1:y2, x1:x2][mask] = np.append(color, 0.55)

    fig, ax = plt.subplots(figsize=(11, 11 * H / W))
    ax.imshow(image_rgb)
    ax.imshow(overlay)

    n_pc = n_amb = 0
    for region in sampling_result.regions:
        rx, ry = region.representative_point
        for child_id in region.child_group_ids:
            child = region_by_group.get(child_id)
            if child is None:
                continue
            cx, cy = child.representative_point
            ax.plot([rx, cx], [ry, cy], color="orange", linewidth=1.0, alpha=0.9)
            n_pc += 1
        for amb_id in region.ambiguous_group_ids:
            if amb_id <= region.group_id:  # 양방향 중복 방지 (한쪽에서만 그림)
                continue
            amb = region_by_group.get(amb_id)
            if amb is None:
                continue
            ax2, ay2 = amb.representative_point
            ax.plot([rx, ax2], [ry, ay2], color="magenta", linewidth=0.8, alpha=0.6, linestyle="--")
            n_amb += 1

    ax.set_title(
        f"{image_name}  |  regions={len(sampling_result.regions)}  "
        f"singleton={sampling_result.diagnostic.singleton_region_count}  "
        f"multilevel={sampling_result.diagnostic.multilevel_region_count}\n"
        f"parent-child={n_pc}  ambiguous={n_amb}  "
        f"(색 영역=Pi_k^base, 주황 실선=parent→child, 자홍 점선=ambiguous)"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out = outdir / f"{Path(image_name).stem}_group_support{suffix}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    args = parse_args()
    if args.outdir is not None:
        outdir = Path(args.outdir)
    elif args.component_filter:
        outdir = Path("Sampling Region After Filtering Visualization")
    else:
        outdir = Path("Sampling Region Visualization")
    outdir.mkdir(parents=True, exist_ok=True)

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise SystemExit(f"[ERROR] Not found: {args.image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_shape = image_bgr.shape[:2]

    level_results = run_pipeline(args.image, args.threshold_mode, args.morphology_mode)
    for level, lr in level_results.items():
        print(f"[level {level}] components={lr.num_components}")

    if args.component_filter:
        level_results = apply_component_filter(level_results)
        for level, lr in level_results.items():
            print(f"[level {level}] components(after filter)={lr.num_components}")

    assoc_cfg = AssociationConfig(
        maximum_level_gap=1, identity_iou_threshold=0.15, centroids_distance_threshold=40.0,
        area_ratio_min=0.2, area_ratio_max=5.0,
        score_weights=(0.4, 0.25, 0.15, 0.2),  # (iou, symmetric_coverage, centroid, response) 순서, 합=1.0
        use_mutual_best=True, parent_containment_threshold=0.8,
        maximum_parents=1, maximum_children=5, epsilon=1e-6, strict_validation=False,
        min_response_similarity=args.response_gate,
    )
    assoc_builder = CrossScaleAssociationBuilder(assoc_cfg)
    assoc_result = assoc_builder.build(level_results)

    region_builder = SamplingRegionBuilder(SamplingRegionConfig())
    sampling_result = region_builder.build(level_results, assoc_result, img_shape)

    d = sampling_result.diagnostic
    print(
        f"\ninput_groups={d.input_group_count}  output_regions={d.output_region_count}  "
        f"skipped={len(d.skipped_group_ids)} {d.skip_reasons_count}\n"
        f"singleton={d.singleton_region_count}  multilevel={d.multilevel_region_count}  "
        f"clipped={d.clipped_region_count}  empty_support={d.empty_support_count}"
    )

    # outdir 자체가 필터 유무로 분리되므로 파일명에 별도 태그를 붙이지 않는다.
    p1 = render_region_tiers(image_rgb, sampling_result, Path(args.image).name, outdir)
    p2 = render_region_tiers(
        image_rgb, sampling_result, Path(args.image).name, outdir,
        min_levels=2, suffix="_multilevel",
    )
    p3 = render_group_support(image_rgb, sampling_result, Path(args.image).name, outdir)
    print(f"\nSaved:\n  {p1.resolve()}\n  {p2.resolve()}\n  {p3.resolve()}")


if __name__ == "__main__":
    main()