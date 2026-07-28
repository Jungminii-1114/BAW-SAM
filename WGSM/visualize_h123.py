"""
H1/H2/H3 candidate 생성 결과 확인용 debug visualization 스크립트.

Sampling Region까지 파이프라인을 돌린 뒤, 각 region에 대해 H1(interior)/H2(boundary offset)/
H3(context grid + holistic) candidate를 전부 생성해서 원본 이미지 위에 겹쳐 그린다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_h123.py --image /mnt/nvme1/Jungmin/data/val2017/000000000139.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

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
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig  # noqa: E402
from H1 import H1InteriorCandidateBuilder, H1Config  # noqa: E402
from H2 import H2BoundaryOffsetCandidateBuilder, H2Config  # noqa: E402
from H3 import H3RegionGridCandidateBuilder, H3Config  # noqa: E402

STAGE_COLORS = {"H1": "cyan", "H2": "magenta", "H3": "yellow"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--threshold-mode", default="quantile", choices=[m.value for m in ThresholdMethods])
    p.add_argument("--morphology-mode", default="isolated_only", choices=[m.value for m in MorphologyMethods])
    p.add_argument("--response-gate", type=float, default=0.0,
                   help="AssociationConfig.min_response_similarity (0.0 = score only, no hard gate)")
    p.add_argument("--component-filter", action="store_true",
                   help="CC.py의 ComponentFilterBuilder(config.py 기본값)를 CC와 Association 사이에 끼워 넣는다")
    p.add_argument("--min-levels", type=int, default=2,
                   help="이 레벨 수 이상 걸친 region만 그린다 (기본 2 = multilevel만; 노이즈성 singleton이 "
                        "다수라 전부 그리면 알아볼 수 없음 -- Sampling Region 리포트와 동일한 이유)")
    p.add_argument("--outdir", default="H123 Visualization")
    return p.parse_args()


def apply_component_filter(level_results: dict[int, CCLevelResult]) -> dict[int, CCLevelResult]:
    filter_builder = ComponentFilterBuilder(ComponentFilterConfig())
    filtered: dict[int, CCLevelResult] = {}
    for level, lr in level_results.items():
        filtered_lr, diag = filter_builder.build(lr)
        print(
            f"  [component filter] level {level}: eligible={diag.input_eligible_count} "
            f"kept={diag.kept_count} filtered={diag.filtered_count}"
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


def render_candidates(image_rgb, regions, h1_result, h2_result, h3_result, image_name: str, outdir: Path, min_levels: int) -> Path:
    """region별 H1/H2/H3 candidate 점을 stage별 색으로 원본 이미지 위에 겹쳐 그린다."""
    H, W = image_rgb.shape[:2]
    keep_region_ids = {r.region_id for r in regions if len(r.base_support.levels) >= min_levels}

    fig, ax = plt.subplots(figsize=(11, 11 * H / W))
    ax.imshow(image_rgb)

    counts = {"H1": 0, "H2": 0, "H3": 0}
    for stage, result in (("H1", h1_result), ("H2", h2_result), ("H3", h3_result)):
        for c in result.candidates:
            if c.region_id not in keep_region_ids:
                continue
            ax.plot(c.x, c.y, marker="o", markersize=3, color=STAGE_COLORS[stage], alpha=0.85, markeredgewidth=0)
            counts[stage] += 1

    ax.set_title(
        f"{image_name}  |  region 필터: levels>={min_levels} ({len(keep_region_ids)}/{len(regions)} region)\n"
        f"H1(cyan)={counts['H1']}  H2(magenta)={counts['H2']}  H3(yellow)={counts['H3']}"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out = outdir / f"{Path(image_name).stem}_h123_candidates.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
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

    assoc_cfg = AssociationConfig(
        maximum_level_gap=1, identity_iou_threshold=0.15, centroids_distance_threshold=40.0,
        area_ratio_min=0.2, area_ratio_max=5.0,
        score_weights=(0.4, 0.25, 0.15, 0.2),  # (iou, symmetric_coverage, centroid, response) 순서, 합=1.0
        use_mutual_best=True, parent_containment_threshold=0.8,
        maximum_parents=1, maximum_children=5, epsilon=1e-6, strict_validation=False,
        min_response_similarity=args.response_gate,
    )
    assoc_result = CrossScaleAssociationBuilder(assoc_cfg).build(level_results)
    sampling_result = SamplingRegionBuilder(SamplingRegionConfig()).build(level_results, assoc_result, img_shape)

    d = sampling_result.diagnostic
    print(
        f"\nregions={d.output_region_count}  singleton={d.singleton_region_count}  "
        f"multilevel={d.multilevel_region_count}  clipped={d.clipped_region_count}"
    )

    regions = sampling_result.regions
    h1_result = H1InteriorCandidateBuilder(H1Config()).build(regions, img_shape)
    h2_result = H2BoundaryOffsetCandidateBuilder(H2Config()).build(regions, img_shape)
    h3_result = H3RegionGridCandidateBuilder(H3Config()).build(regions)

    print(
        f"H1 candidates={len(h1_result.candidates)}  "
        f"H2 candidates={len(h2_result.candidates)}  "
        f"H3 candidates={len(h3_result.candidates)}"
    )

    out = render_candidates(image_rgb, regions, h1_result, h2_result, h3_result, Path(args.image).name, outdir, args.min_levels)
    print(f"\nSaved: {out.resolve()}")


if __name__ == "__main__":
    main()
