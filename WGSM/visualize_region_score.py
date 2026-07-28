"""Region Score(s_k) 시각화 스크립트.

region마다 계산된 s_k와 그 안의 4개 feature(response_strength/cross_scale_support/
capped_log_area/closedness_or_compactness)를 실제 이미지 위에서 확인한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_region_score.py --image /mnt/nvme1/Jungmin/data/val2017/000000000139.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨

_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

from SWT import SWT_generator
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods
from CC import ConnectedComponentBuilder, ConnectedComponentConfig, ComponentFilterBuilder, ComponentFilterConfig
from conservative_crossScale_association import CrossScaleAssociationBuilder, AssociationConfig
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig
from H1 import H1InteriorCandidateBuilder, H1Config
from Region_score import RegionScoreBuilder, RegionScoreConfig, RegionScoreRecord


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--threshold-mode", default="quantile", choices=[m.value for m in ThresholdMethods])
    p.add_argument("--morphology-mode", default="isolated_only", choices=[m.value for m in MorphologyMethods])
    p.add_argument("--outdir", default="Region Score Visualization")
    p.add_argument("--top-n", type=int, default=10, help="feature breakdown bar chart에 보여줄 상위/하위 region 개수")
    return p.parse_args()


def run_pipeline(image_path: str, threshold_mode: str, morphology_mode: str):
    swt = SWT_generator(img_path=image_path)
    level_data = swt.generate()

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods(threshold_mode)))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods(morphology_mode)))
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


def render_score_map(image_rgb: np.ndarray, regions, scores_by_region: dict, image_name: str, outdir: Path) -> Path:
    h, w = image_rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(11, 11 * h / w))
    ax.imshow(image_rgb)

    xs = [r.representative_point[0] for r in regions]
    ys = [r.representative_point[1] for r in regions]
    s_ks = [scores_by_region[r.region_id].score for r in regions]
    is_closed = [scores_by_region[r.region_id].closedness > 0 for r in regions]

    sc = ax.scatter(
        xs, ys, c=s_ks, cmap="viridis", s=28,
        edgecolors=["red" if c else "black" for c in is_closed],
        linewidths=[1.0 if c else 0.3 for c in is_closed],
    )
    fig.colorbar(sc, ax=ax, label="s_k")
    ax.set_title(
        f"{image_name}  |  Region Score s_k ({len(regions)} regions)\n"
        f"(빨간 테두리 = closedness > 0인 region, 즉 H1이 실제로 닫힌 구멍을 찾은 region)"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out_path = outdir / f"{Path(image_name).stem}_region_score_map.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def render_feature_breakdown(
    scores: list[RegionScoreRecord], config: RegionScoreConfig, image_name: str, outdir: Path, top_n: int
) -> Path:
    """s_k = epsilon + w1*resp + w2*cross_scale + w3*log_area + w4*closedness + w5*compactness 를
    각 항의 실제 기여도(weight * feature)로 분해해서 stacked bar로 보여준다."""
    sorted_scores = sorted(scores, key=lambda r: -r.score)
    top = sorted_scores[:top_n]
    bottom = list(reversed(sorted_scores[-top_n:]))

    feature_names = [
        ("response_strength", config.weight_response_strength, "response 강도"),
        ("cross_scale_support", config.weight_cross_scale_support, "cross-scale 지속성"),
        ("capped_log_area", config.weight_capped_log_area, "면적(log, capped)"),
        ("closedness", config.weight_closedness, "closedness"),
        ("compactness", config.weight_compactness, "compactness"),
    ]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, group, title in ((axes[0], top, f"상위 {top_n}"), (axes[1], bottom, f"하위 {top_n}")):
        labels = [r.region_id for r in group]
        bottoms = np.zeros(len(group))
        for (attr, weight, label), color in zip(feature_names, colors):
            values = np.array([getattr(r, attr) * weight for r in group])
            ax.bar(labels, values, bottom=bottoms, color=color, label=label)
            bottoms += values
        eps_values = np.full(len(group), config.epsilon)
        ax.bar(labels, eps_values, bottom=bottoms, color="lightgray", label="epsilon")
        ax.set_title(f"{title} s_k")
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("s_k 기여도")

    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{image_name}  |  s_k feature 분해 (막대 하나 = region 하나)", fontsize=13)
    fig.tight_layout()

    out_path = outdir / f"{Path(image_name).stem}_region_score_breakdown.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def render_histogram(scores: list[RegionScoreRecord], image_name: str, outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    values = [r.score for r in scores]
    ax.hist(values, bins=30, color="#4C72B0", edgecolor="black", linewidth=0.3)
    ax.set_xlabel("s_k")
    ax.set_ylabel("region 개수")
    ax.set_title(f"{image_name}  |  s_k 분포 (n={len(scores)}, mean={np.mean(values):.3f})")
    fig.tight_layout()

    out_path = outdir / f"{Path(image_name).stem}_region_score_hist.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    regions, img_shape = run_pipeline(args.image, args.threshold_mode, args.morphology_mode)
    print(f"regions={len(regions)}")

    h1_result = H1InteriorCandidateBuilder(H1Config()).build(regions, img_shape)
    score_config = RegionScoreConfig()
    score_result = RegionScoreBuilder(score_config).build(regions, h1_result.diagnostics)
    scores_by_region = {r.region_id: r for r in score_result.scores}

    closed_count = sum(1 for r in score_result.scores if r.closedness > 0)
    print(
        f"s_k range=[{min(r.score for r in score_result.scores):.4f}, "
        f"{max(r.score for r in score_result.scores):.4f}]  "
        f"closedness>0={closed_count}/{len(regions)}"
    )

    img_bgr = cv2.imread(args.image)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    image_name = Path(args.image).name

    p1 = render_score_map(img_rgb, regions, scores_by_region, image_name, outdir)
    p2 = render_feature_breakdown(score_result.scores, score_config, image_name, outdir, args.top_n)
    p3 = render_histogram(score_result.scores, image_name, outdir)

    print(f"\nSaved:\n  {p1.resolve()}\n  {p2.resolve()}\n  {p3.resolve()}")


if __name__ == "__main__":
    main()
