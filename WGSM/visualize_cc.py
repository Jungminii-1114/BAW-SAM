"""
CC8(connected component) 추출 결과 확인용 debug visualization 스크립트.

레벨별로 B_l^clean 위에 CC.py가 뽑은 component들의 bbox/centroid를 그리고,
area vs compactness 분포를 같이 그려서 "작은 component들이 area만으로 노이즈/신호를
구분할 수 있는가"를 눈으로 확인할 수 있게 한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_cc.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg \
        --threshold-mode quantile --morphology-mode isolated_only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨
import numpy as np

_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

from SWT import SWT_generator  # noqa: E402
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods  # noqa: E402
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods  # noqa: E402
from CC import ConnectedComponentBuilder, ConnectedComponentConfig, ValidationStatus  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument("--threshold-mode", default="quantile", choices=[m.value for m in ThresholdMethods])
    p.add_argument("--morphology-mode", default="isolated_only", choices=[m.value for m in MorphologyMethods])
    p.add_argument("--outdir", default="CC Visualization")
    return p.parse_args()


def render_level(level: int, cleaned_map: np.ndarray, m_tilde: np.ndarray, cc_result, image_name: str, outdir: Path,
                  threshold_mode: str, morphology_mode: str) -> Path:
    fig, (ax_bbox, ax_scatter) = plt.subplots(1, 2, figsize=(16, 7))

    ax_bbox.imshow(cleaned_map, cmap="gray", vmin=0, vmax=1)
    n_eligible = n_invalid = 0
    for c in cc_result.components:
        x1, y1, x2, y2 = c.bbox
        color = "lime" if c.validation_status == ValidationStatus.ELIGIBLE else "red"
        n_eligible += c.validation_status == ValidationStatus.ELIGIBLE
        n_invalid += c.validation_status == ValidationStatus.INVALID
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=0.6, edgecolor=color, facecolor="none")
        ax_bbox.add_patch(rect)
        gx, gy = c.geometric_centroid
        ax_bbox.plot(gx, gy, marker=".", markersize=1.5, color="cyan")
    ax_bbox.set_title(
        f"level {level}  B_l^clean + CC8 bbox\n"
        f"components={cc_result.num_components}  eligible={n_eligible}  invalid={n_invalid}\n"
        f"(green=ELIGIBLE, red=INVALID, cyan dot=geometric centroid)"
    )
    ax_bbox.set_xticks([])
    ax_bbox.set_yticks([])

    areas = np.array([c.area for c in cc_result.components], dtype=np.float64)
    compactness = np.array([c.compactness for c in cc_result.components], dtype=np.float64)
    response_mean = np.array([c.response_mean for c in cc_result.components], dtype=np.float64)
    border_touch = np.array([c.border_touch for c in cc_result.components], dtype=bool)

    sc = ax_scatter.scatter(
        areas, compactness, c=response_mean, cmap="viridis", s=14,
        edgecolors=np.where(border_touch, "red", "none"), linewidths=0.8,
    )
    ax_scatter.set_xscale("log")
    ax_scatter.set_xlabel("area (log scale, px)")
    ax_scatter.set_ylabel("compactness (4*pi*area / perimeter^2)")
    ax_scatter.set_title(
        f"level {level}  area vs compactness\n"
        f"color=response_mean, red outline=border_touch"
    )
    fig.colorbar(sc, ax=ax_scatter, label="response_mean")

    fig.suptitle(
        f"{image_name}  |  threshold={threshold_mode}  morphology={morphology_mode}",
        fontsize=13,
    )
    fig.tight_layout()

    output_path = outdir / f"{Path(image_name).stem}_{threshold_mode}_{morphology_mode}_L{level:02d}_cc.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    swt = SWT_generator(img_path=args.image)
    level_data = swt.generate()

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods(args.threshold_mode)))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=MorphologyMethods(args.morphology_mode)))
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())

    saved_paths = []
    for level in sorted(level_data.keys()):
        m_tilde = level_data[level].normalized_response

        binary_map, threshold_diag = threshold_builder.build(m_tilde, level)
        cleaned_map, morphology_diag = morphology_builder.build(binary_map, level)
        cc_result = cc_builder.build(cleaned_map, m_tilde, level)

        n_eligible = sum(1 for c in cc_result.components if c.validation_status == ValidationStatus.ELIGIBLE)
        n_invalid = cc_result.num_components - n_eligible
        reason_counts: dict[str, int] = {}
        for c in cc_result.components:
            for r in c.validation_reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1

        areas = [c.area for c in cc_result.components]
        compactness = [c.compactness for c in cc_result.components]
        print(
            f"[level {level}] components={cc_result.num_components} eligible={n_eligible} invalid={n_invalid} "
            f"area(min/median/max)={min(areas) if areas else 0}/"
            f"{int(np.median(areas)) if areas else 0}/{max(areas) if areas else 0} "
            f"compactness(min/median/max)={min(compactness):.3f}/{np.median(compactness):.3f}/{max(compactness):.3f} "
            f"reasons={reason_counts}"
        )

        saved_paths.append(
            render_level(level, cleaned_map, m_tilde, cc_result, Path(args.image).name, outdir,
                         args.threshold_mode, args.morphology_mode)
        )

    print("\nSaved:")
    for path in saved_paths:
        print(f"  {path.resolve()}")


if __name__ == "__main__":
    main()
