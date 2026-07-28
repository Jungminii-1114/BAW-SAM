"""Threshold(absolute/quantile/otsu) x Morphology(전체 조합) grid 시각화 스크립트.

visualize_morphology.py는 (threshold, morphology) 한 쌍만 그려주는데,
이 스크립트는 이미지 한 장에 대해 모든 threshold x morphology 조합을 순회하면서
레벨별 grid figure를 각각 저장한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사용 예:
    python visualize_morphology_grid.py \
        --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg \
        --outdir "Morphology Visualization"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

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

# NONE은 "cleanup 없음" 자체가 baseline이라 grid에서는 나머지 모드들과만 비교한다.
MORPHOLOGY_MODES = [
    MorphologyMethods.NONE,
    MorphologyMethods.ISOLATED_ONLY,
    MorphologyMethods.CLOSING,
    MorphologyMethods.ISOLATED_THEN_CLOSING,
    MorphologyMethods.OPEN_THEN_CLOSE,
]

THRESHOLD_MODES = [
    ThresholdMethods.ABSOLUTE,
    ThresholdMethods.QUANTILE,
    ThresholdMethods.OTSU,
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True)
    p.add_argument(
        "--threshold-modes",
        nargs="+",
        default=[m.value for m in THRESHOLD_MODES],
        choices=[m.value for m in ThresholdMethods],
    )
    p.add_argument(
        "--morphology-modes",
        nargs="+",
        default=[m.value for m in MORPHOLOGY_MODES],
        choices=[m.value for m in MorphologyMethods],
    )
    p.add_argument("--outdir", default="Morphology Visualization")
    return p.parse_args()


def _binary_overlay_rgb(binary_map: np.ndarray, cleaned_map: np.ndarray) -> np.ndarray:
    """B_l -> B_l^clean 변화를 색으로 구분해서 보여주는 RGB 오버레이.

    흰색  : cleanup 이후에도 살아남은 foreground
    빨간색: cleanup으로 지워진 픽셀 (B_l=1 -> B_l^clean=0)
    파란색: cleanup으로 새로 채워진 픽셀 (B_l=0 -> B_l^clean=1)
    """
    removed = binary_map & ~cleaned_map
    added = ~binary_map & cleaned_map

    overlay = np.zeros((*binary_map.shape, 3), dtype=np.float32)
    overlay[cleaned_map] = (1.0, 1.0, 1.0)
    overlay[removed] = (1.0, 0.2, 0.2)
    overlay[added] = (0.2, 0.6, 1.0)
    return overlay


def render_one_combo(
    level_data: dict,
    threshold_mode: ThresholdMethods,
    morphology_mode: MorphologyMethods,
    image_name: str,
    outdir: Path,
) -> Path:
    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=threshold_mode))
    morphology_builder = MorphologyBuilder(MorphologyConfig(mode=morphology_mode))

    levels = sorted(level_data.keys())
    fig, axes = plt.subplots(len(levels), 3, figsize=(13, 4.2 * len(levels)), squeeze=False)

    for row, level in enumerate(levels):
        data = level_data[level]
        m_tilde = data.normalized_response

        binary_map, threshold_diag = threshold_builder.build(m_tilde, level)
        cleaned_map, morphology_diag = morphology_builder.build(binary_map, level)

        foreground_count = max(threshold_diag.foreground_count, 1)
        removed_mask = binary_map & ~cleaned_map
        added_mask = ~binary_map & cleaned_map
        removed_count = int(removed_mask.sum())
        added_count = int(added_mask.sum())
        removed_ratio = removed_count / foreground_count
        added_ratio = added_count / foreground_count

        ax_resp, ax_raw, ax_clean = axes[row]

        ax_resp.imshow(m_tilde, cmap="gray", vmin=0.0, vmax=1.0)
        ax_resp.set_title(
            f"level {level}  M̃_l\n"
            f"mode={threshold_diag.mode}  cutoff={threshold_diag.threshold_value:.3f}"
        )

        ax_raw.imshow(binary_map, cmap="gray", vmin=0, vmax=1)
        ax_raw.set_title(
            f"B_l (raw)\n"
            f"selected_ratio={threshold_diag.selected_ratio:.3f}  "
            f"degenerate={threshold_diag.degenerate}"
        )

        ax_clean.imshow(_binary_overlay_rgb(binary_map, cleaned_map))
        ax_clean.set_title(
            f"B_l^clean ({morphology_diag.mode})\n"
            f"removed={removed_count}px ({removed_ratio:.1%} of B_l)  "
            f"added={added_count}px ({added_ratio:.1%} of B_l)\n"
            f"(red=removed, blue=added)"
        )

        for ax in (ax_resp, ax_raw, ax_clean):
            ax.set_xticks([])
            ax.set_yticks([])

        print(
            f"    level {level}: B_l={foreground_count}px  "
            f"removed={removed_count}px ({removed_ratio:.1%})  "
            f"added={added_count}px ({added_ratio:.1%})"
        )

    fig.suptitle(
        f"{image_name}  |  threshold={threshold_mode.value}  morphology={morphology_mode.value}",
        fontsize=13,
    )
    fig.tight_layout()

    output_path = outdir / f"{Path(image_name).stem}_{threshold_mode.value}_{morphology_mode.value}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    swt = SWT_generator(img_path=args.image)
    level_data = swt.generate()

    threshold_modes = [ThresholdMethods(m) for m in args.threshold_modes]
    morphology_modes = [MorphologyMethods(m) for m in args.morphology_modes]

    saved_paths = []
    for threshold_mode in threshold_modes:
        for morphology_mode in morphology_modes:
            print(f"[{threshold_mode.value} x {morphology_mode.value}]")
            saved_paths.append(
                render_one_combo(level_data, threshold_mode, morphology_mode, Path(args.image).name, outdir)
            )

    print("\nSaved:")
    for path in saved_paths:
        print(f"  {path.resolve()}")


if __name__ == "__main__":
    main()
