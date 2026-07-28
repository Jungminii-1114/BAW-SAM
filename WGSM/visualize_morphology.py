"""Morphology cleanup 전/후 비교용 debug visualization 스크립트.

Level별로 M_tilde_l (정규화된 wavelet response), B_l (threshold 직후),
B_l^clean (morphology 이후)을 나란히 그려서 저장한다.

원격/헤드리스 서버라 plt.show()는 쓸 수 없다 -> 항상 파일로 저장한다.

사전 조건 (SWT.py):
    - breakpoint() 호출이 전부 제거되어 있어야 한다 (안 그러면 여기서 멈춘다).
    - WaveletLevelData(binary_map, cleaned_binary_map)에 기본값(None)이 있어야
      generate()가 정상적으로 WaveletLevelData를 생성할 수 있다.

사용 예:
    python visualize_morphology.py --image /mnt/nvme1/Jungmin/data/val2017/000000001000.jpg \
        --threshold-mode quantile --morphology-mode isolated_then_closing
"""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"  # 한글 렌더링용. 이 시스템엔 "CJK KR" 이름으로는 등록 안 됐지만
plt.rcParams["axes.unicode_minus"] = False        # 같은 .ttc 파일이라 한글 글리프는 그대로 지원됨
import numpy as np

# SWT.py는 공백이 포함된 폴더명("L-SWT Fusing Module")에 있어서 일반 import로는
# 접근이 불편하므로, 절대 경로를 sys.path에 직접 추가한다.
_SWT_MODULE_DIR = Path("/mnt/nvme1/Jungmin/L-SWT Fusing Module")
if str(_SWT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_SWT_MODULE_DIR))

_WGSM_DIR = Path(__file__).resolve().parent
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

from SWT import SWT_generator  # noqa: E402
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods  # noqa: E402
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True, help="/mnt/nvme1/Jungmin/data/val2017/000000001000.jpg")
    p.add_argument(
        "--threshold-mode",
        default="quantile",
        choices=[m.value for m in ThresholdMethods],
    )
    p.add_argument(
        "--morphology-mode",
        default="isolated_then_closing",
        choices=[m.value for m in MorphologyMethods],
    )
    p.add_argument(
        "--output",
        default=None,
        help="000000001000_morphology_vis.png)",
    )
    return p.parse_args()


def _binary_overlay_rgb(binary_map: np.ndarray, cleaned_map: np.ndarray) -> np.ndarray:
    """B_l -> B_l^clean 변화를 색으로 구분해서 보여주는 RGB 오버레이를 만든다.

    흰색  : cleanup 이후에도 살아남은 foreground
    빨간색: cleanup으로 인해 지워진 픽셀 (B_l=1 -> B_l^clean=0)
    파란색: cleanup으로 인해 새로 채워진 픽셀 (B_l=0 -> B_l^clean=1, 예: closing의 gap-fill)
    """
    removed = binary_map & ~cleaned_map
    added = ~binary_map & cleaned_map

    overlay = np.zeros((*binary_map.shape, 3), dtype=np.float32)
    overlay[cleaned_map] = (1.0, 1.0, 1.0)
    overlay[removed] = (1.0, 0.2, 0.2)
    overlay[added] = (0.2, 0.6, 1.0)
    return overlay


def main() -> None:
    args = parse_args()

    swt = SWT_generator(img_path=args.image)
    level_data = swt.generate()  # {1: WaveletLevelData, 2: ..., 3: ...}, level 오름차순

    threshold_cfg = ThresholdConfig(mode=ThresholdMethods(args.threshold_mode))
    threshold_builder = ThresholdBuilder(threshold_cfg)

    morphology_cfg = MorphologyConfig(mode=MorphologyMethods(args.morphology_mode))
    morphology_builder = MorphologyBuilder(morphology_cfg)

    levels = sorted(level_data.keys())
    n_rows = len(levels)

    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 4.2 * n_rows), squeeze=False)

    for row, level in enumerate(levels):
        data = level_data[level]
        m_tilde = data.normalized_response

        binary_map, threshold_diag = threshold_builder.build(m_tilde, level)
        cleaned_map, morphology_diag = morphology_builder.build(binary_map, level)

        # B_l의 foreground 픽셀 수를 기준으로 정규화한다 (전체 이미지 픽셀 수 대비가 아니라).
        # "changed" 하나로 뭉뚱그리면 removed(정리)와 added(병합/확장)가 정반대 의미인데도
        # 구분이 안 되므로, 반드시 둘을 분리해서 본다.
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
            f"  level {level}: B_l={foreground_count}px  "
            f"removed={removed_count}px ({removed_ratio:.1%})  "
            f"added={added_count}px ({added_ratio:.1%})"
        )

    fig.suptitle(
        f"{Path(args.image).name}  |  threshold={args.threshold_mode}  "
        f"morphology={args.morphology_mode}",
        fontsize=13,
    )
    fig.tight_layout()

    output_path = args.output or f"{Path(args.image).stem}_morphology_vis.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {Path(output_path).resolve()}  (threshold={threshold_cfg.mode.value}, "
          f"morphology={morphology_cfg.mode.value})")


if __name__ == "__main__":
    main()
