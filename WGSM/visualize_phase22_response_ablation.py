"""Phase 22 response/threshold/region visual smoke and count diagnostics.

The montage exposes the full causal front-end rather than plotting only final
AP: original -> normalized level responses -> threshold support -> regions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
SWT_DIR = ROOT / "L-SWT Fusing Module"
for path in (str(SWT_DIR), str(THIS_DIR), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from CC import (
    ComponentFilterBuilder,
    ComponentFilterConfig,
    ConnectedComponentBuilder,
    ConnectedComponentConfig,
)
from H1 import H1Config, H1InteriorCandidateBuilder
from H2 import H2BoundaryOffsetCandidateBuilder, H2Config
from H3 import H3Config, H3RegionGridCandidateBuilder
from conservative_crossScale_association import AssociationConfig, CrossScaleAssociationBuilder
from light_morphology import MorphologyBuilder, MorphologyConfig, MorphologyMethods
from multiscale_response import (
    MultiScaleResponseBuilder,
    MultiScaleResponseConfig,
    ResponseOperator,
    response_diagnostics_as_dict,
)
from sampling_region import SamplingRegionBuilder, SamplingRegionConfig
from threshold import ThresholdBuilder, ThresholdConfig, ThresholdMethods


DEFAULT_IMAGE_IDS = (139, 285, 632, 724, 776)
DISPLAY_NAMES = {
    ResponseOperator.SWT_HAAR_L3: "SWT-Haar-L3",
    ResponseOperator.GAUSSIAN_SOBEL_L3: "Gaussian-Sobel-L3",
    ResponseOperator.GAUSSIAN_LOG_L3: "Gaussian-LoG-L3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", default=str(ROOT / "data" / "val2017"))
    parser.add_argument(
        "--image-ids",
        nargs="+",
        type=int,
        default=list(DEFAULT_IMAGE_IDS),
        help="LVIS/COCO integer image ids.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            THIS_DIR
            / "SAM evaluation"
            / "phase22_wavelet_necessity"
            / "response_smoke_5img_v1"
        ),
    )
    parser.add_argument("--panel-width", type=int, default=360)
    return parser.parse_args()


def put_title(image: np.ndarray, title: str) -> np.ndarray:
    bar_height = 38
    canvas = cv2.copyMakeBorder(
        image, bar_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(248, 248, 248)
    )
    cv2.putText(
        canvas,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    return canvas


def resize_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def response_heatmap(response: np.ndarray) -> np.ndarray:
    gray = np.clip(response * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def binary_overlay(image: np.ndarray, support: np.ndarray) -> np.ndarray:
    out = image.copy()
    cyan = np.array([255, 255, 0], dtype=np.float32)
    out[support] = (0.48 * out[support] + 0.52 * cyan).astype(np.uint8)
    return out


def region_overlay(image: np.ndarray, regions: list) -> np.ndarray:
    out = image.copy()
    for region in regions:
        box = region.base_support.bbox
        cv2.rectangle(out, (box.x1, box.y1), (box.x2, box.y2), (0, 255, 255), 1)
        x, y = region.response_weight_point
        cv2.circle(out, (int(round(x)), int(round(y))), 2, (0, 0, 255), -1)
    return out


def run_operator(
    image_path: str, operator: ResponseOperator
) -> tuple[dict, dict, list[np.ndarray], list]:
    started = time.perf_counter()
    level_data = MultiScaleResponseBuilder(
        MultiScaleResponseConfig(operator=operator)
    ).build(image_path)
    response_sec = time.perf_counter() - started

    threshold_builder = ThresholdBuilder(ThresholdConfig(mode=ThresholdMethods.QUANTILE))
    morphology_builder = MorphologyBuilder(
        MorphologyConfig(mode=MorphologyMethods.ISOLATED_ONLY)
    )
    cc_builder = ConnectedComponentBuilder(ConnectedComponentConfig())
    filter_builder = ComponentFilterBuilder(ComponentFilterConfig())

    level_results = {}
    cleaned_maps = []
    per_level = {}
    for level, item in level_data.items():
        binary, threshold_diag = threshold_builder.build(item.normalized_response, level)
        cleaned, morphology_diag = morphology_builder.build(binary, level)
        raw_cc = cc_builder.build(cleaned, item.normalized_response, level)
        filtered_cc, filter_diag = filter_builder.build(raw_cc)
        level_results[level] = filtered_cc
        cleaned_maps.append(cleaned)
        per_level[str(level)] = {
            "threshold_value": float(threshold_diag.threshold_value),
            "foreground_ratio": float(threshold_diag.selected_ratio),
            "foreground_count": int(threshold_diag.foreground_count),
            "morphology_changed_pixel_count": int(morphology_diag.pixel_count),
            "raw_cc_count": int(raw_cc.num_components),
            "filtered_cc_count": int(filtered_cc.num_components),
            "component_cap_applied": bool(filter_diag.cap_applied),
            "component_cap_removed_count": int(filter_diag.cap_removed_count),
        }

    association = CrossScaleAssociationBuilder(AssociationConfig()).build(level_results)
    img_shape = next(iter(level_data.values())).normalized_response.shape
    sampling = SamplingRegionBuilder(SamplingRegionConfig()).build(
        level_results, association, img_shape
    )
    h1 = H1InteriorCandidateBuilder(H1Config()).build(sampling.regions, img_shape)
    h2 = H2BoundaryOffsetCandidateBuilder(H2Config()).build(sampling.regions, img_shape)
    h3 = H3RegionGridCandidateBuilder(H3Config()).build(sampling.regions)
    total_sec = time.perf_counter() - started

    diagnostic = {
        "operator": operator.value,
        "response_sec": response_sec,
        "front_end_sec": total_sec,
        "per_level": per_level,
        "association": vars(association.diagnostic),
        "sampling_region": vars(sampling.diagnostic),
        "candidate_counts": {
            "H1": len(h1.candidates),
            "H2": len(h2.candidates),
            "H3": len(h3.candidates),
        },
        "response": response_diagnostics_as_dict(level_data, operator),
    }
    return level_data, diagnostic, [np.asarray(m, dtype=bool) for m in cleaned_maps], sampling.regions


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_diagnostics = {}
    rows = []

    for image_id in args.image_ids:
        stem = f"{image_id:012d}"
        image_path = Path(args.img_dir) / f"{stem}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        panel_height = max(180, int(round(args.panel_width * image.shape[0] / image.shape[1])))
        original_panel = resize_panel(image, args.panel_width, panel_height)
        operator_rows = []
        image_diagnostics = {}

        for operator in ResponseOperator:
            level_data, diagnostic, cleaned_maps, regions = run_operator(str(image_path), operator)
            image_diagnostics[operator.value] = diagnostic
            union = np.logical_or.reduce(cleaned_maps)
            panels = [put_title(original_panel.copy(), DISPLAY_NAMES[operator])]
            for level in (1, 2, 3):
                heat = response_heatmap(level_data[level].normalized_response)
                heat = resize_panel(heat, args.panel_width, panel_height)
                sigma = level_data[level].scale_sigma
                scale_label = f"L{level}" if sigma is None else f"L{level} (sigma={sigma:g})"
                panels.append(put_title(heat, scale_label))
            binary = binary_overlay(image, union)
            panels.append(
                put_title(
                    resize_panel(binary, args.panel_width, panel_height),
                    f"threshold union ({union.mean() * 100:.1f}%)",
                )
            )
            region_image = region_overlay(image, regions)
            panels.append(
                put_title(
                    resize_panel(region_image, args.panel_width, panel_height),
                    f"regions (n={len(regions)})",
                )
            )
            operator_rows.append(np.hstack(panels))

            base = {
                "image_id": stem,
                "operator": operator.value,
                "response_sec": round(diagnostic["response_sec"], 6),
                "front_end_sec": round(diagnostic["front_end_sec"], 6),
                "region_count": diagnostic["sampling_region"]["output_region_count"],
                "singleton_region_count": diagnostic["sampling_region"]["singleton_region_count"],
                "multilevel_region_count": diagnostic["sampling_region"]["multilevel_region_count"],
                "H1_candidate_count": diagnostic["candidate_counts"]["H1"],
                "H2_candidate_count": diagnostic["candidate_counts"]["H2"],
                "H3_candidate_count": diagnostic["candidate_counts"]["H3"],
            }
            for level in (1, 2, 3):
                ld = diagnostic["per_level"][str(level)]
                base[f"L{level}_foreground_ratio"] = ld["foreground_ratio"]
                base[f"L{level}_raw_cc_count"] = ld["raw_cc_count"]
                base[f"L{level}_filtered_cc_count"] = ld["filtered_cc_count"]
            rows.append(base)

        montage_path = output_dir / f"{stem}_phase22_response_montage.png"
        cv2.imwrite(str(montage_path), np.vstack(operator_rows))
        all_diagnostics[stem] = image_diagnostics
        print(f"saved montage: {montage_path}")

    contract = {
        "phase": "Phase 22 wavelet-necessity response smoke",
        "operators": [operator.value for operator in ResponseOperator],
        "gaussian_sigmas": [1.0, 2.0, 4.0],
        "normalization": {
            "low_percentile": 1.0,
            "high_percentile": 99.0,
            "epsilon": 1e-8,
            "flat_span_threshold": 1e-6,
        },
        "frozen_downstream": {
            "threshold": "quantile",
            "morphology": "isolated_only",
            "component_filter": "config defaults",
            "association": "config defaults",
            "sampling_region": "config defaults",
            "H1_H2_H3": "config defaults",
        },
        "diagnostics": all_diagnostics,
    }
    contract_path = output_dir / "phase22_response_contract.json"
    contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = output_dir / "phase22_candidate_count_by_operator.csv"
    write_csv(csv_path, rows)
    print(f"saved contract: {contract_path}")
    print(f"saved diagnostics: {csv_path}")


if __name__ == "__main__":
    main()
