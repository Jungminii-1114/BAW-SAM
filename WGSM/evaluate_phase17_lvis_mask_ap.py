#!/usr/bin/env python3
"""Evaluate Phase 17 category predictions with the original SAM masks.

``eval_lvis_map.py`` currently emits bbox-only LVIS predictions.  Phase 14,
however, still stores every point-prompt SAM mask in ``masks.npz`` and each
Qwen prediction retains ``run_dir``, ``variant``, ``image_id`` and
``original_mask_index``.  This script reconnects those artifacts, encodes the
original binary masks as COCO RLE, and runs the official LVIS segmentation
evaluation.

The ordering contract is explicit:

1. Qwen predictions are filtered to LVIS-GT images and non-unknown labels in
   the same order used by ``eval_lvis_map.py``.
2. A top-N mapping emits exactly N consecutive LVIS predictions for each
   surviving Qwen prediction.
3. All N category hypotheses reuse the same original SAM mask.

The script fails before evaluation if counts, image IDs, bboxes, mask areas,
or mask shapes violate this contract.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

# lvis==0.5.3 still references the alias removed by NumPy 1.24.  Keep this
# local compatibility shim until the upstream evaluator is upgraded.  It is
# equivalent to replacing ``dtype=np.float`` with the built-in ``float`` and
# does not change metric values.
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]

from lvis import LVIS, LVISResults, LVISEval
from pycocotools import mask as mask_utils


METRIC_KEYS = (
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "APr",
    "APc",
    "APf",
    "AR@300",
    "ARs@300",
    "ARm@300",
    "ARl@300",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconnect Phase 17 LVIS categories to Phase 14 SAM masks."
    )
    parser.add_argument("--qwen-json", required=True)
    parser.add_argument(
        "--mapped-predictions",
        required=True,
        help="BBox LVIS predictions produced by eval_lvis_map.py.",
    )
    parser.add_argument("--lvis-gt", required=True)
    parser.add_argument("--top-n", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--bbox-tolerance-px",
        type=float,
        default=1.01,
        help="Maximum allowed absolute bbox-coordinate difference.",
    )
    parser.add_argument(
        "--include-unknown",
        action="store_true",
        help="Use only if the mapped predictions were also made with --include-unknown.",
    )
    parser.add_argument(
        "--no-save-predictions",
        action="store_true",
        help="Do not persist the potentially large RLE prediction JSON.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def bbox_max_abs_difference(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return math.inf
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def resolve_mask_path(prediction: dict[str, Any]) -> Path:
    run_dir = Path(str(prediction["run_dir"]))
    variant = str(prediction["variant"])
    image_stem = f"{int(prediction['image_id']):012d}"
    return run_dir / variant / image_stem / "masks.npz"


class SequentialMaskLoader:
    """Keep only the most recently used image's mask array in memory."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._masks: np.ndarray | None = None
        self.files_loaded = 0

    def get(self, path: Path, index: int) -> np.ndarray:
        if path != self._path:
            if not path.is_file():
                raise FileNotFoundError(f"Missing masks.npz: {path}")
            with np.load(path, allow_pickle=False) as archive:
                if "masks" not in archive:
                    raise KeyError(f"'masks' array missing from {path}")
                self._masks = np.asarray(archive["masks"], dtype=bool)
            self._path = path
            self.files_loaded += 1

        assert self._masks is not None
        if index < 0 or index >= self._masks.shape[0]:
            raise IndexError(
                f"Mask index {index} out of bounds for {path}; "
                f"available={self._masks.shape[0]}"
            )
        return self._masks[index]


def encode_mask(mask: np.ndarray) -> tuple[dict[str, Any], int, list[float]]:
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got shape={mask.shape}")
    if not mask.any():
        raise ValueError("Encountered an empty SAM mask.")

    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    area = int(mask_utils.area(encoded))
    bbox = [float(value) for value in mask_utils.toBbox(encoded).tolist()]

    counts = encoded["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    serializable = {
        "size": [int(encoded["size"][0]), int(encoded["size"][1])],
        "counts": counts,
    }
    return serializable, area, bbox


def write_per_category_ap(
    output_path: Path,
    lvis_eval: LVISEval,
    lvis_gt: LVIS,
) -> None:
    category_ids = lvis_eval.params.cat_ids
    categories = lvis_gt.load_cats(category_ids)
    id_to_category = {category["id"]: category for category in categories}
    precision = np.asarray(lvis_eval.eval["precision"])

    rows: list[tuple[str, int, str, float]] = []
    for category_index, category_id in enumerate(category_ids):
        category = id_to_category.get(category_id, {})
        name = str(category.get("name", category_id))
        frequency = str(category.get("frequency", ""))

        if category_index >= precision.shape[2]:
            rows.append((name, int(category_id), frequency, math.nan))
            continue

        if precision.ndim == 5:
            values = precision[:, :, category_index, 0, -1]
        elif precision.ndim == 4:
            values = precision[:, :, category_index, 0]
        else:
            values = precision[:, :, category_index]

        values = np.where(values < 0, np.nan, values)
        ap = float(np.nanmean(values)) if np.isfinite(values).any() else math.nan
        rows.append((name, int(category_id), frequency, ap))

    rows.sort(
        key=lambda row: (
            math.isnan(row[3]),
            -row[3] if not math.isnan(row[3]) else 0.0,
        )
    )
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category_name", "category_id", "frequency", "mask_AP"])
        for name, category_id, frequency, ap in rows:
            writer.writerow(
                [
                    name,
                    category_id,
                    frequency,
                    "" if math.isnan(ap) else round(ap * 100.0, 4),
                ]
            )


def main() -> None:
    args = parse_args()
    if args.top_n < 1:
        raise SystemExit("--top-n must be at least 1")

    qwen_path = Path(args.qwen_json).resolve()
    mapped_path = Path(args.mapped_predictions).resolve()
    gt_path = Path(args.lvis_gt).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in (qwen_path, mapped_path, gt_path):
        if not path.is_file():
            raise SystemExit(f"Required file not found: {path}")

    qwen_data = load_json(qwen_path)
    qwen_predictions = qwen_data.get("predictions", [])
    mapped_predictions = load_json(mapped_path)
    if not isinstance(qwen_predictions, list) or not isinstance(mapped_predictions, list):
        raise SystemExit("Prediction JSON payloads must contain lists.")

    lvis_gt = LVIS(str(gt_path))
    gt_image_ids = set(int(image_id) for image_id in lvis_gt.get_img_ids())
    gt_image_records = {
        int(record["id"]): record for record in lvis_gt.load_imgs(sorted(gt_image_ids))
    }

    valid_sources = []
    dropped_non_gt = 0
    dropped_unknown = 0
    dropped_missing_label = 0
    for prediction in qwen_predictions:
        image_id = int(prediction["image_id"])
        if image_id not in gt_image_ids:
            dropped_non_gt += 1
            continue
        label = str(prediction.get("vlm_label") or "").strip()
        if not label:
            dropped_missing_label += 1
            continue
        if not args.include_unknown and label.lower() == "unknown":
            dropped_unknown += 1
            continue
        valid_sources.append(prediction)

    expected_mapped = len(valid_sources) * args.top_n
    if len(mapped_predictions) != expected_mapped:
        raise SystemExit(
            "Ordering contract failed: "
            f"valid_sources={len(valid_sources)}, top_n={args.top_n}, "
            f"expected_mapped={expected_mapped}, actual_mapped={len(mapped_predictions)}"
        )

    print(f"Qwen predictions       : {len(qwen_predictions)}")
    print(f"Valid source proposals : {len(valid_sources)}")
    print(f"Mapped predictions     : {len(mapped_predictions)}")
    print(f"Dropped non-GT images  : {dropped_non_gt}")
    print(f"Dropped unknown labels : {dropped_unknown}")
    print(f"Dropped missing labels : {dropped_missing_label}")

    loader = SequentialMaskLoader()
    segmentation_predictions: list[dict[str, Any]] = []
    bbox_max_difference = 0.0
    bbox_mismatch_count = 0
    area_mismatch_count = 0
    shape_mismatch_count = 0
    encoded_source_masks = 0

    mapped_offset = 0
    for source_index, source in enumerate(valid_sources):
        image_id = int(source["image_id"])
        source_bbox = [float(value) for value in source["bbox"]]
        mapped_chunk = mapped_predictions[mapped_offset : mapped_offset + args.top_n]
        mapped_offset += args.top_n

        for mapped in mapped_chunk:
            if int(mapped["image_id"]) != image_id:
                raise SystemExit(
                    f"Image-order mismatch at source_index={source_index}: "
                    f"source={image_id}, mapped={mapped['image_id']}"
                )
            difference = bbox_max_abs_difference(source_bbox, mapped["bbox"])
            if difference > args.bbox_tolerance_px:
                raise SystemExit(
                    f"Mapped bbox mismatch at source_index={source_index}: "
                    f"source={source_bbox}, mapped={mapped['bbox']}, diff={difference}"
                )

        mask_path = resolve_mask_path(source)
        mask_index = int(source["original_mask_index"])
        mask = loader.get(mask_path, mask_index)

        image_record = gt_image_records[image_id]
        expected_shape = (int(image_record["height"]), int(image_record["width"]))
        if tuple(mask.shape) != expected_shape:
            shape_mismatch_count += 1
            raise SystemExit(
                f"Mask/image shape mismatch for image_id={image_id}: "
                f"mask={mask.shape}, GT={expected_shape}"
            )

        rle, encoded_area, mask_bbox = encode_mask(mask)
        encoded_source_masks += 1
        source_area = int(round(float(source.get("area", encoded_area))))
        if source_area != encoded_area:
            area_mismatch_count += 1
            raise SystemExit(
                f"Mask area mismatch for image_id={image_id}, index={mask_index}: "
                f"source={source_area}, encoded={encoded_area}"
            )

        bbox_difference = bbox_max_abs_difference(source_bbox, mask_bbox)
        bbox_max_difference = max(bbox_max_difference, bbox_difference)
        if bbox_difference > args.bbox_tolerance_px:
            bbox_mismatch_count += 1
            raise SystemExit(
                f"Mask-derived bbox mismatch for image_id={image_id}, index={mask_index}: "
                f"source={source_bbox}, mask={mask_bbox}, diff={bbox_difference}"
            )

        for mapped in mapped_chunk:
            segmentation_predictions.append(
                {
                    "image_id": image_id,
                    "category_id": int(mapped["category_id"]),
                    "segmentation": rle,
                    "bbox": source_bbox,
                    "score": float(mapped["score"]),
                }
            )

        if (source_index + 1) % 1000 == 0:
            print(
                f"  encoded {source_index + 1}/{len(valid_sources)} source masks "
                f"({len(segmentation_predictions)} category predictions)"
            )

    if mapped_offset != len(mapped_predictions):
        raise SystemExit(
            f"Mapped prediction consumption mismatch: {mapped_offset} != "
            f"{len(mapped_predictions)}"
        )

    run_tag = mapped_path.stem
    if run_tag.endswith("_lvis_predictions"):
        run_tag = run_tag[: -len("_lvis_predictions")]

    prediction_path = output_dir / f"{run_tag}_lvis_mask_predictions.json"
    metrics_path = output_dir / f"{run_tag}_mask_metrics.json"
    per_category_path = output_dir / f"{run_tag}_mask_per_category_ap.csv"
    diagnostics_path = output_dir / f"{run_tag}_mask_diagnostics.json"

    diagnostics = {
        "qwen_json": str(qwen_path),
        "mapped_predictions": str(mapped_path),
        "lvis_gt": str(gt_path),
        "top_n": args.top_n,
        "qwen_prediction_count": len(qwen_predictions),
        "valid_source_proposal_count": len(valid_sources),
        "mapped_prediction_count": len(mapped_predictions),
        "segmentation_prediction_count": len(segmentation_predictions),
        "mask_files_loaded": loader.files_loaded,
        "encoded_source_mask_count": encoded_source_masks,
        "dropped_non_gt_image_count": dropped_non_gt,
        "dropped_unknown_count": dropped_unknown,
        "dropped_missing_label_count": dropped_missing_label,
        "bbox_max_abs_difference_px": bbox_max_difference,
        "bbox_mismatch_count": bbox_mismatch_count,
        "area_mismatch_count": area_mismatch_count,
        "shape_mismatch_count": shape_mismatch_count,
        "iou_type": "segm",
    }
    with diagnostics_path.open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)

    if not args.no_save_predictions:
        with prediction_path.open("w", encoding="utf-8") as handle:
            json.dump(segmentation_predictions, handle)
        print(f"Mask predictions saved : {prediction_path}")

    print("Running official LVIS segmentation evaluation...")
    lvis_results = LVISResults(lvis_gt, segmentation_predictions)
    lvis_eval = LVISEval(lvis_gt, lvis_results, iou_type="segm")
    lvis_eval.evaluate()
    lvis_eval.accumulate()
    lvis_eval.summarize()
    lvis_eval.print_results()

    metrics = {key: float(lvis_eval.results[key]) for key in METRIC_KEYS}
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_per_category_ap(per_category_path, lvis_eval, lvis_gt)

    print(f"Metrics saved          : {metrics_path}")
    print(f"Per-category mask AP   : {per_category_path}")
    print(f"Diagnostics saved      : {diagnostics_path}")
    print("Summary (%):")
    for key in METRIC_KEYS:
        print(f"  {key:8s}: {metrics[key] * 100.0:.4f}")


if __name__ == "__main__":
    main()
