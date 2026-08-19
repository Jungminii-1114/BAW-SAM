#!/usr/bin/env python3
"""Generate raw minival proposals from WGSM points without WGSM Postprocessor.

This is the proposal-only bridge required for the supervisor protocol.  It
reuses the existing WGSM prebudget pipeline and BudgetController, but sends the
resulting points to one of two explicitly named SAM paths:

``custom_amg`` (primary controlled experiment)
    Supplies a normalized ``point_grids`` list to Ultralytics SAM automatic
    mask generation.  The production internal thresholds are kept frozen.

``point_prompt`` (directional fallback)
    Uses the already validated batched point-prompt API.  It is useful for a
    quick smoke test, but is not an exact replacement for production AMG.

No call to ``WGSM/postprocess.py`` is made.  Results are written as crash-safe
JSONL, one image per line and one file per variant.  The companion
``evaluate_minival_proposal_recall.py`` reads this format directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
for module_path in (THIS_DIR, ROOT):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

from production_nested_grid import build_production_nested_grid  # noqa: E402
from evaluate_budget_controller_with_sam import (  # noqa: E402
    PrebudgetResult,
    ResponseOperator,
    allocate_queries,
    allocate_fft_energy_queries,
    build_dense_grid_queries,
    build_pools_once,
    final_queries_to_points,
    get_variants,
    is_dense_grid_variant,
    is_fft_energy_variant,
    make_dense_grid_diagnostic,
    read_image_shape,
    serialize_final_queries,
    summarize_selected_interiorization,
    summarize_selected_redundancy,
)


DEFAULT_VARIANTS = "UniformOnly-128,Hybrid-M32-raw-u0.75"
PRODUCTION_METHOD = "Production-Uniform-AMG"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate raw WGSM-guided proposals on the exact LVIS minival manifest."
    )
    parser.add_argument("--gt", required=True, help="Exact lvis_v1_minival.json path.")
    parser.add_argument("--img-dir", default=str(ROOT / "data" / "val2017"))
    parser.add_argument("--checkpoint", default=str(ROOT / "sam2.1_l.pt"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", default="minival_guided_amg")
    parser.add_argument("--variants", default=DEFAULT_VARIANTS)
    parser.add_argument("--total-budget", type=int, default=128)
    parser.add_argument(
        "--include-production-baseline",
        action="store_true",
        help=(
            "Also run the production segment-everything baseline with points_stride. "
            "This is independent of --variants."
        ),
    )
    parser.add_argument("--points-stride", type=int, default=64)
    parser.add_argument(
        "--production-nested-replacement", action="store_true",
        help="Keep the Production 64x64 master grid and replace fixed slots with guided queries.",
    )
    parser.add_argument("--replacement-count", type=int, default=256)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--image-ids-from",
        default=None,
        help=(
            "Optional JSONL proposal file defining the exact image IDs and order to run. "
            "This is used for paired budget ablations on an existing pilot subset."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("custom_amg", "point_prompt"),
        default="custom_amg",
    )
    parser.add_argument("--points-batch-size", type=int, default=64)
    parser.add_argument("--crop-n-layers", type=int, default=0)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.50)
    parser.add_argument("--stability-thresh", type=float, default=0.75)
    parser.add_argument("--gen-nms-thresh", type=float, default=0.70)
    parser.add_argument(
        "--within-crop-iou",
        type=float,
        default=None,
        help=(
            "Override predictor.args.iou, the IoU threshold Ultralytics uses for NMS within "
            "each crop (ultralytics/models/sam/predict.py:419) -- this is what actually "
            "prunes the raw per-point mask candidates down to final proposals. Distinct from "
            "--gen-nms-thresh/crop_nms_thresh, which is a separate later-stage NMS across "
            "crops (predict.py:434-438): with crop_n_layers=0 there is only one crop region, "
            "so that block never executes, and even when it does it can only prune whatever "
            "survived within-crop NMS first -- it cannot restore proposals already removed "
            "here. Defaults to the Ultralytics default (0.7) when unset."
        ),
    )
    parser.add_argument(
        "--response-operator",
        default=ResponseOperator.SWT_HAAR_L3.value,
        choices=[operator.value for operator in ResponseOperator],
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete matching JSONL outputs instead of resuming them.",
    )
    parser.add_argument(
        "--save-query-provenance",
        action="store_true",
        help="Store all FinalQuery metadata in JSONL (useful for smoke tests, large for 5k runs).",
    )
    return parser.parse_args()


def load_manifest(gt_path: Path, image_dir: Path) -> list[dict]:
    with gt_path.open("r", encoding="utf-8") as handle:
        gt = json.load(handle)
    images = sorted(
        gt.get("images", []),
        key=lambda image: str(
            image.get("file_name") or f"{int(image['id']):012d}.jpg"
        ),
    )
    resolved: list[dict] = []
    missing: list[str] = []
    for image in images:
        file_name = image.get("file_name") or f"{int(image['id']):012d}.jpg"
        path = image_dir / file_name
        if not path.is_file():
            missing.append(str(path))
        resolved.append({**image, "file_name": file_name, "path": str(path)})
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} minival images are missing under {image_dir}. First paths:\n{preview}"
        )
    return resolved


def load_ordered_image_ids(path: Path) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                image_id = int(payload["image"]["id"])
            except Exception as exc:
                raise ValueError(
                    f"Cannot read image ID from {path}:{line_no}: {exc}"
                ) from exc
            if image_id in seen:
                raise ValueError(f"Duplicate image ID {image_id} in {path}")
            seen.add(image_id)
            ordered.append(image_id)
    if not ordered:
        raise ValueError(f"No image IDs found in {path}")
    return ordered


def select_manifest_by_ids(images: list[dict], ordered_ids: list[int]) -> list[dict]:
    by_id = {int(image["id"]): image for image in images}
    missing = [image_id for image_id in ordered_ids if image_id not in by_id]
    if missing:
        raise ValueError(
            f"{len(missing)} requested image IDs are absent from the generation manifest; "
            f"first IDs={missing[:10]}"
        )
    return [by_id[image_id] for image_id in ordered_ids]


def selected_variants(raw: str, total_budget: int, allow_empty: bool = False):
    requested = {name.strip() for name in raw.split(",") if name.strip()}
    known = {variant.name: variant for variant in get_variants()}
    unknown = requested - set(known)
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}; known={sorted(known)}")
    variants = [replace(known[name], total_budget=total_budget) for name in requested]
    if not variants and not allow_empty:
        raise ValueError("No variants selected.")
    return sorted(variants, key=lambda variant: variant.name)


def seen_image_ids(path: Path) -> set[int]:
    seen: set[int] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                seen.add(int(payload["image"]["id"]))
            except Exception as exc:
                raise ValueError(f"Cannot resume corrupt JSONL {path}:{line_no}: {exc}") from exc
    return seen


def boxes_from_masks(masks: np.ndarray) -> np.ndarray:
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    for index, mask in enumerate(masks.astype(bool)):
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        boxes[index] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return boxes


def result_arrays(result) -> tuple[np.ndarray, np.ndarray]:
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = result.boxes.xyxy
    scores = result.boxes.conf
    if hasattr(boxes, "detach"):
        boxes = boxes.detach().cpu().numpy()
    else:
        boxes = np.asarray(boxes)
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    else:
        scores = np.asarray(scores)
    boxes = boxes.astype(np.float32)
    scores = scores.astype(np.float32)
    if boxes.shape[0] != scores.shape[0]:
        raise RuntimeError(f"SAM box/score mismatch: {boxes.shape} vs {scores.shape}")
    return boxes, scores


def run_custom_amg(
    predictor,
    image_path: Path,
    points: np.ndarray,
    image_shape: tuple[int, int],
    args: argparse.Namespace,
    normalized_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image_shape
    if normalized_grid is None:
        normalized = points.astype(np.float32).copy()
        normalized[:, 0] /= max(float(width), 1.0)
        normalized[:, 1] /= max(float(height), 1.0)
        normalized = np.clip(normalized, 0.0, 1.0)
    else:
        normalized = np.asarray(normalized_grid, dtype=np.float64)
        if normalized.shape != (args.points_stride**2, 2):
            raise RuntimeError(f'Explicit Production grid has invalid shape: {normalized.shape}')
        if not np.isfinite(normalized).all() or np.any(normalized < 0.0) or np.any(normalized > 1.0):
            raise RuntimeError('Explicit Production grid contains invalid coordinates')
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    try:
        results = predictor(
            source=str(image_path),
            stream=True,
            point_grids=[normalized],
            points_batch_size=args.points_batch_size,
            crop_n_layers=args.crop_n_layers,
            conf_thres=args.pred_iou_thresh,
            stability_score_thresh=args.stability_thresh,
            crop_nms_thresh=args.gen_nms_thresh,
        )
        boxes_parts: list[np.ndarray] = []
        score_parts: list[np.ndarray] = []
        for result in results:
            result = result.cpu()
            boxes, scores = result_arrays(result)
            boxes_parts.append(boxes)
            score_parts.append(scores)
    except (TypeError, SyntaxError) as exc:
        raise RuntimeError(
            "This Ultralytics SAM build did not accept custom point_grids in the automatic "
            "generation path. Run once with --mode point_prompt for a directional smoke test, "
            "then inspect ultralytics/models/sam/predict.py::generate before the controlled run."
        ) from exc
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - start
    boxes = np.concatenate(boxes_parts, axis=0) if boxes_parts else np.zeros((0, 4), np.float32)
    scores = np.concatenate(score_parts, axis=0) if score_parts else np.zeros((0,), np.float32)
    return boxes, scores, elapsed


def run_production_amg(
    predictor,
    image_path: Path,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run the frozen Seher production AMG configuration on one image."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    results = predictor(
        source=str(image_path),
        stream=True,
        points_stride=args.points_stride,
        points_batch_size=args.points_batch_size,
        crop_n_layers=args.crop_n_layers,
        conf_thres=args.pred_iou_thresh,
        stability_score_thresh=args.stability_thresh,
        crop_nms_thresh=args.gen_nms_thresh,
    )
    boxes_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    for result in results:
        result = result.cpu()
        boxes, scores = result_arrays(result)
        boxes_parts.append(boxes)
        score_parts.append(scores)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - start
    boxes = np.concatenate(boxes_parts, axis=0) if boxes_parts else np.zeros((0, 4), np.float32)
    scores = np.concatenate(score_parts, axis=0) if score_parts else np.zeros((0,), np.float32)
    return boxes, scores, elapsed


def run_point_prompt(
    model,
    image_path: Path,
    points: np.ndarray,
    points_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if points_batch_size <= 0:
        raise ValueError(f"points_batch_size must be > 0, got {points_batch_size}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    boxes_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    for batch_start in range(0, points.shape[0], points_batch_size):
        point_batch = points[batch_start : batch_start + points_batch_size]
        results = model.predict(
            str(image_path),
            points=point_batch.tolist(),
            conf=0.0,
            verbose=False,
        )
        if not results:
            raise RuntimeError(
                f"SAM returned no Results object for point batch starting at {batch_start}."
            )
        result = results[0].cpu()
        batch_boxes, batch_scores = result_arrays(result)
        if batch_boxes.shape[0] != point_batch.shape[0]:
            raise RuntimeError(
                "Point-prompt batch contract failed: "
                f"start={batch_start}, points={point_batch.shape[0]}, "
                f"proposals={batch_boxes.shape[0]}"
            )
        boxes_parts.append(batch_boxes)
        score_parts.append(batch_scores)
        del result, results
        if torch.cuda.is_available():
            # Ultralytics keeps large decoder workspaces in the caching allocator.
            # Releasing unused cached blocks prevents later image batches from
            # failing even though live tensors fit in memory.
            torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - start
    boxes = np.concatenate(boxes_parts, axis=0) if boxes_parts else np.zeros((0, 4), np.float32)
    scores = np.concatenate(score_parts, axis=0) if score_parts else np.zeros((0,), np.float32)
    if boxes.shape[0] != points.shape[0]:
        raise RuntimeError(
            f"Point-prompt contract failed: points={points.shape[0]}, proposals={boxes.shape[0]}"
        )
    return boxes, scores, elapsed


def xyxy_annotation(
    image_id: int,
    variant_name: str,
    index: int,
    box: np.ndarray,
    score: float,
) -> dict:
    x1, y1, x2, y2 = [float(value) for value in box]
    width = max(x2 - x1, 0.0)
    height = max(y2 - y1, 0.0)
    return {
        "id": int(index),
        "image_id": int(image_id),
        "category_id": 1,
        "bbox": [x1, y1, width, height],
        "area": width * height,
        "score": float(score),
        "variant": variant_name,
        "segmentation": [],
        "iscrowd": 0,
    }


def update_summary(path: Path, summary: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.gen_nms_thresh <= 1.0:
        raise ValueError(f"--gen-nms-thresh must be within [0, 1], got {args.gen_nms_thresh}")
    if args.within_crop_iou is not None and not 0.0 <= args.within_crop_iou <= 1.0:
        raise ValueError(f"--within-crop-iou must be within [0, 1], got {args.within_crop_iou}")
    gt_path = Path(args.gt).expanduser().resolve()
    image_dir = Path(args.img_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    response_operator = ResponseOperator(args.response_operator)
    if args.production_nested_replacement:
        if args.mode != 'custom_amg':
            raise ValueError('--production-nested-replacement requires --mode custom_amg')
        if args.crop_n_layers != 0:
            raise ValueError('--production-nested-replacement requires --crop-n-layers 0')
        if args.total_budget != args.points_stride**2:
            raise ValueError('Nested protocol requires total_budget == points_stride**2')
    variants = selected_variants(
        args.variants,
        args.total_budget,
        allow_empty=args.include_production_baseline,
    )
    images = load_manifest(gt_path, image_dir)
    if args.image_ids_from:
        image_ids_path = Path(args.image_ids_from).expanduser().resolve()
        images = select_manifest_by_ids(images, load_ordered_image_ids(image_ids_path))
    images = images[args.start_index :]
    if args.max_images is not None:
        images = images[: args.max_images]
    if not images:
        raise RuntimeError("No minival images selected.")

    from ultralytics import SAM

    model = SAM(str(checkpoint))
    model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
    predictor = model.predictor
    predictor.args.verbose = False
    default_within_crop_iou = float(predictor.args.iou)
    if args.within_crop_iou is not None:
        predictor.args.iou = float(args.within_crop_iou)
    effective_within_crop_iou = float(predictor.args.iou)
    if args.within_crop_iou is not None and not np.isclose(
        effective_within_crop_iou, float(args.within_crop_iou)
    ):
        raise RuntimeError(
            "Failed to override within-crop NMS: "
            f"requested={args.within_crop_iou}, effective={effective_within_crop_iou}"
        )
    print(
        "[SAM NMS] "
        f"within_crop_requested={args.within_crop_iou} "
        f"within_crop_default={default_within_crop_iou} "
        f"within_crop_effective={effective_within_crop_iou} "
        f"inter_crop={args.gen_nms_thresh}",
        flush=True,
    )

    output_paths = {
        variant.name: output_dir
        / f"{args.run_name}_{variant.name}_part{args.start_index:05d}_{args.mode}.jsonl"
        for variant in variants
    }
    if args.include_production_baseline:
        output_paths[PRODUCTION_METHOD] = (
            output_dir
            / f"{args.run_name}_{PRODUCTION_METHOD}_part{args.start_index:05d}_custom_amg.jsonl"
        )
    if args.overwrite:
        for path in output_paths.values():
            path.unlink(missing_ok=True)
    seen = {name: seen_image_ids(path) for name, path in output_paths.items()}
    summary = {
        "gt": str(gt_path),
        "image_dir": str(image_dir),
        "checkpoint": str(checkpoint),
        "mode": args.mode,
        "run_name": args.run_name,
        "start_index": args.start_index,
        "selected_image_count": len(images),
        "variants": {},
        "sam_internal_settings": {
            "production_points_stride": args.points_stride,
            "points_batch_size": args.points_batch_size,
            "crop_n_layers": args.crop_n_layers,
            "pred_iou_thresh": args.pred_iou_thresh,
            "stability_thresh": args.stability_thresh,
            "gen_nms_thresh": args.gen_nms_thresh,
            "within_crop_iou_requested": args.within_crop_iou,
            "within_crop_iou_default": default_within_crop_iou,
            "within_crop_iou_effective": effective_within_crop_iou,
            "inter_crop_nms_thresh": args.gen_nms_thresh,
        },
        "wgsm_postprocess_applied": False,
    }
    summary_path = output_dir / f"{args.run_name}_part{args.start_index:05d}_{args.mode}.summary.json"

    for image_index, image in enumerate(images, start=1):
        image_id = int(image["id"])
        image_path = Path(image["path"])
        required = [variant for variant in variants if image_id not in seen[variant.name]]
        production_required = (
            args.include_production_baseline
            and image_id not in seen[PRODUCTION_METHOD]
        )
        if not required and not production_required:
            print(f"[{image_index}/{len(images)}] {image_path.name}: already complete")
            continue
        needs_wgsm = any(
            variant.uniform_fraction < 1.0
            and not is_fft_energy_variant(variant)
            for variant in required
        )
        if needs_wgsm:
            prebudget = build_pools_once(
                str(image_path),
                response_operator=response_operator,
            )
        else:
            prebudget = PrebudgetResult(
                regions=[],
                pools=[],
                img_shape=read_image_shape(str(image_path)),
                pipeline_diagnostic={"response": {"operator": "uniform_only_bypass"}},
            )

        if production_required:
            boxes, scores, sam_sec = run_production_amg(
                predictor,
                image_path,
                args,
            )
            annotations = [
                xyxy_annotation(image_id, PRODUCTION_METHOD, index, box, score)
                for index, (box, score) in enumerate(zip(boxes, scores))
            ]
            payload = {
                "image": {
                    "id": image_id,
                    "file_name": image["file_name"],
                    "height": int(prebudget.img_shape[0]),
                    "width": int(prebudget.img_shape[1]),
                },
                "variant": PRODUCTION_METHOD,
                "mode": "production_amg",
                "input_point_count": int(args.points_stride**2),
                "output_proposal_count": len(annotations),
                "sam_sec": sam_sec,
                "production_settings": {
                    "points_stride": args.points_stride,
                    "points_batch_size": args.points_batch_size,
                    "crop_n_layers": args.crop_n_layers,
                    "pred_iou_thresh": args.pred_iou_thresh,
                    "stability_thresh": args.stability_thresh,
                    "gen_nms_thresh": args.gen_nms_thresh,
                },
                "final_queries": None,
                "annotations": annotations,
            }
            with output_paths[PRODUCTION_METHOD].open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
                handle.flush()
            seen[PRODUCTION_METHOD].add(image_id)
            production_summary = summary["variants"].setdefault(
                PRODUCTION_METHOD,
                {
                    "output": str(output_paths[PRODUCTION_METHOD]),
                    "completed_images": 0,
                    "input_points": 0,
                    "output_proposals": 0,
                    "sam_seconds": 0.0,
                },
            )
            production_summary["completed_images"] += 1
            production_summary["input_points"] += int(args.points_stride**2)
            production_summary["output_proposals"] += len(annotations)
            production_summary["sam_seconds"] += sam_sec
            print(
                f"[{image_index}/{len(images)}] {image_path.name} {PRODUCTION_METHOD}: "
                f"points={args.points_stride**2} proposals={len(annotations)} "
                f"sam={sam_sec:.3f}s",
                flush=True,
            )

        for variant in required:
            fft_diagnostic = None
            if is_dense_grid_variant(variant):
                final_queries = build_dense_grid_queries(
                    prebudget.img_shape,
                    variant.total_budget,
                )
                diagnostic = make_dense_grid_diagnostic(
                    variant.total_budget,
                    len(final_queries),
                )
            elif is_fft_energy_variant(variant):
                final_queries, diagnostic, fft_diagnostic = allocate_fft_energy_queries(
                    str(image_path),
                    prebudget.img_shape,
                    variant,
                )
            else:
                final_queries, diagnostic = allocate_queries(
                    prebudget.pools,
                    prebudget.img_shape,
                    variant,
                )
                fft_diagnostic = None
            points = final_queries_to_points(final_queries, prebudget.img_shape)
            production_nested_diagnostic = None
            normalized_grid = None
            if args.production_nested_replacement:
                normalized_grid, production_nested_diagnostic = build_production_nested_grid(
                    final_queries, prebudget.img_shape,
                    points_stride=args.points_stride,
                    replacement_count=args.replacement_count,
                    crop_n_layers=args.crop_n_layers,
                )
            interiorization_diagnostic = summarize_selected_interiorization(final_queries)
            redundancy_diagnostic = summarize_selected_redundancy(final_queries)
            if points.shape[0] != variant.total_budget:
                raise RuntimeError(
                    f"Budget invariant failed for {variant.name}/{image_id}: "
                    f"expected {variant.total_budget}, got {points.shape[0]}"
                )
            if args.mode == "custom_amg":
                boxes, scores, sam_sec = run_custom_amg(
                    predictor,
                    image_path,
                    points,
                    prebudget.img_shape,
                    args,
                    normalized_grid=normalized_grid,
                )
            else:
                boxes, scores, sam_sec = run_point_prompt(
                    model,
                    image_path,
                    points,
                    args.points_batch_size,
                )
            annotations = [
                xyxy_annotation(image_id, variant.name, index, box, score)
                for index, (box, score) in enumerate(zip(boxes, scores))
            ]
            payload = {
                "image": {
                    "id": image_id,
                    "file_name": image["file_name"],
                    "height": int(prebudget.img_shape[0]),
                    "width": int(prebudget.img_shape[1]),
                },
                "variant": variant.name,
                "variant_settings": {
                    "total_budget": int(variant.total_budget),
                    "uniform_fraction": float(variant.uniform_fraction),
                    "max_active_regions": variant.max_active_regions,
                    "stage_quality_normalization": variant.stage_quality_normalization,
                    "disabled_stages": list(variant.disabled_stages),
                    "interiorization_policy": variant.interiorization_policy,
                    "minimum_h2_queries": variant.minimum_h2_queries,
                    "redundancy_policy": variant.redundancy_policy,
                    "global_candidate_diversity": variant.global_candidate_diversity,
                    "fft_energy_baseline": variant.fft_energy_baseline,
                },
                "mode": args.mode,
                "input_point_count": int(points.shape[0]),
                "output_proposal_count": len(annotations),
                "sam_sec": sam_sec,
                "budget_diagnostic": diagnostic.__dict__,
                "fft_energy_diagnostic": fft_diagnostic,
                "interiorization_diagnostic": interiorization_diagnostic,
                "redundancy_diagnostic": redundancy_diagnostic,
                "production_nested_diagnostic": production_nested_diagnostic,
                "final_queries": (
                    serialize_final_queries(final_queries)
                    if args.save_query_provenance
                    else None
                ),
                "annotations": annotations,
            }
            with output_paths[variant.name].open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
                handle.flush()
            seen[variant.name].add(image_id)
            variant_summary = summary["variants"].setdefault(
                variant.name,
                {
                    "output": str(output_paths[variant.name]),
                    "settings": {
                        "total_budget": int(variant.total_budget),
                        "uniform_fraction": float(variant.uniform_fraction),
                        "max_active_regions": variant.max_active_regions,
                        "stage_quality_normalization": variant.stage_quality_normalization,
                        "disabled_stages": list(variant.disabled_stages),
                        "interiorization_policy": variant.interiorization_policy,
                        "minimum_h2_queries": variant.minimum_h2_queries,
                        "redundancy_policy": variant.redundancy_policy,
                        "global_candidate_diversity": variant.global_candidate_diversity,
                        "fft_energy_baseline": variant.fft_energy_baseline,
                    },
                    "completed_images": 0,
                    "input_points": 0,
                    "output_proposals": 0,
                    "sam_seconds": 0.0,
                },
            )
            variant_summary["completed_images"] += 1
            variant_summary["input_points"] += int(points.shape[0])
            variant_summary["output_proposals"] += len(annotations)
            variant_summary["sam_seconds"] += sam_sec
            print(
                f"[{image_index}/{len(images)}] {image_path.name} {variant.name}: "
                f"points={len(points)} proposals={len(annotations)} sam={sam_sec:.3f}s",
                flush=True,
            )
        update_summary(summary_path, summary)

    print("\nCompleted minival proposal generation")
    if args.include_production_baseline:
        print(f"{PRODUCTION_METHOD}: {output_paths[PRODUCTION_METHOD]}")
    for variant in variants:
        print(f"{variant.name}: {output_paths[variant.name]}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
