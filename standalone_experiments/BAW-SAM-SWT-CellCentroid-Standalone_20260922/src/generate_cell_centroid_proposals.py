#!/usr/bin/env python3
"""Generate Production Uniform and SWT cell-centroid SAM proposals.

This standalone entry point implements the supervisor's simplified hypothesis:
keep the native 64x64 prompt topology, compute a normalized multi-scale SWT
score map, and conditionally move each prompt to the response-weighted centroid
inside its own cell.  Outputs are append-only JSONL and can be resumed safely.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from multiscale_response import (
    MultiScaleResponseBuilder,
    MultiScaleResponseConfig,
    ResponseOperator,
    response_diagnostics_as_dict,
)
from production_cell_centroid_shift import (
    CellCentroidShiftConfig,
    build_production_cell_centroid_grid,
)


UNIFORM_METHOD = "Production-Uniform-AMG"
CENTROID_METHOD = "Production-SWT-CellCentroid-AMG"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", default="production_swt_cell_centroid_v1")
    parser.add_argument("--max-images", type=int, default=4809)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--include-production-baseline", action="store_true")
    parser.add_argument("--points-stride", type=int, default=64)
    parser.add_argument("--points-batch-size", type=int, default=64)
    parser.add_argument("--crop-n-layers", type=int, default=0)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.50)
    parser.add_argument("--stability-thresh", type=float, default=0.75)
    parser.add_argument("--gen-nms-thresh", type=float, default=0.70)
    parser.add_argument("--within-crop-iou", type=float, default=0.70)
    parser.add_argument("--min-shift-cell-fraction", type=float, default=0.20)
    parser.add_argument("--score-power", type=float, default=1.0)
    parser.add_argument("--min-cell-mass", type=float, default=1e-8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_manifest(gt_path: Path, image_dir: Path) -> list[dict]:
    with gt_path.open("r", encoding="utf-8") as handle:
        gt = json.load(handle)
    images = sorted(
        gt.get("images", []),
        key=lambda item: str(item.get("file_name") or f"{int(item['id']):012d}.jpg"),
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
        raise FileNotFoundError(
            f"{len(missing)} images are missing. First paths:\n" + "\n".join(missing[:10])
        )
    return resolved


def read_shape(image_path: Path) -> tuple[int, int]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    return int(image.shape[0]), int(image.shape[1])


def seen_image_ids(path: Path) -> set[int]:
    seen: set[int] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                seen.add(int(json.loads(line)["image"]["id"]))
            except Exception as exc:
                raise ValueError(f"Corrupt resume file {path}:{line_no}: {exc}") from exc
    return seen


def result_arrays(result) -> tuple[np.ndarray, np.ndarray]:
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
    if boxes.shape[0] != scores.shape[0]:
        raise RuntimeError(f"SAM box/score mismatch: {boxes.shape} vs {scores.shape}")
    return boxes, scores


def run_amg(predictor, image_path: Path, args: argparse.Namespace, grid=None):
    kwargs = dict(
        source=str(image_path),
        stream=True,
        points_batch_size=args.points_batch_size,
        crop_n_layers=args.crop_n_layers,
        conf_thres=args.pred_iou_thresh,
        stability_score_thresh=args.stability_thresh,
        crop_nms_thresh=args.gen_nms_thresh,
    )
    if grid is None:
        kwargs["points_stride"] = args.points_stride
    else:
        grid = np.asarray(grid, dtype=np.float64)
        expected = (args.points_stride**2, 2)
        if grid.shape != expected or not np.isfinite(grid).all():
            raise RuntimeError(f"Invalid explicit grid: {grid.shape}; expected {expected}")
        if np.any(grid <= 0.0) or np.any(grid >= 1.0):
            raise RuntimeError("Explicit grid must be strictly inside normalized image bounds")
        kwargs["point_grids"] = [grid]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.time()
    box_parts: list[np.ndarray] = []
    score_parts: list[np.ndarray] = []
    for result in predictor(**kwargs):
        boxes, scores = result_arrays(result)
        box_parts.append(boxes)
        score_parts.append(scores)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - started
    boxes = np.concatenate(box_parts) if box_parts else np.zeros((0, 4), np.float32)
    scores = np.concatenate(score_parts) if score_parts else np.zeros((0,), np.float32)
    return boxes, scores, elapsed


def annotations(image_id: int, method: str, boxes: np.ndarray, scores: np.ndarray) -> list[dict]:
    output: list[dict] = []
    for index, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = [float(value) for value in box]
        width, height = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
        output.append(
            {
                "id": index,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x1, y1, width, height],
                "area": width * height,
                "score": float(score),
                "variant": method,
                "segmentation": [],
                "iscrowd": 0,
            }
        )
    return output


def append_payload(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    args = parse_args()
    if args.crop_n_layers != 0:
        raise ValueError("The cell-centroid protocol requires --crop-n-layers 0")
    if args.points_stride != 64:
        raise ValueError("The paper protocol requires --points-stride 64")
    if args.max_images <= 0:
        raise ValueError("--max-images must be positive")
    for name in ("pred_iou_thresh", "stability_thresh", "gen_nms_thresh", "within_crop_iou"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must lie in [0,1]")

    centroid_config = CellCentroidShiftConfig(
        points_stride=args.points_stride,
        min_shift_cell_fraction=args.min_shift_cell_fraction,
        score_power=args.score_power,
        min_cell_mass=args.min_cell_mass,
    )
    centroid_config.validate()

    gt_path = Path(args.gt).expanduser().resolve()
    image_dir = Path(args.img_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    for required in (gt_path, image_dir, checkpoint):
        if not required.exists():
            raise FileNotFoundError(required)
    output_dir.mkdir(parents=True, exist_ok=True)

    uniform_path = output_dir / f"{args.run_name}_{UNIFORM_METHOD}.jsonl"
    centroid_path = output_dir / f"{args.run_name}_{CENTROID_METHOD}.jsonl"
    summary_path = output_dir / f"{args.run_name}.summary.json"
    if args.overwrite:
        uniform_path.unlink(missing_ok=True)
        centroid_path.unlink(missing_ok=True)

    selected = load_manifest(gt_path, image_dir)[args.start_index :]
    selected = selected[: args.max_images]
    if not selected:
        raise RuntimeError("No images selected")

    from ultralytics import SAM

    model = SAM(str(checkpoint))
    model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)
    predictor = model.predictor
    predictor.args.verbose = False
    predictor.args.iou = float(args.within_crop_iou)
    if not np.isclose(float(predictor.args.iou), args.within_crop_iou):
        raise RuntimeError("Failed to set within-crop NMS threshold")

    seen_uniform = seen_image_ids(uniform_path)
    seen_centroid = seen_image_ids(centroid_path)
    response_builder = MultiScaleResponseBuilder(
        MultiScaleResponseConfig(operator=ResponseOperator.SWT_HAAR_L3)
    )
    session = {
        "run_name": args.run_name,
        "selected_images": len(selected),
        "uniform_output": str(uniform_path) if args.include_production_baseline else None,
        "centroid_output": str(centroid_path),
        "completed_uniform_this_session": 0,
        "completed_centroid_this_session": 0,
        "settings": vars(args),
    }

    for position, image in enumerate(selected, start=1):
        image_id = int(image["id"])
        image_path = Path(image["path"])
        height, width = read_shape(image_path)

        if args.include_production_baseline and image_id not in seen_uniform:
            boxes, scores, sam_sec = run_amg(predictor, image_path, args)
            proposal_rows = annotations(image_id, UNIFORM_METHOD, boxes, scores)
            append_payload(
                uniform_path,
                {
                    "image": {"id": image_id, "file_name": image["file_name"], "height": height, "width": width},
                    "variant": UNIFORM_METHOD,
                    "mode": "production_amg",
                    "input_point_count": args.points_stride**2,
                    "output_proposal_count": len(proposal_rows),
                    "sam_sec": sam_sec,
                    "annotations": proposal_rows,
                },
            )
            seen_uniform.add(image_id)
            session["completed_uniform_this_session"] += 1
            print(
                f"[{position}/{len(selected)}] {image_path.name} {UNIFORM_METHOD}: "
                f"points=4096 proposals={len(proposal_rows)} sam={sam_sec:.3f}s",
                flush=True,
            )

        if image_id not in seen_centroid:
            level_data = response_builder.build(str(image_path))
            normalized_maps = {
                level: item.normalized_response for level, item in level_data.items()
            }
            grid, movement = build_production_cell_centroid_grid(
                normalized_maps, config=centroid_config, crop_n_layers=0
            )
            boxes, scores, sam_sec = run_amg(predictor, image_path, args, grid=grid)
            proposal_rows = annotations(image_id, CENTROID_METHOD, boxes, scores)
            append_payload(
                centroid_path,
                {
                    "image": {"id": image_id, "file_name": image["file_name"], "height": height, "width": width},
                    "variant": CENTROID_METHOD,
                    "mode": "production_cell_centroid_amg",
                    "input_point_count": int(grid.shape[0]),
                    "output_proposal_count": len(proposal_rows),
                    "sam_sec": sam_sec,
                    "response_diagnostic": response_diagnostics_as_dict(
                        level_data, ResponseOperator.SWT_HAAR_L3
                    ),
                    "cell_centroid_diagnostic": movement,
                    "annotations": proposal_rows,
                },
            )
            seen_centroid.add(image_id)
            session["completed_centroid_this_session"] += 1
            print(
                f"[{position}/{len(selected)}] {image_path.name} {CENTROID_METHOD}: "
                f"points=4096 moved={movement['moved_point_count']} "
                f"proposals={len(proposal_rows)} sam={sam_sec:.3f}s",
                flush=True,
            )
        elif not args.include_production_baseline or image_id in seen_uniform:
            print(f"[{position}/{len(selected)}] {image_path.name}: already complete", flush=True)

        temporary = summary_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(session, indent=2, default=str), encoding="utf-8")
        os.replace(temporary, summary_path)

    print("Completed proposal generation")
    if args.include_production_baseline:
        print(f"{UNIFORM_METHOD}: {uniform_path}")
    print(f"{CENTROID_METHOD}: {centroid_path}")
    print(f"Session summary: {summary_path}")


if __name__ == "__main__":
    main()
