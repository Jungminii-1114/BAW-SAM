#!/usr/bin/env python3
"""Decompose each LVIS GT outcome across the frozen Phase 14/17 pipeline.

The causal stages are evaluated without new inference:
any raw SAM mask -> postprocess -> VLM label/LVIS mapping -> hit.

Point-in-GT coverage is retained as an independent diagnostic.  It is not a
causal gate because a point outside (or on the discretized boundary of) a GT
mask can still prompt SAM to return a mask that overlaps that GT.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as mask_utils


VARIANTS = (
    "DenseGrid-128",
    "UniformOnly-128",
    "Hybrid-M32-raw-u0.75",
    "Hybrid-M32-rank_percentile-u0.75",
)
RAW = "Hybrid-M32-raw-u0.75"
THRESHOLDS = (0.50, 0.75)
QUALITY_THRESHOLD = 0.5
MIN_MASK_AREA = 16
MAX_MASK_AREA_RATIO = 0.98


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase14-run-dir", type=Path, default=None)
    parser.add_argument("--phase17-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS),
        choices=VARIANTS,
    )
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--image-ids",
        type=str,
        default=None,
        help="Optional comma-separated LVIS image IDs.",
    )
    return parser.parse_args()


def detect_paths() -> tuple[Path, Path]:
    wgsm = Path(__file__).resolve().parent
    phase14_candidates = (
        Path(
            "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/phase14_lvis_400img/"
            "run_400img_core5_v1"
        ),
        wgsm / "SAM evaluation/phase14_lvis_400img/run_400img_core5_v1",
    )
    phase17_candidates = (
        Path(
            "/mnt/nvme1/Jungmin/WGSM/SAM evaluation/"
            "phase17_controlled_sam_oed"
        ),
        wgsm / "SAM evaluation/phase17_controlled_sam_oed",
    )
    phase14 = next((path for path in phase14_candidates if path.is_dir()), None)
    phase17 = next((path for path in phase17_candidates if path.is_dir()), None)
    if phase14 is None or phase17 is None:
        raise FileNotFoundError("Could not auto-detect Phase 14/17 result roots.")
    return phase14, phase17


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def size_bucket(area: float) -> str:
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def ann_to_rle(annotation: dict[str, Any], height: int, width: int) -> dict:
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        return mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    if isinstance(segmentation.get("counts"), list):
        return mask_utils.frPyObjects(segmentation, height, width)
    rle = dict(segmentation)
    if isinstance(rle.get("counts"), str):
        rle["counts"] = rle["counts"].encode("ascii")
    return rle


def encode_masks(masks: np.ndarray) -> list[dict]:
    encoded = mask_utils.encode(
        np.asfortranarray(masks.astype(np.uint8).transpose(1, 2, 0))
    )
    if isinstance(encoded, dict):
        return [encoded]
    return list(encoded)


def normalize_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def category_terms(category: dict[str, Any]) -> set[str]:
    values = [str(category.get("name", ""))]
    values.extend(str(value) for value in category.get("synonyms", []))
    return {normalize_label(value) for value in values if normalize_label(value)}


def bbox_difference(left: list[float], right: list[float]) -> float:
    return max(abs(float(a) - float(b)) for a, b in zip(left, right))


def load_qwen_mapping(
    phase17: Path,
    variant: str,
    gt_image_ids: set[int],
) -> dict[int, dict[int, dict[str, Any]]]:
    qwen_path = phase17 / "qwen_redbox/topall" / f"{variant}_topall_qwen_redbox.json"
    mapped_path = (
        phase17
        / "eval_lvis_map/topall_subsetgt"
        / f"{variant}_product_topn1"
        / f"{variant}_topall_qwen_redbox_lvis_predictions.json"
    )
    qwen = load_json(qwen_path)["predictions"]
    mapped = load_json(mapped_path)
    mapped_offset = 0
    grouped: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)

    for record in qwen:
        image_id = int(record["image_id"])
        if image_id not in gt_image_ids:
            continue
        item = dict(record)
        item["mapped_category_id"] = None
        item["final_detection_score"] = None
        label = str(item.get("vlm_label") or "").strip()
        if label and label.lower() != "unknown":
            if mapped_offset >= len(mapped):
                raise RuntimeError(f"Mapped predictions exhausted for {variant}")
            final = mapped[mapped_offset]
            mapped_offset += 1
            if int(final["image_id"]) != image_id:
                raise RuntimeError(f"Qwen/mapped image order mismatch for {variant}")
            if bbox_difference(item["bbox"], final["bbox"]) > 1.01:
                raise RuntimeError(f"Qwen/mapped bbox mismatch for {variant}/{image_id}")
            item["mapped_category_id"] = int(final["category_id"])
            item["final_detection_score"] = float(final["score"])

        mask_index = int(item["original_mask_index"])
        if mask_index in grouped[image_id]:
            raise RuntimeError(
                f"Duplicate kept mask index {mask_index} for {variant}/{image_id}"
            )
        grouped[image_id][mask_index] = item

    if mapped_offset != len(mapped):
        raise RuntimeError(
            f"Unconsumed mapped predictions for {variant}: {len(mapped)-mapped_offset}"
        )
    if set(grouped) != gt_image_ids:
        raise RuntimeError(
            f"Qwen image coverage mismatch for {variant}: "
            f"missing={sorted(gt_image_ids-set(grouped))}"
        )
    return dict(grouped)


def query_provenance(query: dict[str, Any]) -> dict[str, Any]:
    metadata = query.get("metadata") or {}
    jitter = metadata.get("jitter") or {}
    is_seed = jitter.get("is_seed")
    return {
        "source": query.get("source"),
        "source_stage": query.get("source_stage"),
        "stage_or_source": query.get("source_stage") or query.get("source"),
        "region_id": query.get("region_id"),
        "jitter_role": (
            "jit_seed" if is_seed is True else "jit_copy" if is_seed is False else "none"
        ),
        "quality": query.get("quality"),
    }


def best_index(values: np.ndarray, candidates: np.ndarray | None = None) -> tuple[int | None, float]:
    if candidates is None:
        candidates = np.arange(values.size, dtype=np.int64)
    if candidates.size == 0:
        return None, 0.0
    local = int(np.argmax(values[candidates]))
    index = int(candidates[local])
    return index, float(values[index])


def reconstruct_postprocess_partition(
    masks: np.ndarray,
    scores: np.ndarray,
    kept_indices: set[int],
) -> dict[str, set[int]]:
    count, height, width = masks.shape
    all_indices = set(range(count))
    areas = masks.reshape(count, -1).sum(axis=1)
    quality = {int(i) for i in np.flatnonzero(scores < QUALITY_THRESHOLD)}
    passed_quality = all_indices - quality
    max_area = height * width * MAX_MASK_AREA_RATIO
    size = {
        index
        for index in passed_quality
        if areas[index] < MIN_MASK_AREA or areas[index] > max_area
    }
    duplicate = passed_quality - size - kept_indices
    partitions = {
        "kept": kept_indices,
        "quality": quality,
        "size": size,
        "duplicate": duplicate,
    }
    union = set().union(*partitions.values())
    if union != all_indices or sum(len(value) for value in partitions.values()) != count:
        raise RuntimeError("Postprocess partition is not exhaustive/disjoint.")
    return partitions


def removal_reason(index: int | None, partitions: dict[str, set[int]]) -> str | None:
    if index is None:
        return None
    for reason in ("kept", "quality", "size", "duplicate"):
        if index in partitions[reason]:
            return reason
    raise RuntimeError(f"Mask index {index} is absent from postprocess partition")


def flatten_best(prefix: str, index: int | None, iou: float, queries: list[dict]) -> dict:
    row = {f"{prefix}_index": index, f"{prefix}_iou": iou}
    if index is None:
        for key in ("source", "source_stage", "stage_or_source", "region_id", "jitter_role", "quality"):
            row[f"{prefix}_{key}"] = None
    else:
        for key, value in query_provenance(queries[index]).items():
            row[f"{prefix}_{key}"] = value
    return row


def analyze_case(
    phase14: Path,
    variant: str,
    image: dict[str, Any],
    annotations: list[dict[str, Any]],
    categories: dict[int, dict[str, Any]],
    qwen_by_index: dict[int, dict[str, Any]],
    expected_postprocess: dict[str, Any],
) -> list[dict[str, Any]]:
    image_id = int(image["id"])
    case_dir = phase14 / variant / f"{image_id:012d}"
    report = load_json(case_dir / "smoke_report.json")
    queries = report["final_queries"]
    with np.load(case_dir / "masks.npz", allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"], dtype=bool)
        points = np.asarray(archive["points"], dtype=np.float32)
        scores = np.asarray(archive["scores"], dtype=np.float32)
    if not (len(queries) == masks.shape[0] == points.shape[0] == scores.shape[0]):
        raise RuntimeError(f"Query/mask/point/score count mismatch: {variant}/{image_id}")
    query_points = np.asarray([[q["x"], q["y"]] for q in queries], dtype=np.float32)
    if float(np.max(np.abs(query_points - points))) >= 1e-4:
        raise RuntimeError(f"Query/point alignment failed: {variant}/{image_id}")

    kept_indices = set(qwen_by_index)
    if any(index < 0 or index >= masks.shape[0] for index in kept_indices):
        raise RuntimeError(f"Qwen kept index out of range: {variant}/{image_id}")
    for index, proposal in qwen_by_index.items():
        if int(proposal.get("query_index", index)) != index:
            raise RuntimeError(f"Qwen query index mismatch: {variant}/{image_id}/{index}")
    partitions = reconstruct_postprocess_partition(masks, scores, kept_indices)
    expected_counts = {
        "kept": int(expected_postprocess["masks_after"]),
        "quality": int(expected_postprocess["removed_by_quality_count"]),
        "size": int(expected_postprocess["removed_by_size_count"]),
        "duplicate": int(expected_postprocess["removed_by_duplicate_count"]),
    }
    actual_counts = {key: len(value) for key, value in partitions.items()}
    if actual_counts != expected_counts:
        raise RuntimeError(
            f"Postprocess count mismatch {variant}/{image_id}: "
            f"actual={actual_counts}, expected={expected_counts}"
        )

    height, width = int(image["height"]), int(image["width"])
    if masks.shape[1:] != (height, width):
        raise RuntimeError(f"Mask/GT image shape mismatch: {variant}/{image_id}")
    gt_rles = [ann_to_rle(annotation, height, width) for annotation in annotations]
    raw_rles = encode_masks(masks)
    ious = np.asarray(
        mask_utils.iou(raw_rles, gt_rles, [0] * len(gt_rles)), dtype=np.float64
    )
    decoded = mask_utils.decode(gt_rles)
    if decoded.ndim == 2:
        decoded = decoded[:, :, None]
    gt_masks = decoded.transpose(2, 0, 1).astype(bool)
    xs = np.clip(np.floor(points[:, 0] + 0.5).astype(int), 0, width - 1)
    ys = np.clip(np.floor(points[:, 1] + 0.5).astype(int), 0, height - 1)
    point_inside = gt_masks[:, ys, xs]
    kept_array = np.asarray(sorted(kept_indices), dtype=np.int64)

    rows = []
    for gt_index, annotation in enumerate(annotations):
        gt_ious = ious[:, gt_index]
        inside_indices = np.flatnonzero(point_inside[gt_index])
        raw_index, raw_iou = best_index(gt_ious)
        inside_index, inside_iou = best_index(gt_ious, inside_indices)
        post_index, post_iou = best_index(gt_ious, kept_array)
        category_id = int(annotation["category_id"])
        category = categories[category_id]
        terms = category_terms(category)

        for threshold in THRESHOLDS:
            good_kept = [
                index for index in kept_array.tolist() if gt_ious[index] >= threshold
            ]
            correct_good = [
                index
                for index in good_kept
                if qwen_by_index[index]["mapped_category_id"] == category_id
            ]
            final_index, final_iou = best_index(
                gt_ious, np.asarray(correct_good, dtype=np.int64)
            )
            final_hit = final_index is not None
            if final_hit:
                failure = "success"
            elif raw_iou < threshold:
                # Point coverage is useful for diagnosing *why* the raw mask
                # oracle failed, but it is not a prerequisite for a valid SAM
                # mask.  Outside/boundary prompts can still segment the GT.
                suffix = "with_point" if inside_indices.size else "no_point"
                failure = f"no_usable_raw_mask_{suffix}"
            elif not good_kept:
                reason = removal_reason(raw_index, partitions)
                failure = f"postprocess_{reason}_removal"
            else:
                labels = [str(qwen_by_index[index].get("vlm_label") or "") for index in good_kept]
                nonempty = [label for label in labels if label.strip()]
                nonunknown = [label for label in nonempty if label.lower() != "unknown"]
                semantic_match = any(normalize_label(label) in terms for label in nonunknown)
                if not nonempty:
                    failure = "vlm_missing_label"
                elif not nonunknown:
                    failure = "vlm_unknown"
                elif semantic_match:
                    failure = "lvis_mapping_failure"
                else:
                    failure = "vlm_label_mismatch"

            best_score = None
            if correct_good:
                best_score = max(
                    float(qwen_by_index[index]["final_detection_score"])
                    for index in correct_good
                )
            stage_counts = Counter(
                query_provenance(queries[index])["stage_or_source"]
                for index in inside_indices.tolist()
            )
            row = {
                "variant": variant,
                "image_id": image_id,
                "ann_id": int(annotation["id"]),
                "category_id": category_id,
                "category_name": category.get("name"),
                "gt_area": float(annotation.get("area", mask_utils.area(gt_rles[gt_index]))),
                "size_bucket": size_bucket(float(annotation.get("area", 0.0))),
                "iou_threshold": threshold,
                "point_inside_count": int(inside_indices.size),
                "point_coverage": bool(inside_indices.size),
                "point_inside_stage_counts": json.dumps(stage_counts, sort_keys=True),
                "good_kept_mask_count": len(good_kept),
                "correct_good_mask_count": len(correct_good),
                "final_hit": final_hit,
                "final_best_score": best_score,
                "failure_stage": failure,
                "best_inside_removal_reason": removal_reason(inside_index, partitions),
                **flatten_best("raw_best", raw_index, raw_iou, queries),
                **flatten_best("inside_best", inside_index, inside_iou, queries),
                **flatten_best("post_best", post_index, post_iou, queries),
                **flatten_best("final_best", final_index, final_iou, queries),
            }
            rows.append(row)
    return rows


def summarize_failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for include_size in (False, True):
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            key = (
                row["variant"],
                row["iou_threshold"],
                row["size_bucket"] if include_size else "all",
            )
            groups[key].append(row)
        for (variant, threshold, size), group in sorted(groups.items()):
            counts = Counter(row["failure_stage"] for row in group)
            total = len(group)
            for failure, count in sorted(counts.items()):
                output.append(
                    {
                        "variant": variant,
                        "iou_threshold": threshold,
                        "size_bucket": size,
                        "failure_stage": failure,
                        "count": count,
                        "total_gt": total,
                        "rate": count / total,
                    }
                )
    return output


def oracle_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for include_size in (False, True):
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            key = (
                row["variant"],
                row["iou_threshold"],
                row["size_bucket"] if include_size else "all",
            )
            groups[key].append(row)
        for (variant, threshold, size), group in sorted(groups.items()):
            total = len(group)
            output.append(
                {
                    "variant": variant,
                    "iou_threshold": threshold,
                    "size_bucket": size,
                    "gt_count": total,
                    "point_coverage_rate": np.mean([row["point_coverage"] for row in group]),
                    "raw_any_mask_oracle_rate": np.mean(
                        [row["raw_best_iou"] >= threshold for row in group]
                    ),
                    "inside_raw_mask_oracle_rate": np.mean(
                        [row["inside_best_iou"] >= threshold for row in group]
                    ),
                    "postprocess_mask_oracle_rate": np.mean(
                        [row["post_best_iou"] >= threshold for row in group]
                    ),
                    "final_class_aware_hit_rate": np.mean(
                        [row["final_hit"] for row in group]
                    ),
                }
            )
    return output


def paired_outcomes(rows: list[dict[str, Any]], variants: list[str]) -> tuple[list[dict], list[dict]]:
    lookup = {
        (row["variant"], row["image_id"], row["ann_id"], row["iou_threshold"]): row
        for row in rows
    }
    detail = []
    for comparator in variants:
        if comparator == RAW:
            continue
        raw_keys = [key for key in lookup if key[0] == RAW]
        for _, image_id, ann_id, threshold in raw_keys:
            raw = lookup[(RAW, image_id, ann_id, threshold)]
            other = lookup[(comparator, image_id, ann_id, threshold)]
            if raw["final_hit"] and other["final_hit"]:
                outcome = "shared_hit"
            elif raw["final_hit"]:
                outcome = "raw_only"
            elif other["final_hit"]:
                outcome = "comparator_only"
            else:
                outcome = "shared_miss"
            detail.append(
                {
                    "comparator": comparator,
                    "image_id": image_id,
                    "ann_id": ann_id,
                    "category_id": raw["category_id"],
                    "category_name": raw["category_name"],
                    "size_bucket": raw["size_bucket"],
                    "iou_threshold": threshold,
                    "outcome": outcome,
                    "raw_failure_stage": raw["failure_stage"],
                    "comparator_failure_stage": other["failure_stage"],
                    "raw_final_stage": raw["final_best_stage_or_source"],
                    "comparator_final_stage": other["final_best_stage_or_source"],
                    "raw_final_iou": raw["final_best_iou"],
                    "comparator_final_iou": other["final_best_iou"],
                }
            )

    summary = []
    for include_size in (False, True):
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in detail:
            key = (
                row["comparator"],
                row["iou_threshold"],
                row["size_bucket"] if include_size else "all",
            )
            groups[key].append(row)
        for (comparator, threshold, size), group in sorted(groups.items()):
            counts = Counter(row["outcome"] for row in group)
            total = len(group)
            for outcome, count in sorted(counts.items()):
                summary.append(
                    {
                        "comparator": comparator,
                        "iou_threshold": threshold,
                        "size_bucket": size,
                        "outcome": outcome,
                        "count": count,
                        "total_gt": total,
                        "rate": count / total,
                    }
                )
    return detail, summary


def dense_medium_summary(rows: list[dict[str, Any]], annotations_by_image: dict[int, list[dict]]) -> tuple[list[int], list[dict]]:
    dense_ids = []
    for image_id, annotations in annotations_by_image.items():
        small_count = sum(size_bucket(float(ann.get("area", 0))) == "small" for ann in annotations)
        if small_count >= 20:
            dense_ids.append(image_id)
    selected = [
        row
        for row in rows
        if row["image_id"] in dense_ids and row["size_bucket"] == "medium"
    ]
    return dense_ids, summarize_failures(selected) if selected else []


def main() -> None:
    args = parse_args()
    detected14, detected17 = detect_paths()
    phase14 = (args.phase14_run_dir or detected14).resolve()
    phase17 = (args.phase17_root or detected17).resolve()
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else Path(__file__).resolve().parent
        / "SAM evaluation/phase20_provenance_failure_analysis/run_389img_core4_v1"
    )
    output.mkdir(parents=True, exist_ok=True)

    gt = load_json(phase17 / "gt/lvis_v1_val_phase14_subset.json")
    images = {int(image["id"]): image for image in gt["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in gt["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    categories = {int(category["id"]): category for category in gt["categories"]}
    image_ids = sorted(images)
    if args.image_ids:
        requested = {int(value) for value in args.image_ids.split(",") if value.strip()}
        missing = requested - set(image_ids)
        if missing:
            raise RuntimeError(f"Requested image IDs absent from GT: {sorted(missing)}")
        image_ids = [image_id for image_id in image_ids if image_id in requested]
    if args.max_images is not None:
        image_ids = image_ids[: args.max_images]
    selected_set = set(image_ids)
    if not image_ids:
        raise RuntimeError("No images selected.")

    config_path = output / "run_config.json"
    case_jsonl = output / "phase20_case_results.jsonl"
    config = {
        "phase14_run_dir": str(phase14),
        "phase17_root": str(phase17),
        "variants": list(args.variants),
        "image_ids": image_ids,
        "iou_thresholds": list(THRESHOLDS),
        "postprocess_contract": {
            "pred_iou_thresh": QUALITY_THRESHOLD,
            "min_mask_area_px": MIN_MASK_AREA,
            "max_mask_area_ratio": MAX_MASK_AREA_RATIO,
        },
    }
    if config_path.is_file():
        old_config = load_json(config_path)
        if old_config != config:
            raise RuntimeError(
                "Existing Phase 20 output configuration does not match this run."
            )
        if not args.resume:
            raise RuntimeError(
                f"Output already exists; pass --resume or use a new directory: {output}"
            )
    else:
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)

    completed: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if case_jsonl.is_file():
        with case_jsonl.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (str(record["variant"]), int(record["image_id"]))
                if key in completed:
                    raise RuntimeError(
                        f"Duplicate case {key} at {case_jsonl}:{line_number}"
                    )
                completed[key] = record["rows"]

    export_summary = load_json(
        phase14
        / "seher_proposal_export/phase14_400img_core5_proposals_seher_style.summary.json"
    )
    postprocess_lookup = {
        (case["variant"], int(case["image_stem"])): case["postprocess"]
        for case in export_summary["cases"]
    }
    qwen_mapping = {
        variant: load_qwen_mapping(phase17, variant, set(images))
        for variant in args.variants
    }

    mode = "a" if completed else "w"
    with case_jsonl.open(mode, encoding="utf-8") as case_handle:
        for variant in args.variants:
            for offset, image_id in enumerate(image_ids, start=1):
                key = (variant, image_id)
                if key in completed:
                    continue
                if key not in postprocess_lookup:
                    raise RuntimeError(f"Missing Phase 14 postprocess summary: {key}")
                rows = analyze_case(
                    phase14,
                    variant,
                    images[image_id],
                    annotations_by_image[image_id],
                    categories,
                    qwen_mapping[variant][image_id],
                    postprocess_lookup[key],
                )
                record = {"variant": variant, "image_id": image_id, "rows": rows}
                case_handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                case_handle.flush()
                completed[key] = rows
                if offset % 10 == 0 or offset == len(image_ids):
                    print(f"[{variant}] {offset}/{len(image_ids)} images")

    expected_cases = {(variant, image_id) for variant in args.variants for image_id in image_ids}
    if set(completed) != expected_cases:
        missing = sorted(expected_cases - set(completed))
        raise RuntimeError(f"Missing completed Phase 20 cases: {missing[:20]}")
    detail_rows = [
        row
        for variant in args.variants
        for image_id in image_ids
        for row in completed[(variant, image_id)]
    ]

    expected_rows = sum(len(annotations_by_image[image_id]) for image_id in image_ids) * len(args.variants) * len(THRESHOLDS)
    if len(detail_rows) != expected_rows:
        raise RuntimeError(f"Detail row count mismatch: {len(detail_rows)} != {expected_rows}")
    failure_rows = summarize_failures(detail_rows)
    oracle_rows = oracle_summary(detail_rows)
    pair_detail, pair_summary = paired_outcomes(detail_rows, list(args.variants))
    dense_ids, dense_summary = dense_medium_summary(detail_rows, annotations_by_image)

    write_csv(output / "phase20_gt_failure_details.csv", detail_rows)
    write_csv(output / "phase20_failure_summary.csv", failure_rows)
    write_csv(output / "phase20_oracle_stage_summary.csv", oracle_rows)
    write_csv(output / "phase20_paired_gt_outcomes.csv", pair_detail)
    write_csv(output / "phase20_paired_gt_outcome_summary.csv", pair_summary)
    if dense_summary:
        write_csv(output / "phase20_dense_medium_failure_summary.csv", dense_summary)
    diagnostics = {
        "phase14_run_dir": str(phase14),
        "phase17_root": str(phase17),
        "variants": list(args.variants),
        "image_count": len(image_ids),
        "image_ids": image_ids,
        "gt_annotation_count": sum(len(annotations_by_image[i]) for i in image_ids),
        "detail_row_count": len(detail_rows),
        "iou_thresholds": list(THRESHOLDS),
        "postprocess_contract": {
            "pred_iou_thresh": QUALITY_THRESHOLD,
            "min_mask_area_px": MIN_MASK_AREA,
            "max_mask_area_ratio": MAX_MASK_AREA_RATIO,
        },
        "dense_small_gt_threshold": 20,
        "dense_image_ids": sorted(image_id for image_id in dense_ids if image_id in selected_set),
        "failure_taxonomy_version": "v2_any_raw_mask_causal_chain",
        "failure_taxonomy_note": (
            "Causal stages are any raw SAM mask -> postprocess -> VLM/LVIS mapping "
            "-> final hit. Point-in-GT coverage is diagnostic only and subdivides "
            "raw-mask failures; it is not treated as a required causal gate."
        ),
        "ranking_note": (
            "Ranking is not assigned as a GT recall failure stage because each image "
            "has fewer than the LVIS maxDets=300; score ordering affects precision/AP "
            "and is retained separately in final_best_score."
        ),
    }
    with (output / "phase20_diagnostics.json").open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2, ensure_ascii=False)
    print(f"saved: {output}")
    print(f"detail rows: {len(detail_rows)}")


if __name__ == "__main__":
    main()
