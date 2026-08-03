#!/usr/bin/env python3
"""Causally decompose Phase 21B Top-4 category-mapping misses.

No inference is performed.  Frozen Phase 14 masks/query provenance, Phase 17
Qwen labels, Phase 21 Top-4 mappings, and LVIS GT are joined and checked against
the Phase 21B GT-level result contract.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as mask_utils

from evaluate_phase20_provenance_failures import (
    RAW,
    THRESHOLDS,
    VARIANTS,
    ann_to_rle,
    detect_paths,
    encode_masks,
    load_json,
    query_provenance,
    reconstruct_postprocess_partition,
    size_bucket,
    write_csv,
)
from evaluate_phase21b_category_rank_attribution import load_top4_mapping
from normalize_vlm_labels import (
    BACKGROUND_LABELS,
    GENERIC_LABELS,
    LOCAL_ALIAS_TO_LVIS,
    PART_LABELS,
    canonicalize_label,
    normalize_one,
    space_to_underscore,
)


CAUSES = (
    "mapper_retrieval_or_fusion_miss",
    "vlm_wrong_lvis_category",
    "vlm_non_lvis_or_unevaluable",
    "vlm_unknown",
    "vlm_missing",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase14-run-dir", type=Path, default=None)
    parser.add_argument("--phase17-root", type=Path, default=None)
    parser.add_argument("--phase21b-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS
    )
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--image-ids", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def add_unique(mapping: dict[str, int], key: str, category_id: int) -> None:
    if not key:
        return
    existing = mapping.get(key)
    if existing is not None and existing != category_id:
        raise RuntimeError(
            f"LVIS name/synonym collision for {key!r}: {existing} vs {category_id}"
        )
    mapping[key] = category_id


def build_audit_taxonomy(
    categories: dict[int, dict[str, Any]],
) -> tuple[
    dict[str, int],
    set[str],
    dict[str, int],
    dict[str, dict[str, Any]],
    dict[str, str],
]:
    """Build a category-first normalization contract.

    LVIS names and synonyms intentionally precede background/part/generic lists.
    This prevents valid LVIS labels such as ``handle`` from being discarded as
    generic object parts.
    """
    term_to_id: dict[str, int] = {}
    canonical_name_keys: set[str] = set()
    categories_by_name: dict[str, dict[str, Any]] = {}
    legacy_synonym_to_name: dict[str, str] = {}

    for category_id, category in categories.items():
        name = canonicalize_label(category["name"])
        categories_by_name[name] = category
        canonical_name_keys.update((name, space_to_underscore(name)))
        for term in (category["name"], *category.get("synonyms", [])):
            normalized = canonicalize_label(term)
            for key in (normalized, space_to_underscore(normalized)):
                add_unique(term_to_id, key, category_id)
                if key:
                    legacy_synonym_to_name[key] = name

    alias_to_id: dict[str, int] = {}
    for alias, target in LOCAL_ALIAS_TO_LVIS.items():
        target_key = canonicalize_label(target)
        category = categories_by_name.get(target_key)
        if category is None:
            raise RuntimeError(
                f"Local alias target is not an LVIS canonical name: {alias!r}->{target!r}"
            )
        for key in (
            canonicalize_label(alias),
            space_to_underscore(canonicalize_label(alias)),
        ):
            alias_to_id[key] = int(category["id"])

    return (
        term_to_id,
        canonical_name_keys,
        alias_to_id,
        categories_by_name,
        legacy_synonym_to_name,
    )


def normalize_for_mapper_audit(
    raw_label: Any,
    term_to_id: dict[str, int],
    canonical_name_keys: set[str],
    alias_to_id: dict[str, int],
    categories: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    raw = canonicalize_label(raw_label)
    raw_us = space_to_underscore(raw)
    if not raw:
        return {
            "audit_label_status": "missing",
            "audit_normalization_reason": "empty_label",
            "audit_category_id": None,
            "audit_category_name": None,
        }
    if raw == "unknown":
        return {
            "audit_label_status": "unknown",
            "audit_normalization_reason": "vlm_returned_unknown",
            "audit_category_id": None,
            "audit_category_name": None,
        }

    for key in (raw, raw_us):
        category_id = term_to_id.get(key)
        if category_id is not None:
            status = "valid_lvis" if key in canonical_name_keys else "synonym_mapped"
            return {
                "audit_label_status": status,
                "audit_normalization_reason": (
                    "direct_lvis_name" if status == "valid_lvis" else "lvis_synonym"
                ),
                "audit_category_id": category_id,
                "audit_category_name": categories[category_id]["name"],
            }

    for key in (raw, raw_us):
        category_id = alias_to_id.get(key)
        if category_id is not None:
            return {
                "audit_label_status": "alias_mapped",
                "audit_normalization_reason": "project_local_alias",
                "audit_category_id": category_id,
                "audit_category_name": categories[category_id]["name"],
            }

    status_reason = (
        ("background", "background_or_stuff_label")
        if raw in BACKGROUND_LABELS or raw_us in BACKGROUND_LABELS
        else ("part", "object_part_label")
        if raw in PART_LABELS or raw_us in PART_LABELS
        else ("generic", "too_generic_for_lvis_category")
        if raw in GENERIC_LABELS or raw_us in GENERIC_LABELS
        else ("invalid_non_lvis", "no_lvis_match_or_known_status")
    )
    return {
        "audit_label_status": status_reason[0],
        "audit_normalization_reason": status_reason[1],
        "audit_category_id": None,
        "audit_category_name": None,
    }


def load_phase21b_contract(
    phase21b_dir: Path,
    variants: list[str],
    image_ids: set[int],
) -> tuple[set[tuple[str, int, int, float]], dict[tuple[str, float, str], dict[str, int]]]:
    rows = read_csv(phase21b_dir / "phase21b_gt_rank_details.csv")
    expected_misses: set[tuple[str, int, int, float]] = set()
    group_counts: dict[tuple[str, float, str], dict[str, int]] = defaultdict(
        lambda: {"total": 0, "reachable": 0, "hit4": 0, "miss": 0}
    )
    for row in rows:
        variant = row["variant"]
        image_id = int(row["image_id"])
        if variant not in variants or image_id not in image_ids:
            continue
        threshold = float(row["iou_threshold"])
        size = row["size_bucket"]
        for bucket in ("all", size):
            stats = group_counts[(variant, threshold, bucket)]
            stats["total"] += 1
            if row["status"] != "mask_unreachable":
                stats["reachable"] += 1
            if row["status"].startswith("recovered_rank_"):
                stats["hit4"] += 1
            if row["status"] == "mapping_miss_top4":
                stats["miss"] += 1
        if row["status"] == "mapping_miss_top4":
            expected_misses.add(
                (variant, image_id, int(row["ann_id"]), threshold)
            )
    return expected_misses, dict(group_counts)


def classify_gt_cause(mask_rows: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    mapper = [row for row in mask_rows if row["audit_matches_gt"]]
    if mapper:
        return CAUSES[0], mapper
    wrong = [row for row in mask_rows if row["audit_category_id"] is not None]
    if wrong:
        return CAUSES[1], wrong
    non_lvis = [
        row
        for row in mask_rows
        if row["audit_label_status"]
        in {"background", "part", "generic", "invalid_non_lvis"}
    ]
    if non_lvis:
        return CAUSES[2], non_lvis
    unknown = [row for row in mask_rows if row["audit_label_status"] == "unknown"]
    if unknown:
        return CAUSES[3], unknown
    missing = [row for row in mask_rows if row["audit_label_status"] == "missing"]
    if missing and len(missing) == len(mask_rows):
        return CAUSES[4], missing
    raise RuntimeError("Could not assign a mutually exclusive Phase 21C cause.")


def analyze_case(
    phase14: Path,
    variant: str,
    image: dict[str, Any],
    annotations: list[dict[str, Any]],
    categories: dict[int, dict[str, Any]],
    proposal_by_index: dict[int, dict[str, Any]],
    expected_postprocess: dict[str, Any],
    taxonomy: tuple,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    image_id = int(image["id"])
    case_dir = phase14 / variant / f"{image_id:012d}"
    report = load_json(case_dir / "smoke_report.json")
    queries = report["final_queries"]
    with np.load(case_dir / "masks.npz", allow_pickle=False) as archive:
        masks = np.asarray(archive["masks"], dtype=bool)
        points = np.asarray(archive["points"], dtype=np.float32)
        scores = np.asarray(archive["scores"], dtype=np.float32)
    if not (len(queries) == len(masks) == len(points) == len(scores)):
        raise RuntimeError(f"Query/mask/point/score mismatch: {variant}/{image_id}")
    query_points = np.asarray([[q["x"], q["y"]] for q in queries], dtype=np.float32)
    if float(np.max(np.abs(query_points - points))) >= 1e-4:
        raise RuntimeError(f"Query/point order mismatch: {variant}/{image_id}")

    kept_indices = set(proposal_by_index)
    for index, proposal in proposal_by_index.items():
        if not 0 <= index < len(masks):
            raise RuntimeError(f"Kept index out of range: {variant}/{image_id}/{index}")
        if int(proposal.get("query_index", index)) != index:
            raise RuntimeError(f"Qwen/query index mismatch: {variant}/{image_id}/{index}")
        if proposal.get("sam_score") is not None and abs(
            float(proposal["sam_score"]) - float(scores[index])
        ) >= 1e-4:
            raise RuntimeError(f"Qwen/SAM score mismatch: {variant}/{image_id}/{index}")
        candidate_count = len(proposal["top4_candidates"])
        label = str(proposal.get("vlm_label") or "").strip().lower()
        expected_count = 0 if not label or label == "unknown" else 4
        if candidate_count != expected_count:
            raise RuntimeError(
                f"Unexpected Top-4 candidate count: {variant}/{image_id}/{index} "
                f"({candidate_count} != {expected_count})"
            )
    partitions = reconstruct_postprocess_partition(masks, scores, kept_indices)
    expected_counts = {
        "kept": int(expected_postprocess["masks_after"]),
        "quality": int(expected_postprocess["removed_by_quality_count"]),
        "size": int(expected_postprocess["removed_by_size_count"]),
        "duplicate": int(expected_postprocess["removed_by_duplicate_count"]),
    }
    if {key: len(value) for key, value in partitions.items()} != expected_counts:
        raise RuntimeError(f"Postprocess partition mismatch: {variant}/{image_id}")

    height, width = int(image["height"]), int(image["width"])
    if masks.shape[1:] != (height, width):
        raise RuntimeError(f"Mask/GT shape mismatch: {variant}/{image_id}")
    gt_rles = [ann_to_rle(ann, height, width) for ann in annotations]
    kept_array = np.asarray(sorted(kept_indices), dtype=np.int64)
    kept_rles = encode_masks(masks[kept_array])
    ious = np.asarray(
        mask_utils.iou(kept_rles, gt_rles, [0] * len(gt_rles)), dtype=np.float64
    )
    mask_areas = masks.reshape(len(masks), -1).sum(axis=1)
    (
        term_to_id,
        canonical_name_keys,
        alias_to_id,
        legacy_categories_by_name,
        legacy_synonym_to_name,
    ) = taxonomy

    proposal_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    for gt_offset, annotation in enumerate(annotations):
        gt_category_id = int(annotation["category_id"])
        gt_category = categories[gt_category_id]
        gt_area = float(annotation.get("area", mask_utils.area(gt_rles[gt_offset])))
        gt_ious = ious[:, gt_offset]
        for threshold in THRESHOLDS:
            good_local = np.flatnonzero(gt_ious >= threshold)
            if good_local.size == 0:
                continue
            good_global = [int(kept_array[index]) for index in good_local]
            top4_hit = any(
                int(candidate["category_id"]) == gt_category_id
                for mask_index in good_global
                for candidate in proposal_by_index[mask_index]["top4_candidates"]
            )
            if top4_hit:
                continue

            current_mask_rows: list[dict[str, Any]] = []
            for local_index, mask_index in zip(good_local.tolist(), good_global):
                proposal = proposal_by_index[mask_index]
                raw_label = proposal.get("vlm_label")
                audit = normalize_for_mapper_audit(
                    raw_label,
                    term_to_id,
                    canonical_name_keys,
                    alias_to_id,
                    categories,
                )
                legacy = normalize_one(
                    raw_label,
                    legacy_categories_by_name,
                    legacy_synonym_to_name,
                )
                category_disagreement = (
                    audit["audit_category_id"] != legacy["lvis_category_id"]
                )
                evaluability_disagreement = (
                    (audit["audit_category_id"] is None)
                    != (legacy["lvis_category_id"] is None)
                )
                status_disagreement = (
                    audit["audit_label_status"] != legacy["label_status"]
                )
                candidates = [
                    {
                        "rank": int(candidate["rank"]),
                        "category_id": int(candidate["category_id"]),
                        "category_name": categories[int(candidate["category_id"])]["name"],
                        "score": float(candidate["score"]),
                    }
                    for candidate in proposal["top4_candidates"]
                ]
                provenance = query_provenance(queries[mask_index])
                row = {
                    "variant": variant,
                    "image_id": image_id,
                    "ann_id": int(annotation["id"]),
                    "gt_category_id": gt_category_id,
                    "gt_category_name": gt_category["name"],
                    "gt_area": gt_area,
                    "size_bucket": size_bucket(gt_area),
                    "iou_threshold": threshold,
                    "good_mask_index": mask_index,
                    "mask_iou": float(gt_ious[local_index]),
                    "mask_area": int(mask_areas[mask_index]),
                    "sam_score": float(scores[mask_index]),
                    "query_x": float(queries[mask_index]["x"]),
                    "query_y": float(queries[mask_index]["y"]),
                    "proposal_bbox_x": float(proposal["bbox"][0]),
                    "proposal_bbox_y": float(proposal["bbox"][1]),
                    "proposal_bbox_w": float(proposal["bbox"][2]),
                    "proposal_bbox_h": float(proposal["bbox"][3]),
                    "vlm_label": raw_label,
                    "vlm_score": (
                        float(proposal["vlm_score"])
                        if proposal.get("vlm_score") is not None
                        else None
                    ),
                    **audit,
                    "audit_matches_gt": audit["audit_category_id"] == gt_category_id,
                    "legacy_label_status": legacy["label_status"],
                    "legacy_normalization_reason": legacy["normalization_reason"],
                    "legacy_category_id": legacy["lvis_category_id"],
                    "legacy_normalized_label": legacy["normalized_label"],
                    "normalizer_category_disagreement": category_disagreement,
                    "normalizer_evaluability_disagreement": evaluability_disagreement,
                    "normalizer_status_disagreement": status_disagreement,
                    "normalizer_disagreement": category_disagreement or status_disagreement,
                    "top4_candidates": json.dumps(candidates, separators=(",", ":")),
                    **provenance,
                }
                current_mask_rows.append(row)
                proposal_rows.append(row)

            cause, cause_candidates = classify_gt_cause(current_mask_rows)
            representative = max(
                cause_candidates,
                key=lambda row: (
                    float(row["mask_iou"]),
                    float(row["sam_score"]),
                    -int(row["good_mask_index"]),
                ),
            )
            status_counts = Counter(row["audit_label_status"] for row in current_mask_rows)
            gt_rows.append(
                {
                    "variant": variant,
                    "image_id": image_id,
                    "ann_id": int(annotation["id"]),
                    "gt_category_id": gt_category_id,
                    "gt_category_name": gt_category["name"],
                    "gt_area": gt_area,
                    "size_bucket": size_bucket(gt_area),
                    "iou_threshold": threshold,
                    "primary_cause": cause,
                    "good_mask_count": len(current_mask_rows),
                    "label_status_counts": json.dumps(status_counts, sort_keys=True),
                    "raw_vlm_labels": json.dumps(
                        sorted({str(row["vlm_label"]) for row in current_mask_rows}),
                        ensure_ascii=False,
                    ),
                    "representative_mask_index": representative["good_mask_index"],
                    "representative_mask_iou": representative["mask_iou"],
                    "representative_sam_score": representative["sam_score"],
                    "representative_vlm_label": representative["vlm_label"],
                    "representative_vlm_score": representative["vlm_score"],
                    "representative_audit_label_status": representative[
                        "audit_label_status"
                    ],
                    "representative_audit_category_id": representative[
                        "audit_category_id"
                    ],
                    "representative_audit_category_name": representative[
                        "audit_category_name"
                    ],
                    "representative_top4_candidates": representative[
                        "top4_candidates"
                    ],
                    "representative_source": representative["source"],
                    "representative_source_stage": representative["source_stage"],
                    "representative_stage_or_source": representative["stage_or_source"],
                    "representative_region_id": representative["region_id"],
                    "representative_jitter_role": representative["jitter_role"],
                    "representative_quality": representative["quality"],
                }
            )
    return gt_rows, proposal_rows


def summarize_causes(
    rows: list[dict[str, Any]],
    phase21b_groups: dict[tuple[str, float, str], dict[str, int]],
) -> list[dict[str, Any]]:
    output = []
    for include_size in (False, True):
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            size = row["size_bucket"] if include_size else "all"
            groups[(row["variant"], row["iou_threshold"], size)].append(row)
        for key, group in sorted(groups.items()):
            variant, threshold, size = key
            expected = phase21b_groups[key]
            counts = Counter(row["primary_cause"] for row in group)
            if len(group) != expected["miss"]:
                raise RuntimeError(f"Phase 21B miss-count mismatch for {key}")
            for cause in CAUSES:
                count = counts[cause]
                output.append(
                    {
                        "variant": variant,
                        "iou_threshold": threshold,
                        "size_bucket": size,
                        "primary_cause": cause,
                        "count": count,
                        "mapping_miss_total": len(group),
                        "all_gt_total": expected["total"],
                        "rate_among_mapping_misses": count / len(group),
                        "rate_among_all_gt": count / expected["total"],
                    }
                )
    return output


def summarize_source_stage(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    denominators = Counter()
    for row in rows:
        stage = row["representative_stage_or_source"] or "none"
        key = (
            row["variant"],
            row["iou_threshold"],
            row["size_bucket"],
            row["primary_cause"],
            stage,
        )
        groups[key].append(row)
        denominators[key[:4]] += 1
    for key, group in sorted(groups.items()):
        variant, threshold, size, cause, stage = key
        output.append(
            {
                "variant": variant,
                "iou_threshold": threshold,
                "size_bucket": size,
                "primary_cause": cause,
                "stage_or_source": stage,
                "count": len(group),
                "cause_total": denominators[key[:4]],
                "within_cause_rate": len(group) / denominators[key[:4]],
            }
        )
    return output


def summarize_confusions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counter = Counter()
    for row in rows:
        if row["primary_cause"] != "vlm_wrong_lvis_category":
            continue
        key = (
            row["variant"],
            row["iou_threshold"],
            row["size_bucket"],
            row["gt_category_id"],
            row["gt_category_name"],
            row["representative_audit_category_id"],
            row["representative_audit_category_name"],
            str(row["representative_vlm_label"]),
        )
        counter[key] += 1
    output = []
    for key, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        (
            variant,
            threshold,
            size,
            gt_id,
            gt_name,
            pred_id,
            pred_name,
            raw_label,
        ) = key
        output.append(
            {
                "variant": variant,
                "iou_threshold": threshold,
                "size_bucket": size,
                "gt_category_id": gt_id,
                "gt_category_name": gt_name,
                "vlm_category_id": pred_id,
                "vlm_category_name": pred_name,
                "raw_vlm_label": raw_label,
                "count": count,
            }
        )
    return output


def summarize_label_status(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["variant"],
            row["iou_threshold"],
            row["size_bucket"],
        )
        groups[key].append(row)
    for key, group in sorted(groups.items()):
        counts = Counter(row["audit_label_status"] for row in group)
        for status, count in sorted(counts.items()):
            output.append(
                {
                    "variant": key[0],
                    "iou_threshold": key[1],
                    "size_bucket": key[2],
                    "audit_label_status": status,
                    "count": count,
                    "good_mask_row_total": len(group),
                    "rate": count / len(group),
                }
            )
    return output


def build_headroom(
    cause_rows: list[dict[str, Any]],
    phase21b_groups: dict[tuple[str, float, str], dict[str, int]],
) -> list[dict[str, Any]]:
    mapper_counts = Counter()
    for row in cause_rows:
        if row["primary_cause"] != "mapper_retrieval_or_fusion_miss":
            continue
        for size in ("all", row["size_bucket"]):
            mapper_counts[(row["variant"], row["iou_threshold"], size)] += 1
    output = []
    for key, stats in sorted(phase21b_groups.items()):
        mapper_count = mapper_counts[key]
        current = stats["hit4"]
        mapper_oracle = current + mapper_count
        perfect_semantics = stats["reachable"]
        total = stats["total"]
        output.append(
            {
                "variant": key[0],
                "iou_threshold": key[1],
                "size_bucket": key[2],
                "total_gt": total,
                "current_hit4_count": current,
                "current_hit4_rate": current / total,
                "mapper_fix_headroom_count": mapper_count,
                "mapper_fix_headroom_rate": mapper_count / total,
                "mapper_fix_oracle_count": mapper_oracle,
                "mapper_fix_oracle_rate": mapper_oracle / total,
                "vlm_semantics_headroom_count": perfect_semantics - mapper_oracle,
                "vlm_semantics_headroom_rate": (perfect_semantics - mapper_oracle) / total,
                "perfect_semantics_oracle_count": perfect_semantics,
                "perfect_semantics_oracle_rate": perfect_semantics / total,
                "mask_unreachable_count": total - perfect_semantics,
                "mask_unreachable_rate": (total - perfect_semantics) / total,
            }
        )
    return output


def main() -> None:
    args = parse_args()
    detected14, detected17 = detect_paths()
    phase14 = (args.phase14_run_dir or detected14).resolve()
    phase17 = (args.phase17_root or detected17).resolve()
    wgsm = Path(__file__).resolve().parent
    phase21b = (
        args.phase21b_dir.resolve()
        if args.phase21b_dir
        else wgsm
        / "SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1"
    )
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else wgsm
        / "SAM evaluation/phase21_category_topn_curve/mapper_miss_audit_389img_v1"
    )
    output.mkdir(parents=True, exist_ok=True)

    gt = load_json(phase17 / "gt/lvis_v1_val_phase14_subset.json")
    images = {int(image["id"]): image for image in gt["images"]}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in gt["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    categories = {int(category["id"]): category for category in gt["categories"]}
    all_image_ids = set(images)
    image_ids = sorted(all_image_ids)
    if args.image_ids:
        requested = {int(value) for value in args.image_ids.split(",") if value.strip()}
        if requested - all_image_ids:
            raise RuntimeError(f"Unknown image IDs: {sorted(requested-all_image_ids)}")
        image_ids = [image_id for image_id in image_ids if image_id in requested]
    if args.max_images is not None:
        image_ids = image_ids[: args.max_images]
    if not image_ids:
        raise RuntimeError("No images selected.")
    selected_ids = set(image_ids)
    taxonomy = build_audit_taxonomy(categories)
    expected_misses, phase21b_groups = load_phase21b_contract(
        phase21b, list(args.variants), selected_ids
    )

    config = {
        "analysis": "phase21c_mapper_miss_audit_v1",
        "phase14_run_dir": str(phase14),
        "phase17_root": str(phase17),
        "phase21b_dir": str(phase21b),
        "variants": list(args.variants),
        "image_ids": image_ids,
        "iou_thresholds": list(THRESHOLDS),
        "normalization_contract": "lvis_name_synonym_then_alias_then_unevaluable_v1",
        "cause_priority": list(CAUSES),
        "representative_rule": "max mask IoU, then SAM score, then lowest mask index",
    }
    config_path = output / "run_config.json"
    case_path = output / "phase21c_case_results.jsonl"
    if config_path.exists():
        if load_json(config_path) != config:
            raise RuntimeError("Existing Phase 21C output configuration differs.")
        if not args.resume:
            raise RuntimeError(f"Output exists; use --resume or another path: {output}")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    completed: dict[tuple[str, int], dict[str, Any]] = {}
    if case_path.exists():
        for line_number, line in enumerate(
            case_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["variant"], int(record["image_id"]))
            if key in completed:
                raise RuntimeError(f"Duplicate case at line {line_number}: {key}")
            completed[key] = record

    export_summary = load_json(
        phase14
        / "seher_proposal_export/phase14_400img_core5_proposals_seher_style.summary.json"
    )
    postprocess_lookup = {
        (case["variant"], int(case["image_stem"])): case["postprocess"]
        for case in export_summary["cases"]
    }
    mappings = {
        variant: load_top4_mapping(phase17, variant, all_image_ids)
        for variant in args.variants
    }

    with case_path.open("a" if completed else "w", encoding="utf-8") as handle:
        for variant in args.variants:
            for offset, image_id in enumerate(image_ids, start=1):
                key = (variant, image_id)
                if key in completed:
                    continue
                gt_rows, proposal_rows = analyze_case(
                    phase14,
                    variant,
                    images[image_id],
                    annotations_by_image[image_id],
                    categories,
                    mappings[variant][image_id],
                    postprocess_lookup[key],
                    taxonomy,
                )
                record = {
                    "variant": variant,
                    "image_id": image_id,
                    "gt_rows": gt_rows,
                    "proposal_rows": proposal_rows,
                }
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                handle.flush()
                completed[key] = record
                if offset % 10 == 0 or offset == len(image_ids):
                    print(f"[{variant}] {offset}/{len(image_ids)} images")

    expected_cases = {(variant, image_id) for variant in args.variants for image_id in image_ids}
    if set(completed) != expected_cases:
        raise RuntimeError(f"Incomplete cases: {sorted(expected_cases-set(completed))[:20]}")
    gt_rows = [
        row
        for variant in args.variants
        for image_id in image_ids
        for row in completed[(variant, image_id)]["gt_rows"]
    ]
    proposal_rows = [
        row
        for variant in args.variants
        for image_id in image_ids
        for row in completed[(variant, image_id)]["proposal_rows"]
    ]
    actual_misses = {
        (row["variant"], int(row["image_id"]), int(row["ann_id"]), float(row["iou_threshold"]))
        for row in gt_rows
    }
    if actual_misses != expected_misses:
        raise RuntimeError(
            "Phase 21B miss-key contract failed: "
            f"missing={len(expected_misses-actual_misses)}, extra={len(actual_misses-expected_misses)}"
        )
    if len(actual_misses) != len(gt_rows):
        raise RuntimeError("Duplicate GT-level Phase 21C rows detected.")
    if any(row["primary_cause"] not in CAUSES for row in gt_rows):
        raise RuntimeError("Unclassified GT-level cause detected.")

    cause_summary = summarize_causes(gt_rows, phase21b_groups)
    source_summary = summarize_source_stage(gt_rows)
    confusion_rows = summarize_confusions(gt_rows)
    label_status_rows = summarize_label_status(proposal_rows)
    disagreements = [row for row in proposal_rows if row["normalizer_disagreement"]]
    category_disagreements = [
        row for row in proposal_rows if row["normalizer_category_disagreement"]
    ]
    evaluability_disagreements = [
        row for row in proposal_rows if row["normalizer_evaluability_disagreement"]
    ]
    status_only_disagreements = [
        row
        for row in proposal_rows
        if row["normalizer_status_disagreement"]
        and not row["normalizer_category_disagreement"]
    ]
    headroom_rows = build_headroom(gt_rows, phase21b_groups)
    write_csv(output / "phase21c_good_mask_label_details.csv", proposal_rows)
    write_csv(output / "phase21c_gt_miss_details.csv", gt_rows)
    write_csv(output / "phase21c_cause_summary.csv", cause_summary)
    write_csv(
        output / "phase21c_cause_by_size.csv",
        [row for row in cause_summary if row["size_bucket"] != "all"],
    )
    write_csv(output / "phase21c_cause_by_source_stage.csv", source_summary)
    if confusion_rows:
        write_csv(output / "phase21c_vlm_gt_confusion.csv", confusion_rows)
    write_csv(output / "phase21c_label_status_summary.csv", label_status_rows)
    if disagreements:
        write_csv(output / "phase21c_normalizer_disagreements.csv", disagreements)
    write_csv(output / "phase21c_headroom_oracle.csv", headroom_rows)

    subset_75_violations = 0
    by_base: dict[tuple, dict[float, set[int]]] = defaultdict(lambda: defaultdict(set))
    for row in proposal_rows:
        base = (row["variant"], row["image_id"], row["ann_id"])
        by_base[base][float(row["iou_threshold"])].add(int(row["good_mask_index"]))
    for threshold_sets in by_base.values():
        # Only compare GTs that are mapping misses at both thresholds.  A GT may
        # be a miss at 0.75 but recovered at 0.50 by an additional lower-IoU mask,
        # in which case no 0.50 miss-detail rows exist by construction.
        if (
            0.50 in threshold_sets
            and 0.75 in threshold_sets
            and not threshold_sets[0.75].issubset(threshold_sets[0.50])
        ):
            subset_75_violations += 1
    if subset_75_violations:
        raise RuntimeError(f"IoU 0.75 subset violations: {subset_75_violations}")

    diagnostics = {
        **config,
        "image_count": len(image_ids),
        "gt_annotation_count": sum(len(annotations_by_image[i]) for i in image_ids),
        "mapping_miss_gt_row_count": len(gt_rows),
        "good_mask_label_row_count": len(proposal_rows),
        "normalizer_disagreement_row_count": len(disagreements),
        "normalizer_category_disagreement_row_count": len(category_disagreements),
        "normalizer_evaluability_disagreement_row_count": len(
            evaluability_disagreements
        ),
        "normalizer_status_only_disagreement_row_count": len(
            status_only_disagreements
        ),
        "lvis_category_count": len(categories),
        "lvis_name_synonym_key_count": len(taxonomy[0]),
        "lvis_name_synonym_collision_count": 0,
        "integrity_checks": {
            "phase21b_mapping_miss_key_set": "passed",
            "query_mask_point_score_order": "passed",
            "qwen_original_mask_index": "passed",
            "postprocess_partition_counts": "passed",
            "top4_image_bbox_order_contract": "passed",
            "top4_candidate_count": "passed",
            "mutually_exclusive_gt_cause": "passed",
            "iou75_good_masks_subset_of_iou50": "passed",
        },
        "interpretation_note": (
            "Headroom values are GT-recall oracles, not AP estimates; false positives "
            "and global detection-score ordering are not modeled."
        ),
    }
    (output / "phase21c_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved: {output}")
    print(f"mapping-miss GT rows: {len(gt_rows)}")
    print(f"good-mask label rows: {len(proposal_rows)}")


if __name__ == "__main__":
    main()
