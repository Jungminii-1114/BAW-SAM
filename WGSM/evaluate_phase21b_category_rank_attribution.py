#!/usr/bin/env python3
"""Attribute each GT recovery to its first correct Top-4 category rank.

This is a frozen-result analysis.  It joins Phase 14 masks/query provenance,
Phase 17 Qwen proposals, Phase 21 ordered Top-4 CLIP-to-LVIS mappings, and the
389-image LVIS subset GT.  It performs no SAM, Qwen, or CLIP inference.
"""

from __future__ import annotations

import argparse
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
    bbox_difference,
    detect_paths,
    encode_masks,
    load_json,
    query_provenance,
    reconstruct_postprocess_partition,
    size_bucket,
    write_csv,
)


TOP_N = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase14-run-dir", type=Path, default=None)
    parser.add_argument("--phase17-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS
    )
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--image-ids", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def top4_prediction_path(phase17: Path, variant: str) -> Path:
    return (
        phase17
        / "eval_lvis_map/topall_topn_curve"
        / f"{variant}_product_topn4"
        / f"{variant}_topall_qwen_redbox_lvis_predictions.json"
    )


def load_top4_mapping(
    phase17: Path,
    variant: str,
    gt_image_ids: set[int],
) -> dict[int, dict[int, dict[str, Any]]]:
    """Restore ordered Top-4 candidates to each source proposal.

    The Phase 21 mapper writes four consecutive predictions for every
    non-empty/non-unknown Qwen proposal, in the original Qwen order.  Unknown
    proposals consume no mapped rows.  Image ID and bbox checks make this
    implicit order contract fail loudly if either upstream file changed.
    """
    qwen_path = phase17 / "qwen_redbox/topall" / f"{variant}_topall_qwen_redbox.json"
    mapped_path = top4_prediction_path(phase17, variant)
    qwen = load_json(qwen_path)["predictions"]
    mapped = load_json(mapped_path)
    offset = 0
    grouped: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)

    for record in qwen:
        image_id = int(record["image_id"])
        if image_id not in gt_image_ids:
            continue
        item = dict(record)
        label = str(item.get("vlm_label") or "").strip()
        candidates: list[dict[str, Any]] = []
        if label and label.lower() != "unknown":
            chunk = mapped[offset : offset + TOP_N]
            if len(chunk) != TOP_N:
                raise RuntimeError(f"Top-4 predictions exhausted for {variant}")
            offset += TOP_N
            for rank, final in enumerate(chunk, start=1):
                if int(final["image_id"]) != image_id:
                    raise RuntimeError(
                        f"Qwen/Top-4 image order mismatch: {variant}/{image_id}/rank{rank}"
                    )
                if bbox_difference(item["bbox"], final["bbox"]) > 1.01:
                    raise RuntimeError(
                        f"Qwen/Top-4 bbox mismatch: {variant}/{image_id}/rank{rank}"
                    )
                candidates.append(
                    {
                        "rank": rank,
                        "category_id": int(final["category_id"]),
                        "score": float(final["score"]),
                    }
                )
        item["top4_candidates"] = candidates
        mask_index = int(item["original_mask_index"])
        if mask_index in grouped[image_id]:
            raise RuntimeError(
                f"Duplicate mask index: {variant}/{image_id}/{mask_index}"
            )
        grouped[image_id][mask_index] = item

    if offset != len(mapped):
        raise RuntimeError(
            f"Unconsumed Top-4 rows for {variant}: {len(mapped) - offset}"
        )
    if set(grouped) != gt_image_ids:
        raise RuntimeError(
            f"Qwen coverage mismatch for {variant}: "
            f"missing={sorted(gt_image_ids - set(grouped))[:20]}"
        )
    return dict(grouped)


def analyze_case(
    phase14: Path,
    variant: str,
    image: dict[str, Any],
    annotations: list[dict[str, Any]],
    categories: dict[int, dict[str, Any]],
    proposal_by_index: dict[int, dict[str, Any]],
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
    if not (len(queries) == len(masks) == len(points) == len(scores)):
        raise RuntimeError(f"Count mismatch: {variant}/{image_id}")
    query_points = np.asarray([[q["x"], q["y"]] for q in queries], dtype=np.float32)
    if float(np.max(np.abs(query_points - points))) >= 1e-4:
        raise RuntimeError(f"Query/point order mismatch: {variant}/{image_id}")

    kept_indices = set(proposal_by_index)
    for index, proposal in proposal_by_index.items():
        if not 0 <= index < len(masks):
            raise RuntimeError(f"Kept index out of bounds: {variant}/{image_id}/{index}")
        if int(proposal.get("query_index", index)) != index:
            raise RuntimeError(f"Qwen query index mismatch: {variant}/{image_id}/{index}")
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
        raise RuntimeError(f"Mask shape mismatch: {variant}/{image_id}")
    gt_rles = [ann_to_rle(ann, height, width) for ann in annotations]
    kept_array = np.asarray(sorted(kept_indices), dtype=np.int64)
    kept_rles = encode_masks(masks[kept_array])
    ious = np.asarray(
        mask_utils.iou(kept_rles, gt_rles, [0] * len(gt_rles)), dtype=np.float64
    )

    rows: list[dict[str, Any]] = []
    for gt_offset, annotation in enumerate(annotations):
        category_id = int(annotation["category_id"])
        category = categories[category_id]
        gt_ious = ious[:, gt_offset]
        area = float(annotation.get("area", mask_utils.area(gt_rles[gt_offset])))

        for threshold in THRESHOLDS:
            good_local = np.flatnonzero(gt_ious >= threshold)
            good_global = [int(kept_array[index]) for index in good_local]
            candidate_hits: list[dict[str, Any]] = []
            for local_index, mask_index in zip(good_local.tolist(), good_global):
                proposal = proposal_by_index[mask_index]
                for candidate in proposal["top4_candidates"]:
                    if int(candidate["category_id"]) == category_id:
                        candidate_hits.append(
                            {
                                **candidate,
                                "mask_index": mask_index,
                                "iou": float(gt_ious[local_index]),
                            }
                        )

            representative = None
            first_rank = None
            if not good_global:
                status = "mask_unreachable"
            elif not candidate_hits:
                status = "mapping_miss_top4"
            else:
                first_rank = min(int(hit["rank"]) for hit in candidate_hits)
                same_rank = [hit for hit in candidate_hits if hit["rank"] == first_rank]
                representative = max(
                    same_rank,
                    key=lambda hit: (float(hit["score"]), float(hit["iou"]), -int(hit["mask_index"])),
                )
                status = f"recovered_rank_{first_rank}"

            provenance = {
                "source": None,
                "source_stage": None,
                "stage_or_source": None,
                "region_id": None,
                "jitter_role": None,
                "quality": None,
            }
            proposal = None
            if representative is not None:
                mask_index = int(representative["mask_index"])
                provenance = query_provenance(queries[mask_index])
                proposal = proposal_by_index[mask_index]

            row = {
                "variant": variant,
                "image_id": image_id,
                "ann_id": int(annotation["id"]),
                "category_id": category_id,
                "category_name": category.get("name"),
                "gt_area": area,
                "size_bucket": size_bucket(area),
                "iou_threshold": threshold,
                "status": status,
                "good_kept_mask_count": len(good_global),
                "candidate_hit_count": len(candidate_hits),
                "first_recovery_rank": first_rank,
                "hit_at_1": first_rank is not None and first_rank <= 1,
                "hit_at_2": first_rank is not None and first_rank <= 2,
                "hit_at_3": first_rank is not None and first_rank <= 3,
                "hit_at_4": first_rank is not None and first_rank <= 4,
                "representative_mask_index": (
                    int(representative["mask_index"]) if representative else None
                ),
                "representative_iou": (
                    float(representative["iou"]) if representative else None
                ),
                "representative_fused_score": (
                    float(representative["score"]) if representative else None
                ),
                "representative_sam_score": (
                    float(proposal.get("sam_score"))
                    if proposal is not None and proposal.get("sam_score") is not None
                    else None
                ),
                "representative_vlm_label": (
                    proposal.get("vlm_label") if proposal is not None else None
                ),
                "representative_vlm_score": (
                    float(proposal.get("vlm_score"))
                    if proposal is not None and proposal.get("vlm_score") is not None
                    else None
                ),
                **{f"representative_{key}": value for key, value in provenance.items()},
            }
            rows.append(row)
    return rows


def grouped_rows(rows: list[dict[str, Any]]):
    for include_size in (False, True):
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            key = (
                row["variant"],
                row["iou_threshold"],
                row["size_bucket"] if include_size else "all",
            )
            groups[key].append(row)
        yield from sorted(groups.items())


def summarize_status(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for (variant, threshold, size), group in grouped_rows(rows):
        counts = Counter(row["status"] for row in group)
        for status, count in sorted(counts.items()):
            output.append(
                {
                    "variant": variant,
                    "iou_threshold": threshold,
                    "size_bucket": size,
                    "status": status,
                    "count": count,
                    "total_gt": len(group),
                    "rate": count / len(group),
                }
            )
    return output


def summarize_cumulative(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for (variant, threshold, size), group in grouped_rows(rows):
        total = len(group)
        reachable = sum(row["status"] != "mask_unreachable" for row in group)
        mapped = sum(row["first_recovery_rank"] is not None for row in group)
        for rank in range(1, TOP_N + 1):
            cumulative = sum(
                row["first_recovery_rank"] is not None
                and int(row["first_recovery_rank"]) <= rank
                for row in group
            )
            incremental = sum(row["first_recovery_rank"] == rank for row in group)
            output.append(
                {
                    "variant": variant,
                    "iou_threshold": threshold,
                    "size_bucket": size,
                    "category_top_n": rank,
                    "total_gt": total,
                    "mask_reachable_count": reachable,
                    "mask_reachable_rate": reachable / total,
                    "mapping_top4_hit_count": mapped,
                    "mapping_top4_hit_rate": mapped / total,
                    "cumulative_hit_count": cumulative,
                    "cumulative_hit_rate": cumulative / total,
                    "incremental_recovered_count": incremental,
                    "incremental_recovered_rate": incremental / total,
                }
            )
    return output


def summarize_source_stage(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    recovered = [row for row in rows if row["first_recovery_rank"] is not None]
    output = []
    for include_size in (False, True):
        groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        denominators = Counter()
        for row in recovered:
            size = row["size_bucket"] if include_size else "all"
            base = (row["variant"], row["iou_threshold"], size, row["first_recovery_rank"])
            stage = row["representative_stage_or_source"] or "none"
            groups[(*base, stage)].append(row)
            denominators[base] += 1
        for key, group in sorted(groups.items()):
            variant, threshold, size, rank, stage = key
            output.append(
                {
                    "variant": variant,
                    "iou_threshold": threshold,
                    "size_bucket": size,
                    "first_recovery_rank": rank,
                    "stage_or_source": stage,
                    "count": len(group),
                    "rank_total": denominators[(variant, threshold, size, rank)],
                    "within_rank_rate": len(group)
                    / denominators[(variant, threshold, size, rank)],
                }
            )
    return output


def paired_summary(rows: list[dict[str, Any]], variants: list[str]) -> list[dict[str, Any]]:
    lookup = {
        (row["variant"], row["image_id"], row["ann_id"], row["iou_threshold"]): row
        for row in rows
    }
    output = []
    for comparator in variants:
        if comparator == RAW:
            continue
        for threshold in THRESHOLDS:
            raw_rows = [
                row
                for row in rows
                if row["variant"] == RAW and row["iou_threshold"] == threshold
            ]
            for size in ("all", "small", "medium", "large"):
                subset = raw_rows if size == "all" else [r for r in raw_rows if r["size_bucket"] == size]
                if not subset:
                    continue
                for rank in range(1, TOP_N + 1):
                    counts = Counter()
                    for raw in subset:
                        other = lookup[(comparator, raw["image_id"], raw["ann_id"], threshold)]
                        raw_hit = bool(raw[f"hit_at_{rank}"])
                        other_hit = bool(other[f"hit_at_{rank}"])
                        outcome = (
                            "shared_hit" if raw_hit and other_hit
                            else "raw_only" if raw_hit
                            else "comparator_only" if other_hit
                            else "shared_miss"
                        )
                        counts[outcome] += 1
                    for outcome in ("shared_hit", "raw_only", "comparator_only", "shared_miss"):
                        output.append(
                            {
                                "comparator": comparator,
                                "iou_threshold": threshold,
                                "size_bucket": size,
                                "category_top_n": rank,
                                "outcome": outcome,
                                "count": counts[outcome],
                                "total_gt": len(subset),
                                "rate": counts[outcome] / len(subset),
                            }
                        )
    return output


def main() -> None:
    args = parse_args()
    detected14, detected17 = detect_paths()
    phase14 = (args.phase14_run_dir or detected14).resolve()
    phase17 = (args.phase17_root or detected17).resolve()
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else Path(__file__).resolve().parent
        / "SAM evaluation/phase21_category_topn_curve/rank_attribution_389img_v1"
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
            raise RuntimeError(f"Unknown requested image IDs: {sorted(requested-all_image_ids)}")
        image_ids = [image_id for image_id in image_ids if image_id in requested]
    if args.max_images is not None:
        image_ids = image_ids[: args.max_images]
    if not image_ids:
        raise RuntimeError("No images selected.")

    config = {
        "analysis": "phase21b_category_rank_attribution_v1",
        "phase14_run_dir": str(phase14),
        "phase17_root": str(phase17),
        "variants": list(args.variants),
        "image_ids": image_ids,
        "iou_thresholds": list(THRESHOLDS),
        "category_top_n": TOP_N,
        "representative_rule": "minimum correct rank, then maximum fused score, then maximum IoU",
    }
    config_path = output / "run_config.json"
    case_path = output / "phase21b_case_results.jsonl"
    if config_path.exists():
        if load_json(config_path) != config:
            raise RuntimeError("Existing Phase 21B output configuration differs.")
        if not args.resume:
            raise RuntimeError(f"Output exists; use --resume or another output: {output}")
    else:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    completed: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if case_path.exists():
        for line_number, line in enumerate(case_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = (str(record["variant"]), int(record["image_id"]))
            if key in completed:
                raise RuntimeError(f"Duplicate case at line {line_number}: {key}")
            completed[key] = record["rows"]

    export_summary = load_json(
        phase14 / "seher_proposal_export/phase14_400img_core5_proposals_seher_style.summary.json"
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
                if key not in postprocess_lookup:
                    raise RuntimeError(f"Missing postprocess summary: {key}")
                rows = analyze_case(
                    phase14,
                    variant,
                    images[image_id],
                    annotations_by_image[image_id],
                    categories,
                    mappings[variant][image_id],
                    postprocess_lookup[key],
                )
                handle.write(json.dumps({"variant": variant, "image_id": image_id, "rows": rows}, separators=(",", ":")) + "\n")
                handle.flush()
                completed[key] = rows
                if offset % 10 == 0 or offset == len(image_ids):
                    print(f"[{variant}] {offset}/{len(image_ids)} images")

    expected_cases = {(variant, image_id) for variant in args.variants for image_id in image_ids}
    if set(completed) != expected_cases:
        raise RuntimeError(f"Incomplete cases: {sorted(expected_cases-set(completed))[:20]}")
    rows = [
        row
        for variant in args.variants
        for image_id in image_ids
        for row in completed[(variant, image_id)]
    ]
    expected_rows = sum(len(annotations_by_image[i]) for i in image_ids) * len(args.variants) * len(THRESHOLDS)
    if len(rows) != expected_rows:
        raise RuntimeError(f"Detail row mismatch: {len(rows)} != {expected_rows}")

    status_rows = summarize_status(rows)
    cumulative_rows = summarize_cumulative(rows)
    source_rows = summarize_source_stage(rows)
    paired_rows = paired_summary(rows, list(args.variants))
    write_csv(output / "phase21b_gt_rank_details.csv", rows)
    write_csv(output / "phase21b_rank_summary.csv", status_rows)
    write_csv(output / "phase21b_cumulative_recovery.csv", cumulative_rows)
    write_csv(output / "phase21b_rank_by_size.csv", [r for r in cumulative_rows if r["size_bucket"] != "all"])
    write_csv(output / "phase21b_rank_by_source_stage.csv", source_rows)
    write_csv(output / "phase21b_paired_summary.csv", paired_rows)

    diagnostics = {
        **config,
        "image_count": len(image_ids),
        "gt_annotation_count": sum(len(annotations_by_image[i]) for i in image_ids),
        "detail_row_count": len(rows),
        "expected_detail_row_count": expected_rows,
        "integrity_checks": {
            "query_mask_point_score_order": "passed",
            "qwen_original_mask_index": "passed",
            "postprocess_partition_counts": "passed",
            "top4_image_bbox_order_contract": "passed",
            "top4_rows_fully_consumed": "passed",
        },
        "interpretation_note": (
            "Cumulative GT hit@N is a category-rank attribution/recall diagnostic, "
            "not official LVIS AP. AP also depends on false positives and global score ordering."
        ),
    }
    (output / "phase21b_rank_attribution.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"saved: {output}")
    print(f"detail rows: {len(rows)}")


if __name__ == "__main__":
    main()
