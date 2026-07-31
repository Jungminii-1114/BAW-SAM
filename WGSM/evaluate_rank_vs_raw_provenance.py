import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as mask_utils


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(THIS_DIR))

from config import PostprocessConfig
from postprocess import Postprocessor


RUN_DIR = (
    THIS_DIR
    / "SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_with_query_provenance_v2"
)
OUT_DIR = THIS_DIR / "SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_analysis"
ANN_PATH = ROOT / "data/annotations/lvis_v1_val.json"

RAW_VARIANT = "Hybrid-M32-raw"
RANK_VARIANT = "Hybrid-M32-rank_percentile"

IMAGE_STEMS = [
    # rank_percentile wins over raw in Phase 7
    "000000005037",
    "000000001268",
    "000000003553",
    "000000004795",
    # rank_percentile losses against raw in Phase 7
    "000000001584",
    "000000002157",
    "000000002006",
    "000000000139",
]

IOU_THRESHOLDS = [0.50, 0.75]


def decode_lvis_ann(ann: dict[str, Any], h: int, w: int) -> np.ndarray:
    seg = ann["segmentation"]

    if isinstance(seg, list):
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg.get("counts"), list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg

    return mask_utils.decode(rle).astype(bool)


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / union) if union > 0 else 0.0


def size_bucket(area: float) -> str:
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_lvis_gt(lvis: dict[str, Any], image_id: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image = next(img for img in lvis["images"] if img["id"] == image_id)
    anns = [ann for ann in lvis["annotations"] if ann["image_id"] == image_id]
    h, w = int(image["height"]), int(image["width"])

    gt_items = []
    for gt_index, ann in enumerate(anns):
        area = float(ann.get("area", 0.0))
        mask = decode_lvis_ann(ann, h, w)
        gt_items.append(
            {
                "gt_index": gt_index,
                "ann_id": ann.get("id"),
                "category_id": ann.get("category_id"),
                "area": area,
                "size_bucket": size_bucket(area),
                "bbox": ann.get("bbox"),
                "mask": mask,
            }
        )

    return image, gt_items


def validate_query_point_alignment(
    final_queries: list[dict[str, Any]],
    points: np.ndarray,
) -> dict[str, Any]:
    if len(final_queries) != int(points.shape[0]):
        return {
            "ok": False,
            "reason": "query_count_mismatch",
            "query_count": len(final_queries),
            "point_count": int(points.shape[0]),
            "max_abs_diff": None,
        }

    query_points = np.array([[q["x"], q["y"]] for q in final_queries], dtype=np.float32)
    diff = np.abs(query_points - points.astype(np.float32))
    max_abs_diff = float(diff.max()) if diff.size else 0.0
    return {
        "ok": bool(max_abs_diff < 1e-4),
        "reason": "ok" if max_abs_diff < 1e-4 else "coordinate_mismatch",
        "query_count": len(final_queries),
        "point_count": int(points.shape[0]),
        "max_abs_diff": max_abs_diff,
    }


def query_provenance(query: dict[str, Any] | None) -> dict[str, Any]:
    if query is None:
        return {
            "query_index": None,
            "x": None,
            "y": None,
            "source": None,
            "source_stage": None,
            "stage_or_source": None,
            "region_id": None,
            "quality": None,
            "is_jitter_seed": None,
            "jitter_role": "none",
            "stage_pool_size": None,
        }

    metadata = query.get("metadata") or {}
    jitter = metadata.get("jitter") or {}
    is_seed = jitter.get("is_seed")
    if is_seed is True:
        jitter_role = "jit_seed"
    elif is_seed is False:
        jitter_role = "jit_copy"
    else:
        jitter_role = "none"

    source = query.get("source")
    source_stage = query.get("source_stage")

    return {
        "query_index": query.get("query_index"),
        "x": query.get("x"),
        "y": query.get("y"),
        "source": source,
        "source_stage": source_stage,
        "stage_or_source": source_stage or source,
        "region_id": query.get("region_id"),
        "quality": query.get("quality"),
        "is_jitter_seed": is_seed,
        "jitter_role": jitter_role,
        "stage_pool_size": metadata.get("stage_pool_size"),
    }


def load_variant_case(
    variant: str,
    image_stem: str,
    postprocessor: Postprocessor,
) -> dict[str, Any]:
    case_dir = RUN_DIR / variant / image_stem
    mask_path = case_dir / "masks.npz"
    report_path = case_dir / "smoke_report.json"

    data = np.load(mask_path)
    masks = data["masks"]
    scores = data["scores"]
    points = data["points"]

    report = load_json(report_path)
    final_queries = report.get("final_queries")
    if final_queries is None:
        raise KeyError(f"{report_path} does not contain final_queries")

    alignment = validate_query_point_alignment(final_queries, points)
    if not alignment["ok"]:
        raise ValueError(f"Query/point alignment failed for {variant}/{image_stem}: {alignment}")

    post = postprocessor.apply(masks, scores, masks.shape[1:])

    return {
        "variant": variant,
        "image_stem": image_stem,
        "masks": masks,
        "scores": scores,
        "points": points,
        "post": post,
        "post_masks": post.masks,
        "kept_indices": post.kept_indices.astype(int),
        "final_queries": final_queries,
        "alignment": alignment,
        "smoke_report": report,
        "postprocess_diagnostics": asdict(post.diagnostics),
    }


def best_predictions_for_gt(
    pred_masks: np.ndarray,
    kept_indices: np.ndarray,
    final_queries: list[dict[str, Any]],
    gt_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    best_rows = []

    for gt in gt_items:
        best_iou = 0.0
        best_post_idx = None
        best_query_idx = None

        for post_idx, pred_mask in enumerate(pred_masks):
            iou = mask_iou(pred_mask, gt["mask"])
            if iou > best_iou:
                best_iou = iou
                best_post_idx = int(post_idx)
                best_query_idx = int(kept_indices[post_idx])

        query = final_queries[best_query_idx] if best_query_idx is not None else None
        best_rows.append(
            {
                "gt_index": gt["gt_index"],
                "ann_id": gt["ann_id"],
                "category_id": gt["category_id"],
                "gt_area": gt["area"],
                "gt_size_bucket": gt["size_bucket"],
                "best_iou": best_iou,
                "best_postprocess_index": best_post_idx,
                "best_query_index": best_query_idx,
                "query": query,
                "query_provenance": query_provenance(query),
            }
        )

    return best_rows


def flatten_provenance_row(prefix: str, best: dict[str, Any] | None) -> dict[str, Any]:
    if best is None:
        prov = query_provenance(None)
        return {
            f"{prefix}_best_iou": None,
            f"{prefix}_postprocess_index": None,
            f"{prefix}_query_index": None,
            **{f"{prefix}_{k}": v for k, v in prov.items()},
        }

    prov = best["query_provenance"]
    return {
        f"{prefix}_best_iou": best["best_iou"],
        f"{prefix}_postprocess_index": best["best_postprocess_index"],
        f"{prefix}_query_index": best["best_query_index"],
        **{f"{prefix}_{k}": v for k, v in prov.items()},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lvis = load_json(ANN_PATH)
    pp = Postprocessor(PostprocessConfig())

    gt_hit_summary_rows = []
    provenance_rows = []
    stage_summary_counts: dict[tuple[Any, ...], int] = {}
    details = []

    for image_stem in IMAGE_STEMS:
        image_id = int(image_stem)
        image_meta, gt_items = load_lvis_gt(lvis, image_id)

        raw_case = load_variant_case(RAW_VARIANT, image_stem, pp)
        rank_case = load_variant_case(RANK_VARIANT, image_stem, pp)

        raw_best = best_predictions_for_gt(
            raw_case["post_masks"],
            raw_case["kept_indices"],
            raw_case["final_queries"],
            gt_items,
        )
        rank_best = best_predictions_for_gt(
            rank_case["post_masks"],
            rank_case["kept_indices"],
            rank_case["final_queries"],
            gt_items,
        )

        raw_by_gt = {row["gt_index"]: row for row in raw_best}
        rank_by_gt = {row["gt_index"]: row for row in rank_best}

        for threshold in IOU_THRESHOLDS:
            raw_hits = {row["gt_index"] for row in raw_best if row["best_iou"] >= threshold}
            rank_hits = {row["gt_index"] for row in rank_best if row["best_iou"] >= threshold}
            all_gt = {gt["gt_index"] for gt in gt_items}

            rank_only = rank_hits - raw_hits
            raw_only = raw_hits - rank_hits
            shared = raw_hits & rank_hits
            both_missed = all_gt - (raw_hits | rank_hits)

            gt_hit_summary_rows.append(
                {
                    "image_id": image_id,
                    "image_stem": image_stem,
                    "threshold": threshold,
                    "gt_count": len(gt_items),
                    "raw_pred_after": int(raw_case["post_masks"].shape[0]),
                    "rank_pred_after": int(rank_case["post_masks"].shape[0]),
                    "raw_hit_count": len(raw_hits),
                    "rank_hit_count": len(rank_hits),
                    "rank_only_count": len(rank_only),
                    "raw_only_count": len(raw_only),
                    "shared_count": len(shared),
                    "both_missed_count": len(both_missed),
                    "raw_recall": len(raw_hits) / len(gt_items) if gt_items else 0.0,
                    "rank_recall": len(rank_hits) / len(gt_items) if gt_items else 0.0,
                }
            )

            hit_groups = [
                ("rank_only", RANK_VARIANT, rank_only, rank_by_gt),
                ("raw_only", RAW_VARIANT, raw_only, raw_by_gt),
                ("shared_rank_query", RANK_VARIANT, shared, rank_by_gt),
                ("shared_raw_query", RAW_VARIANT, shared, raw_by_gt),
            ]

            for hit_type, variant, gt_indices, best_by_gt in hit_groups:
                for gt_index in sorted(gt_indices):
                    best = best_by_gt[gt_index]
                    gt = gt_items[gt_index]
                    prov = best["query_provenance"]
                    row = {
                        "image_id": image_id,
                        "image_stem": image_stem,
                        "threshold": threshold,
                        "hit_type": hit_type,
                        "variant": variant,
                        "gt_index": gt_index,
                        "ann_id": gt["ann_id"],
                        "category_id": gt["category_id"],
                        "gt_area": gt["area"],
                        "gt_size_bucket": gt["size_bucket"],
                        "best_iou": best["best_iou"],
                        "best_postprocess_index": best["best_postprocess_index"],
                        "best_query_index": best["best_query_index"],
                        **prov,
                    }
                    provenance_rows.append(row)

                    key = (
                        threshold,
                        hit_type,
                        variant,
                        prov["source"],
                        prov["stage_or_source"],
                        prov["jitter_role"],
                        gt["size_bucket"],
                    )
                    stage_summary_counts[key] = stage_summary_counts.get(key, 0) + 1

            # Detailed raw/rank comparison per GT, useful for debugging.
            for gt_index in sorted(all_gt):
                gt = gt_items[gt_index]
                raw_row = raw_by_gt[gt_index]
                rank_row = rank_by_gt[gt_index]
                details.append(
                    {
                        "image_id": image_id,
                        "image_stem": image_stem,
                        "threshold": threshold,
                        "gt_index": gt_index,
                        "ann_id": gt["ann_id"],
                        "category_id": gt["category_id"],
                        "gt_area": gt["area"],
                        "gt_size_bucket": gt["size_bucket"],
                        "raw_hit": raw_row["best_iou"] >= threshold,
                        "rank_hit": rank_row["best_iou"] >= threshold,
                        "hit_relation": (
                            "shared"
                            if raw_row["best_iou"] >= threshold and rank_row["best_iou"] >= threshold
                            else "raw_only"
                            if raw_row["best_iou"] >= threshold
                            else "rank_only"
                            if rank_row["best_iou"] >= threshold
                            else "both_missed"
                        ),
                        **flatten_provenance_row("raw", raw_row),
                        **flatten_provenance_row("rank", rank_row),
                    }
                )

    stage_summary_rows = []
    for (
        threshold,
        hit_type,
        variant,
        source,
        stage_or_source,
        jitter_role,
        gt_size_bucket,
    ), count in sorted(stage_summary_counts.items()):
        stage_summary_rows.append(
            {
                "threshold": threshold,
                "hit_type": hit_type,
                "variant": variant,
                "source": source,
                "stage_or_source": stage_or_source,
                "jitter_role": jitter_role,
                "gt_size_bucket": gt_size_bucket,
                "count": count,
            }
        )

    write_csv(OUT_DIR / "rank_vs_raw_gt_hit_summary.csv", gt_hit_summary_rows)
    write_csv(OUT_DIR / "rank_vs_raw_hit_provenance.csv", provenance_rows)
    write_csv(OUT_DIR / "rank_vs_raw_hit_provenance_summary_by_stage.csv", stage_summary_rows)

    with (OUT_DIR / "rank_vs_raw_hit_details.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    print("saved:", OUT_DIR / "rank_vs_raw_gt_hit_summary.csv")
    print("saved:", OUT_DIR / "rank_vs_raw_hit_provenance.csv")
    print("saved:", OUT_DIR / "rank_vs_raw_hit_provenance_summary_by_stage.csv")
    print("saved:", OUT_DIR / "rank_vs_raw_hit_details.json")

    print("\nGT hit summary:")
    for row in gt_hit_summary_rows:
        if row["threshold"] == 0.50:
            print(
                row["image_stem"],
                "gt=",
                row["gt_count"],
                "raw/rank=",
                f"{row['raw_hit_count']}/{row['rank_hit_count']}",
                "rank_only=",
                row["rank_only_count"],
                "raw_only=",
                row["raw_only_count"],
                "shared=",
                row["shared_count"],
                "missed=",
                row["both_missed_count"],
            )

    print("\nStage summary @0.50:")
    for row in stage_summary_rows:
        if row["threshold"] == 0.50 and row["hit_type"] in {"rank_only", "raw_only"}:
            print(
                row["hit_type"],
                row["variant"],
                row["stage_or_source"],
                row["jitter_role"],
                row["gt_size_bucket"],
                row["count"],
            )


if __name__ == "__main__":
    main()
