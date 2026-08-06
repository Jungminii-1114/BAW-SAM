#!/usr/bin/env python3
"""
Evaluate open-ended label correctness for VLM-labeled SAM proposals.

This script answers a different question from class-agnostic proposal recall.

Previous proposal-stage metrics asked:

    Does any predicted SAM mask cover each LVIS GT object?

This script asks:

    For each VLM-labeled proposal, which LVIS GT object does its mask best
    overlap, and does the normalized VLM label match that GT category?

Inputs
------
1. A normalized VLM output JSON from normalize_vlm_labels.py.
   Each prediction/annotation should contain at least:

       image_id
       variant
       original_mask_index
       normalized_label
       label_status
       lvis_category_id
       source/source_stage/query provenance

2. The SAM run directory containing:

       <run-dir>/<variant>/<image_stem>/masks.npz

3. LVIS val annotations:

       data/annotations/lvis_v1_val.json

Outputs
-------
  - openended_label_correctness_by_proposal.csv
  - openended_label_correctness_summary.json
  - openended_label_correctness_by_status.csv
  - openended_label_correctness_by_source_stage.csv
  - openended_label_correctness_by_threshold.csv
  - openended_label_correctness_details.json
  - openended_label_correctness_skipped.json

Important interpretation
------------------------
Correctness is measured only against the best-IoU LVIS GT mask for each
proposal.  If max_iou < threshold, the proposal is considered unmatched at that
threshold even if its label is plausible for something in the image.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as mask_utils


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
DEFAULT_ANN = ROOT / "data" / "annotations" / "lvis_v1_val.json"
DEFAULT_VLM_JSON = (
    THIS_DIR
    / "SAM evaluation/phase15_openended_smoke/label_normalization/"
    / "phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix_phase15e_audit/"
    / "phase15_raw_u075_50img_top5_qwen_redbox_smoke_provenancefix_normalized.json"
)


EVALUABLE_STATUSES = {"valid_lvis", "synonym_mapped"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate VLM normalized label correctness against LVIS GT masks."
    )
    parser.add_argument(
        "--vlm-json",
        default=str(DEFAULT_VLM_JSON),
        help="Normalized VLM JSON produced by normalize_vlm_labels.py.",
    )
    parser.add_argument(
        "--ann",
        default=str(DEFAULT_ANN),
        help="LVIS annotation JSON path.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help=(
            "Optional run directory containing <variant>/<image_stem>/masks.npz. "
            "If omitted, each record's run_dir field is used."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory. Default: <vlm-json parent>/openended_label_correctness"
        ),
    )
    parser.add_argument(
        "--iou-thresholds",
        default="0.50,0.75",
        help="Comma-separated IoU thresholds for match/correctness summaries.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional debug limit on number of VLM records.",
    )
    return parser.parse_args()


def resolve_path(path_like: str | Path, base: Path = Path.cwd()) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def parse_thresholds(text: str) -> list[float]:
    thresholds = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = float(chunk)
        if value < 0 or value > 1:
            raise ValueError(f"IoU threshold must be in [0,1], got {value}")
        thresholds.append(value)
    if not thresholds:
        raise ValueError("At least one IoU threshold is required.")
    return sorted(thresholds)


def load_vlm_records(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "predictions" in data:
        return data, list(data["predictions"]), "predictions"
    if "annotations" in data:
        return data, list(data["annotations"]), "annotations"
    raise KeyError("VLM JSON must contain either predictions or annotations.")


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


def source_stage_bucket(record: dict[str, Any]) -> str:
    stage = record.get("source_stage")
    if stage in {"H1", "H2", "H3"}:
        return str(stage)
    source = record.get("source")
    if source:
        return str(source)
    return "none"


def is_evaluable(record: dict[str, Any]) -> bool:
    return (
        record.get("label_status") in EVALUABLE_STATUSES
        and record.get("lvis_category_id") is not None
    )


def category_synonyms_text(cat: dict[str, Any] | None) -> str:
    if not cat:
        return ""
    return "|".join(str(s) for s in cat.get("synonyms", []))


class MaskCache:
    def __init__(self, run_dir_override: Path | None):
        self.run_dir_override = run_dir_override
        self.cache: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray, Path]] = {}

    def mask_path_for(self, record: dict[str, Any]) -> Path:
        variant = record["variant"]
        image_id = int(record["image_id"])
        image_stem = f"{image_id:012d}"

        if self.run_dir_override is not None:
            run_dir = self.run_dir_override
        else:
            run_dir_value = record.get("run_dir")
            if not run_dir_value:
                raise KeyError(
                    f"Record id={record.get('id')} lacks run_dir; pass --run-dir explicitly."
                )
            run_dir = Path(run_dir_value)
            if not run_dir.is_absolute():
                run_dir = resolve_path(run_dir)

        return run_dir / variant / image_stem / "masks.npz"

    def load(self, record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Path]:
        variant = str(record["variant"])
        image_id = int(record["image_id"])
        run_dir_key = str(self.run_dir_override or record.get("run_dir", ""))
        key = (variant, image_id, run_dir_key)
        if key not in self.cache:
            mask_path = self.mask_path_for(record)
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing masks.npz: {mask_path}")
            data = np.load(mask_path)
            self.cache[key] = (data["masks"].astype(bool), data["scores"], mask_path)
        return self.cache[key]


class GtCache:
    def __init__(self, lvis: dict[str, Any]):
        self.images_by_id = {int(img["id"]): img for img in lvis.get("images", [])}
        self.anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in lvis.get("annotations", []):
            self.anns_by_image[int(ann["image_id"])].append(ann)
        self.categories_by_id = {int(cat["id"]): cat for cat in lvis.get("categories", [])}
        self.cache: dict[int, list[dict[str, Any]]] = {}

    def load(self, image_id: int) -> list[dict[str, Any]]:
        if image_id not in self.cache:
            if image_id not in self.images_by_id:
                raise KeyError(f"image_id {image_id} is not in LVIS images.")
            img = self.images_by_id[image_id]
            h, w = int(img["height"]), int(img["width"])
            gt_items = []
            for local_idx, ann in enumerate(self.anns_by_image.get(image_id, [])):
                category_id = int(ann["category_id"])
                cat = self.categories_by_id.get(category_id, {})
                mask = decode_lvis_ann(ann, h, w)
                gt_items.append(
                    {
                        "local_gt_index": local_idx,
                        "ann_id": ann.get("id"),
                        "category_id": category_id,
                        "category_name": cat.get("name", ""),
                        "category_synonyms": cat.get("synonyms", []),
                        "area": ann.get("area"),
                        "decoded_area": int(mask.sum()),
                        "bbox": ann.get("bbox"),
                        "mask": mask,
                    }
                )
            self.cache[image_id] = gt_items
        return self.cache[image_id]


def best_gt_match(pred_mask: np.ndarray, gt_items: list[dict[str, Any]]) -> dict[str, Any]:
    if not gt_items:
        return {
            "best_iou": 0.0,
            "best_gt_local_index": None,
            "best_gt_ann_id": None,
            "best_gt_category_id": None,
            "best_gt_category_name": None,
            "best_gt_category_synonyms": "",
            "best_gt_area": None,
            "best_gt_decoded_area": None,
        }

    best = None
    best_iou = -1.0
    for gt in gt_items:
        iou = mask_iou(pred_mask, gt["mask"])
        if iou > best_iou:
            best_iou = iou
            best = gt

    assert best is not None
    return {
        "best_iou": float(best_iou),
        "best_gt_local_index": best["local_gt_index"],
        "best_gt_ann_id": best["ann_id"],
        "best_gt_category_id": best["category_id"],
        "best_gt_category_name": best["category_name"],
        "best_gt_category_synonyms": category_synonyms_text(best),
        "best_gt_area": best["area"],
        "best_gt_decoded_area": best["decoded_area"],
    }


def build_base_row(
    record: dict[str, Any],
    match: dict[str, Any],
    *,
    mask_path: Path,
    mask_count: int,
    mask_score: float | None,
) -> dict[str, Any]:
    predicted_category_id = record.get("lvis_category_id")
    try:
        predicted_category_id_int = int(predicted_category_id) if predicted_category_id else None
    except (TypeError, ValueError):
        predicted_category_id_int = None

    best_gt_category_id = match.get("best_gt_category_id")
    label_category_correct = (
        predicted_category_id_int is not None
        and best_gt_category_id is not None
        and int(predicted_category_id_int) == int(best_gt_category_id)
    )

    return {
        "id": record.get("id"),
        "image_id": int(record["image_id"]),
        "variant": record.get("variant"),
        "source": record.get("source"),
        "source_stage": record.get("source_stage"),
        "source_stage_bucket": source_stage_bucket(record),
        "region_id": record.get("region_id"),
        "proposal_index": record.get("proposal_index"),
        "original_mask_index": record.get("original_mask_index"),
        "query_index": record.get("query_index"),
        "sam_score": record.get("sam_score", record.get("score")),
        "mask_score_from_npz": mask_score,
        "vlm_label": record.get("vlm_label"),
        "vlm_score": record.get("vlm_score"),
        "normalized_label": record.get("normalized_label"),
        "label_status": record.get("label_status"),
        "normalization_reason": record.get("normalization_reason"),
        "pred_lvis_category_id": predicted_category_id_int,
        "is_evaluable_label": int(is_evaluable(record)),
        "best_iou": match["best_iou"],
        "best_gt_local_index": match["best_gt_local_index"],
        "best_gt_ann_id": match["best_gt_ann_id"],
        "best_gt_category_id": match["best_gt_category_id"],
        "best_gt_category_name": match["best_gt_category_name"],
        "best_gt_category_synonyms": match["best_gt_category_synonyms"],
        "best_gt_area": match["best_gt_area"],
        "best_gt_decoded_area": match["best_gt_decoded_area"],
        "label_category_correct": int(label_category_correct),
        "mask_count_in_npz": mask_count,
        "mask_path": str(mask_path),
        "bbox": json.dumps(record.get("bbox"), ensure_ascii=False),
    }


def summarize_rows(rows: list[dict[str, Any]], thresholds: list[float]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "proposal_count": len(rows),
        "evaluable_label_count": sum(int(r["is_evaluable_label"]) for r in rows),
        "label_status_counts": dict(Counter(r["label_status"] for r in rows)),
        "source_stage_bucket_counts": dict(Counter(r["source_stage_bucket"] for r in rows)),
    }
    summary["evaluable_label_rate"] = (
        summary["evaluable_label_count"] / summary["proposal_count"]
        if summary["proposal_count"]
        else 0.0
    )

    threshold_summaries = {}
    for threshold in thresholds:
        key = f"{threshold:.2f}"
        matched = [r for r in rows if float(r["best_iou"]) >= threshold]
        matched_evaluable = [r for r in matched if int(r["is_evaluable_label"])]
        correct = [r for r in matched if int(r["label_category_correct"])]
        correct_evaluable = [r for r in matched_evaluable if int(r["label_category_correct"])]

        threshold_summaries[key] = {
            "matched_proposal_count": len(matched),
            "matched_proposal_rate": len(matched) / len(rows) if rows else 0.0,
            "matched_evaluable_count": len(matched_evaluable),
            "correct_label_count": len(correct),
            "correct_label_rate_over_all": len(correct) / len(rows) if rows else 0.0,
            "accuracy_among_matched": len(correct) / len(matched) if matched else 0.0,
            "accuracy_among_matched_evaluable": (
                len(correct_evaluable) / len(matched_evaluable) if matched_evaluable else 0.0
            ),
        }
    summary["thresholds"] = threshold_summaries
    return summary


def group_summary_rows(
    rows: list[dict[str, Any]],
    thresholds: list[float],
    group_key: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(group_key))].append(row)

    out = []
    for group_value, group_rows in sorted(grouped.items()):
        base = {
            group_key: group_value,
            "proposal_count": len(group_rows),
            "evaluable_label_count": sum(int(r["is_evaluable_label"]) for r in group_rows),
        }
        base["evaluable_label_rate"] = (
            base["evaluable_label_count"] / base["proposal_count"]
            if base["proposal_count"]
            else 0.0
        )
        for threshold in thresholds:
            suffix = f"{threshold:.2f}"
            matched = [r for r in group_rows if float(r["best_iou"]) >= threshold]
            matched_evaluable = [r for r in matched if int(r["is_evaluable_label"])]
            correct = [r for r in matched if int(r["label_category_correct"])]
            correct_evaluable = [r for r in matched_evaluable if int(r["label_category_correct"])]
            base[f"matched_count_iou_{suffix}"] = len(matched)
            base[f"matched_rate_iou_{suffix}"] = (
                len(matched) / len(group_rows) if group_rows else 0.0
            )
            base[f"correct_count_iou_{suffix}"] = len(correct)
            base[f"accuracy_among_matched_iou_{suffix}"] = (
                len(correct) / len(matched) if matched else 0.0
            )
            base[f"accuracy_among_matched_evaluable_iou_{suffix}"] = (
                len(correct_evaluable) / len(matched_evaluable)
                if matched_evaluable
                else 0.0
            )
        out.append(base)
    return out


def threshold_rows(rows: list[dict[str, Any]], thresholds: list[float]) -> list[dict[str, Any]]:
    out = []
    for threshold in thresholds:
        matched = [r for r in rows if float(r["best_iou"]) >= threshold]
        matched_evaluable = [r for r in matched if int(r["is_evaluable_label"])]
        correct = [r for r in matched if int(r["label_category_correct"])]
        correct_evaluable = [r for r in matched_evaluable if int(r["label_category_correct"])]
        out.append(
            {
                "iou_threshold": threshold,
                "proposal_count": len(rows),
                "evaluable_label_count": sum(int(r["is_evaluable_label"]) for r in rows),
                "matched_proposal_count": len(matched),
                "matched_proposal_rate": len(matched) / len(rows) if rows else 0.0,
                "matched_evaluable_count": len(matched_evaluable),
                "correct_label_count": len(correct),
                "correct_label_rate_over_all": len(correct) / len(rows) if rows else 0.0,
                "accuracy_among_matched": len(correct) / len(matched) if matched else 0.0,
                "accuracy_among_matched_evaluable": (
                    len(correct_evaluable) / len(matched_evaluable)
                    if matched_evaluable
                    else 0.0
                ),
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        if fieldnames is None:
            fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    vlm_path = resolve_path(args.vlm_json)
    ann_path = resolve_path(args.ann)
    run_dir_override = resolve_path(args.run_dir) if args.run_dir else None
    thresholds = parse_thresholds(args.iou_thresholds)

    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else vlm_path.parent / "openended_label_correctness"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    vlm_data, records, record_key = load_vlm_records(vlm_path)
    if args.max_records is not None:
        records = records[: args.max_records]

    with ann_path.open("r", encoding="utf-8") as f:
        lvis = json.load(f)

    gt_cache = GtCache(lvis)
    mask_cache = MaskCache(run_dir_override)

    rows = []
    details = []
    skipped = []

    for idx, record in enumerate(records, start=1):
        try:
            image_id = int(record["image_id"])
            original_mask_index = int(record["original_mask_index"])
            masks, scores, mask_path = mask_cache.load(record)
            if original_mask_index < 0 or original_mask_index >= masks.shape[0]:
                raise IndexError(
                    f"original_mask_index {original_mask_index} out of range for {mask_path}"
                )
            pred_mask = masks[original_mask_index]
            mask_score = float(scores[original_mask_index]) if scores is not None else None

            gt_items = gt_cache.load(image_id)
            match = best_gt_match(pred_mask, gt_items)
            row = build_base_row(
                record,
                match,
                mask_path=mask_path,
                mask_count=int(masks.shape[0]),
                mask_score=mask_score,
            )
            rows.append(row)

            details.append(
                {
                    **row,
                    "all_gt_count": len(gt_items),
                    "threshold_matches": {
                        f"{threshold:.2f}": {
                            "matched": bool(row["best_iou"] >= threshold),
                            "correct": bool(
                                row["best_iou"] >= threshold
                                and row["label_category_correct"]
                            ),
                        }
                        for threshold in thresholds
                    },
                }
            )
        except Exception as exc:  # keep large runs debuggable
            skipped.append(
                {
                    "record_index": idx,
                    "id": record.get("id"),
                    "image_id": record.get("image_id"),
                    "variant": record.get("variant"),
                    "reason": repr(exc),
                }
            )

    if not rows:
        raise RuntimeError("No rows evaluated; all records were skipped.")

    summary = {
        "vlm_json": str(vlm_path),
        "record_key": record_key,
        "ann": str(ann_path),
        "run_dir_override": str(run_dir_override) if run_dir_override else None,
        "iou_thresholds": thresholds,
        "records_input": len(records),
        "records_evaluated": len(rows),
        "records_skipped": len(skipped),
        **summarize_rows(rows, thresholds),
    }

    by_threshold = threshold_rows(rows, thresholds)
    by_status = group_summary_rows(rows, thresholds, "label_status")
    by_stage = group_summary_rows(rows, thresholds, "source_stage_bucket")

    out_proposal = output_dir / "openended_label_correctness_by_proposal.csv"
    out_summary = output_dir / "openended_label_correctness_summary.json"
    out_status = output_dir / "openended_label_correctness_by_status.csv"
    out_stage = output_dir / "openended_label_correctness_by_source_stage.csv"
    out_threshold = output_dir / "openended_label_correctness_by_threshold.csv"
    out_details = output_dir / "openended_label_correctness_details.json"
    out_skipped = output_dir / "openended_label_correctness_skipped.json"

    write_csv(out_proposal, rows)
    write_csv(out_status, by_status)
    write_csv(out_stage, by_stage)
    write_csv(out_threshold, by_threshold)

    with out_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with out_details.open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    with out_skipped.open("w", encoding="utf-8") as f:
        json.dump(skipped, f, indent=2, ensure_ascii=False)

    print("vlm_json:", vlm_path)
    print("records_evaluated:", len(rows))
    print("records_skipped:", len(skipped))
    print("evaluable_label_count:", summary["evaluable_label_count"])
    print("evaluable_label_rate:", round(summary["evaluable_label_rate"], 4))
    print("\nBy threshold:")
    for row in by_threshold:
        print(
            "IoU>=",
            row["iou_threshold"],
            "matched=",
            row["matched_proposal_count"],
            "correct=",
            row["correct_label_count"],
            "acc_matched=",
            round(row["accuracy_among_matched"], 4),
            "acc_matched_eval=",
            round(row["accuracy_among_matched_evaluable"], 4),
        )
    print("\nSaved:")
    for path in [
        out_proposal,
        out_summary,
        out_status,
        out_stage,
        out_threshold,
        out_details,
        out_skipped,
    ]:
        print("saved:", path)


if __name__ == "__main__":
    main()
