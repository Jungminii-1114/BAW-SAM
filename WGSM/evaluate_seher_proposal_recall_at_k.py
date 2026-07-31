"""
Evaluate Seher-style proposal JSON with detection-style class-agnostic Recall@K / AR@K.

Input:
    A COCO-like proposal JSON exported by export_wgsm_sam_proposals_to_seher.py.

Evaluation:
    - Uses LVIS GT bboxes, class-agnostic.
    - Groups proposals by (variant, image_id).
    - Sorts proposals by score descending.
    - Keeps top K proposals for K in {10, 25, 50, 100} by default.
    - Computes GT recall at IoU thresholds 0.50:0.95.
    - Reports macro image-average and micro GT-pooled metrics.

Why bbox instead of mask?
    The Seher/SAM-OED proposal bridge currently exports COCO-like bbox proposals
    without segmentation masks. This script therefore evaluates detection-style
    bbox proposal quality. It complements the earlier mask-IoU LVIS metrics.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
DEFAULT_PROPOSALS = (
    THIS_DIR
    / "SAM evaluation/phase12_seher_proposal_export/wgsm_sam_100img_core4_proposals_seher_style.json"
)
DEFAULT_ANN = ROOT / "data/annotations/lvis_v1_val.json"
THRESHOLDS = np.arange(0.50, 0.951, 0.05)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Class-agnostic bbox proposal Recall@K/AR@K for Seher-style proposal JSON."
    )
    parser.add_argument("--proposals", default=str(DEFAULT_PROPOSALS))
    parser.add_argument("--ann", default=str(DEFAULT_ANN))
    parser.add_argument(
        "--k",
        default="10,25,50,100",
        help="Comma-separated top-K cutoffs.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to <proposal-json-parent>/proposal_recall_at_k",
    )
    return parser.parse_args()


def resolve_path(path_like):
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def size_bucket_from_area(area):
    if area < 32**2:
        return "small"
    if area < 96**2:
        return "medium"
    return "large"


def compute_best_ious(gt_boxes, proposals):
    best = []
    for gt in gt_boxes:
        if not proposals:
            best.append(0.0)
        else:
            best.append(max(iou_xywh(gt["bbox"], p["bbox"]) for p in proposals))
    return best


def metrics_from_best_ious(best_ious):
    gt_count = len(best_ious)
    if gt_count == 0:
        return {
            "gt_count": 0,
            "hit_50": 0,
            "hit_75": 0,
            "recall_50": 0.0,
            "recall_75": 0.0,
            "ar_50_95": 0.0,
            "hits_by_threshold": {f"{t:.2f}": 0 for t in THRESHOLDS},
            "max_iou_mean": 0.0,
            "max_iou_max": 0.0,
        }

    hits_by_threshold = {
        f"{t:.2f}": int(sum(iou >= t for iou in best_ious))
        for t in THRESHOLDS
    }
    recalls = [hits_by_threshold[f"{t:.2f}"] / gt_count for t in THRESHOLDS]
    return {
        "gt_count": gt_count,
        "hit_50": hits_by_threshold["0.50"],
        "hit_75": hits_by_threshold["0.75"],
        "recall_50": float(recalls[0]),
        "recall_75": float(recalls[5]),
        "ar_50_95": float(np.mean(recalls)),
        "hits_by_threshold": hits_by_threshold,
        "max_iou_mean": float(np.mean(best_ious)),
        "max_iou_max": float(np.max(best_ious)),
    }


def macro(rows, key):
    return float(sum(float(r[key]) for r in rows) / len(rows)) if rows else 0.0


def aggregate(rows, group_keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)

    out = []
    for key, rs in sorted(grouped.items()):
        gt_total = sum(int(r["gt_count"]) for r in rs)
        hit_50 = sum(int(r["hit_50"]) for r in rs)
        hit_75 = sum(int(r["hit_75"]) for r in rs)
        threshold_hits = {f"{t:.2f}": 0 for t in THRESHOLDS}
        for r in rs:
            for t in threshold_hits:
                threshold_hits[t] += int(r[f"hit_{t}"])

        if gt_total > 0:
            micro_recalls = [threshold_hits[f"{t:.2f}"] / gt_total for t in THRESHOLDS]
            recall_50_micro = hit_50 / gt_total
            recall_75_micro = hit_75 / gt_total
            ar_micro = float(np.mean(micro_recalls))
        else:
            recall_50_micro = 0.0
            recall_75_micro = 0.0
            ar_micro = 0.0

        row = {group_keys[i]: key[i] for i in range(len(group_keys))}
        row.update(
            {
                "n_images": len(rs),
                "gt_count_sum": gt_total,
                "proposal_count_mean": macro(rs, "proposal_count"),
                "recall_50_macro": macro(rs, "recall_50"),
                "recall_75_macro": macro(rs, "recall_75"),
                "ar_50_95_macro": macro(rs, "ar_50_95"),
                "recall_50_micro": recall_50_micro,
                "recall_75_micro": recall_75_micro,
                "ar_50_95_micro": ar_micro,
                "max_iou_mean_macro": macro(rs, "max_iou_mean"),
                "hit_50_sum": hit_50,
                "hit_75_sum": hit_75,
            }
        )
        out.append(row)
    return out


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    proposal_path = resolve_path(args.proposals)
    ann_path = resolve_path(args.ann)
    output_dir = resolve_path(args.output_dir) if args.output_dir else proposal_path.parent / "proposal_recall_at_k"
    output_dir.mkdir(parents=True, exist_ok=True)
    ks = [int(x) for x in args.k.split(",") if x.strip()]

    proposals = json.load(open(proposal_path, "r", encoding="utf-8"))
    lvis = json.load(open(ann_path, "r", encoding="utf-8"))

    proposal_images = {img["id"] for img in proposals["images"]}
    gt_by_image = defaultdict(list)
    for ann in lvis["annotations"]:
        image_id = ann["image_id"]
        if image_id not in proposal_images:
            continue
        bbox = [float(v) for v in ann["bbox"]]
        gt_by_image[image_id].append(
            {
                "bbox": bbox,
                "area": float(ann.get("area", bbox[2] * bbox[3])),
                "size": size_bucket_from_area(float(ann.get("area", bbox[2] * bbox[3]))),
                "category_id": ann.get("category_id"),
            }
        )

    proposals_by_variant_image = defaultdict(list)
    variants = set()
    for ann in proposals["annotations"]:
        variant = ann.get("variant", "unknown")
        variants.add(variant)
        proposals_by_variant_image[(variant, ann["image_id"])].append(ann)

    image_ids = sorted(proposal_images & set(gt_by_image.keys()))
    case_rows = []
    size_rows = []
    details = []

    for variant in sorted(variants):
        for image_id in image_ids:
            gt_all = gt_by_image[image_id]
            props_all = sorted(
                proposals_by_variant_image.get((variant, image_id), []),
                key=lambda p: float(p.get("score", 0.0)),
                reverse=True,
            )

            for k in ks:
                props_k = props_all[:k]
                best_ious = compute_best_ious(gt_all, props_k)
                metric = metrics_from_best_ious(best_ious)
                row = {
                    "variant": variant,
                    "image_id": image_id,
                    "k": k,
                    "gt_count": metric["gt_count"],
                    "proposal_count": len(props_k),
                    "hit_50": metric["hit_50"],
                    "hit_75": metric["hit_75"],
                    "recall_50": metric["recall_50"],
                    "recall_75": metric["recall_75"],
                    "ar_50_95": metric["ar_50_95"],
                    "max_iou_mean": metric["max_iou_mean"],
                    "max_iou_max": metric["max_iou_max"],
                }
                for threshold, hit_count in metric["hits_by_threshold"].items():
                    row[f"hit_{threshold}"] = hit_count
                case_rows.append(row)
                details.append({**row, "max_iou_per_gt": best_ious})

                for size in ("small", "medium", "large"):
                    gt_size = [gt for gt in gt_all if gt["size"] == size]
                    if not gt_size:
                        continue
                    best_size = compute_best_ious(gt_size, props_k)
                    metric_size = metrics_from_best_ious(best_size)
                    srow = {
                        "variant": variant,
                        "image_id": image_id,
                        "k": k,
                        "size": size,
                        "gt_count": metric_size["gt_count"],
                        "proposal_count": len(props_k),
                        "hit_50": metric_size["hit_50"],
                        "hit_75": metric_size["hit_75"],
                        "recall_50": metric_size["recall_50"],
                        "recall_75": metric_size["recall_75"],
                        "ar_50_95": metric_size["ar_50_95"],
                        "max_iou_mean": metric_size["max_iou_mean"],
                        "max_iou_max": metric_size["max_iou_max"],
                    }
                    for threshold, hit_count in metric_size["hits_by_threshold"].items():
                        srow[f"hit_{threshold}"] = hit_count
                    size_rows.append(srow)

    by_variant_k = aggregate(case_rows, ["variant", "k"])
    by_variant_k_size = aggregate(size_rows, ["variant", "k", "size"])

    out_case = output_dir / "proposal_recall_by_case_k.csv"
    out_variant = output_dir / "proposal_recall_by_variant_k.csv"
    out_case_size = output_dir / "proposal_recall_by_case_k_size.csv"
    out_variant_size = output_dir / "proposal_recall_by_variant_k_size.csv"
    out_details = output_dir / "proposal_recall_details.json"

    write_csv(out_case, case_rows)
    write_csv(out_variant, by_variant_k)
    write_csv(out_case_size, size_rows)
    write_csv(out_variant_size, by_variant_k_size)
    with out_details.open("w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    print("proposal_json:", proposal_path)
    print("images:", len(image_ids))
    print("variants:", sorted(variants))
    print("saved:", out_case)
    print("saved:", out_variant)
    print("saved:", out_case_size)
    print("saved:", out_variant_size)
    print("saved:", out_details)
    print("\nBy variant @ max K:")
    max_k = max(ks)
    for row in by_variant_k:
        if int(row["k"]) != max_k:
            continue
        print(
            row["variant"],
            "K=",
            row["k"],
            "R50_macro=",
            round(float(row["recall_50_macro"]), 4),
            "R75_macro=",
            round(float(row["recall_75_macro"]), 4),
            "AR_macro=",
            round(float(row["ar_50_95_macro"]), 4),
            "R50_micro=",
            round(float(row["recall_50_micro"]), 4),
            "R75_micro=",
            round(float(row["recall_75_micro"]), 4),
            "AR_micro=",
            round(float(row["ar_50_95_micro"]), 4),
        )


if __name__ == "__main__":
    main()
