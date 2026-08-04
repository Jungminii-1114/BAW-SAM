#!/usr/bin/env python3
"""No-GPU uncertainty/fairness audit for the B512 50-image policy pilot.

This script deliberately uses only completed proposal JSONL files. It provides:
  1. image-paired bootstrap CIs for Recall differences versus Uniform-B512;
  2. dense score-threshold Recall-vs-proposal-count curves;
  3. a common global Top-K comparison that removes raw proposal-count imbalance;
  4. a uniform-lattice topology audit showing that 384/448/480/512 grids are
     independently regenerated policies, not nested subsets of one fixed grid.

The analysis is diagnostic. The disjoint 500-image experiment remains the
confirmatory result.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


WGSM = Path(__file__).resolve().parent
ROOT = WGSM.parent
GT_PATH = ROOT / "data/annotations/lvis_v1_minival.json"
BASE = WGSM / "SAM evaluation/minival_proposal_protocol"
CURVE_B512 = BASE / "minival50_prompt_budget_curve_v2_corrected/B512"
H2OFF = BASE / "minival50_b512_h2off_intervention_v1"
REFINE = BASE / "minival50_b512_uniform_fraction_refinement_v1"
OUT = BASE / "minival50_b512_policy_uncertainty_v1"

METHOD_PATHS = {
    "Uniform-B512": CURVE_B512
    / "minival50_prompt_budget_curve_v2_corrected_B512_UniformOnly-128_part00000_custom_amg.jsonl",
    "WGSM-u0.75-B512": CURVE_B512
    / "minival50_prompt_budget_curve_v2_corrected_B512_Hybrid-M32-raw-u0.75_part00000_custom_amg.jsonl",
    "WGSM-u0.75-H2Off-B512": H2OFF
    / "minival50_b512_h2off_intervention_v1_Hybrid-M32-raw-u0.75-H2Off_part00000_custom_amg.jsonl",
    "WGSM-u0.875-B512": REFINE
    / "minival50_b512_uniform_fraction_refinement_v1_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl",
    "WGSM-u0.9375-B512": REFINE
    / "minival50_b512_uniform_fraction_refinement_v1_Hybrid-M32-raw-u0.9375_part00000_custom_amg.jsonl",
}

IOU_THRESHOLD = 0.50
SCORE_THRESHOLDS = np.round(np.arange(0.50, 0.901, 0.01), 2)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260804


def xywh_to_xyxy(box):
    x, y, w, h = map(float, box)
    return np.array([x, y, x + w, y + h], dtype=np.float64)


def iou_matrix(pred_boxes, gt_boxes):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float64)
    p = np.asarray(pred_boxes, dtype=np.float64)
    g = np.asarray(gt_boxes, dtype=np.float64)
    ix0 = np.maximum(p[:, None, 0], g[None, :, 0])
    iy0 = np.maximum(p[:, None, 1], g[None, :, 1])
    ix1 = np.minimum(p[:, None, 2], g[None, :, 2])
    iy1 = np.minimum(p[:, None, 3], g[None, :, 3])
    inter = np.maximum(ix1 - ix0, 0) * np.maximum(iy1 - iy0, 0)
    pa = np.maximum(p[:, 2] - p[:, 0], 0) * np.maximum(p[:, 3] - p[:, 1], 0)
    ga = np.maximum(g[:, 2] - g[:, 0], 0) * np.maximum(g[:, 3] - g[:, 1], 0)
    union = pa[:, None] + ga[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def size_name(area):
    if area < 32**2:
        return "small"
    if area < 96**2:
        return "medium"
    return "large"


def load_jsonl(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                image_id = int(record["image"]["id"])
                if image_id in records:
                    raise RuntimeError(f"Duplicate image {image_id} in {path}")
                records[image_id] = record
    return records


def recall_from_best_scores(best_scores, size_labels, threshold):
    result = {}
    hit = best_scores >= threshold
    result["overall"] = float(hit.mean()) if len(hit) else 0.0
    for size in ("small", "medium", "large"):
        mask = size_labels == size
        result[size] = float(hit[mask].mean()) if mask.any() else 0.0
    return result


def build_best_scores(records, gt_by_image, area_source):
    per_image = {}
    for image_id, record in records.items():
        gt_anns = gt_by_image[image_id]
        gt_boxes = np.stack([xywh_to_xyxy(ann["bbox"]) for ann in gt_anns])
        gt_areas = np.array(
            [
                float(ann["bbox"][2] * ann["bbox"][3])
                if area_source == "bbox"
                else float(ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
                for ann in gt_anns
            ]
        )
        labels = np.array([size_name(area) for area in gt_areas], dtype=object)
        annotations = record["annotations"]
        pred_boxes = np.stack([xywh_to_xyxy(ann["bbox"]) for ann in annotations]) if annotations else np.zeros((0, 4))
        scores = np.array([float(ann["score"]) for ann in annotations], dtype=np.float64)
        ious = iou_matrix(pred_boxes, gt_boxes)
        matched = ious >= IOU_THRESHOLD
        best = np.where(matched, scores[:, None], -1.0).max(axis=0) if len(scores) else np.full(len(gt_boxes), -1.0)
        per_image[image_id] = {"best_scores": best, "size_labels": labels}
    return per_image


def bootstrap_differences(uniform, candidate, image_ids, size, rng):
    uniform_hits, candidate_hits, denominators = [], [], []
    for image_id in image_ids:
        labels = uniform[image_id]["size_labels"]
        mask = np.ones(len(labels), dtype=bool) if size == "overall" else labels == size
        denominators.append(int(mask.sum()))
        uniform_hits.append(int(np.sum(uniform[image_id]["best_scores"][mask] >= 0.50)))
        candidate_hits.append(int(np.sum(candidate[image_id]["best_scores"][mask] >= 0.50)))
    denominators = np.asarray(denominators, dtype=np.int64)
    uniform_hits = np.asarray(uniform_hits, dtype=np.int64)
    candidate_hits = np.asarray(candidate_hits, dtype=np.int64)
    observed = (candidate_hits.sum() - uniform_hits.sum()) / denominators.sum()
    samples = rng.integers(0, len(image_ids), size=(BOOTSTRAP_REPLICATES, len(image_ids)))
    sampled_den = denominators[samples].sum(axis=1)
    sampled_diff = (
        candidate_hits[samples].sum(axis=1) - uniform_hits[samples].sum(axis=1)
    ) / np.maximum(sampled_den, 1)
    return {
        "observed_delta": float(observed),
        "ci_low": float(np.quantile(sampled_diff, 0.025)),
        "ci_high": float(np.quantile(sampled_diff, 0.975)),
        "probability_delta_gt_zero": float(np.mean(sampled_diff > 0)),
        "gt_count": int(denominators.sum()),
        "uniform_hits": int(uniform_hits.sum()),
        "candidate_hits": int(candidate_hits.sum()),
    }


def select_global_top_k(records, k):
    ranked = []
    for image_id, record in records.items():
        for ann_index, ann in enumerate(record["annotations"]):
            ranked.append((float(ann["score"]), image_id, ann_index))
    ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
    selected = defaultdict(set)
    for _, image_id, ann_index in ranked[:k]:
        selected[image_id].add(ann_index)
    return selected


def best_scores_for_top_k(records, gt_by_image, selected, area_source):
    per_image = {}
    for image_id, record in records.items():
        gt_anns = gt_by_image[image_id]
        gt_boxes = np.stack([xywh_to_xyxy(ann["bbox"]) for ann in gt_anns])
        labels = np.array(
            [
                size_name(
                    float(ann["bbox"][2] * ann["bbox"][3])
                    if area_source == "bbox"
                    else float(ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
                )
                for ann in gt_anns
            ],
            dtype=object,
        )
        keep = sorted(selected.get(image_id, set()))
        anns = [record["annotations"][index] for index in keep]
        boxes = np.stack([xywh_to_xyxy(ann["bbox"]) for ann in anns]) if anns else np.zeros((0, 4))
        scores = np.array([float(ann["score"]) for ann in anns])
        ious = iou_matrix(boxes, gt_boxes)
        best = np.where(ious >= IOU_THRESHOLD, scores[:, None], -1.0).max(axis=0) if len(scores) else np.full(len(gt_boxes), -1.0)
        per_image[image_id] = {"best_scores": best, "size_labels": labels}
    return per_image


def aggregate_per_image(per_image, threshold=0.50):
    scores = np.concatenate([row["best_scores"] for row in per_image.values()])
    labels = np.concatenate([row["size_labels"] for row in per_image.values()])
    return recall_from_best_scores(scores, labels, threshold)


def nearest_distance_summary(reference_points, candidate_points):
    if len(reference_points) == 0 or len(candidate_points) == 0:
        return {"n": len(candidate_points), "exact_match_pct": 0.0, "mean_px": None, "median_px": None, "p95_px": None}
    delta = candidate_points[:, None, :] - reference_points[None, :, :]
    nearest = np.sqrt(np.min(np.sum(delta * delta, axis=2), axis=1))
    return {
        "n": int(len(candidate_points)),
        "exact_match_pct": float(100 * np.mean(nearest < 1e-6)),
        "mean_px": float(np.mean(nearest)),
        "median_px": float(np.median(nearest)),
        "p95_px": float(np.quantile(nearest, 0.95)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = json.load(GT_PATH.open(encoding="utf-8"))
    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)

    methods = {name: load_jsonl(path) for name, path in METHOD_PATHS.items()}
    image_sets = [set(records) for records in methods.values()]
    image_ids = sorted(set.intersection(*image_sets) & set(gt_by_image))
    if len(image_ids) != 50:
        raise RuntimeError(f"Expected 50 common GT images, got {len(image_ids)}")
    methods = {name: {image_id: records[image_id] for image_id in image_ids} for name, records in methods.items()}

    best_by_area = {
        area: {name: build_best_scores(records, gt_by_image, area) for name, records in methods.items()}
        for area in ("bbox", "annotation")
    }

    # 1) Paired image bootstrap.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_rows = []
    for area in ("bbox", "annotation"):
        uniform = best_by_area[area]["Uniform-B512"]
        for name, candidate in best_by_area[area].items():
            if name == "Uniform-B512":
                continue
            for size in ("overall", "small", "medium", "large"):
                result = bootstrap_differences(uniform, candidate, image_ids, size, rng)
                bootstrap_rows.append({"area_source": area, "candidate": name, "size": size, **result})
    with (OUT / "paired_bootstrap_vs_uniform.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bootstrap_rows[0]))
        writer.writeheader()
        writer.writerows(bootstrap_rows)

    # 2) Dense threshold curve.
    curve_rows = []
    for area in ("bbox", "annotation"):
        for name, records in methods.items():
            per_image = best_by_area[area][name]
            all_best = np.concatenate([row["best_scores"] for row in per_image.values()])
            all_sizes = np.concatenate([row["size_labels"] for row in per_image.values()])
            all_proposal_scores = np.array(
                [float(ann["score"]) for record in records.values() for ann in record["annotations"]]
            )
            for threshold in SCORE_THRESHOLDS:
                recall = recall_from_best_scores(all_best, all_sizes, float(threshold))
                curve_rows.append(
                    {
                        "area_source": area,
                        "method": name,
                        "score_threshold": float(threshold),
                        "proposal_count": int(np.sum(all_proposal_scores >= threshold)),
                        **recall,
                    }
                )
    with (OUT / "dense_threshold_recall_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)

    # 3) Same total proposal count. Use the minimum available count so every
    # method is only truncated, never padded.
    proposal_totals = {name: sum(len(record["annotations"]) for record in records.values()) for name, records in methods.items()}
    common_k = min(proposal_totals.values())
    topk_rows = []
    for area in ("bbox", "annotation"):
        for name, records in methods.items():
            selected = select_global_top_k(records, common_k)
            per_image = best_scores_for_top_k(records, gt_by_image, selected, area)
            topk_rows.append(
                {
                    "area_source": area,
                    "method": name,
                    "common_global_top_k": common_k,
                    "raw_proposal_count": proposal_totals[name],
                    **aggregate_per_image(per_image),
                }
            )
    with (OUT / "common_global_topk_recall.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(topk_rows[0]))
        writer.writeheader()
        writer.writerows(topk_rows)

    # 4) Lattice non-nesting. Compare only queries explicitly marked uniform;
    # backfill is reported separately in the generation contracts.
    lattice = {name: {"per_image": [], "aggregate": {}} for name in methods if name != "Uniform-B512"}
    reference = methods["Uniform-B512"]
    for name, records in methods.items():
        if name == "Uniform-B512":
            continue
        summaries = []
        for image_id in image_ids:
            ref_points = np.array(
                [[q["x"], q["y"]] for q in reference[image_id]["final_queries"] if q.get("source") == "uniform"],
                dtype=np.float64,
            )
            candidate_points = np.array(
                [[q["x"], q["y"]] for q in records[image_id]["final_queries"] if q.get("source") == "uniform"],
                dtype=np.float64,
            )
            row = nearest_distance_summary(ref_points, candidate_points)
            row["image_id"] = image_id
            summaries.append(row)
        lattice[name]["per_image"] = summaries
        lattice[name]["aggregate"] = {
            "images": len(summaries),
            "uniform_points_per_image": float(np.mean([row["n"] for row in summaries])),
            "mean_exact_match_pct": float(np.mean([row["exact_match_pct"] for row in summaries])),
            "mean_nearest_reference_distance_px": float(np.mean([row["mean_px"] for row in summaries])),
            "median_of_image_medians_px": float(np.median([row["median_px"] for row in summaries])),
        }
    (OUT / "uniform_lattice_topology_audit.json").write_text(json.dumps(lattice, indent=2), encoding="utf-8")

    summary = {
        "images": len(image_ids),
        "gt_source": str(GT_PATH),
        "proposal_totals": proposal_totals,
        "common_global_top_k": common_k,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "headline_bootstrap_bbox": [
            row for row in bootstrap_rows if row["area_source"] == "bbox" and row["size"] in {"overall", "small"}
        ],
        "common_topk_bbox": [row for row in topk_rows if row["area_source"] == "bbox"],
        "lattice_aggregate": {name: value["aggregate"] for name, value in lattice.items()},
    }
    (OUT / "policy_uncertainty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"images: {len(image_ids)}  common_global_top_k: {common_k}")
    print("\nPaired bootstrap vs Uniform (bbox area):")
    for row in summary["headline_bootstrap_bbox"]:
        print(
            row["candidate"], row["size"],
            f"delta={100*row['observed_delta']:+.2f}%p",
            f"CI=[{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}]%p",
            f"P(>0)={row['probability_delta_gt_zero']:.3f}",
        )
    print("\nCommon Top-K bbox recall:")
    for row in summary["common_topk_bbox"]:
        print(
            row["method"],
            f"raw={row['raw_proposal_count']} K={common_k}",
            f"overall={100*row['overall']:.2f}% small={100*row['small']:.2f}%",
        )
    print("\nLattice overlap with Uniform-B512:")
    for name, row in summary["lattice_aggregate"].items():
        print(name, row)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
