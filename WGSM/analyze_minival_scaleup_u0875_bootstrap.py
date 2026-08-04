#!/usr/bin/env python3
"""Paired bootstrap for the 3,000-image B512 u0.875 scale-up run
(WGSM-u0.875-B512 vs Uniform-B512, bbox/annotation area, all size buckets).
Same methodology as analyze_minival500_confirmatory_bootstrap.py:
image-paired bootstrap, 10,000 replicates, seed 20260804.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

WGSM = Path(__file__).resolve().parent
GT_PATH = Path("/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json")
RUN = WGSM / "SAM evaluation/minival_proposal_protocol/minival_scaleup_u0875_v1"
RUN_NAME = "minival_scaleup_u0875_v1"
OUT = RUN

METHOD_PATHS = {
    "Uniform-B512": RUN / f"{RUN_NAME}_UniformOnly-128_part00000_custom_amg.jsonl",
    "WGSM-u0.875-B512": RUN / f"{RUN_NAME}_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl",
}

IOU_THRESHOLD = 0.50
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260804
EXPECTED_IMAGES = 3000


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


def main():
    gt = json.load(GT_PATH.open(encoding="utf-8"))
    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)

    methods = {name: load_jsonl(path) for name, path in METHOD_PATHS.items()}
    image_sets = [set(records) for records in methods.values()]
    generated_ids = set.intersection(*image_sets)
    if len(generated_ids) != EXPECTED_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_IMAGES} common generated images, got {len(generated_ids)}")
    image_ids = sorted(generated_ids & set(gt_by_image))
    zero_gt_ids = generated_ids - set(gt_by_image)
    print(f"generated images={EXPECTED_IMAGES}, images with >=1 GT annotation={len(image_ids)}, zero-GT images excluded={len(zero_gt_ids)}")
    methods = {name: {image_id: records[image_id] for image_id in image_ids} for name, records in methods.items()}

    best_by_area = {
        area: {name: build_best_scores(records, gt_by_image, area) for name, records in methods.items()}
        for area in ("bbox", "annotation")
    }

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for area in ("bbox", "annotation"):
        uniform = best_by_area[area]["Uniform-B512"]
        for name, candidate in best_by_area[area].items():
            if name == "Uniform-B512":
                continue
            for size in ("overall", "small", "medium", "large"):
                result = bootstrap_differences(uniform, candidate, image_ids, size, rng)
                rows.append({"area_source": area, "candidate": name, "size": size, **result})

    with (OUT / "paired_bootstrap_vs_uniform_scaleup3000.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    primary = [r for r in rows if r["area_source"] == "bbox" and r["candidate"] == "WGSM-u0.875-B512" and r["size"] == "small"][0]
    (OUT / "policy_uncertainty_summary_scaleup3000.json").write_text(
        json.dumps({"images": len(image_ids), "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED, "primary_comparison": primary, "all_rows": rows}, indent=2),
        encoding="utf-8",
    )

    print(f"images={len(image_ids)}")
    print("\n=== PRIMARY: WGSM-u0.875-B512 vs Uniform-B512, bbox Small Recall@0.50 ===")
    print(
        f"delta={100*primary['observed_delta']:+.2f}%p  "
        f"CI=[{100*primary['ci_low']:+.2f}, {100*primary['ci_high']:+.2f}]%p  "
        f"P(>0)={primary['probability_delta_gt_zero']:.3f}  "
        f"hits: uniform={primary['uniform_hits']} candidate={primary['candidate_hits']} / {primary['gt_count']}"
    )
    print("\n=== All comparisons (bbox area) ===")
    for row in rows:
        if row["area_source"] != "bbox":
            continue
        print(
            row["candidate"], row["size"],
            f"delta={100*row['observed_delta']:+.2f}%p",
            f"CI=[{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}]%p",
            f"P(>0)={row['probability_delta_gt_zero']:.3f}",
        )
    print("\n=== All comparisons (annotation area) ===")
    for row in rows:
        if row["area_source"] != "annotation":
            continue
        print(
            row["candidate"], row["size"],
            f"delta={100*row['observed_delta']:+.2f}%p",
            f"CI=[{100*row['ci_low']:+.2f}, {100*row['ci_high']:+.2f}]%p",
            f"P(>0)={row['probability_delta_gt_zero']:.3f}",
        )
    print("\nsaved:", OUT / "paired_bootstrap_vs_uniform_scaleup3000.csv")


if __name__ == "__main__":
    main()
