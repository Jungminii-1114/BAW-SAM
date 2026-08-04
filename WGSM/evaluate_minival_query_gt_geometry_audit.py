"""Query-to-GT geometry/coverage audit for the B512 minival WGSM-vs-Uniform gap.

Uses only already-generated point_prompt-mode JSONL (query <-> annotation are
index-aligned 1:1, verified separately) plus official LVIS GT. No new SAM
inference. For every query point, computes:
  - whether the point lies inside any decoded GT segmentation mask
  - signed distance to the nearest GT *segmentation* boundary (union of all GT
    masks in the image; positive = inside an object, negative = background)
  - the SAM score and max-IoU-with-any-GT of that query's matched proposal
Then aggregates by source (uniform/weighted) and source_stage (H1/H2/H3) to
test the coverage-redundancy and boundary-bias hypotheses without any new
GPU inference.
"""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

ROOT = Path("/mnt/nvme1/Jungmin")
WGSM_DIR = ROOT / "WGSM"
OFFICIAL_GT = Path("/mnt/nvme1/Seher/Dataset/lvis/lvis_v1_minival.json")
# The production evaluator's 4,809-image minival JSON is bbox-only.  This
# project-local copy contains the same 50,672 annotated instances plus the
# original LVIS segmentations (and 191 zero-annotation manifest images).
# Keep OFFICIAL_GT authoritative for the evaluated image/annotation set and
# join only the missing segmentation payload by annotation id.
SEGMENTATION_GT = ROOT / "data/annotations/lvis_v1_minival.json"
POINT_PROMPT_DIR = (
    WGSM_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_mode_ablation_b512_v1/point_prompt"
)
UNIFORM_JSONL = (
    POINT_PROMPT_DIR
    / "minival50_mode_ablation_b512_point_prompt_v1_UniformOnly-128_part00000_point_prompt.jsonl"
)
WGSM_JSONL = (
    POINT_PROMPT_DIR
    / "minival50_mode_ablation_b512_point_prompt_v1_Hybrid-M32-raw-u0.75_part00000_point_prompt.jsonl"
)
OUT_DIR = (
    WGSM_DIR
    / "SAM evaluation/minival_proposal_protocol/minival50_query_gt_geometry_audit_v2_segmentation"
)

IOU_HIT = 0.50
SMALL_AREA_MAX = 32 * 32
MEDIUM_AREA_MAX = 96 * 96


def size_bucket(area):
    if area < SMALL_AREA_MAX:
        return "small"
    if area < MEDIUM_AREA_MAX:
        return "medium"
    return "large"


def query_subgroup(query, bucket):
    """Return the within-stage geometry label needed for the intervention."""
    metadata = query.get("metadata") or {}
    if bucket == "WGSM-H2":
        return f"H2:{metadata.get('offset_role', 'unknown')}"
    if bucket == "WGSM-H3":
        return f"H3:{metadata.get('tier', 'unknown')}"
    if bucket == "WGSM-H1":
        jitter = metadata.get("jitter") or {}
        return "H1:seed" if jitter.get("is_seed") else "H1:jitter_copy"
    return bucket


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def iou_xyxy(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def decode_segmentation(seg, h, w):
    if isinstance(seg, list):
        if not seg:
            return np.zeros((h, w), dtype=bool)
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg.get("counts"), list):
        rle = mask_utils.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_utils.decode(rle).astype(bool)


def load_records(path):
    records = {}
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            records[int(rec["image"]["id"])] = rec
    return records


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gt = json.load(OFFICIAL_GT.open())
    segmentation_gt = json.load(SEGMENTATION_GT.open())
    segmentation_by_ann_id = {
        int(ann["id"]): ann["segmentation"]
        for ann in segmentation_gt["annotations"]
        if "segmentation" in ann
    }
    missing_segmentation_ids = [
        int(ann["id"])
        for ann in gt["annotations"]
        if "segmentation" not in ann and int(ann["id"]) not in segmentation_by_ann_id
    ]
    if missing_segmentation_ids:
        raise RuntimeError(
            "Could not recover LVIS segmentation for official minival annotations; "
            f"missing={len(missing_segmentation_ids)}, first={missing_segmentation_ids[:10]}"
        )

    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        if "segmentation" not in ann:
            ann = {**ann, "segmentation": segmentation_by_ann_id[int(ann["id"])]}
        gt_by_image[int(ann["image_id"])].append(ann)
    img_meta = {int(im["id"]): im for im in gt["images"]}

    uniform_records = load_records(UNIFORM_JSONL)
    wgsm_records = load_records(WGSM_JSONL)
    common_ids = sorted(set(uniform_records) & set(wgsm_records) & set(gt_by_image))
    print(f"images: {len(common_ids)}")

    # per-query rows: bucket = "Uniform" | "WGSM-uniform" | "WGSM-H1" | "WGSM-H2" | "WGSM-H3"
    rows = []
    # per-image, per-method unique-GT-coverage bookkeeping
    coverage_rows = []

    for image_id in common_ids:
        meta = img_meta[image_id]
        h, w = meta["height"], meta["width"]
        gts = gt_by_image[image_id]
        gt_boxes_xyxy = [xywh_to_xyxy(a["bbox"]) for a in gts]
        gt_areas = [float(a.get("area", a["bbox"][2] * a["bbox"][3])) for a in gts]
        gt_sizes = [size_bucket(area) for area in gt_areas]
        small_flags = [size == "small" for size in gt_sizes]

        union_mask = np.zeros((h, w), dtype=bool)
        for a in gts:
            # IMPORTANT: v1 filled the GT bbox rectangle here.  That measured
            # distance to a box edge, not distance to the actual object mask.
            # Decode LVIS segmentation so the boundary-bias claim is tested
            # against the real annotated shape.
            union_mask |= decode_segmentation(a["segmentation"], h, w)
        inside_dt = cv2.distanceTransform(union_mask.astype(np.uint8), cv2.DIST_L2, 5)
        outside_dt = cv2.distanceTransform((~union_mask).astype(np.uint8), cv2.DIST_L2, 5)

        for method_name, rec in (("Uniform", uniform_records[image_id]), ("WGSM", wgsm_records[image_id])):
            queries = rec["final_queries"]
            anns = rec["annotations"]
            n = min(len(queries), len(anns))

            gt_hit_by_query = [set() for _ in gts]  # which query indices hit each GT (IoU>=0.5)
            hit_buckets_by_gt = [set() for _ in gts]

            for i in range(n):
                q = queries[i]
                a = anns[i]
                qx, qy = q["x"], q["y"]
                xi, yi = int(np.clip(qx, 0, w - 1)), int(np.clip(qy, 0, h - 1))
                inside_obj = bool(union_mask[yi, xi])
                signed_dist = float(inside_dt[yi, xi]) if inside_obj else -float(outside_dt[yi, xi])

                pred_box = xywh_to_xyxy(a["bbox"])
                best_iou, best_gt_idx = 0.0, -1
                for gi, gb in enumerate(gt_boxes_xyxy):
                    iou = iou_xyxy(pred_box, gb)
                    if iou > best_iou:
                        best_iou, best_gt_idx = iou, gi
                hit = best_iou >= IOU_HIT
                if hit:
                    gt_hit_by_query[best_gt_idx].add(i)

                if method_name == "Uniform":
                    bucket = "Uniform"
                else:
                    src = q.get("source")
                    stage = q.get("source_stage")
                    bucket = "WGSM-uniform" if src == "uniform" else f"WGSM-{stage}"
                subgroup = query_subgroup(q, bucket)
                if hit:
                    hit_buckets_by_gt[best_gt_idx].add(bucket)

                rows.append(
                    {
                        "image_id": image_id,
                        "bucket": bucket,
                        "score": a["score"],
                        "max_iou": best_iou,
                        "hit": hit,
                        "point_inside_object": inside_obj,
                        "signed_boundary_dist_px": signed_dist,
                        "normalized_boundary_dist_sqrt_area": (
                            signed_dist / max(np.sqrt(gt_areas[best_gt_idx]), 1.0)
                            if best_gt_idx >= 0
                            else None
                        ),
                        "best_gt_size": gt_sizes[best_gt_idx] if best_gt_idx >= 0 else None,
                        "small_gt_target": small_flags[best_gt_idx] if best_gt_idx >= 0 else None,
                        "subgroup": subgroup,
                    }
                )

            unique_hit_gt = sum(1 for s in gt_hit_by_query if s)
            small_unique_hit = sum(
                1 for gi, s in enumerate(gt_hit_by_query) if s and small_flags[gi]
            )
            coverage_rows.append(
                {
                    "image_id": image_id,
                    "method": method_name,
                    "n_gt": len(gts),
                    "n_small_gt": sum(small_flags),
                    "unique_gt_covered": unique_hit_gt,
                    "unique_small_gt_covered": small_unique_hit,
                    "mean_queries_per_covered_gt": (
                        sum(len(s) for s in gt_hit_by_query) / unique_hit_gt
                        if unique_hit_gt
                        else 0.0
                    ),
                    "unique_by_bucket": {
                        bucket: sum(bucket in hit_buckets for hit_buckets in hit_buckets_by_gt)
                        for bucket in (
                            ["Uniform"]
                            if method_name == "Uniform"
                            else ["WGSM-uniform", "WGSM-H1", "WGSM-H2", "WGSM-H3"]
                        )
                    },
                    "weighted_only_unique_gt": (
                        sum(
                            bool(hit_buckets & {"WGSM-H1", "WGSM-H2", "WGSM-H3"})
                            and "WGSM-uniform" not in hit_buckets
                            for hit_buckets in hit_buckets_by_gt
                        )
                        if method_name == "WGSM"
                        else 0
                    ),
                    "weighted_only_unique_small_gt": (
                        sum(
                            small_flags[gi]
                            and bool(hit_buckets & {"WGSM-H1", "WGSM-H2", "WGSM-H3"})
                            and "WGSM-uniform" not in hit_buckets
                            for gi, hit_buckets in enumerate(hit_buckets_by_gt)
                        )
                        if method_name == "WGSM"
                        else 0
                    ),
                }
            )

    # ---- aggregate by bucket ----
    by_bucket = defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)

    print("\n=== Per-bucket query efficiency ===")
    print(f"{'bucket':<16}{'n':>7}{'inside_obj%':>13}{'hit%':>8}{'mean_score':>12}{'mean_|dist|':>13}")
    bucket_summary = {}
    for bucket in ["Uniform", "WGSM-uniform", "WGSM-H1", "WGSM-H2", "WGSM-H3"]:
        rs = by_bucket.get(bucket, [])
        if not rs:
            continue
        n = len(rs)
        inside_pct = 100.0 * sum(r["point_inside_object"] for r in rs) / n
        hit_pct = 100.0 * sum(r["hit"] for r in rs) / n
        mean_score = float(np.mean([r["score"] for r in rs]))
        mean_abs_dist = float(np.mean([abs(r["signed_boundary_dist_px"]) for r in rs]))
        print(f"{bucket:<16}{n:>7}{inside_pct:>12.2f}%{hit_pct:>7.2f}%{mean_score:>12.4f}{mean_abs_dist:>13.2f}")
        bucket_summary[bucket] = {
            "n": n,
            "inside_object_pct": inside_pct,
            "hit_pct": hit_pct,
            "mean_score": mean_score,
            "mean_abs_boundary_dist_px": mean_abs_dist,
        }

    # small-target-only hit rate per bucket (only queries whose best-matching GT is small)
    print("\n=== Per-bucket hit rate, SMALL best-matching-GT queries only ===")
    small_bucket_summary = {}
    for bucket in ["Uniform", "WGSM-uniform", "WGSM-H1", "WGSM-H2", "WGSM-H3"]:
        rs = [r for r in by_bucket.get(bucket, []) if r["small_gt_target"] is True]
        if not rs:
            print(f"{bucket:<16} n=0")
            continue
        n = len(rs)
        hit_pct = 100.0 * sum(r["hit"] for r in rs) / n
        print(f"{bucket:<16} n={n:>5}  hit%={hit_pct:.2f}%")
        small_bucket_summary[bucket] = {"n": n, "hit_pct": hit_pct}

    # H2 outward/inward and H3 tier breakdown: this is the direct decision
    # table for the next controlled intervention.
    print("\n=== Within-stage subgroup efficiency ===")
    by_subgroup = defaultdict(list)
    for r in rows:
        by_subgroup[r["subgroup"]].append(r)
    subgroup_summary = {}
    for subgroup in sorted(by_subgroup):
        if not (subgroup.startswith("H1:") or subgroup.startswith("H2:") or subgroup.startswith("H3:")):
            continue
        rs = by_subgroup[subgroup]
        small_rs = [r for r in rs if r["best_gt_size"] == "small"]
        hit_pct = 100.0 * sum(r["hit"] for r in rs) / len(rs)
        small_hit_pct = (
            100.0 * sum(r["hit"] for r in small_rs) / len(small_rs) if small_rs else None
        )
        inside_pct = 100.0 * sum(r["point_inside_object"] for r in rs) / len(rs)
        print(
            f"{subgroup:<22} n={len(rs):>5} hit%={hit_pct:6.2f} "
            f"inside_mask%={inside_pct:6.2f} "
            f"small_n={len(small_rs):>4} "
            f"small_hit%={small_hit_pct if small_hit_pct is not None else float('nan'):6.2f}"
        )
        subgroup_summary[subgroup] = {
            "n": len(rs),
            "hit_pct": hit_pct,
            "inside_segmentation_pct": inside_pct,
            "small_n": len(small_rs),
            "small_hit_pct": small_hit_pct,
        }

    # boundary-distance vs hit-rate, binned (weighted queries only, all stages combined)
    print("\n=== Boundary distance (px) vs hit rate, WGSM weighted queries only ===")
    weighted_rows = [
        r for b in ("WGSM-H1", "WGSM-H2", "WGSM-H3") for r in by_bucket.get(b, [])
    ]
    bins = [(-1e9, -20), (-20, -5), (-5, 0), (0, 5), (5, 20), (20, 1e9)]
    boundary_bin_summary = {}
    for lo, hi in bins:
        rs = [r for r in weighted_rows if lo <= r["signed_boundary_dist_px"] < hi]
        if not rs:
            continue
        n = len(rs)
        hit_pct = 100.0 * sum(r["hit"] for r in rs) / n
        mean_score = float(np.mean([r["score"] for r in rs]))
        label = f"[{lo if lo > -1e8 else '-inf'}, {hi if hi < 1e8 else 'inf'})"
        print(f"  dist{label:<16} n={n:>5}  hit%={hit_pct:6.2f}%  mean_score={mean_score:.4f}")
        boundary_bin_summary[label] = {
            "n": n,
            "hit_pct": hit_pct,
            "mean_score": mean_score,
        }

    # Raw pixel depth is confounded by object size (small objects cannot have a
    # 20+ px interior).  Print the same relation separately per LVIS size.
    print("\n=== Segmentation-boundary distance vs hit rate by best-GT size ===")
    boundary_by_size = {}
    for size in ("small", "medium", "large"):
        size_rows = [r for r in weighted_rows if r["best_gt_size"] == size]
        boundary_by_size[size] = {}
        print(f"  [{size}] n={len(size_rows)}")
        for lo, hi in bins:
            rs = [r for r in size_rows if lo <= r["signed_boundary_dist_px"] < hi]
            if not rs:
                continue
            label = f"[{lo if lo > -1e8 else '-inf'}, {hi if hi < 1e8 else 'inf'})"
            hit_pct = 100.0 * sum(r["hit"] for r in rs) / len(rs)
            print(f"    dist{label:<16} n={len(rs):>5} hit%={hit_pct:6.2f}%")
            boundary_by_size[size][label] = {"n": len(rs), "hit_pct": hit_pct}

    # coverage summary
    print("\n=== Unique-GT coverage summary (sum over 50 images) ===")
    cov_by_method = defaultdict(
        lambda: {
            "n_gt": 0,
            "n_small_gt": 0,
            "unique": 0,
            "unique_small": 0,
            "qsum": 0.0,
            "qn": 0,
            "unique_by_bucket": defaultdict(int),
            "weighted_only_unique_gt": 0,
            "weighted_only_unique_small_gt": 0,
        }
    )
    for c in coverage_rows:
        m = cov_by_method[c["method"]]
        m["n_gt"] += c["n_gt"]
        m["n_small_gt"] += c["n_small_gt"]
        m["unique"] += c["unique_gt_covered"]
        m["unique_small"] += c["unique_small_gt_covered"]
        if c["unique_gt_covered"]:
            m["qsum"] += c["mean_queries_per_covered_gt"]
            m["qn"] += 1
        for bucket, count in c["unique_by_bucket"].items():
            m["unique_by_bucket"][bucket] += count
        m["weighted_only_unique_gt"] += c["weighted_only_unique_gt"]
        m["weighted_only_unique_small_gt"] += c["weighted_only_unique_small_gt"]
    for method, m in cov_by_method.items():
        print(
            f"{method:<10} unique_gt_covered={m['unique']}/{m['n_gt']} "
            f"({100*m['unique']/m['n_gt']:.2f}%)  "
            f"unique_small_covered={m['unique_small']}/{m['n_small_gt']} "
            f"({100*m['unique_small']/m['n_small_gt']:.2f}%)  "
            f"mean_queries_per_covered_gt={m['qsum']/m['qn']:.2f}"
        )
        if method == "WGSM":
            print(
                " " * 10
                + f"weighted_only_unique_gt={m['weighted_only_unique_gt']}  "
                + f"weighted_only_unique_small_gt={m['weighted_only_unique_small_gt']}  "
                + f"unique_by_bucket={dict(m['unique_by_bucket'])}"
            )

    out_json = OUT_DIR / "query_gt_geometry_audit_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "boundary_source": "official_lvis_segmentation_union",
                "important_note": (
                    "v1 used filled GT bbox rectangles despite its segmentation-boundary label; "
                    "v2 decodes official LVIS segmentations and stratifies raw pixel depth by size"
                ),
                "bucket_summary": bucket_summary,
                "small_bucket_summary": small_bucket_summary,
                "subgroup_summary": subgroup_summary,
                "boundary_bins": boundary_bin_summary,
                "boundary_bins_by_best_gt_size": boundary_by_size,
                "coverage_by_method": {
                    k: {
                        **{kk: vv for kk, vv in v.items() if kk != "unique_by_bucket"},
                        "unique_by_bucket": dict(v["unique_by_bucket"]),
                    }
                    for k, v in cov_by_method.items()
                },
            },
            indent=2,
        )
    )
    print(f"\nsaved: {out_json}")


if __name__ == "__main__":
    main()
