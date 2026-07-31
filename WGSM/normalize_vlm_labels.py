#!/usr/bin/env python3
"""
Normalize raw VLM labels against LVIS categories and assign label statuses.

This is the first lightweight bridge from raw open-ended labels to an evaluable
label space.  It intentionally separates several cases that would otherwise be
collapsed into "wrong":

  - valid_lvis: raw label directly matches an LVIS name or synonym
  - synonym_mapped: project/local alias maps to an LVIS category
  - background: label names scene/background/stuff rather than a countable LVIS object
  - part: label names an object part
  - generic: label is too broad to be an evaluable LVIS category
  - unknown: VLM explicitly returned unknown
  - invalid: non-empty label not covered by the above

The script writes:
  - <input_stem>_normalized.json
  - label_normalization_summary.json
  - label_normalization_by_status.csv
  - label_normalization_by_label.csv
  - label_normalization_predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_LVIS_ANN = THIS_DIR.parent / "data" / "annotations" / "lvis_v1_val.json"


# Minimal project-local aliases observed in Phase 15A.
# Keep this list conservative: map only very obvious abbreviated forms.
LOCAL_ALIAS_TO_LVIS = {
    "stop": "stop_sign",
    "stop sign": "stop_sign",
    "teddy": "teddy_bear",
    "teddy bear": "teddy_bear",
    "tv": "television_set",
    "television": "television_set",
    "bus": "bus_(vehicle)",
    "laptop": "laptop_computer",
    "monitor": "monitor_(computer_equipment) computer_monitor",
    "computer_monitor": "monitor_(computer_equipment) computer_monitor",
    "tie": "necktie",
    "skier": "person",
    "baseball_player": "person",
    "paddleboarder": "person",
}


# Stuff/background labels should not become open-ended object detections.
BACKGROUND_LABELS = {
    "background",
    "ceiling",
    "floor",
    "wall",
    "road",
    "street",
    "sky",
    "grass",
    "carpet",
    "rug",
    "window",
    "door",
    "water",
    "ground",
    "snow",
    "sand",
    "mountain",
    "cloud",
    "dirt",
    "pavement",
    "stone",
    "tile",
    "brick",
    "tree",
    "baseball_field",
    "tabletop",
    "wood",
}


# Part labels are semantically meaningful but not necessarily object detections.
PART_LABELS = {
    "nose",
    "ear",
    "eye",
    "eyes",
    "mouth",
    "leg",
    "arm",
    "hand",
    "foot",
    "paw",
    "tail",
    "wheel",
    "handle",
    "screen",
    "head",
    "face",
}


GENERIC_LABELS = {
    "object",
    "thing",
    "item",
    "stuff",
    "furniture",
    "animal",
    "clothing",
    "clothes",
    "food",
    "plant",
    "vehicle",
    "container",
    "box",
    "sign",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize raw VLM labels against LVIS and assign statuses."
    )
    parser.add_argument("--input", required=True, help="Qwen/VLM output JSON.")
    parser.add_argument(
        "--lvis-ann",
        default=str(DEFAULT_LVIS_ANN),
        help="LVIS annotation JSON containing categories.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Default: <input_parent>/label_normalization/<input_stem>/",
    )
    parser.add_argument(
        "--write-normalized-json",
        action="store_true",
        help="Write a full copy of predictions with normalized_label fields.",
    )
    return parser.parse_args()


def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def canonicalize_label(label: Any) -> str:
    if label is None:
        return ""
    text = str(label).strip().lower()
    text = re.sub(r"[\n\r\t]+", " ", text)
    text = re.sub(r"[^a-z0-9_() -]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def space_to_underscore(label: str) -> str:
    return label.replace(" ", "_")


def load_vlm_records(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "predictions" in data:
        return data, list(data["predictions"]), "predictions"
    if "annotations" in data:
        return data, list(data["annotations"]), "annotations"
    raise KeyError("Input JSON must contain either 'predictions' or 'annotations'.")


def load_lvis_categories(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories_by_name = {}
    synonym_to_name = {}
    for cat in data.get("categories", []):
        name = canonicalize_label(cat["name"])
        categories_by_name[name] = cat
        synonym_to_name[name] = name
        for synonym in cat.get("synonyms", []):
            syn = canonicalize_label(synonym)
            if syn:
                synonym_to_name[syn] = name
                synonym_to_name[space_to_underscore(syn)] = name
    return categories_by_name, synonym_to_name


def normalize_one(
    raw_label: Any,
    categories_by_name: dict[str, dict[str, Any]],
    synonym_to_name: dict[str, str],
) -> dict[str, Any]:
    raw = canonicalize_label(raw_label)
    raw_us = space_to_underscore(raw)

    if not raw:
        return {
            "raw_vlm_label": raw_label,
            "normalized_label": None,
            "label_status": "invalid",
            "normalization_reason": "empty_label",
            "lvis_category_id": None,
        }

    if raw == "unknown":
        return {
            "raw_vlm_label": raw_label,
            "normalized_label": None,
            "label_status": "unknown",
            "normalization_reason": "vlm_returned_unknown",
            "lvis_category_id": None,
        }

    if raw in BACKGROUND_LABELS or raw_us in BACKGROUND_LABELS:
        return {
            "raw_vlm_label": raw_label,
            "normalized_label": None,
            "label_status": "background",
            "normalization_reason": "background_or_stuff_label",
            "lvis_category_id": None,
        }

    if raw in PART_LABELS or raw_us in PART_LABELS:
        return {
            "raw_vlm_label": raw_label,
            "normalized_label": None,
            "label_status": "part",
            "normalization_reason": "object_part_label",
            "lvis_category_id": None,
        }

    if raw in GENERIC_LABELS or raw_us in GENERIC_LABELS:
        return {
            "raw_vlm_label": raw_label,
            "normalized_label": None,
            "label_status": "generic",
            "normalization_reason": "too_generic_for_lvis_category",
            "lvis_category_id": None,
        }

    for candidate in (raw, raw_us):
        mapped = LOCAL_ALIAS_TO_LVIS.get(candidate)
        if mapped and mapped in categories_by_name:
            cat = categories_by_name[mapped]
            return {
                "raw_vlm_label": raw_label,
                "normalized_label": mapped,
                "label_status": "synonym_mapped",
                "normalization_reason": "project_local_alias",
                "lvis_category_id": cat["id"],
            }

    for candidate in (raw, raw_us):
        mapped = synonym_to_name.get(candidate)
        if mapped:
            cat = categories_by_name[mapped]
            status = "valid_lvis" if candidate == mapped else "synonym_mapped"
            reason = "direct_lvis_name" if candidate == mapped else "lvis_synonym"
            return {
                "raw_vlm_label": raw_label,
                "normalized_label": mapped,
                "label_status": status,
                "normalization_reason": reason,
                "lvis_category_id": cat["id"],
            }

    return {
        "raw_vlm_label": raw_label,
        "normalized_label": None,
        "label_status": "invalid",
        "normalization_reason": "no_lvis_match_or_known_status",
        "lvis_category_id": None,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    lvis_path = resolve_path(args.lvis_ann)
    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else input_path.parent / "label_normalization" / input_path.stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data, records, record_key = load_vlm_records(input_path)
    categories_by_name, synonym_to_name = load_lvis_categories(lvis_path)

    normalized_records = []
    status_counter = Counter()
    label_counter = Counter()
    normalized_label_counter = Counter()
    by_status_label = defaultdict(int)

    for record in records:
        enriched = dict(record)
        norm = normalize_one(record.get("vlm_label"), categories_by_name, synonym_to_name)
        enriched.update(norm)
        normalized_records.append(enriched)

        status = norm["label_status"]
        raw = canonicalize_label(record.get("vlm_label")) or "<empty>"
        normalized = norm["normalized_label"] or ""
        status_counter[status] += 1
        label_counter[raw] += 1
        if normalized:
            normalized_label_counter[normalized] += 1
        by_status_label[(status, raw, normalized, norm["normalization_reason"])] += 1

    total = len(normalized_records)
    evaluable = [
        r for r in normalized_records
        if r["label_status"] in {"valid_lvis", "synonym_mapped"}
    ]

    summary = {
        "input": str(input_path),
        "record_key": record_key,
        "lvis_ann": str(lvis_path),
        "records_total": total,
        "evaluable_lvis_label_count": len(evaluable),
        "evaluable_lvis_label_rate": len(evaluable) / total if total else 0.0,
        "status_counts": dict(sorted(status_counter.items())),
        "raw_label_counts": label_counter.most_common(),
        "normalized_label_counts": normalized_label_counter.most_common(),
        "local_alias_to_lvis": LOCAL_ALIAS_TO_LVIS,
        "background_labels": sorted(BACKGROUND_LABELS),
        "part_labels": sorted(PART_LABELS),
        "generic_labels": sorted(GENERIC_LABELS),
    }

    summary_path = output_dir / "label_normalization_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    status_rows = [
        {
            "label_status": status,
            "count": count,
            "rate": count / total if total else 0.0,
        }
        for status, count in sorted(status_counter.items())
    ]
    write_csv(
        output_dir / "label_normalization_by_status.csv",
        status_rows,
        ["label_status", "count", "rate"],
    )

    label_rows = [
        {
            "label_status": status,
            "raw_vlm_label": raw,
            "normalized_label": normalized,
            "normalization_reason": reason,
            "count": count,
        }
        for (status, raw, normalized, reason), count in sorted(by_status_label.items())
    ]
    write_csv(
        output_dir / "label_normalization_by_label.csv",
        label_rows,
        [
            "label_status",
            "raw_vlm_label",
            "normalized_label",
            "normalization_reason",
            "count",
        ],
    )

    prediction_rows = []
    for r in normalized_records:
        prediction_rows.append(
            {
                "id": r.get("id"),
                "image_id": r.get("image_id"),
                "variant": r.get("variant"),
                "source": r.get("source"),
                "source_stage": r.get("source_stage"),
                "proposal_index": r.get("proposal_index"),
                "query_index": r.get("query_index"),
                "sam_score": r.get("sam_score", r.get("score")),
                "vlm_label": r.get("vlm_label"),
                "vlm_score": r.get("vlm_score"),
                "normalized_label": r.get("normalized_label"),
                "label_status": r.get("label_status"),
                "normalization_reason": r.get("normalization_reason"),
                "lvis_category_id": r.get("lvis_category_id"),
                "bbox": json.dumps(r.get("bbox"), ensure_ascii=False),
            }
        )
    write_csv(
        output_dir / "label_normalization_predictions.csv",
        prediction_rows,
        [
            "id",
            "image_id",
            "variant",
            "source",
            "source_stage",
            "proposal_index",
            "query_index",
            "sam_score",
            "vlm_label",
            "vlm_score",
            "normalized_label",
            "label_status",
            "normalization_reason",
            "lvis_category_id",
            "bbox",
        ],
    )

    if args.write_normalized_json:
        out_data = dict(data)
        out_data[record_key] = normalized_records
        out_data["label_normalization"] = {
            "summary": summary,
            "output_dir": str(output_dir),
        }
        normalized_json_path = output_dir / f"{input_path.stem}_normalized.json"
        with normalized_json_path.open("w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        print("saved:", normalized_json_path)

    print("input:", input_path)
    print("records_total:", total)
    print("evaluable_lvis_label_count:", len(evaluable))
    print("evaluable_lvis_label_rate:", round(summary["evaluable_lvis_label_rate"], 4))
    print("status_counts:", dict(sorted(status_counter.items())))
    print("normalized_label_counts:", normalized_label_counter.most_common())
    print("saved:", summary_path)
    print("saved:", output_dir / "label_normalization_by_status.csv")
    print("saved:", output_dir / "label_normalization_by_label.csv")
    print("saved:", output_dir / "label_normalization_predictions.csv")


if __name__ == "__main__":
    main()
