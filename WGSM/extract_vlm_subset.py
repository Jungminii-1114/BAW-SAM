#!/usr/bin/env python3
"""
Extract a subset from a VLM/proposal JSON while preserving proposal provenance.

Primary use in Phase 15D:
  - take the 50-image top-score red-box output
  - extract only H3 proposals
  - feed the same proposal IDs to a more expensive VLM prompt (two-image CoT)

The output is COCO-like with an "annotations" list so it can be consumed by
Seher_code/SAM_OED-main/qwen_label_crops.py.  Existing VLM labels are removed
by default so qwen_label_crops.py will relabel the subset.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract proposal/VLM subset by source/stage.")
    parser.add_argument("--input", required=True, help="Input JSON with predictions or annotations.")
    parser.add_argument("--output", required=True, help="Output COCO-like subset JSON.")
    parser.add_argument(
        "--source-stage",
        default=None,
        help="Keep only records with this source_stage, e.g. H3.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Keep only records with this source, e.g. weighted or uniform.",
    )
    parser.add_argument(
        "--image-ids",
        default=None,
        help="Optional comma-separated image IDs to keep.",
    )
    parser.add_argument(
        "--keep-existing-vlm",
        action="store_true",
        help="Do not remove vlm_label/vlm_score/final_label fields from output annotations.",
    )
    return parser.parse_args()


def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def load_records(data: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    if "predictions" in data:
        return list(data["predictions"]), "predictions"
    if "annotations" in data:
        return list(data["annotations"]), "annotations"
    raise KeyError("Input JSON must contain either predictions or annotations.")


def clean_for_relabel(record: dict[str, Any], keep_existing_vlm: bool) -> dict[str, Any]:
    out = dict(record)
    if not keep_existing_vlm:
        for key in [
            "vlm_label",
            "vlm_score",
            "vlm_description",
            "final_label",
            "final_score",
            "verified",
            "earlier_label",
        ]:
            out.pop(key, None)
    return out


def stage_bucket(record: dict[str, Any]) -> str:
    stage = record.get("source_stage")
    if stage in {"H1", "H2", "H3"}:
        return stage
    source = record.get("source")
    if source:
        return str(source)
    return "none"


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    records, record_key = load_records(data)
    image_id_filter = None
    if args.image_ids:
        image_id_filter = {int(x.strip()) for x in args.image_ids.split(",") if x.strip()}

    selected = []
    for record in records:
        if args.source_stage is not None and record.get("source_stage") != args.source_stage:
            continue
        if args.source is not None and record.get("source") != args.source:
            continue
        if image_id_filter is not None and int(record["image_id"]) not in image_id_filter:
            continue
        selected.append(clean_for_relabel(record, args.keep_existing_vlm))

    selected_image_ids = {int(r["image_id"]) for r in selected}
    if "images" in data:
        images = [img for img in data.get("images", []) if int(img["id"]) in selected_image_ids]
    else:
        # qwen_label_crops.py only needs file_name/height/width embedded in each
        # annotation after _coco_to_predictions(), but keep a minimal image list
        # for COCO-style consistency.
        seen = {}
        for r in selected:
            image_id = int(r["image_id"])
            if image_id not in seen:
                seen[image_id] = {
                    "id": image_id,
                    "file_name": r.get("file_name") or f"{image_id:012d}.jpg",
                    "height": r.get("height", 0),
                    "width": r.get("width", 0),
                }
        images = list(seen.values())

    stage_counts = Counter(stage_bucket(r) for r in selected)
    source_counts = Counter(str(r.get("source", "none")) for r in selected)

    subset = {
        "info": {
            **data.get("info", {}),
            "description": "Extracted VLM/proposal subset",
            "source_json": str(input_path),
            "source_record_key": record_key,
            "filter_source": args.source,
            "filter_source_stage": args.source_stage,
            "filter_image_ids": sorted(image_id_filter) if image_id_filter else None,
            "keep_existing_vlm": args.keep_existing_vlm,
            "annotation_ids_preserved": True,
        },
        "licenses": data.get("licenses", []),
        "images": images,
        "annotations": selected,
        "categories": data.get("categories", [{"id": 1, "name": "proposal"}]),
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2, ensure_ascii=False)

    summary_path = output_path.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input": str(input_path),
                "output": str(output_path),
                "records_input": len(records),
                "records_selected": len(selected),
                "images_selected": len(images),
                "source_counts": dict(sorted(source_counts.items())),
                "stage_counts": dict(sorted(stage_counts.items())),
                "selected_image_ids": sorted(selected_image_ids),
                "keep_existing_vlm": args.keep_existing_vlm,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("input:", input_path)
    print("output:", output_path)
    print("records_input:", len(records))
    print("records_selected:", len(selected))
    print("images_selected:", len(images))
    print("source_counts:", dict(sorted(source_counts.items())))
    print("stage_counts:", dict(sorted(stage_counts.items())))
    print("saved summary:", summary_path)


if __name__ == "__main__":
    main()
