#!/usr/bin/env python3
"""Build the 5k LVIS minival annotation file from LVIS val + COCO val2017.

LVIS v1 val contains more images than COCO val2017.  The supervisor protocol
uses the 5,000-image minival subset corresponding to the images physically
present in ``data/val2017``.  This utility performs that deterministic filter
and fails unless the expected 5,000 images and 50,672 annotations are obtained.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvis-val", required=True)
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expect-images", type=int, default=5000)
    parser.add_argument("--expect-annotations", type=int, default=50672)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def image_id_from_path(path: Path) -> int:
    try:
        return int(path.stem)
    except ValueError as exc:
        raise ValueError(f"Image file does not have a numeric LVIS/COCO stem: {path}") from exc


def main() -> None:
    args = parse_args()
    lvis_val_path = Path(args.lvis_val).expanduser().resolve()
    image_dir = Path(args.img_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists; pass --overwrite to replace it: {output_path}")
    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    disk_path_by_id = {image_id_from_path(path): path for path in image_paths}
    disk_ids = set(disk_path_by_id)
    if len(disk_ids) != args.expect_images:
        raise RuntimeError(
            f"Image directory count mismatch: expected {args.expect_images:,}, "
            f"got {len(disk_ids):,} unique numeric IDs"
        )

    with lvis_val_path.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    source_images = source.get("images", [])
    source_annotations = source.get("annotations", [])
    source_by_id = {int(image["id"]): image for image in source_images}
    missing_ids = sorted(disk_ids - set(source_by_id))
    synthesized_images: dict[int, dict] = {}
    for image_id in missing_ids:
        image_path = disk_path_by_id[image_id]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read missing-LVIS image metadata: {image_path}")
        height, width = image.shape[:2]
        synthesized_images[image_id] = {
            "id": image_id,
            "file_name": image_path.name,
            "height": int(height),
            "width": int(width),
            "not_in_lvis_val_manifest": True,
        }

    selected_images = [
        source_by_id.get(image_id, synthesized_images[image_id])
        if image_id not in source_by_id
        else source_by_id[image_id]
        for image_id in sorted(disk_ids)
    ]
    selected_annotations = [
        annotation
        for annotation in source_annotations
        if int(annotation["image_id"]) in disk_ids
    ]
    if len(selected_images) != args.expect_images:
        raise RuntimeError(
            f"Filtered image count mismatch: expected {args.expect_images:,}, "
            f"got {len(selected_images):,}"
        )
    if len(selected_annotations) != args.expect_annotations:
        raise RuntimeError(
            f"Filtered annotation count mismatch: expected {args.expect_annotations:,}, "
            f"got {len(selected_annotations):,}. Do not use this file for the supervisor table."
        )

    output = dict(source)
    output["images"] = selected_images
    output["annotations"] = selected_annotations
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, separators=(",", ":"))
    os.replace(temporary_path, output_path)

    annotation_image_ids = {int(annotation["image_id"]) for annotation in selected_annotations}
    print(f"saved: {output_path}")
    print(f"images: {len(selected_images):,}")
    print(f"annotations: {len(selected_annotations):,}")
    print(f"images with annotations: {len(annotation_image_ids):,}")
    print(f"zero-GT images synthesized from val2017: {len(missing_ids):,}")
    print(f"categories retained: {len(output.get('categories', [])):,}")


if __name__ == "__main__":
    main()
