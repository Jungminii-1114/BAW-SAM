import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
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
ANALYSIS_DIR = THIS_DIR / "SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_analysis"
OUT_DIR = THIS_DIR / "SAM evaluation/phase8_rank_vs_raw_provenance/rank_vs_raw_8img_overlay"
ANN_PATH = ROOT / "data/annotations/lvis_v1_val.json"
IMAGE_DIR = ROOT / "data/val2017"

RAW_VARIANT = "Hybrid-M32-raw"
RANK_VARIANT = "Hybrid-M32-rank_percentile"

IMAGE_STEMS = [
    "000000005037",
    "000000001268",
    "000000003553",
    "000000004795",
    "000000001584",
    "000000002157",
    "000000002006",
    "000000000139",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.50, choices=[0.50, 0.75])
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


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


def load_lvis_index() -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    lvis = load_json(ANN_PATH)
    images_by_id = {img["id"]: img for img in lvis["images"]}
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in lvis["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    return images_by_id, anns_by_image


def load_postprocessed_union(variant: str, image_stem: str, postprocessor: Postprocessor) -> tuple[np.ndarray, dict[str, Any]]:
    mask_path = RUN_DIR / variant / image_stem / "masks.npz"
    data = np.load(mask_path)
    masks = data["masks"]
    scores = data["scores"]
    result = postprocessor.apply(masks, scores, masks.shape[1:])
    union = np.any(result.masks, axis=0) if result.masks.shape[0] else np.zeros(masks.shape[1:], dtype=bool)
    return union, {
        "pred_after": int(result.masks.shape[0]),
        "removed_by_quality": int(result.diagnostics.removed_by_quality_count),
        "removed_by_size": int(result.diagnostics.removed_by_size_count),
        "removed_by_duplicate": int(result.diagnostics.removed_by_duplicate_count),
    }


def blend_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    out = image.copy()
    color_arr = np.zeros_like(out)
    color_arr[..., 0] = color[0]
    color_arr[..., 1] = color[1]
    color_arr[..., 2] = color[2]
    out[mask] = ((1.0 - alpha) * out[mask] + alpha * color_arr[mask]).astype(np.uint8)
    return out


def draw_header(panel: Image.Image, text: str) -> None:
    draw = ImageDraw.Draw(panel)
    draw.rectangle([0, 0, panel.width, 34], fill=(0, 0, 0))
    draw.text((8, 10), text, fill=(255, 255, 255))


def draw_point(
    image: np.ndarray,
    x: Any,
    y: Any,
    color: tuple[int, int, int],
    radius: int = 6,
    thickness: int = -1,
) -> None:
    if x in (None, "") or y in (None, ""):
        return
    px = int(round(float(x)))
    py = int(round(float(y)))
    cv2.circle(image, (px, py), radius, color, thickness)
    cv2.circle(image, (px, py), radius + 2, (0, 0, 0), 1)


def draw_legend(panel: Image.Image, threshold: float) -> None:
    draw = ImageDraw.Draw(panel)
    y0 = panel.height - 62
    draw.rectangle([0, y0, panel.width, panel.height], fill=(0, 0, 0))
    lines = [
        f"IoU threshold = {threshold:.2f}",
        "cyan: rank-only   magenta: raw-only   yellow: shared",
        "red overlay: LVIS GT union   green overlay: postprocessed SAM mask union",
    ]
    for i, line in enumerate(lines):
        draw.text((8, y0 + 8 + i * 16), line, fill=(255, 255, 255))


def main() -> None:
    args = parse_args()
    threshold = args.threshold

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    details = load_json(ANALYSIS_DIR / "rank_vs_raw_hit_details.json")
    details_by_image: dict[str, list[dict[str, Any]]] = {}
    for row in details:
        if abs(float(row["threshold"]) - threshold) < 1e-9:
            details_by_image.setdefault(row["image_stem"], []).append(row)

    images_by_id, anns_by_image = load_lvis_index()
    pp = Postprocessor(PostprocessConfig())

    manifest = []

    for image_stem in IMAGE_STEMS:
        image_id = int(image_stem)
        image = np.array(Image.open(IMAGE_DIR / f"{image_stem}.jpg").convert("RGB"))
        h, w = image.shape[:2]

        anns = anns_by_image.get(image_id, [])
        gt_masks = [decode_lvis_ann(ann, h, w) for ann in anns]
        gt_union = np.any(np.stack(gt_masks, axis=0), axis=0) if gt_masks else np.zeros((h, w), dtype=bool)

        raw_union, raw_diag = load_postprocessed_union(RAW_VARIANT, image_stem, pp)
        rank_union, rank_diag = load_postprocessed_union(RANK_VARIANT, image_stem, pp)

        gt_panel_np = blend_mask(image, gt_union, (255, 0, 0), alpha=0.45)
        for ann in anns:
            x, y, bw, bh = ann.get("bbox", [0, 0, 0, 0])
            cv2.rectangle(gt_panel_np, (int(x), int(y)), (int(x + bw), int(y + bh)), (255, 220, 220), 1)

        raw_panel_np = blend_mask(image, raw_union, (0, 255, 0), alpha=0.45)
        rank_panel_np = blend_mask(image, rank_union, (0, 255, 0), alpha=0.45)

        image_rows = details_by_image.get(image_stem, [])
        counters = {
            "rank_only": 0,
            "raw_only": 0,
            "shared": 0,
            "both_missed": 0,
        }

        for row in image_rows:
            relation = row["hit_relation"]
            counters[relation] = counters.get(relation, 0) + 1

            if relation == "rank_only":
                draw_point(rank_panel_np, row.get("rank_x"), row.get("rank_y"), (0, 255, 255), radius=6)
            elif relation == "raw_only":
                draw_point(raw_panel_np, row.get("raw_x"), row.get("raw_y"), (255, 0, 255), radius=6)
            elif relation == "shared":
                draw_point(raw_panel_np, row.get("raw_x"), row.get("raw_y"), (255, 255, 0), radius=5)
                draw_point(rank_panel_np, row.get("rank_x"), row.get("rank_y"), (255, 255, 0), radius=5)

        gt_panel = Image.fromarray(gt_panel_np)
        raw_panel = Image.fromarray(raw_panel_np)
        rank_panel = Image.fromarray(rank_panel_np)

        draw_header(gt_panel, f"{image_stem} | LVIS GT union | GT={len(anns)}")
        draw_header(
            raw_panel,
            f"raw | kept={raw_diag['pred_after']} | raw-only={counters.get('raw_only', 0)} shared={counters.get('shared', 0)}",
        )
        draw_header(
            rank_panel,
            f"rank_percentile | kept={rank_diag['pred_after']} | rank-only={counters.get('rank_only', 0)} shared={counters.get('shared', 0)}",
        )

        panel_w, panel_h = gt_panel.size
        canvas = Image.new("RGB", (panel_w * 3, panel_h), (255, 255, 255))
        canvas.paste(gt_panel, (0, 0))
        canvas.paste(raw_panel, (panel_w, 0))
        canvas.paste(rank_panel, (panel_w * 2, 0))
        draw_legend(canvas, threshold)

        out_path = OUT_DIR / f"{image_stem}_raw_vs_rank_provenance_thr{threshold:.2f}.png"
        canvas.save(out_path)

        manifest.append(
            {
                "image_stem": image_stem,
                "image_id": image_id,
                "threshold": threshold,
                "gt_count": len(anns),
                "rank_only": counters.get("rank_only", 0),
                "raw_only": counters.get("raw_only", 0),
                "shared": counters.get("shared", 0),
                "both_missed": counters.get("both_missed", 0),
                "raw_pred_after": raw_diag["pred_after"],
                "rank_pred_after": rank_diag["pred_after"],
                "path": str(out_path),
            }
        )

        print("saved:", out_path)

    manifest_path = OUT_DIR / f"overlay_manifest_thr{threshold:.2f}.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("saved manifest:", manifest_path)


if __name__ == "__main__":
    main()
