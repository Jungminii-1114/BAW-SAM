"""Visualize small-GT wins exchanged by Uniform and Hybrid-u0.875 at B512.

The 50-image pilot showed almost identical aggregate recall, but the aggregate
number hides *which* GT instances each policy recovers.  This script makes the
comparison auditable on the original images.  It selects images containing
small GT boxes recovered by only one policy and renders paired panels with the
same score/IoU protocol used by the proposal-recall evaluator.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
PROTOCOL_DIR = SCRIPT_DIR / "SAM evaluation/minival_proposal_protocol"
BASELINE_DIR = PROTOCOL_DIR / "minival50_prompt_budget_curve_v2_corrected/B512"
REFINEMENT_DIR = PROTOCOL_DIR / "minival50_b512_uniform_fraction_refinement_v1"

GT_PATH = ROOT / "data/annotations/lvis_v1_minival.json"
IMAGE_DIR = ROOT / "data/val2017"
UNIFORM_JSONL = (
    BASELINE_DIR
    / "minival50_prompt_budget_curve_v2_corrected_B512_UniformOnly-128_part00000_custom_amg.jsonl"
)
HYBRID_JSONL = (
    REFINEMENT_DIR
    / "minival50_b512_uniform_fraction_refinement_v1_Hybrid-M32-raw-u0.875_part00000_custom_amg.jsonl"
)
OUT_DIR = PROTOCOL_DIR / "minival50_u0875_vs_uniform_small_gt_visualization_v1"

SCORE_THRESHOLD = 0.50
IOU_THRESHOLD = 0.50
SMALL_BBOX_AREA_MAX = 32 * 32
MAX_IMAGES_PER_DIRECTION = 3

COLORS = {
    "proposal": (70, 170, 255, 85),
    "hit": (40, 230, 90, 255),
    "miss": (255, 60, 60, 255),
    "exclusive": (255, 210, 30, 255),
    "uniform": (0, 235, 210, 190),
    "H1": (255, 145, 35, 235),
    "H2": (255, 65, 190, 235),
    "H3": (255, 235, 45, 235),
    "weighted": (255, 235, 45, 235),
}


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = map(float, box)
    return [x, y, x + w, y + h]


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_jsonl(path: Path) -> dict[int, dict]:
    records: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record["image"]["id"])] = record
    return records


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def kept_boxes(record: dict) -> list[list[float]]:
    return [
        xywh_to_xyxy(ann["bbox"])
        for ann in record.get("annotations", [])
        if float(ann.get("score", 0.0)) >= SCORE_THRESHOLD
    ]


def find_hits(gt_boxes: list[list[float]], proposal_boxes: list[list[float]]) -> list[bool]:
    return [
        any(iou_xyxy(gt_box, proposal_box) >= IOU_THRESHOLD for proposal_box in proposal_boxes)
        for gt_box in gt_boxes
    ]


def draw_panel(
    base: Image.Image,
    record: dict,
    gt_boxes: list[list[float]],
    hits: list[bool],
    exclusive_indices: set[int],
    title: str,
) -> Image.Image:
    panel = base.copy()
    draw = ImageDraw.Draw(panel, "RGBA")

    for ann in record.get("annotations", []):
        if float(ann.get("score", 0.0)) >= SCORE_THRESHOLD:
            draw.rectangle(xywh_to_xyxy(ann["bbox"]), outline=COLORS["proposal"], width=1)

    for query in record.get("final_queries", []):
        stage = query.get("source_stage")
        source = query.get("source", "uniform")
        key = stage if stage in {"H1", "H2", "H3"} else source
        color = COLORS.get(key, COLORS["uniform"])
        x, y = float(query["x"]), float(query["y"])
        radius = 2.4 if source == "weighted" else 1.8
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    for index, (box, hit) in enumerate(zip(gt_boxes, hits)):
        color = COLORS["hit"] if hit else COLORS["miss"]
        width = 5 if index in exclusive_indices else 3
        draw.rectangle(box, outline=color, width=width)
        if index in exclusive_indices:
            x0, y0, _, _ = box
            draw.rectangle((x0, max(0, y0 - 17), x0 + 52, y0), fill=(0, 0, 0, 190))
            draw.text((x0 + 3, max(0, y0 - 16)), "ONLY", fill=COLORS["exclusive"], font=load_font(11, True))

    header_h = 38
    header = Image.new("RGB", (panel.width, header_h), (18, 18, 18))
    header_draw = ImageDraw.Draw(header)
    header_draw.text((8, 4), title, fill=(255, 255, 255), font=load_font(14, True))
    header_draw.text(
        (8, 22),
        f"small GT hit {sum(hits)}/{len(hits)} | retained proposals {len(kept_boxes(record))}",
        fill=(210, 210, 210),
        font=load_font(11),
    )

    canvas = Image.new("RGB", (panel.width, panel.height + header_h), (18, 18, 18))
    canvas.paste(header, (0, 0))
    canvas.paste(panel, (0, header_h))
    return canvas


def make_pair(
    image_id: int,
    direction: str,
    gt_boxes: list[list[float]],
    uniform_hits: list[bool],
    hybrid_hits: list[bool],
    uniform_record: dict,
    hybrid_record: dict,
) -> Image.Image:
    image_path = IMAGE_DIR / f"{image_id:012d}.jpg"
    base = Image.open(image_path).convert("RGB")
    if direction == "hybrid_only":
        exclusive = {i for i, (u, h) in enumerate(zip(uniform_hits, hybrid_hits)) if h and not u}
        headline = "Hybrid-u0.875-only small-GT recovery"
    else:
        exclusive = {i for i, (u, h) in enumerate(zip(uniform_hits, hybrid_hits)) if u and not h}
        headline = "Uniform-only small-GT recovery"

    panels = [
        draw_panel(base, uniform_record, gt_boxes, uniform_hits, exclusive, "Uniform B512"),
        draw_panel(base, hybrid_record, gt_boxes, hybrid_hits, exclusive, "Hybrid M32 raw u0.875 B512"),
    ]
    gutter = 8
    pair = Image.new("RGB", (panels[0].width * 2 + gutter, panels[0].height), (10, 10, 10))
    pair.paste(panels[0], (0, 0))
    pair.paste(panels[1], (panels[0].width + gutter, 0))

    title_h = 48
    title = Image.new("RGB", (pair.width, title_h), (8, 8, 8))
    title_draw = ImageDraw.Draw(title)
    title_draw.text(
        (8, 4),
        f"{image_id:012d}.jpg | {headline} | exclusive GT={len(exclusive)}",
        fill=(255, 255, 255),
        font=load_font(14, True),
    )
    title_draw.text(
        (8, 25),
        "GT: green=hit, red=miss, thick/ONLY=policy-exclusive | points: teal=uniform, orange=H1, magenta=H2, yellow=H3",
        fill=(220, 220, 220),
        font=load_font(11),
    )
    result = Image.new("RGB", (pair.width, pair.height + title_h), (8, 8, 8))
    result.paste(title, (0, 0))
    result.paste(pair, (0, title_h))
    return result


def make_montage(images: list[Image.Image], out_path: Path) -> None:
    if not images:
        return
    width = 1200
    resized = []
    for image in images:
        scale = min(1.0, width / image.width)
        resized.append(image.resize((int(image.width * scale), int(image.height * scale))))
    canvas_h = sum(image.height for image in resized) + 12 * (len(resized) - 1)
    canvas = Image.new("RGB", (max(image.width for image in resized), canvas_h), (6, 6, 6))
    y = 0
    for image in resized:
        canvas.paste(image, (0, y))
        y += image.height + 12
    canvas.save(out_path, quality=95)


def main() -> None:
    for required in (GT_PATH, UNIFORM_JSONL, HYBRID_JSONL):
        if not required.exists():
            raise FileNotFoundError(required)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in gt["annotations"]:
        if float(ann["bbox"][2]) * float(ann["bbox"][3]) < SMALL_BBOX_AREA_MAX:
            gt_by_image[int(ann["image_id"])].append(ann)

    uniform = load_jsonl(UNIFORM_JSONL)
    hybrid = load_jsonl(HYBRID_JSONL)
    common_ids = sorted(set(uniform) & set(hybrid) & set(gt_by_image))

    candidates: dict[str, list[dict]] = {"hybrid_only": [], "uniform_only": []}
    details: dict[int, dict] = {}
    for image_id in common_ids:
        gt_boxes = [xywh_to_xyxy(ann["bbox"]) for ann in gt_by_image[image_id]]
        uniform_hits = find_hits(gt_boxes, kept_boxes(uniform[image_id]))
        hybrid_hits = find_hits(gt_boxes, kept_boxes(hybrid[image_id]))
        hybrid_only = sum(h and not u for u, h in zip(uniform_hits, hybrid_hits))
        uniform_only = sum(u and not h for u, h in zip(uniform_hits, hybrid_hits))
        details[image_id] = {
            "gt_boxes": gt_boxes,
            "uniform_hits": uniform_hits,
            "hybrid_hits": hybrid_hits,
            "hybrid_only": hybrid_only,
            "uniform_only": uniform_only,
        }
        if hybrid_only:
            candidates["hybrid_only"].append(
                {"image_id": image_id, "exclusive": hybrid_only, "opposite": uniform_only, "small_gt": len(gt_boxes)}
            )
        if uniform_only:
            candidates["uniform_only"].append(
                {"image_id": image_id, "exclusive": uniform_only, "opposite": hybrid_only, "small_gt": len(gt_boxes)}
            )

    selections: dict[str, list[dict]] = {}
    all_rendered: list[Image.Image] = []
    for direction in ("hybrid_only", "uniform_only"):
        ranked = sorted(
            candidates[direction],
            key=lambda row: (row["exclusive"], -row["opposite"], row["small_gt"], -row["image_id"]),
            reverse=True,
        )
        selections[direction] = ranked[:MAX_IMAGES_PER_DIRECTION]
        rendered: list[Image.Image] = []
        for row in selections[direction]:
            image_id = row["image_id"]
            item = details[image_id]
            image = make_pair(
                image_id,
                direction,
                item["gt_boxes"],
                item["uniform_hits"],
                item["hybrid_hits"],
                uniform[image_id],
                hybrid[image_id],
            )
            out_path = OUT_DIR / f"{direction}_{image_id:012d}.png"
            image.save(out_path, quality=95)
            rendered.append(image)
            all_rendered.append(image)
            print("saved:", out_path)
        make_montage(rendered, OUT_DIR / f"montage_{direction}.png")

    make_montage(all_rendered, OUT_DIR / "montage_policy_exclusive_small_gt.png")
    manifest = {
        "protocol": {
            "small_definition": "GT bbox area < 32^2 pixels",
            "proposal_score_threshold": SCORE_THRESHOLD,
            "bbox_iou_threshold": IOU_THRESHOLD,
            "uniform_jsonl": str(UNIFORM_JSONL.relative_to(ROOT)),
            "hybrid_jsonl": str(HYBRID_JSONL.relative_to(ROOT)),
        },
        "candidate_image_counts": {key: len(value) for key, value in candidates.items()},
        "selections": selections,
    }
    (OUT_DIR / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("saved:", OUT_DIR / "selection_manifest.json")


if __name__ == "__main__":
    main()
