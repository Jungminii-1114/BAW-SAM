"""Render the frozen 50-pilot -> 500-confirmation -> 4,809-final analysis design."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
OUT_PATH = (
    SCRIPT_DIR
    / "SAM evaluation/minival_proposal_protocol/minival500_b512_uniform_fraction_confirmatory_v1"
    / "confirmatory_analysis_design.png"
)


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def centered(draw, box, text, fnt, fill):
    x0, y0, x1, y1 = box
    bounds = draw.multiline_textbbox((0, 0), text, font=fnt, spacing=6, align="center")
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    draw.multiline_text(
        ((x0 + x1 - width) / 2, (y0 + y1 - height) / 2),
        text,
        font=fnt,
        fill=fill,
        spacing=6,
        align="center",
    )


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (1600, 660), (15, 20, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((60, 35), "B512 uniform-fraction validation protocol", font=font(34, True), fill=(245, 248, 252))
    draw.text(
        (60, 82),
        "Policy selection and confirmation are separated to prevent a 50-image pilot from becoming the final claim.",
        font=font(20),
        fill=(180, 191, 205),
    )

    boxes = [
        (60, 155, 460, 430),
        (600, 155, 1000, 430),
        (1140, 155, 1540, 430),
    ]
    fills = [(33, 65, 96), (30, 86, 76), (88, 60, 31)]
    titles = ["Discovery", "Confirmation", "Final validation"]
    bodies = [
        "50-image pilot\n\nChoose u0.875\nInspect H2-off and ratios\nEstimate uncertainty",
        "Disjoint 500 images\nseed = 20260804\n\nPrimary:\nSmall Recall@0.50\nu0.875 vs Uniform",
        "Official 4,809 images\n\nRequired before\nfull-minival headline\nor publication claim",
    ]
    for box, fill, title, body in zip(boxes, fills, titles, bodies):
        draw.rounded_rectangle(box, radius=24, fill=fill, outline=(135, 151, 170), width=2)
        centered(draw, (box[0], box[1] + 15, box[2], box[1] + 75), title, font(27, True), (255, 255, 255))
        centered(draw, (box[0] + 24, box[1] + 80, box[2] - 24, box[3] - 18), body, font(21), (235, 240, 245))

    for start, end in ((boxes[0], boxes[1]), (boxes[1], boxes[2])):
        y = (start[1] + start[3]) // 2
        x0, x1 = start[2] + 30, end[0] - 30
        draw.line((x0, y, x1, y), fill=(120, 196, 255), width=7)
        draw.polygon(((x1, y), (x1 - 22, y - 15), (x1 - 22, y + 15)), fill=(120, 196, 255))

    draw.rounded_rectangle((60, 485, 1540, 610), radius=18, fill=(24, 31, 42), outline=(76, 91, 108), width=2)
    footer = (
        "Frozen controls: same 512 point budget · custom AMG · same SAM/filter/NMS · bbox IoU≥0.50 · score≥0.50\n"
        "Primary inference: image-paired bootstrap, 10,000 resamples; u0.75/u0.9375 and common Top-K remain secondary."
    )
    centered(draw, (90, 500, 1510, 595), footer, font(19), (221, 228, 237))
    canvas.save(OUT_PATH, quality=95)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
