import os
import sys
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import pywt
import time
import json
import argparse

from ultralytics import SAM
from SWT import SWT_generator

_WGSM_DIR = Path(__file__).resolve().parent / "WGSM"
if str(_WGSM_DIR) not in sys.path:
    sys.path.insert(0, str(_WGSM_DIR))

from budget_controller import RegionCandidate, RegionCandidatePool  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    #p.add_argument("--img-dir",    default="/home/ljm/datasets/coco/val2017")
    p.add_argument("--img-dir",    default="/mnt/nvme1/Jungmin/data/val2017")
    p.add_argument("--model",      default="sam2.1_l.pt")
    p.add_argument("--output-dir", default="outputs/SWT_basic")
    p.add_argument("--output",     default=None,
                   help="Override output JSON path (required when splitting across GPUs)")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--start-idx",  type=int, default=0,
                   help="Skip the first N images (for splitting work across GPUs)")
    p.add_argument("--extensions", nargs="+",
                   default=[".jpg", ".jpeg", ".png", ".bmp", ".webp"])

    g = p.add_argument_group("SAM generation")
    g.add_argument("--points-stride",   type=int,   default=64)

    # add batch size controller
    g.add_argument("--points-batch-size", type=int, default=64)
    g.add_argument("--crop-n-layers",   type=int,   default=0,
                   help="Sub-region crop layers (default 0 = full image only)")
    g.add_argument("--pred-iou-thresh", type=float, default=0.50)
    g.add_argument("--stability-thresh",type=float, default=0.75)
    g.add_argument("--gen-nms-thresh",  type=float, default=0.70)
    return p.parse_args()

# ===================== COCO helpers ========================

def coco_skeleton(model_name, args):
    return {"info": {"description":     "SAM 2.1 wavelet proposals (no post-processing)",
                     "model":           model_name,
                     "date_created":    time.strftime("%Y/%m/%d"),
                     "params": {
                         "points_stride":       args.points_stride,
                         "points_batch_size":   args.points_batch_size,
                         "crop_n_layers":       args.crop_n_layers,
                         "stability_thresh":    args.stability_thresh,
                         "gen_nms_thresh":      args.gen_nms_thresh,
                     }},
            "licenses": [], "images": [], "annotations": [],
            "categories": [{"id": 1, "name": "object", "supercategory": "object"}]}

def image_entry(img_id, name, h, w):
    return {"id": img_id, "file_name": name, "height": h, "width": w}


def ann_entry(ann_id, img_id, x1, y1, bw, bh, score, fill_ratio, rel_area):
    return {"id":          ann_id,
            "image_id":    img_id,
            "category_id": 1,
            "bbox":        [round(float(x1), 2), round(float(y1), 2),
                            round(float(bw), 2), round(float(bh), 2)],
            "area":        round(float(bw * bh), 2),
            "score":       round(float(score), 4),
            "fill_ratio":  round(float(fill_ratio), 4),
            "rel_area":    round(float(rel_area), 6),
            "segmentation": [], "iscrowd": 0}


# ========================= Visualization ============================


_PAL = [
    (255, 56, 56),(255,157, 51),( 54,203,205),( 57,209, 83),
    (181, 44,244),(255, 77,195),( 61,145,255),(255,195, 77),
    (145,235,140),(255,128,  0),(  0,200,255),(200,  0,200),
    (  0,255,128),(128,  0,255),(255,  0,128),(  0,128,255),
    (255,255,  0),(  0,255,255),(255,  0,255),(128,255,  0),
]

def draw_boxes(image, boxes, scores):
    canvas = image.copy()
    for idx, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = (int(v) for v in box)
        color = _PAL[idx % len(_PAL)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{float(score):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
        cv2.putText(canvas, label, (x1+2, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    return canvas
# ===========================================================

def build_fixed_budget_queries():
    pass

def get_diagonal(bbox: tuple[int, int, int, int]) -> float:
    return float(np.hypot(max(0, bbox.x2 - bbox.x1), max(0, bbox.y2 - bbox.y1)))

def build_region_candidate_pools(
    regions,          # list[SamplingRegionRecord] (sampling_region.py)
    h1_result,        # H1Result (H1.py)
    h2_result,        # H2Result (H2.py)
    h3_result,        # H3Result (H3.py)
    jitter_builder,   # JitterBuilder (Jitter.py), 이미 JitterConfig로 생성돼 있어야 함
    region_scores,    # dict[str, float] -- region_id -> s_k. Region_score.py(section 17)가
                      # 아직 구현되지 않았으므로 호출부가 직접 계산해서 넘긴다.
    image_shape,      # (H, W) -- Jitter가 흔든 점을 이미지 경계로 clip하는 데 필요

) -> list:
    """Base Pool 조립: H1+H2+H3 -> Jitter -> RegionCandidatePool.

    파이프라인 순서 (WGSM/README.md, HANDOFF_PROMPT.md 4.2절 참고):
        H1.candidates + H2.candidates + H3.candidates (단순 union)
        -> JitterBuilder.build(...) (region별 seed 선별 + optional jitter + region-local dedup)
        -> region_id로 groupby
        -> RegionCandidate(x, y, quality, source_stage, group_id, metadata)로 변환
        -> region_scores의 s_k를 붙여서 RegionCandidatePool로 wrap

    candidates가 하나도 없는 region도 빈 리스트로 포함시킨다 (budget_controller가 그런 region을
    starved_region으로 진단할 수 있어야 하므로, 여기서 조용히 걸러내면 안 된다).

    이 함수는 pool 조립만 책임진다 -- s_k 계산(Region_score.py)이나 실제 예산 배분
    (budget_controller.BudgetController.allocate)의 책임은 갖지 않는다.
    """
    all_candidates = h1_result.candidates + h2_result.candidates + h3_result.candidates
    jitter_result = jitter_builder.build(all_candidates, regions, image_shape)

    candidates_by_region: dict = {}
    for candidate in jitter_result.candidates:
        candidates_by_region.setdefault(candidate.region_id, []).append(candidate)

    
    pools = []
    for region in regions:
        region_candidates = [
            RegionCandidate(
                x=c.x,
                y=c.y,
                quality=c.quality,
                source_stage=c.source_stage,
                group_id=c.group_id,
                metadata=c.metadata,
            )
            for c in candidates_by_region.get(region.region_id, [])
        ]
        pools.append(
            RegionCandidatePool(
                region_id=region.region_id,
                score=region_scores.get(region.region_id, 0.0),
                candidates=region_candidates,
                region_diagonal=get_diagonal(region.base_support.bbox)
            )
        )
    return pools


def main():
    args = parse_args()

    img_dir = Path(args.img_dir)
    if not img_dir .is_dir():
        raise SystemExit(f"[ERROR] Not found: {img_dir}")

    date_str = time.strftime("%Y-%m-%d")
    out_dir = Path(args.output_dir)
    vis_dir = out_dir / f"{date_str}_visualizations"

    out_dir.mkdir(parents=True, exist_ok = True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    images = sorted({p for ext in args.extensions for p in list(img_dir.glob(f"*{ext}")) + list(img_dir.glob(f"*{ext.upper()}"))})

    if args.start_idx:
        images = images[args.start_idx:]
    if args.max_images:
        images = images[:args.max_images]
    if not images:
        raise SystemExit(f"[ERROR] No images found in {img_dir}")
    
    print(
        f"\nImages : {len(images)}  |  model={args.model}"
        f"\n── SAM generation ──────────────────────────────"
        f"\n  points-stride     = {args.points_stride}"
        f"\n  points-batch-size = {args.points_batch_size}"
        f"\n  crop-n-layers     = {args.crop_n_layers}"
        f"\n  pred-iou-thresh   = {args.pred_iou_thresh}"
        f"\n  stability-thresh  = {args.stability_thresh}"
        f"\n  gen-nms-thresh    = {args.gen_nms_thresh}"
        f"\n── No post-processing filters applied ──────────"
        f"\nOutput : {out_dir.resolve()}\n"
    )

    model = SAM(args.model)
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    model.predict(dummy, verbose=True)
    predictor = model.predictor

    coco = coco_skeleton(args.model, args)
    ann_id = 1
    total = 0

    # 메인 루프
    for img_path in images:
        try:
            img_id = int(img_path.stem)
        except ValueError:
            img_id = hash(img_path.name) & 0x7FFFFFFF

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"    [SKIP] {img_path.name}")
            continue

        ### Call SWT_generator Module
        output = SWT_generator(img_path=img_path)
        output = SWT_generator(img_path=img_path).generate()

        


        #print(f"\nOUTPUT: {output}")
        

        h, w        =img_bgr.shape[:2]
        image_area = float(h * w)
        coco["images"].append(image_entry(img_id, img_path.name, h, w))

        predictor.args.verbose = False

        n_raw = 0
        with torch.inference_mode():
            results = predictor(
                source=str(img_path),
                stream=True,
                points_stride           = args.points_stride,
                points_batch_size       = args.points_batch_size,
                crop_n_layers           = args.crop_n_layers,
                conf_thres              = args.pred_iou_thresh,
                stability_score_thresh  = args.stability_thresh,
                crop_nms_thresh         = args.gen_nms_thresh,
            )
            for r in results:
                r = r.cpu()

                if r.boxes is None or len(r.boxes) == 0:
                    continue
                confs = r.boxes.conf.cpu().numpy()
                xyxys = r.boxes.xyxy.cpu().numpy()

                # 기존 코드는 Segmentation mask는 살리지 않고 box만 넘겼는데, 우리는 WGSM에서 Mask 자체가
                # 필요하기 때문에 이 부분은 추후 살려야 함.

                #segs  = r.masks.data.cpu().numpy() if r.masks is not None else None
                segs = None

                for i, (conf, xyxy) in enumerate(zip(confs, xyxys)):
                    x1, y1, x2, y2 = xyxy
                    bw, bh = float(x2 - x1), float(y2 - y1)
                    bbox_area = max(bw * bh, 1.0)

                    # Precompute mask metrics so filter_proposals.py can filter later
                    if segs is not None and i < len(segs):
                        m = segs[i]
                        if m.shape[:2] != (h, w):
                            m = cv2.resize(m.astype(np.uint8), (w, h),
                                        interpolation=cv2.INTER_NEAREST)
                        mask_px   = float(m.astype(bool).sum())
                        fill_ratio = mask_px / bbox_area
                        rel_area   = mask_px / image_area
                    else:
                        fill_ratio = 1.0
                        rel_area   = bbox_area / image_area

                    coco["annotations"].append(
                        ann_entry(ann_id, img_id, x1, y1, bw, bh,
                                conf, fill_ratio, rel_area))
                    ann_id += 1
                    n_raw  += 1
        del results
        try:
            del r, confs, xyxys, segs
        except NameError:
            pass
    
        torch.cuda.empty_cache()

        total += n_raw

        # Visualise raw boxes (draw all of them)
        if n_raw > 0:
            raw_boxes  = np.array([[a["bbox"][0], a["bbox"][1],
                                    a["bbox"][0]+a["bbox"][2],
                                    a["bbox"][1]+a["bbox"][3]]
                                   for a in coco["annotations"]
                                   if a["image_id"] == img_id], dtype=np.float32)
            raw_scores = np.array([a["score"] for a in coco["annotations"]
                                   if a["image_id"] == img_id])
            vis = draw_boxes(img_bgr, raw_boxes, raw_scores)
        else:
            vis = img_bgr

        cv2.imwrite(str(vis_dir / img_path.name), vis)
        print(f"  [{img_id:>6}] {img_path.name:<30}  proposals={n_raw}")

    json_path = Path(args.output) if args.output else out_dir / f"{date_str}_sam_proposals_raw.json"
    with open(json_path, "w") as f:
        json.dump(coco, f, indent=2)

    print(f"\nDone.  Total proposals : {total}"
          f"\nJSON  → {json_path.resolve()}"
          f"\nVis   → {vis_dir.resolve()}")



if __name__ == "__main__":
    main()