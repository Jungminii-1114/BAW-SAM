import cv2
import numpy as np
from ultralytics import SAM

from pathlib import Path

_JUNGMIN_ROOT = Path(__file__).resolve().parents[3]  # phase1_api_smoke -> SAM evaluation -> WGSM -> Jungmin
IMAGE_PATH = str(_JUNGMIN_ROOT / "data/val2017/000000000724.jpg")
CHECKPOINT = str(_JUNGMIN_ROOT / "sam2.1_l.pt")


# IMAGE_PATH = "data/val2017/000000000724.jpg"  # 500x375, 비정사각형이라 좌표계 버그를 잘 드러냄
# CHECKPOINT = "sam2.1_l.pt"

img = cv2.imread(IMAGE_PATH)
h, w = img.shape[:2]
print(f"image (H,W)=({h},{w})")

model = SAM(CHECKPOINT)  # 전체 스크립트에서 1번만 생성

test_points = {
    "pole":      (w // 2, h // 2),        # 표지판 기둥 근처
    "sign_face": (int(w * 0.5), int(h * 0.20)),  # 표지판 몸체 근처
}

for name, (x, y) in test_points.items():
    print(f"\n=== {name}: point (x,y)=({x},{y}) ===")
    results = model.predict(IMAGE_PATH, points=[[x, y]])  # multimask_output kwarg는
                                                            # 이 ultralytics 버전(8.4.102)에서
                                                            # SyntaxError 남 -- 기본값이 이미
                                                            # point당 mask 1개라 생략해도 됨
    r = results[0]
    masks = r.masks.data.cpu().numpy()  # (N, H, W) bool
    print("masks.shape:", masks.shape, "dtype:", masks.dtype)
    mask0 = masks[0]
    print("mask shape matches image (H,W)?", mask0.shape == (h, w))
    print("mask area (px):", int(mask0.sum()), "ratio:", mask0.sum() / (h * w))

    overlay = img.copy()
    m = mask0.astype(bool)
    overlay[m] = (0.5 * overlay[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.circle(overlay, (x, y), 6, (0, 0, 255), -1)
    out_path = f"sam_smoke_test_{name}.png"
    cv2.imwrite(out_path, overlay)
    print("saved:", out_path)
