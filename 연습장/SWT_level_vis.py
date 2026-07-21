import matplotlib.pyplot as plt
import numpy as np
import pywt
import os
import cv2
from skimage import data, color

sample_image = "000000001000.jpg"
image_path = "/mnt/nvme1/Jungmin/data/val2017"
sample_image_path = os.path.join(image_path, sample_image)

print(sample_image_path)
original_image = cv2.imread(sample_image_path, cv2.IMREAD_GRAYSCALE)

level = 3
h, w = original_image.shape
factor = 2 ** level
new_h = int(np.ceil(h / factor) * factor)
new_w = int(np.ceil(w / factor) * factor)

pad_h = new_h - h
pad_w = new_w - w
img_padded = cv2.copyMakeBorder(original_image, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_ISOLATED)

#coeffs = pywt.dwt2(original_image, "haar")
coeffs = pywt.swt2(img_padded, 'haar', 3)
response = np.zeros_like(img_padded, dtype=np.float32)

_, (cH, cV, cD) = coeffs
response += np.abs(cH) + np.abs(cV) + np.abs(cD)

response = response[:h, :w]

response = response - response.min()
response = response / (response.max() + 1e-8)


titles = [
    "Original Image",
    f"Approximation (cA_{level})",
    f"Horizontal Detail (cH_{level})"
    f"Vertical Detail (cV_{level})",
    f"Diagonal Detail (cD_{level})",
]

images = [original_image, cH, cV, cD]

fig = plt.figure(figsize=(12, 8))

for i, (img, title) in enumerate(zip(images, titles)):
    ax = fig.add_subplot(2, 3, i + 1)

    if i > 1:
        ax.imshow(np.abs(img), cmap="gray")
    else:
        ax.imshow(img, cmap="gray")

    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
# plt.show()는 원격에서 사용 불가 

plt.savefig("/mnt/nvme1/Jungmin/연습장/swt_level_vis.png", dpi=150)