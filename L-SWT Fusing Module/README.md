# L-SWT Fusing Module

`L-SWT Fusing Module` is the structural-response extraction component used by the BAW-SAM / WGSM pipeline.
It converts an input image into multi-scale, class-agnostic wavelet response maps that later drive thresholding,
connected-component extraction, cross-scale association, and wavelet-guided SAM prompt allocation.

In the current research framing, this module should be understood as the first stage of the pipeline:

```text
RGB / grayscale image
  ↓
Stationary Wavelet Transform (SWT)
  ↓
per-level detail response maps
  ↓
percentile-normalized structural responses
  ↓
WGSM threshold / morphology / CC / prompt-region generation
```

It does **not** perform object detection, SAM inference, VLM labeling, or evaluation. Its output is a set of structural cues.

---

## Why SWT is used

The goal of this module is to find image locations that contain strong local structure: edges, thin parts, texture discontinuities,
and small-object-like supports. These cues are class-agnostic and therefore fit the open-ended setting, where the system should not
assume a closed vocabulary of object categories before proposal generation.

SWT is useful here because it preserves spatial alignment across scales. Unlike a decimated wavelet transform, SWT does not downsample
feature maps after each level. This makes it easier for downstream modules to compare responses at different scales and associate
structural evidence back to the original image coordinates.

Important caveat from the experiments:

> Wavelet response is informative, but it is often boundary-biased. In the final WGSM design, wavelet cues are used conservatively as
> region-level guidance, not as a full replacement for uniform SAM prompts.

---

## Files

```text
L-SWT Fusing Module/
├── README.md   # this document
└── SWT.py      # SWT_generator and response-normalization dataclasses
```

`SWT.py` exposes a small library-style API. It does not define a CLI entry point.

---

## Main API

### `SWT_generator`

```python
from SWT import SWT_generator

generator = SWT_generator(
    img_path="/path/to/image.jpg",
    wavelet="haar",
    level=3,
    low_percentile=1.0,
    high_percentile=99.0,
    normalizatoin_e=1e-8,
    flat_span_threshold=1e-6,
    verbose=False,
)

levels = generator.generate()
```

Returns:

```python
{
    1: WaveletLevelData(...),
    2: WaveletLevelData(...),
    3: WaveletLevelData(...),
}
```

Level IDs are mapped so that:

- `level=1` corresponds to the finest structural scale;
- larger level IDs correspond to coarser structural scales.

This mapping is intentionally human-readable and differs from the raw order returned by `pywt.swt2`, which lists coarse coefficients first.

---

## Processing contract

For each image, `SWT_generator.generate()` performs the following operations.

1. Read the image as grayscale with OpenCV.
2. Convert pixel values to `float32` in `[0, 1]`.
3. Pad the image with reflection padding so that height and width are divisible by `2 ** level`.
4. Run `pywt.swt2` with the configured wavelet and number of levels.
5. Crop coefficients back to the original image size.
6. For each level, compute the response magnitude:

   ```text
   M_l = |cH_l| + |cV_l| + |cD_l|
   ```

7. Independently normalize each level with percentile normalization:

   ```text
   M_tilde_l = clip((M_l - p_low) / (p_high - p_low + epsilon), 0, 1)
   ```

8. Return one `WaveletLevelData` object per level.

The module intentionally does **not** fuse all levels into a single response map. Downstream WGSM modules need per-level maps so they can
perform scale-aware thresholding and cross-scale association.

---

## Data structures

### `WaveletLevelData`

Each SWT level is represented as:

```python
@dataclass
class WaveletLevelData:
    level: int
    cH: np.ndarray
    cV: np.ndarray
    cD: np.ndarray
    response_map: np.ndarray
    normalized_response: np.ndarray
    normalized_diagnostic: PercentileNormDiagnostic
    binary_map: Optional[np.ndarray] = None
    cleaned_binary_map: Optional[np.ndarray] = None
```

Important fields:

- `cH`, `cV`, `cD`: raw horizontal, vertical, and diagonal detail coefficients.
- `response_map`: raw structural response `M_l` after invalid-value sanitization.
- `normalized_response`: percentile-normalized response map `M_tilde_l`; this is the primary output consumed by WGSM.
- `normalized_diagnostic`: normalization metadata used for debugging degenerate or near-flat responses.

The `binary_map` and `cleaned_binary_map` fields are currently legacy placeholders. Thresholding and morphology are performed in the
WGSM modules, not inside `SWT.py`.

### `PercentileNormDiagnostic`

Normalization diagnostics include:

- configured percentile range;
- actual `p_low` and `p_high` values;
- percentile span;
- invalid-value count;
- whether the level was treated as degenerate;
- the degenerate reason, if any.

A level becomes degenerate when:

- no finite response values exist; or
- the percentile span is too small and would amplify noise into artificial structure.

---

## Connection to WGSM

This module is normally consumed by the WGSM proposal pipeline:

```text
L-SWT Fusing Module/SWT.py
  → WGSM thresholding
  → light morphology
  → connected components
  → cross-scale association
  → prompt-region generation
  → budget controller
  → SAM proposal generation
```

The key interface is the per-level `normalized_response` array. The downstream code treats it as a structural support map and uses it to
select candidate regions and prompt locations.

---

## Known implementation notes

- The constructor argument is currently named `normalizatoin_e` because of an early typo. Existing callers may depend on this spelling, so
  it has not been renamed in-place. A future cleanup can add a backward-compatible alias such as `normalization_epsilon`.
- `binary_map` and `cleaned_binary_map` are legacy dataclass fields and can be removed if no downstream code consumes them.
- This module should remain lightweight. Generated response images, masks, logs, JSONL proposals, and model checkpoints should not be
  committed to this directory.

---

## Minimal example

```python
from pathlib import Path
from SWT import SWT_generator

img_path = Path("data/val2017/000000397133.jpg")
levels = SWT_generator(str(img_path), level=3).generate()

for level_id, data in levels.items():
    print(level_id, data.normalized_response.shape, data.normalized_diagnostic)
```

Expected output shape for each level is the original image height and width.

---

## Repository hygiene

This directory should track only source code and documentation:

```text
README.md
SWT.py
```

Do not commit:

```text
__pycache__/
*.pyc
ad-hoc visualizations
experiment logs
large image dumps
model checkpoints
```
