# FFT Energy Prompt Baseline

## Question

Does WGSM improve proposal recall because it uses localized multiscale wavelet
structure, or would a generic global high-frequency signal produce the same
benefit?

This baseline replaces only the 32-point weighted branch at `B=512`. The 480
uniform prompts, exact budget controller, SAM 2.1 Large, postprocessing, image
order, and LVIS metrics remain frozen.

## Paired variants

- `UniformOnly-128`: 512 uniform prompts after the CLI budget override.
- `Hybrid-M32-raw-u0.9375`: 480 uniform + 32 WGSM prompts.
- `Hybrid-FFT-Energy-u0.9375`: 480 uniform + 32 FFT-energy prompts.

The legacy `UniformOnly-128` name is retained for compatibility; the actual
budget is recorded as 512 in `summary.csv` and every smoke report.

## Frozen FFT operator

1. Read with OpenCV and convert BGR to grayscale explicitly.
2. Subtract the image mean and compute centered 2-D FFT.
3. Remove frequencies inside a radial cutoff of `0.10 * min(H, W)`.
4. Inverse transform, square the magnitude, apply `log1p`, and normalize.
5. Ignore the same 8-pixel border used by the uniform branch.
6. Select 32 maxima with deterministic circular NMS (`radius=8 px`).
7. If a tiny image cannot fit the requested points, halve NMS until the exact
   number of unique in-bounds coordinates is available; record this event.

The controller receives a single global FFT candidate pool. Because the pool
contains exactly the weighted budget, all 32 FFT points are selected; the
existing controller then builds and deduplicates the 480 uniform prompts.

## Diagnostics and invariants

Each FFT query retains `source_stage=FFT`, energy rank, normalized energy,
effective NMS radius, and the frozen configuration. `smoke_report.json` records
the energy distribution and selection diagnostics. Required invariants are:

- exactly 512 final queries;
- exactly 32 FFT queries and 480 uniform queries at `u=0.9375`;
- no duplicate FFT pixel and no out-of-bounds coordinate;
- identical downstream SAM and LVIS evaluation.

## Commands

Five-image end-to-end smoke test:

```bash
bash WGSM/run_fft_energy_pair.sh 5 fft_energy_pair_5img_b512
```

Generate 500-image proposals without starting another CPU-heavy LVIS evaluator:

```bash
bash WGSM/run_fft_energy_generate_only.sh 500 fft_energy_pair_500img_b512
```

Evaluate the saved run later:

```bash
bash WGSM/run_fft_energy_evaluate.sh fft_energy_pair_500img_b512
```

This is a frequency-family control, not a claim that FFT is intrinsically an
objectness model. If FFT ties WGSM, the contribution is likely generic spectral
saliency. If WGSM wins, the result supports localized multiscale structure as
the useful inductive bias.
