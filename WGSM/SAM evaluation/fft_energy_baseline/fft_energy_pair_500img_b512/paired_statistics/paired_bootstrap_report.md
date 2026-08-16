# Paired LVIS statistical analysis

- Treatment: `Hybrid-FFT-Energy-u0.9375`
- References: `Hybrid-M32-raw-u0.9375`, `UniformOnly-128`
- Bootstrap resamples: 20,000
- Sign-flip permutations: 50,000
- Confidence level: 95.0%
- Random seed: 20260813
- Experimental unit: image (paired by image ID)
- Reported means and deltas below are macro averages over paired images.

## Pairing validation

| Scope | Comparison | Treatment rows | Reference rows | Pairs | Missing treatment | Missing reference |
|---|---|---:|---:|---:|---:|---:|
| overall | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | 486 | 486 | 486 | 0 | 0 |
| overall | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | 486 | 486 | 486 | 0 | 0 |
| small | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | 309 | 309 | 309 | 0 | 0 |
| small | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | 309 | 309 | 309 | 0 | 0 |
| medium | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | 342 | 342 | 342 | 0 | 0 |
| medium | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | 342 | 342 | 342 | 0 | 0 |
| large | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | 314 | 314 | 314 | 0 | 0 |
| large | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | 314 | 314 | 314 | 0 | 0 |

## Results

All recall values are shown as percentages; Δ and its CI are percentage points.

| Scope | Comparison | Metric | N | Reference | Treatment | Δ | 95% CI | p | Holm p | W/T/L |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R50 | 486 | 72.5913 | 72.9866 | +0.3953 | [-0.2866, 1.1539] | 0.294454 | 1 | 49/390/47 |
| overall | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R75 | 486 | 60.6679 | 61.5470 | +0.8790 | [0.0256, 1.8385] | 0.0583188 | 0.99142 | 45/401/40 |
| overall | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | mR | 486 | 56.2823 | 56.8808 | +0.5985 | [0.0341, 1.2447] | 0.0453391 | 0.816104 | 100/299/87 |
| overall | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R50 | 486 | 71.4780 | 72.9866 | +1.5086 | [0.2187, 2.7756] | 0.0207596 | 0.394432 | 105/312/69 |
| overall | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R75 | 486 | 59.8479 | 61.5470 | +1.6991 | [0.3464, 3.1175] | 0.0149397 | 0.298794 | 86/336/64 |
| overall | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | mR | 486 | 55.4800 | 56.8808 | +1.4008 | [0.4892, 2.3866] | 0.00315994 | 0.0663587 | 190/166/130 |
| small | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R50 | 309 | 48.0196 | 48.7910 | +0.7715 | [-0.6644, 2.2735] | 0.308774 | 1 | 46/220/43 |
| small | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R75 | 309 | 31.1077 | 31.9584 | +0.8508 | [-0.5413, 2.2976] | 0.256555 | 1 | 34/244/31 |
| small | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | mR | 309 | 29.3280 | 29.8741 | +0.5461 | [-0.3335, 1.4727] | 0.243755 | 1 | 71/181/57 |
| small | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R50 | 309 | 43.5608 | 48.7910 | +5.2303 | [2.0827, 8.4809] | 0.00165997 | 0.0365193 | 93/158/58 |
| small | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R75 | 309 | 27.7975 | 31.9584 | +4.1609 | [1.7406, 6.6932] | 0.00103998 | 0.0239195 | 70/189/50 |
| small | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | mR | 309 | 26.3741 | 29.8741 | +3.5000 | [1.7716, 5.3258] | 9.9998e-05 | 0.00239995 | 123/97/89 |
| medium | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R50 | 342 | 85.9185 | 85.7693 | -0.1492 | [-0.9538, 0.7519] | 0.758525 | 1 | 5/330/7 |
| medium | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R75 | 342 | 72.7355 | 73.1226 | +0.3871 | [-0.3937, 1.2028] | 0.355033 | 1 | 10/325/7 |
| medium | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | mR | 342 | 65.9371 | 66.1681 | +0.2310 | [-0.3468, 0.8336] | 0.455551 | 1 | 41/271/30 |
| medium | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R50 | 342 | 85.9823 | 85.7693 | -0.2131 | [-1.3825, 0.9784] | 0.730765 | 1 | 11/315/16 |
| medium | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R75 | 342 | 73.5638 | 73.1226 | -0.4412 | [-2.0336, 1.1068] | 0.588628 | 1 | 27/284/31 |
| medium | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | mR | 342 | 66.3300 | 66.1681 | -0.1618 | [-1.0768, 0.7214] | 0.731385 | 1 | 96/172/74 |
| large | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R50 | 314 | 95.5113 | 95.5909 | +0.0796 | [0.0000, 0.2389] | 1 | 1 | 1/313/0 |
| large | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | R75 | 314 | 86.2317 | 86.1786 | -0.0531 | [-0.8493, 0.8493] | 1 | 1 | 2/309/3 |
| large | Hybrid-FFT-Energy-u0.9375 vs Hybrid-M32-raw-u0.9375 | mR | 314 | 81.1063 | 81.4317 | +0.3254 | [-0.1486, 1.0308] | 0.385892 | 1 | 14/287/13 |
| large | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R50 | 314 | 94.7311 | 95.5909 | +0.8599 | [-0.0478, 1.9108] | 0.119938 | 1 | 8/303/3 |
| large | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | R75 | 314 | 85.9499 | 86.1786 | +0.2287 | [-1.7012, 2.2002] | 0.828503 | 1 | 11/293/10 |
| large | Hybrid-FFT-Energy-u0.9375 vs UniformOnly-128 | mR | 314 | 81.0065 | 81.4317 | +0.4252 | [-0.8535, 1.7815] | 0.538109 | 1 | 51/211/52 |

## Interpretation guardrails

- A confidence interval excluding zero supports a non-zero paired macro-average effect for this sampled subset.
- A confidence interval including zero is inconclusive; it does not prove equivalence.
- Win/tie/loss counts measure image-level direction, not GT-instance-weighted effect.
- Size rows use only images containing GT objects in that size group.
- These B512 mask-IoU statistics must not be numerically compared as if they were the supervisor's Production B4096 bbox-recall protocol.
- Multiple metrics and comparisons are reported; claims should emphasize effect sizes and CIs rather than p-values alone.
