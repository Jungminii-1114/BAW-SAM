# Interiorized Prompt Correction — controlled experiment

## Research question

Can the useful structural signal in H2 be retained while correcting H2 points
that lie outside or too close to the boundary of their class-agnostic WGSM
support?

Phase 23F supplies the causal motivation: query hit rate rose sharply when a
point crossed from immediately outside the true segmentation boundary to the
inside. Ground truth cannot be used at inference time, so this experiment uses
the pre-existing WGSM region support as a proxy. No GT annotation participates
in candidate correction.

## Frozen components

- response operator, threshold, morphology, connected components, association
- H1/H2/H3 generation and candidate quality
- region score, quota allocation, uniform fraction, total point budget
- SAM checkpoint and AMG settings
- proposal filtering and evaluation metric

Only the coordinates of shallow/outside H2 candidates change. H1 and H3 are
frozen because Phase 23F found that they already provide useful query-level
coverage.

## Policies

- `Hybrid-M32-raw-u0.9375`: unchanged comparator
- `Hybrid-M32-raw-u0.9375-H2InteriorD3`: primary conservative correction
- `Hybrid-M32-raw-u0.9375-H2InteriorD5`: preregistered depth sensitivity check
- `UniformOnly-128`: external baseline under the same CLI point budget

The five-image smoke showed that the natural controller selected only four H2
queries across 160 weighted slots.  The follow-up therefore adds an exact
paired exposure diagnostic:

- `Hybrid-M32-raw-u0.9375-H2Min8`: force at least 8 H2 queries, no correction
- `Hybrid-M32-raw-u0.9375-H2Min8-InteriorD3`: the identical selected H2 set,
  corrected only after selection

At `B=512`, `H2Min8` occupies 8 of 32 weighted slots and never replaces any of
the 480 uniform safety-net prompts.  It is a causal diagnostic, not yet the
production method.

For each H2 candidate, the implementation finds the nearest pixel in the same
WGSM support that reaches the requested support depth. If the support is too
thin, it chooses the deepest reachable support pixel within 24 px. A move is
accepted only when support depth increases by at least 0.5 px. Candidates that
already satisfy the requested depth remain unchanged.

Both D3 and D5 alternatives are precomputed on the shared candidate pool, but
the original coordinates are never overwritten. BudgetController first selects
from the original shared pool; the selected variant materializes exactly one
alternative only after selection. This guarantees paired arms use identical
candidate identities and differ only in coordinates.

## H2Min8 smoke command

```bash
python WGSM/evaluate_budget_controller_with_sam.py \
  --variants Hybrid-M32-raw-u0.9375-H2Min8,Hybrid-M32-raw-u0.9375-H2Min8-InteriorD3 \
  --total-budget 512 --max-images 5 --save-masks \
  --output-dir "WGSM/SAM evaluation/interiorized_prompt" \
  --run-name h2min8_pair_5img_b512
```

Required invariants: both variants have `H2=8`, the same non-interiorized
candidate identities, 512 total points, zero out-of-bounds points, and the D3
arm reports positive moved count and depth gain.

## Provenance contract

Every corrected candidate records:

- policy and correction reason
- original and corrected coordinates
- support depth before and after correction
- target depth and actual shift
- availability and whether a move was applied
- all original H2 pair/jitter metadata

The summary also reports selected H2 correction count, mean shift, and mean
before/after depth. These fields must be checked before interpreting recall.

## Execution order

### 1. Unit and syntax checks

```bash
PYTHONPATH="$PWD/WGSM:$PWD" python -m unittest WGSM.test_interiorized_prompt -v
python -m py_compile \
  WGSM/interiorized_prompt.py \
  WGSM/evaluate_budget_controller_with_sam.py \
  WGSM/generate_minival_guided_amg_proposals.py
```

### 2. Five-image point-prompt smoke

This validates coordinates, budget, provenance, and mask generation. It is not
the paper metric.

```bash
python WGSM/evaluate_budget_controller_with_sam.py \
  --variants UniformOnly-128,Hybrid-M32-raw-u0.9375,Hybrid-M32-raw-u0.9375-H2InteriorD3,Hybrid-M32-raw-u0.9375-H2InteriorD5 \
  --total-budget 512 \
  --max-images 5 \
  --save-masks \
  --output-dir "WGSM/SAM evaluation/interiorized_prompt" \
  --run-name smoke_5img_b512
```

Required smoke checks:

- all variants use exactly 512 points per image
- no out-of-bounds points and `final_shortfall=0`
- original/Uniform have zero `interiorized_moved_count`
- D3/D5 select at least some materialized H2 candidates
- selected after-depth is greater than before-depth
- H1/H3 coordinates and metadata are unchanged

### 3. Pilot and held-out protocol

Use `generate_minival_guided_amg_proposals.py` with `custom_amg`, the frozen
SAM thresholds from Phase 23, and an explicit image selector. D3 is the primary
policy and D5 is secondary. Select a policy on a pilot only; report performance
on a disjoint held-out set. Do not tune target depth on the held-out set.

Primary metric:

- bbox-area Small class-agnostic proposal Recall@0.50

Guardrails:

- Overall Recall@0.50 must not decrease materially
- proposal count and common global Top-K should be reported
- paired image bootstrap confidence intervals are required
- report both bbox-area and annotation-area size definitions

## Decision rule

Interiorization advances only if it improves held-out Small recall with a
paired 95% confidence interval whose lower bound is above zero, while Overall
recall does not show a meaningful loss. Otherwise retain the result as a
geometry diagnostic rather than a claimed method improvement.
