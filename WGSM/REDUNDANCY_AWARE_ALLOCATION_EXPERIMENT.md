# Redundancy-aware region allocation

## Question

Does reallocating the fixed WGSM budget away from strongly overlapping
sampling-region supports improve unique class-agnostic object coverage?

## Exact intervention

The comparator is `Hybrid-M32-raw-u0.9375`. The treatment
`Hybrid-M32-raw-u0.9375-RedundancyIoU` keeps the same 512-point budget, 480
uniform prompts, candidate pool, quality scores, QD selection, SAM checkpoint,
and postprocessing. Only the region score seen by quota allocation changes.

Regions are processed in descending original-score order. A later region with
support IoU at most 0.50 keeps its full score. Above 0.50, its score is softly
reduced according to normalized non-overlap, with a conservative lower factor
of 0.25. No region or candidate is hard-deleted, so the normal capacity,
redistribution, global dedup, and backfill contracts remain active.

## Diagnostics

The run records the number of penalized regions, selected queries from
penalized regions, selected region count, and mean selected score factor. If
the smoke test reports zero penalized selected queries, the intervention did
not reach allocation and must not be interpreted as a performance test.

## Run

```bash
bash WGSM/run_redundancy_iou_pair.sh
```

After a valid five-image smoke, run the paired 50-image pilot:

```bash
bash WGSM/run_redundancy_iou_pair.sh 50 redundancy_iou_pair_50img_b512
```

## Decision rule

Advance only if Small R50 improves over the paired comparator while Overall
R50 does not materially decrease. Proposal count, selected-region diversity,
and paired per-image changes are secondary diagnostics. A null result means
region-support overlap is not the dominant source of proposal redundancy; it
does not justify changing SAM postprocessing.

## V2 continuous penalty

The five-image V1 smoke observed maximum post-association support IoU 0.314, so
the 0.50 gate never activated. V2 uses `score_factor=max(0.50, 1-IoU)` for every
positive overlap. This is not a threshold fitted to the five images: it is the
original overlap-proportional formulation, with a conservative factor floor.
The runner now compares the baseline against `RedundancyContinuous`.
