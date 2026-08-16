# Candidate-level global diversity

## Research question

Does extending quality-diversity selection across region boundaries reduce
spatially redundant weighted prompts and improve unique GT coverage?

## Controlled comparison

- Baseline: `Hybrid-M32-raw-u0.9375`
- Treatment: `Hybrid-M32-raw-u0.9375-GlobalCandidateDiversity`

Both use B=512, 480 uniform prompts, 32 weighted prompts, the same region
quotas, active-region set, candidates, raw qualities, alpha=0.65, SAM, and
postprocessing. Baseline diversity sees only candidates previously selected in
the current region. Treatment additionally sees weighted prompts already
selected from higher-score regions.

Regions are visited deterministically by descending region score. Global
distance is normalized by `sqrt(image_area / weighted_budget)`, a budget-aware
spacing scale rather than a fitted pixel radius. The candidate score remains
`alpha*quality + (1-alpha)*diversity`.

## Execution

```bash
bash WGSM/run_global_candidate_diversity_pair.sh
```

After confirming nonzero `GLOBAL_DIVERSITY_DIAG` and actual point-set changes,
run the paired 500-image evaluation:

```bash
nohup bash WGSM/run_global_candidate_diversity_pair.sh 500 global_candidate_diversity_pair_500img_b512 > ~/khs-jm/global_diversity_500.log 2>&1 < /dev/null &
```

## Decision rule

Advance only if Small R50 improves and Overall R50 does not materially fall.
R75/mR, proposal count, and per-image paired changes are guardrails. A null
result indicates the remaining bottleneck is not point-level spatial collapse
under the fixed 32-query weighted supplement.
