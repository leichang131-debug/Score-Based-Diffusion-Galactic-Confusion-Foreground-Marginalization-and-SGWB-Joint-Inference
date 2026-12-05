# P6.5 R3 independent screening of the low-frequency proposal

The [frozen protocol](../../../../configs/research/route-b/tdcii-p6-proposal-screen.json) was committed before evaluation. It binds the original proposal, the R2 proposal, the historical holds, and the unchanged [R1 target](../p6-tdcii-sampler-r1/README.md). Both proposals were evaluated on the same two-day equal-arm P observation.

## Results

R2 completed screening and failed at least one admission gate. The unchanged proposal is ineligible for long chains. Use the registered results to design the conditional R4 kernel and qualify that kernel before R5.

| Metric | Original | R2 |
| --- | ---: | ---: |
| Importance ESS | 1356.0 | 188.1 |
| Importance ESS fraction | 8.277% | 1.148% |
| Estimated stationary mean acceptance, Direct MH | 37.146% | 34.062% |
| Estimated stationary mean acceptance, Delayed-acceptance MH | 34.864% | 31.992% |

| Historical hold | Method | Original exit | R2 exit | R2 exit lower bound | Improvement lower bound |
| --- | --- | ---: | ---: | ---: | ---: |
| -2.996448 | Direct MH | 0.135% | 51.432% | 50.542% | 50.407 pp |
| -2.996448 | Delayed-acceptance MH | 0.122% | 49.560% | 48.685% | 48.563 pp |
| -2.987299 | Direct MH | 0.800% | 27.544% | 26.918% | 26.118 pp |
| -2.987299 | Delayed-acceptance MH | 0.700% | 24.711% | 24.133% | 23.433 pp |

The maximum normalized weight rose from 1.873% to 7.105%. This concentration is consistent with the lower full-sample ESS despite stronger exits at the two known holds. The global acceptance point estimates are about 92% of the original, while the predeclared uncertainty-adjusted noninferiority gates fail for both methods. Both proposals had zero adaptive-solver failures.

Failed gates:

- `importance_ess_fraction`
- `direct_mh_stationary_acceptance`
- `delayed_acceptance_mh_stationary_acceptance`

The [screening receipt](screening.json) contains all decisions, uncertainty estimates, importance-weight tails, and likelihood counts. The [replay receipt](replay.json) independently reconstructs the proposal draws and decision.

## Design and decision rule

The original P proposal and the R2 tail proposal were frozen before this comparison. Each used 16,384 new independent draws in the R1 logit coordinates, with separate streams under namespace 2606593. Every draw was sent through both the cheap screen and the frozen full target. Drawing from q and keeping only cheap-screen passes would change the sampling measure and bias this comparison. A point that numerically reaches the prior boundary contributes zero importance weight and zero acceptance. Full-target failures abort the evaluation.

The replay archives store the frequency coordinate, log q, full log posterior and screen log posterior for each draw. The verifier reconstructs all proposal draws and log densities from the registered RNG keys, checks the held-point values, repeats 128 deterministic full and screen calls per model, and recomputes all decision statistics. It also reports importance ESS fractions across 32 disjoint batches as a stability diagnostic.

For one-step direct MH at a fixed historical hold x, the acceptance probability of candidate y is min(1, w(y)/w(x)), where w = π/q. The delayed probability is the product of the two ordinary delayed-acceptance factors using the frozen coarse screen. The exit probability averages the respective acceptance probabilities weighted by the indicator that y has log_fp at least −2.95. Acceptance within the low-frequency region therefore contributes to the mean acceptance statistic and contributes zero to the exit statistic. The evaluation integrates over the MH uniforms conditional on the drawn candidates.

Estimated stationary mean acceptance uses disjoint pairs of proposal draws and importance-weights the start. The ratio estimator symmetrizes the pair, with denominator w(x)+w(y). Monte Carlo error uses the independent-pair influence function. Exit means and differences use ordinary independent-draw Monte Carlo errors. Approximate one-sided bounds use multiplier 2.498 for the eight non-ESS comparisons. These are pilot Monte Carlo bounds and do not cover uncertainty from a different observation or model.

Eligibility requires normalized importance ESS of at least 10% for R2, a positive lower bound on exit improvement at both holds under both methods, a lower bound of at least 1% on each R2 exit probability, and a lower bound on stationary acceptance of at least 80% of the original for each method. The 10% gate applies to this finite screening sample. The audit also records proposal frequency counts, importance-weighted masses and raw and centered log(π/q) quantiles.

## Reproduce

Use the Full-Covariance Python environment with the frozen P3 fixture available. The output directory for the screen must be new.

```sh
export PYTHONPATH=src
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
artifact_dir="$(mktemp -d)/screen"
python scripts/research/route-b/screen-tdcii-p6-proposals.py --output "$artifact_dir"
python scripts/research/route-b/verify-tdcii-p6-proposal-screen.py --artifacts "$artifact_dir"
```
