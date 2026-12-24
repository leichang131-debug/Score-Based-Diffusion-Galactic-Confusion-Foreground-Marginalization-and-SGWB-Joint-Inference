# v1.9.1 Item 05 · two fresh ACC-aware confirmations

**Both fresh confirmation batches passed. Item 06 is eligible to start.**

LC5.9 formal sampling and the original P6.6.6 long chains remain paused.

The two registered roots supplied 16 independent transition streams for the same two-day, equal-arm
G and P observations, with five retained frequency bins per day and a 60-real-dimensional
likelihood. The normalized likelihood, ten-parameter prior and qualified proposal match the accepted
ACC-aware formal run. Each quartet started with 12,288 steps per chain and discarded its first 256 steps.
Extension required an independently verified pass of the original continuation rule.

[Protocol](../../../../configs/research/route-b/protocol-05-acc-confirmations.md) · [Registry](../../../../configs/research/route-b/tdcii-v191-step05-acc-confirmations.json) · [Accepted ACC-aware formal run](../v191-step05-acc-formal/README.md) · [Original confirmation archive](../v191-step05-confirmations/README.md)

The original confirmation archive is unchanged relative to `eb7ba881`. Its failed gates remain recorded.

## Original sampling criteria and focused ACC precision

| Batch | Law | Steps per chain | Formal gate | Least peak crossings | Max rank Rhat | Min bulk ESS | Min tail ESS | Min region ESS | Max region MCSE | G ACC 5% ESS | P ACC 2.5% ESS | P ACC 2.5% MCSE | ACC gate |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Required | | | | ≥ 8 | ≤ 1.01 | ≥ 400 | ≥ 200 | ≥ 200 | ≤ 0.05 | ≥ 200 | | ≤ 0.4 | |
| Batch 1 | G | 12,288 | Pass | 148 | 1.00202 | 2770.41 | 2265.36 | 7223.29 | 0.00478 | 3741.48 | — | — | Pass |
| Batch 1 | P | 12,288 | Pass | 176 | 1.00184 | 2960.81 | 1996.19 | 8858.27 | 0.00407 | — | 4433.69 | 0.05331 | Pass |
| Batch 2 | G | 12,288 | Pass | 140 | 1.00124 | 2379.48 | 1667.00 | 7270.96 | 0.00474 | 2606.75 | — | — | Pass |
| Batch 2 | P | 12,288 | Pass | 166 | 1.00237 | 3018.89 | 1555.25 | 8047.44 | 0.00433 | — | 1047.43 | 0.12077 | Pass |

| Batch | Law | Crossings at −2.95 | Crossings at −2.8 | Crossings at −2.5 |
| --- | --- | --- | --- | --- |
| Batch 1 | G | 148 / 176 / 162 / 164 | 596 / 560 / 600 / 599 | 1271 / 1260 / 1206 / 1279 |
| Batch 1 | P | 202 / 186 / 176 / 184 | 662 / 720 / 650 / 680 | 1270 / 1240 / 1296 / 1250 |
| Batch 2 | G | 182 / 154 / 140 / 159 | 590 / 586 / 554 / 621 | 1254 / 1182 / 1202 / 1247 |
| Batch 2 | P | 208 / 166 / 172 / 190 | 646 / 648 / 598 / 616 | 1304 / 1303 / 1218 / 1214 |

## Agreement across the two batches

| Law | Marginal quantiles | Cumulative peak probabilities | Joint events | Largest difference / combined MCSE |
| --- | ---: | ---: | ---: | ---: |
| G | 30/30 | 3/3 | 5/5 | 1.956 |
| P | 30/30 | 3/3 | 5/5 | 3.140 |

76/76 registered endpoints passed. Each endpoint had to meet both difference caps and both per-batch MCSE caps. The [independent receipt](independent-verification.json) includes all 76 comparison rows, event counts and decisions.

[Terminal statistics recomputation](terminal-crosscheck.json) · [Source](../../../../scripts/research/route-b/crosscheck-tdcii-item05-acc-confirmations.py)

## Calls, time and full chains

| Batch | Law | Likelihood calls | Sampling seconds | First-budget replay seconds | Peak RSS GiB | Complete chain |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Batch 1 | G | 49,156 | 776.85 | 34.64 | 0.430 | [NPZ](confirmation_1/G/checkpoint-12288.npz) · [First-budget receipt](confirmation_1/G/first-budget-verification.json) |
| Batch 1 | P | 49,155 | 778.67 | 33.70 | 0.430 | [NPZ](confirmation_1/P/checkpoint-12288.npz) · [First-budget receipt](confirmation_1/P/first-budget-verification.json) |
| Batch 2 | G | 49,156 | 782.55 | 32.97 | 0.430 | [NPZ](confirmation_2/G/checkpoint-12288.npz) · [First-budget receipt](confirmation_2/G/first-budget-verification.json) |
| Batch 2 | P | 49,156 | 780.74 | 33.11 | 0.430 | [NPZ](confirmation_2/P/checkpoint-12288.npz) · [First-budget receipt](confirmation_2/P/first-budget-verification.json) |

The four quartets used 196,623 likelihood calls. Sampling wall time summed across jobs was 3118.81 seconds. The concurrent registration-to-terminal-receipt window was 1062.24 seconds. Final independent replay verified 196,608 transitions and 128 checkpoint RNG states in 90.99 seconds.

[Decision](decision.json) · [Timing](timing.json) · [Checksums](SHA256SUMS)

## Scope

This campaign tests sampling repeatability on the fixed observations and 60-dimensional target. Cross-injection calibration, posterior improvement over a matched Gaussian model and transfer to the full frequency band require separate studies. Item 06 has its own dimension-ladder checkpoints. This archive records the admission decision. Item 06 has not started.

[Item 04 likelihood controls](../v191-step04-confirmation/README.md) · [v1.9.1 implementation plan](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.1.pdf)

## Replay

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-acc-confirmations
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-acc-confirmations.py --out "$evidence"
```
