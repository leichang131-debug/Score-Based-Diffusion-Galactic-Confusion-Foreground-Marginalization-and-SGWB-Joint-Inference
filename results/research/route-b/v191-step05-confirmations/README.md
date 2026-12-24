# v1.9.1 Item 05 · two independent confirmation batches

**The registered confirmation did not pass every criterion. Item 06 remains closed.** LC5.9 formal sampling and the original P6.6.6 long chains remain paused.

The two reserved roots supplied independent sampling streams for the same G
and P observations, normalized 60-real-dimensional likelihood, ten-parameter
prior, and qualified proposal. Each batch and law started four fresh chains
with a first budget of 12,288 steps per chain. Each full chain discards its
first 256 steps. Extension requires an independent receipt passing all the
original extension criteria.

[Frozen protocol](../../../../configs/research/route-b/protocol-05-confirmations.md) ·
[Registry](../../../../configs/research/route-b/tdcii-v191-step05-confirmations.json) ·
[Production acceptance](../v191-step05-formal-retry-extension/README.md) · [Decision](decision.json)

## Original formal gates

| Batch | Law | Steps per chain | Result | Least peak crossings | Max rank Rhat | Min bulk ESS | Min tail ESS | Min region ESS | Max region MCSE |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Required | | | | ≥ 8 | ≤ 1.01 | ≥ 400 | ≥ 200 | ≥ 200 | ≤ 0.05 |
| confirmation_1 | G | 12,288 | Pass | 188 | 1.00474 | 1444.90 | 417.53 | 6423.76 | 0.00510 |
| confirmation_1 | P | 12,288 | Pass | 238 | 1.00234 | 2076.19 | 747.32 | 11836.61 | 0.00347 |
| confirmation_2 | G | 24,576 | Fail | 350 | 1.01618 | 256.31 | 64.91 | 17424.38 | 0.00305 |
| confirmation_2 | P | 12,288 | Pass | 238 | 1.00390 | 990.37 | 325.75 | 11987.72 | 0.00359 |

| Batch | Law | Crossings at −2.95 | Crossings at −2.8 | Crossings at −2.5 |
| --- | --- | --- | --- | --- |
| confirmation_1 | G | 192 / 190 / 188 / 218 | 720 / 708 / 756 / 738 | 1496 / 1478 / 1548 / 1575 |
| confirmation_1 | P | 252 / 250 / 238 / 262 | 836 / 868 / 782 / 900 | 1613 / 1622 / 1530 / 1738 |
| confirmation_2 | G | 402 / 370 / 350 / 378 | 1508 / 1404 / 1289 / 1420 | 3130 / 3199 / 2894 / 2954 |
| confirmation_2 | P | 238 / 280 / 254 / 280 | 949 / 898 / 796 / 902 | 1692 / 1698 / 1588 / 1679 |

In the second G batch, ACC is the limiting parameter for Rhat, bulk ESS and
tail ESS. Its lower 5% and upper 95% ESS were 64.91 and 19,995.14. G chain
3 spent 2,709 consecutive steps in the lower ACC region, from steps 14,821
through 17,529. The batch reached the registered cap of 24,576 steps.

confirmation_2/G continued from its verified first budget after missing tail_ess.

## Agreement between batches

| Law | Marginal quantiles | Peak probabilities | Joint tails | Largest difference in units of combined MCSE |
| --- | ---: | ---: | ---: | ---: |
| G | 30/30 | 3/3 | 5/5 | 2.260 |
| P | 29/30 | 3/3 | 5/5 | 3.711 |

In P, the ACC 2.5% quantile estimates were 1.04935 and 0.77386. Their
difference of 0.27549 meets both difference bounds. The second batch's
MCSE of 0.43880 exceeds its preregistered absolute cap of 0.40000. This
is the only failed comparison across the 76 registered endpoints.

Every scalar had to meet four times the combined MCSE, the absolute
difference cap, and both per-batch precision caps. For physical quantiles
the absolute caps are 10% and 2% of the frozen prior width. For
probabilities they are 0.05 and 0.0125. The receipt records all event counts,
estimates, MCSE values and verdicts. These replicas assess the fixed
60-dimensional posterior target. Same-observation likelihood controls against
the dense Gaussian reference are already archived. Posterior risk on new
injections and full-band translation require separate acceptance.
[Item 04 same-observation grids](../v191-step04-confirmation/README.md)

## Calls, time, and full chains

| Batch | Law | Likelihood calls | Sampling wall seconds | First-budget replay seconds | Peak RSS GiB | Full chain |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| confirmation_1 | G | 49,156 | 1131.02 | 33.82 | 0.428 | [NPZ](confirmation_1/G/checkpoint-12288.npz) |
| confirmation_1 | P | 49,156 | 1128.61 | 34.25 | 0.428 | [NPZ](confirmation_1/P/checkpoint-12288.npz) |
| confirmation_2 | G | 98,308 | 1659.61 | 32.99 | 0.449 | [NPZ](confirmation_2/G/checkpoint-24576.npz) |
| confirmation_2 | P | 49,156 | 1131.43 | 33.72 | 0.429 | [NPZ](confirmation_2/P/checkpoint-12288.npz) |

The four jobs used the original Apple M5 CPU runtime with one numerical
thread per chain set. Aggregate calls were 245,776.
The registration-to-final-checkpoint window was
1717.14 seconds.

The final independent verifier replayed all 245,760 transitions and
checked 160 archived checkpoint RNG states in
84.73 seconds. Maximum Hastings
and target witness discrepancies were 3.1e-13 and 9.09e-13 nat. The full
archives include the discarded prefix and complete recovery state.

[Timing](timing.json) · [Independent replay and comparisons](independent-verification.json)

## Replay

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-confirmations
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-confirmations.py --out "$evidence"
```
