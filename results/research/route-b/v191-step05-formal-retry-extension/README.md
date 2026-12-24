# v1.9.1 Item 05 · G continuation to 24,576 steps

**G and the preserved P result pass all six original gates. The pair is eligible for separate confirmation registration.** Both confirmation streams remain sealed. LC5.9 formal sampling
and the original P6.6.6 long chains remain paused.

The four G chains resumed directly from the verified first-budget checkpoint
at step 12,288 with the same observation, normalized likelihood, prior,
joint proposal and PCG64 states. Discard remains the first
256 steps of each full chain. P retains its
passing 12,288-step result. First-budget files are published in the
original archive and the continuation checkpoints here.

[Continuation protocol](../../../../configs/research/route-b/protocol-05-formal-retry-extension.md) ·
[Original first budget](../v191-step05-formal-retry/README.md) ·
[Independent replay](independent-verification.json) · [Decision](decision.json)

## Frozen acceptance criteria

| Law | Result | Minimum peak crossing count | Maximum rank Rhat | Minimum bulk ESS | Minimum tail ESS | Minimum region ESS | Maximum region MCSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Required | | ≥ 8 | ≤ 1.01 | ≥ 400 | ≥ 200 | ≥ 200 | ≤ 0.05 |
| G | Pass | 352 | 1.00181 | 1676.16 | 586.57 | 11592.08 | 0.00375 |
| P | Pass | 226 | 1.00201 | 2332.68 | 912.28 | 9739.68 | 0.00402 |

| Law | Crossings at −2.95, chains 1–4 | Crossings at −2.8, chains 1–4 | Crossings at −2.5, chains 1–4 |
| --- | --- | --- | --- |
| G | 426 / 352 / 380 / 386 | 1430 / 1402 / 1462 / 1494 | 2924 / 3077 / 3156 / 3128 |
| P | 250 / 226 / 256 / 276 | 797 / 857 / 814 / 906 | 1570 / 1663 / 1600 / 1754 |

The G ACC tail ESS moved from **181.08** to **586.57**.
At the final checkpoint its separate lower and upper quantile ESS values
are 586.57 and 19913.17. The retained G
chains crossed into and out of the pooled lower ACC tail
311 and 312 times. The
independent receipt also reports full and half-chain ACC diagnostics.

## Complete chain and measured time

| Law | Retained steps per chain | Added likelihood calls | Cumulative likelihood calls | Continuation sampling seconds | Cumulative sampling seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| G | 24,320 | 49,152 | 98,308 | 518.80 | 1128.17 |
| P | 12,032 | 0 | 49,156 | 0.00 | 609.59 |

The G continuation used one numerical thread on the original Apple M5
CPU runtime. Its registration-to-final-receipt wall time was
521.38 seconds. Independent
verification took 33.69 seconds.

The verifier replayed all 98,304 G MH transitions,
matched 64 random states across
16 cumulative checkpoints, and checked the exact original 12,288-step
prefix. The largest Hastings discrepancy was
3.52e-13 nat, and target witnesses agreed within
9.09e-13 nat. The P checkpoint and provenance were checked against the
independent first-budget receipt.

[G full chain](G/checkpoint-24576.npz) ·
[P full chain](../v191-step05-formal-retry/P/checkpoint-12288.npz) · [Timing](timing.json)

## Reproduction

Use the verified Triangle runtime with ArviZ 0.21.0 and one numerical thread.
From the repository root, verify the archived manifests and replay the
continuation. The original first-budget archive supplies the verified
restart and the P result.

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-formal-retry-extension
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-formal-retry-extension.py --out "$evidence"
```
