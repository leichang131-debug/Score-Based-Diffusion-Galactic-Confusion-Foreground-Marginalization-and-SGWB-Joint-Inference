# v1.9.1 Item 05 · formal G/P retry

**P passed all six formal gates. G passed five and is eligible for the original extension. Both independent confirmation streams remain sealed.** This is the first budget for the already qualified tail-aware
proposal and a new production stream. Each law ran four chains of 12,288
steps on the same fixed 60-real-dimensional observation and ten-parameter
target as the original attempt. The first 256 steps of each chain were
discarded. LC5.9 formal sampling and the original P6.6.6 long chains remain
paused.

[Frozen protocol](../../../../configs/research/route-b/protocol-05-formal-retry.md) ·
[Qualified proposals](../v191-step05-retry/README.md) ·
[Previous first budget](../v191-step05-formal/README.md) · [Decision](decision.json)

## Original formal gates

| Observation | Result | Maximum rank Rhat | Minimum bulk ESS | Minimum tail ESS | Minimum regional ESS | Maximum regional MCSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Required | | ≤ 1.01 | ≥ 400 | ≥ 200 | ≥ 200 | ≤ 0.05 |
| G | Fail | 1.00804 (N_acc_amp) | 584.56 (N_acc_amp) | 181.08 (N_acc_amp) | 4576.96 | 0.00594 |
| P | Pass | 1.00201 (delta_x_amp) | 2332.68 (N_acc_amp) | 912.28 (N_acc_amp) | 9739.68 | 0.00402 |

Each row below shows the four chain counts at each of the three peak frequency
cuts. The frozen minimum was eight crossings for every chain and cut.

| Observation | −2.95 | −2.8 | −2.5 |
| --- | --- | --- | --- |
| G | 206 / 160 / 188 / 190 | 680 / 700 / 738 / 734 | 1409 / 1522 / 1514 / 1544 |
| P | 250 / 226 / 256 / 276 | 797 / 857 / 814 / 906 | 1570 / 1663 / 1600 / 1754 |


G missed the ACC tail ESS gate at 181.08 against 200. It met every original
extension criterion. The registered run stopped at 12,288 steps. A future
extension would resume the exact G checkpoint with the same target,
proposal and random state up to 24,576 steps per chain.

## P group mixing diagnostics

- ACC pooled lower 5% and upper 95% ESS were 912.28 and
  10252.55. The resulting tail ESS was 912.28.
  The per-chain and half-chain values and accepted tail crossings are in
  the independent receipt.
- P chain 1 accepted 1170/2139
  (54.70%) global proposals in the first retained half and
  1091/2145 (50.86%)
  in the second. Its longest gap was 276 steps. The previous
  budget had a 2,559-step gap. The 256-step maximum was a development
  screening rule. The formal gate set treats this gap as a diagnostic.
- P chain 4 entered and exited alpha2 ≥ −5.725 209 and
  209 times. The longest visit was
  27 consecutive steps. The full-chain
  alpha2 tail ESS was 1413.00, with
  694.88 and 764.00
  in the two halves. The previous full-chain alpha2 tail ESS was 122.07.

## Complete chain evidence and timing

| Observation | Likelihood calls | Sampling wall seconds | Registration to final receipt, seconds | Peak RSS, GiB |
| --- | ---: | ---: | ---: | ---: |
| G | 49,156 | 609.38 | 610.31 | 0.409 |
| P | 49,156 | 609.59 | 610.58 | 0.408 |

Both jobs used the Apple M5 MacBook Air CPU with one numerical thread per
law and ran concurrently. The independent verifier replayed all
98,304 MH transitions and matched 64 archived per-chain checkpoint
RNG states. Maximum discrepancies were 3.52e-13 nat in the Hastings
correction and 9.09e-13 nat on the independently evaluated target witnesses.
Each final checkpoint contains the entire chain, including the discarded
prefix, and its restart state. All earlier cumulative prefixes are also
included.

[G full chain](G/checkpoint-12288.npz) · [P full chain](P/checkpoint-12288.npz) ·
[Timing](timing.json) · [Independent verification](independent-verification.json) ·
[Diagnostic traces](formal-traces.png)

## Reproduction

Use the verified Triangle runtime with ArviZ 0.21.0 and fetch the registered
protocol from GitHub main. Run from the repository root with the original
source and data pins available. To reproduce the trajectories, use
`run-tdcii-item05-formal-retry.py --law G --out <new-directory>`
and the equivalent `--law P` command. The verifier can read the published
archive directly.

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-formal-retry
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-formal-retry.py --out "$evidence"
```
