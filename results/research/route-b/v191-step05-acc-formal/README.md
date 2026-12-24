# Item 05 · ACC-aware formal first budget

**Both laws passed the original gates and the ACC checks. Two fresh independent confirmations can be registered.** The two new confirmation streams remain closed. The historical
confirmation results remain archived. LC5.9 formal sampling and the original
P6.6.6 long chains remain paused.

Each law used four fresh PCG64 streams, 12,288 transitions per chain and the
original 256-step discard. The observations, normalized 60-real-dimensional
target, ten-parameter prior and qualified ACC–AST proposals were frozen
before production. This registration covers the first budget.

[Frozen protocol](../../../../configs/research/route-b/protocol-05-acc-formal.md) ·
[Proposal qualification](../v191-step05-acc-retry/README.md) ·
[Original confirmation](../v191-step05-confirmations/README.md) · [Decision](decision.json)

## Original formal gates

| Law | Result | Minimum crossings | Max rank Rhat | Min bulk ESS | Min tail ESS | Min regional ESS | Max regional MCSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Required | | ≥ 8 | ≤ 1.01 | ≥ 400 | ≥ 200 | ≥ 200 | ≤ 0.05 |
| G | Pass | 144 | 1.00276 | 2105.38 | 1586.73 | 6267.16 | 0.00512 |
| P | Pass | 162 | 1.00212 | 2184.31 | 1069.55 | 9506.76 | 0.00400 |

| Law | Crossings at −2.95 | Crossings at −2.8 | Crossings at −2.5 |
| --- | --- | --- | --- |
| G | 168 / 200 / 144 / 173 | 568 / 622 / 571 / 555 | 1191 / 1306 / 1199 / 1243 |
| P | 214 / 228 / 183 / 162 | 658 / 662 / 671 / 668 | 1279 / 1290 / 1194 / 1264 |

## ACC focus

G's ACC lower 5% ESS was **3095.71** against a 200 minimum.
P's ACC 2.5% quantile was 0.62845, with ESS
4602.80 and MCSE **0.05887**, against the
original confirmation cap of 0.4. The precision check is separate from
the six formal gates. The corresponding historical second-confirmation
diagnostics were 64.91 and 0.43880, from different chains and budgets.

G had 88 entries and 88 exits for ACC < 0.1 and log_Omega_ast ≥ −11.5. The longest retained visit was 12 steps.

P had 47 entries and 47 exits for ACC < 0.1 and log_Omega_ast ≥ −11.5. The longest retained visit was 8 steps.

## Complete chains and timing

| Law | Likelihood calls | Sampling wall seconds | Peak RSS GiB | Full chain |
| --- | ---: | ---: | ---: | --- |
| G | 49,156 | 552.54 | 0.410 | [NPZ](G/checkpoint-12288.npz) |
| P | 49,156 | 552.41 | 0.409 | [NPZ](P/checkpoint-12288.npz) |

Both jobs ran concurrently on the Apple M5 CPU, one numerical thread per
law. The overall registration-to-final-checkpoint window was 553.23
seconds, with 98,312 calls. Independent replay took
43.64 seconds, verified
98,304 transitions and matched 64 checkpoint RNG states. The maximum
Hastings and target witness discrepancies were 6.39e-13 and 4.55e-13 nat.
Full archives include the discarded prefix and restart states.

The replay entry point adapts the flat production-master field to the
legacy verifier's nested representation. The registered configuration,
transition seeds and pinned verifier retain their published bytes.
[Independent receipt](independent-verification.json) · [Timing](timing.json)

## Reproduce the replay

Use the qualified Triangle environment with ArviZ 0.21.0 and the published
registration on GitHub main.

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-acc-formal
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/replay-tdcii-item05-acc-formal.py --out "$evidence"
```
