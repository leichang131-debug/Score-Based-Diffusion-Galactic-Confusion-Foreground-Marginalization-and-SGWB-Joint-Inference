# Item 05 · ACC-aware proposal redevelopment

**Both development studies and both short chains passed, including exact step-137 recovery. A fresh formal run can be registered.** The previous confirmation and its failed endpoints remain archived.
New formal and confirmation flows remain sealed. LC5.9 and P6.6.6 remain paused.

[Frozen protocol](../../../../configs/research/route-b/protocol-05-acc-retry.md) ·
[Candidate manifest](../../../../configs/research/route-b/tdcii-v191-step05-acc-retry-candidates.json) ·
[Previous confirmations](../v191-step05-confirmations/README.md) · [Decision](decision.json)

## Unchanged target and redesigned transitions

The original 60-real-dimensional G/P observations, normalized learned
likelihood, ten-parameter prior and logit chart are used throughout. Both
fits retained 81 proposal components and added 49 low-ACC profiles.
The ACC–AST conditionals use separately weighted, normalized mixture
densities. The seventh branch is a physical ACC piecewise-uniform
independence move, with the logit Jacobian included in its Hastings ratio.

| Law | Original global mass ACC < 0.03 | Updated global mass | Fit calls | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| G | 0.00519% | 2.945% | 3,834 | 114.10 |
| P | 0.00225% | 2.942% | 3,825 | 113.68 |

These are proposal probabilities. Independent development runs test
whether the candidate translates into accepted transitions. Each law and
replica used four chains of 4,096 steps with the first 128 discarded.

## Independent development

| Law | Replica | ACC Rhat | ACC 5% ESS | ACC 2.5% ESS | ACC 2.5% MCSE | ACC < 0.03 in / out | Low-ACC high-AST in / out | Calls | Sampling seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G | A | 1.00287 | 1787.25 | 1281.47 | 0.05680 | 20 / 20 | 31 / 31 | 16,388 | 179.67 |
| G | B | 1.00250 | 1637.88 | 1105.28 | 0.07641 | 13 / 13 | 29 / 29 | 16,388 | 185.55 |
| P | A | 1.00487 | 1061.47 | 1739.68 | 0.05432 | 4 / 4 | 15 / 15 | 16,388 | 179.70 |
| P | B | 1.00234 | 1901.72 | 2411.92 | 0.10463 | 3 / 3 | 9 / 9 | 16,388 | 185.50 |

G longest low-ACC or joint-region dwell was 14 steps. The ACC–AST block made 28 accepted entries and 18 exits at the joint boundary. All frozen development gates passed.

P longest low-ACC or joint-region dwell was 12 steps. The ACC–AST block made 13 accepted entries and 9 exits at the joint boundary. All frozen development gates passed.

The joint region uses ACC < 0.1 and log_Omega_ast ≥ −11.5. G's primary
development precision gate is its ACC 5% ESS of at least 250. P must have
2.5% quantile ESS of at least 250 and MCSE at most 0.35 in each replica.
Reports keep the different tail levels and the independent replicas separate.

[Development receipt](development-verification.json) · [Historical failure diagnostics](historical-diagnostics.json)

## Unchanged short-chain qualification

| Law | Original short gates | Local / global acceptance | Minimum crossings at −2.95, −2.8, −2.5 | Exact matching fields | Calls | Sampling seconds |
| --- | --- | --- | --- | ---: | ---: | ---: |
| G | Pass | 55.17% / 44.48% | 6, 36, 85 | 14 | 4,100 | 45.97 |
| P | Pass | 56.87% / 50.27% | 10, 36, 86 | 14 | 4,100 | 45.98 |

Each law used four fresh chains, 1,024 steps, discard 128 and a separate
process resumed from the step-137 prefix. All archived chain fields apart
from time are checked for equality. Formal ESS and precision will be
measured on a separately registered budget.

[Final independent receipt and short-chain diagnostics](independent-verification.json)

## Replay

The verifier replayed 73,728 updates, with maximum independent Hastings
discrepancy 6.98e-13 nat and maximum target witness discrepancy 4.55e-13 nat.
The archived evidence was generated on an arm64 Apple M5 CPU, using one
numerical thread per process and ArviZ 0.21.0.

From the repository root with the Triangle environment available:

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-acc-retry
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-acc-retry.py --out "$evidence" --include-short --receipt /tmp/item05-acc-replay.json
```
