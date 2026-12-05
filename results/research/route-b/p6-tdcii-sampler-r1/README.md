# P6.5 R1 frozen numerical posterior

R1 freezes the two-day, equal-arm TDC II G/P development targets for proposal qualification. The [numerical target contract](../../../../configs/research/route-b/tdcii-p6-numerical-target.json) records each observation bundle and the shared ten-parameter prior, coordinate transform, P5 B-linear EMA, fixed whitening, covariance fixture and cache, VP schedule and terminal law, numerical settings and implementation fingerprints. The target and screen have separate canonical SHA-256 identities. A new run manifest and a new checkpoint both bind those identities and the proposal fingerprint.

For a code-coordinate parameter vector inside the prior, the sampler evaluates the corrected log likelihood plus the normalized uniform code prior. The sampler adds the logit Jacobian in unconstrained coordinates. The default target uses 48-step RK4 with a log-spaced mesh (stretch 1000). The adaptive branch uses DOP853 over [0, 1] with relative tolerance 1e-11 and state and integral absolute tolerances 1e-13. The branch activates if the normalized Gaussian code log posterior is below the frozen floor or the RK4 result is nonfinite. An unsuccessful adaptive solve aborts. Delayed acceptance uses its separately registered 12-step screen and Gaussian fallback.

The floors were taken from the existing qualified-target run manifests. G uses 211956.38515078474 and P uses 211854.5902474727. New proposal fitting and refitting can change proposal density, starting draws and transition behavior while the target evaluation and identity stay fixed. Historical archives keep their original format and exact recorded solver. Legacy resume checks also require the canonical R1 target and screen identities.

## Acceptance

| Probe set | Points | Maximum pairwise error in G | Maximum pairwise error in P |
| --- | ---: | ---: | ---: |
| RK4 / adaptive switch | 20 per law | 0.00527211 nat | 0.00566952 nat |
| Peak-amplitude / frequency grid | 9 per law | 0.000300328 nat | 0.000357434 nat |
| Neighborhoods of both archived low-frequency P holds | 22 | — | 0.000125501 nat |

Pairwise error is the range of the signed fast-versus-strict error over the probe set. Across all sets together the maximum pairwise and single-point errors were 0.00527211 nat for G and 0.00566952 nat for P. Both pass the registered 0.1 nat thresholds. The probe collection covers the switch neighborhoods and the observed low-frequency holds. Numerical agreement elsewhere in the prior can be checked as new proposals expose additional support.

- The regression changes proposal mode, center and scale. The old proposal-derived rule would have changed branches at ten tested points per law. Each actual sampler wrote a new proposal fingerprint with the same target and screen fingerprints and produced bitwise equal evaluations on all switch probes.
- Four tampering cases were rejected in each law and sampler combination, for a total of 16. These cover the run target, run screen, solver floor and checkpoint target fingerprints/settings. The clean checkpoint resumed in all four combinations. Archived endpoint densities were reproduced within 1e-8 nat.
- The historical G delayed-acceptance checkpoint at step 19 resumed to step 40 and matched the uninterrupted historical state, draws, actions, random state, counters and identity exactly. The new-format [fault regression](failure-replay.json) also stops on a forced adaptive failure and replays exactly from the last valid checkpoint.

The [machine-readable receipt](acceptance.json) contains pointwise results, target hashes and the execution environment. The [legacy replay receipt](legacy-replay.json) records the archived restart check. These tests used the local macOS CPU with JAX float64. The short restart chains serve the R1 checkpoint tests. The independent P-chain convergence result remains recorded in the [P6.5 follow-up](../p6-tdcii-sampler-closure/README.md). R2 can use these frozen targets to fit the tail-aware proposal.

## Reproduce

Run from the repository root in the Full-Covariance environment with the frozen P3 fixture and R1 input files available.

```sh
export PYTHONPATH=src
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/research/route-b/verify-tdcii-p6-numerical-target.py --report /tmp/tdcii-p6-r1.json
python scripts/research/route-b/verify-tdcii-p6-failure.py validate --output "$(mktemp -d)"
```
