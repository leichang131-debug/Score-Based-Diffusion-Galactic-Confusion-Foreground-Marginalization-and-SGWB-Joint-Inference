# v1.9.1 Item 05 tail-aware proposal retry

**Both development screens and both four-chain pilots passed, including exact
recovery at step 137.** The new proposals qualify for a fresh formal registration.
The prior failed formal run remains ineligible for extension. The new formal
run, both independent confirmation streams, LC5.9 formal sampling, and the
original P6.6.6 long chains remain paused.

[Registered protocol](../../../../configs/research/route-b/protocol-05-retry.md) ·
[Frozen candidate hashes](../../../../configs/research/route-b/tdcii-v191-step05-retry-candidate.json) ·
[Independent receipt](independent-verification.json) · [Decision](decision.json)

## Proposal and development screen

The G and P fits use the same observations, ten-dimensional prior, prior-logit
chart, and 60-real-dimensional normalized likelihood with model seed
2612692931 as the previous formal attempt. Each fit contains 56 AST amplitude
and peak-frequency profiles, 24 additional alpha2 upper-tail profiles, and a
full-support Student-t component. The first conditional block now updates
ACC and both AST parameters together. The sound-wave, Galactic, frequency-only,
and random-walk updates retain their previous role and selection probabilities.

The global proposal mass below log_Omega_ast = -13.9 rose from 0.0344% to
4.625% for G and from 0.2057% to 5.365% for P. These are probabilities under
the proposal law. The 2,048-step development trajectories, with 128 steps
discarded per chain, establish that the extra coverage yields accepted
transitions in both directions.

| Development diagnostic | G | P |
| --- | ---: | ---: |
| Entries / exits at log_Omega_ast = -13.9 | 72 / 72 | 79 / 80 |
| Global entries / exits at -13.9 | 40 / 45 | 48 / 48 |
| Chains with samples on both sides of -13.9 | 4 | 4 |
| Entries / exits at log_Omega_ast = -13.5 | 302 / 301 | 362 / 363 |
| Chains with samples on both sides of -13.5 | 4 | 4 |

In P chain 1 the longest retained interval without a global acceptance was
49 steps, below the registered development limit of 256. Global acceptance
was 165/356 in the first half and 180/353 in the second. P chain 4 entered and
exited the alpha2 upper region at -5.725 32 and 31 times. Its longest upper
dwell was 11 steps, with an upper-indicator ESS of 403.34 and second-half
alpha2 tail ESS of 56.50. For comparison, the first 2,048 steps of the old
formal run had a 675-step gap for P chain 1, and its full retained trajectory
contained a 2,559-step gap and a 239-step upper dwell for P chain 4. These
comparisons use different starts and random draws. Absolute ESS and maximum
dwell also depend on trajectory length.

[Development receipt](development-verification.json) · [Historical diagnostics](historical-comparison.json)

## Original short-chain gates and recovery

Each law used four fresh seeds, 1,024 steps per chain, and a 128-step discard.
The local and global pooled acceptance floors were 8% and 5%. Each chain had
a global acceptance in both retained halves and visited both sides of all
three peak-frequency cuts. Region ESS and MCSE were finite.

| Short-chain diagnostic | G | P |
| --- | ---: | ---: |
| Local / global pooled acceptance | 66.83% / 46.06% | 67.89% / 52.42% |
| Minimum crossings at -2.95, -2.8, -2.5 | 10, 42, 102 | 20, 56, 110 |
| Entries / exits at log_Omega_ast = -13.9 | 32 / 32 | 45 / 45 |
| Maximum rank Rhat, descriptive | 1.02242 | 1.04107 |
| Minimum bulk / tail ESS, descriptive | 255.24 / 141.34 | 132.03 / 43.09 |
| Exact recovery of all 14 non-runtime fields | Pass | Pass |

In the short run, P chain 1's longest gap was 27 steps with global acceptance
85/157 and 108/170 in successive halves. P chain 4 entered and exited the
upper alpha2 region 12 times each. Its longest continuous visit was 12
steps and the lower of the two half-chain alpha2 tail ESS values was 47.07.
The worst short-chain G metrics came from OMS, and the worst P metrics
from ACC. These short-run values remain descriptive. Formal convergence
must be measured at the original 12,288-step first budget with the original
gates and a fresh production stream.

Independent replay reproduced 16,384 development transitions and 8,192
pilot transitions with exact prefix and final random states. The maximum
Hastings discrepancy was 2.46e-13 nat. The frozen target agreed within
4.55e-13 nat on the replay sentinels.

## Reproduction

The runs used the existing Triangle Python runtime on an arm64 MacBook Air
with Apple M5 and 16 GB memory. G and P ran in separate processes, one
numeric thread each. Python 3.11.14, NumPy 1.26.4, SciPy 1.13.1, and ArviZ
0.21.0 were used. Fitting took 200.08 s (G) and 196.87 s (P). The development
trajectories each used 8,196 target evaluations and approximately 98.0 s.
The continuous short trajectories each used 4,100 evaluations and 48.7 s.
Cumulative times for prefix plus resumed runs were 49.92 s for each law.

From the repository root, use the verified Triangle runtime with ArviZ
0.21.0, set the same project module paths and limit numeric libraries to one
thread. The archived evidence directories are immutable output locations.
Use separate empty scratch roots when reproducing trajectories. The two
frozen candidates are already registered. The fit phase accepts an unused
output path and reproduces candidate parameters with the registered fit
stream.

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
evidence=results/research/route-b/v191-step05-retry
base=configs/research/route-b/tdcii-v191-step05.json
retry=configs/research/route-b/tdcii-v191-step05-retry.json
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-retry.py \
  --dev "$evidence/development" --out "$evidence/short" --config "$base" --retry "$retry"
```

The execution entry point is
[`run-tdcii-item05-retry.py`](../../../../scripts/research/route-b/run-tdcii-item05-retry.py).
For each law write the `stress` phase to a fresh development root. Obtain a
development-only receipt from the verifier by omitting `--out` and passing
`--receipt`. Run `continuous`, `prefix`, and `resumed` in separate processes
with a fresh short root, passing the verified `--dev` and
`--development-receipt`. The runner checks both development receipts before
using any short-chain seed. Data dependencies and observation hashes are
bound by the original [target registry](../../../../configs/research/route-b/tdcii-v191-step05.json).
