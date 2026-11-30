# Route B P4.5 — Probability-flow error budget

This CPU float64 sweep uses the P4.1 affine map, four- and eight-day observations, original ten-parameter coordinates and registered candidates. The analytic controls cover matched nulls on all four observations and known nonzero mean shifts on the four-day P and eight-day expanded observations. The mean shift is 0.01 per Cholesky-whitened coordinate with alternating signs. This gives every candidate a controlled perturbation measured in its own covariance units.

[Configuration](../../../../configs/research/route-b/p4.5-error-budget.json) · [Verifier](../../../../scripts/research/route-b/verify-p4-5-error-budget.py) · [Numerical evidence](verification.json)

## Order and interpretation

1. [Strict reference](strict-reference.csv) checks the time-zero likelihood obtained with an exact terminal and strict tolerances against an independent direct Cholesky density for each registered case.
2. [Terminal-only scan](terminal-scan.csv) changes only the terminal log density on the same integrated state. Each terminal time uses an exact-terminal run as its local reference.
3. [Same-state positive-start scan](same-state-start-scan.csv) evaluates the smoothed marginal at the unmodified observed coordinates. The reported effect is the analytic difference from the time-zero density, after confirming the positive-start solver reproduces that smoothed marginal. [Transported-start scan](transported-start-scan.csv) instead supplies the exact state on the Gaussian flow and the omitted early Jacobian, then checks recovery of the original density. A general learned field would require an independently validated early flow.
4. [Solver-only scan](solver-tolerance-scan.csv) keeps the exact terminal and starts at zero. [Combined scan](combined-scan.csv) takes the same solver trajectory and applies the standard Gaussian terminal at T = 1. The gate is the maximum absolute likelihood difference error relative to the injection within each observation and control. The report also retains absolute log-density errors and the worst registered candidate.

The [initial reference stress check](initial-reference-stress.csv) records the worst two rows of each early trial. The preliminary mean shift used the marginal standard deviations along stored axes. This magnified its Mahalanobis norm along a nearly singular covariance direction, leaving an approximately 0.0014 log-unit discrepancy even after tightening the solver. The registered perturbation was changed to Cholesky-whitened coordinates. All original parameter points and the strict and combined error gates were retained. The [P4.5 follow-up](../p4.5-stress-audit/README.md) rechecks the original marginal-axis perturbation on the complete four- and eight-day candidate sets and records the audited setting for P4.6.

The new low-level integrator supports positive start times for sensitivity tests. The stored-observation likelihood interface still evaluates the original time-zero density. The P4.4 regression returned the same numeric verdict, posterior grid and failure checks after adding the start-time switch.

## Acceptance

The 198 strict reference cases pass the 1e−3 absolute gate. Their maximum error is 1.34e−6 natural log units. The endpoint sweep covers 90 evaluations on five sentinel candidates per observation/control and each start-time sweep covers 120 evaluations. Both solver sweeps retain 594 records, covering three tolerances over the complete candidate matrix.

| Isolated or combined check | Maximum error in log units |
| --- | --- |
| Standard terminal only at T = 0.1, 0.5 and 1 | Anchored errors 5.74e3, 12.62 and 2.92e−10 |
| Same-state start at t = 1e−8, 1e−4 and 1e−2 | Anchored errors 6.10e−5, 0.621 and 23.92 |
| Transported start with early Jacobian | Maximum absolute error 2.54e−7 |
| Combined with coarse rtol = 1e−4 | Anchored error 3.894. Fails the 0.1 gate. |
| Combined with base rtol = 1e−6 | Anchored error 0.03843 and absolute error 0.04016. Passes. |
| Combined with tight rtol = 1e−8 | Anchored error 0.0004374. Passes. |

The selected candidate for P4.6 benchmarking uses DOP853, time zero as its start, the standard-normal terminal at T = 1, rtol = 1e−6 and 1e−8 absolute tolerance for the state and integral. The largest anchored error occurs on the expanded known-mean-shift case near the lower optical metrology noise amplitude edge. The selection compares engineering errors on exact Gaussian controls. A learned score and the production data representation require their own endpoint and precision checks.

## Replay

Run from the repository root in the pinned environment with a new output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p4-5-error-budget.py \
  --output runs/route-b/p4.5-error-budget-replay
```
