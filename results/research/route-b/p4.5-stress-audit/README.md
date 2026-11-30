# Route B P4.5 follow-up — Original stress cases and likelihood differences

This audit reruns both original stress failures and all 33 registered candidates for each of their observations. It preserves the original per-axis mean shift at one percent of the marginal standard deviation, with alternating coordinate signs. The earlier Cholesky-whitened perturbation remains a separate controlled test.

[Configuration](../../../../configs/research/route-b/p4.5-stress-audit.json) · [Verifier](../../../../scripts/research/route-b/verify-p4-5-stress-audit.py) · [P4.5 sweep](../p4.5-error-budget/README.md) · [Original failures](../p4.5-error-budget/initial-reference-stress.csv)

## Reference discrepancy

The original direct check passed the assembled affine covariance to Cholesky in stored units. The VP reference instead scales each block and then takes its symmetric part before factoring. The blocks near the upper `log_A1` edge are sufficiently ill-conditioned for differences at the floating-point representation level to alter the density of this strong stress probe.

The revised oracle performs an independent triangular solve and Cholesky log determinant on the exact scaled symmetric blocks given to the production VP reference. For the two original failures, a separate 45-digit decimal triangular factorization evaluates the same serialized float64 blocks, scales and residual values. The original discrepancy is retained in the audit table. The strict tolerances, original stress observations and the 0.001 log-unit reference gate are preserved.

## Error comparison

The replay exercises the public corrected-likelihood interface with the standard Gaussian terminal at T = 1 and the original time-zero observation. It evaluates the registered coarse, base and tight solver settings on the original stress family. The audit verifies the six published P4.5 table hashes, then checks all candidate pairs within each observation and control. For a set of signed errors e(theta), the largest difference error is max(e) minus min(e). This covers both the injection-anchored checks and comparisons between two non-anchor points.

The chosen setting applies to the engineering controls and the P4.6 benchmark. The learned score and production input will require new precision and endpoint checks.

## Results

| Check | Maximum or outcome |
| --- | --- |
| Four-day P original failure, strict ODE vs decimal | 8.7406e−4 log units, below 1e−3 |
| Eight-day original failure, strict ODE vs decimal | 4.1118e−7 log units, below 1e−3 |
| All 66 original-stress cases, strict ODE vs same-matrix float64 Cholesky | 2.052e−6 log units |
| Coarse rtol = 1e−4, combined maximum pairwise error | 4.70753, fails |
| Base rtol = 1e−6, combined maximum pairwise error | 0.05811, passes |
| Tight rtol = 1e−8, combined maximum pairwise error | 0.0021494, passes |

The four-day stress case remains close to the strict gate. Its float64 direct and spectral values share an approximately 8.74e−4 discrepancy from the decimal oracle. The ODE and spectral time-zero density agree within 4.05e−7 in that case, which isolates the remaining error to covariance factorization at float64 precision. The P4.6 candidate remains time zero to T = 1 with a standard-normal terminal, rtol = 1e−6, and state and integral absolute tolerances of 1e−8.

[Verification report](verification.json) · [264 pointwise stress records](original-stress-scan.csv)

## Replay

Run from the repository root with the pinned CPU environment and a new output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p4-5-stress-audit.py \
  --output runs/route-b/p4.5-stress-audit-replay
```
