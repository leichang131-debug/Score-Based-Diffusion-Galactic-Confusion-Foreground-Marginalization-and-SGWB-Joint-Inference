# Route A P3.4 — Parameter-dependent matched Gaussian likelihood

**P3.4 passed for the four-day equal-arm `fit_081` engineering pilot.** E4 uses the P3.3 matched Gaussian observation and E5 uses the frozen P2.7 population observation. Both are ready for P3.5 diagnostic fitting with the same ten-parameter coordinates, priors, response tables and 396-bin mask.

[Implementation](../../../../src/sgwb_diffusion/likelihoods/matched_gaussian.py) · [Configuration](../../../../configs/research/route-a/p3.4-matched-likelihood.json) · [Verification](verification.json)

## Covariance and normalization

For each candidate, integrate the original four-parameter Galactic spectral model over the eight populated source-frame bands using the P1.5 log-frequency quadrature. Divide each target power by the calibrated full-catalogue power in the corresponding source band. These ratios are the squared amplitude weights. The day-by-frequency Galactic covariance is their weighted sum of the unweighted P3.3 band matrices, divided once by the FFT likelihood factor `F = 6912.000000000001`. This replaces the original isotropic Galactic covariance. The ACC, OMS, astrophysical and sound-wave terms retain the A-original transfer tables and definitions.

Both observations and response matrices use the left-conjugated XYZ convention. With observed CSD `O` and model covariance `C`, each day-frequency contribution is `-[3 log(πF) + log det(C) + Re tr(C⁻¹ O)/F]`. A scaled complex Cholesky and triangular solves evaluate each contribution in float64/complex128. The likelihood sums contributions after applying each day's covariance. Singular and indefinite total covariance yield negative infinity without diagonal regularization.

The Galactic covariance includes the window and preprocessing effects represented in the P3.3 source quadratures. The proper-complex product retains the within-day, within-frequency XYZ blocks. It omits cross-block covariance and complex pseudo-covariance. ACC, OMS, AST and SW retain the original table approximations. This validation applies to the selected cohort and pilot band.

## Numerical acceptance

The independent reference bypasses the grouped cache. It sums all 384 individual source quadratures with NumPy band power weights, then computes the proper-complex log likelihood directly on the observed coefficients using Hermitian eigenvalues and a linear solve.

| Check | Accepted result |
| --- | --- |
| Grouped JAX covariance compared with per-source NumPy at 11 distinct points | Maximum relative peak error `3.32e-15` |
| E4/E5 likelihood compared with the independent reference | Maximum absolute error `2.16e-9` and maximum error relative to the injection `1.98e-9`, in log units |
| Forced day-shared covariance reproduces A-original | Maximum absolute error `2.33e-10` over 11 tests with the Galactic spectrum fixed |
| XYZ to AET transform | Absolute error in the predicted complex-density Jacobian shift `8.78e-11` |
| Day averaging on E5 | Replacing the four covariance blocks with their daily mean changes the injection log likelihood by `+0.04905` |
| Hermitian and positive-definite checks | All 59 tested points passed, including 16 Galactic corners and 32 joint-prior interior points. Singular and indefinite controls were rejected. |
| Local CPU timing | About 1,930 synchronized calls/s after compilation across E4/E5 |

## Fit interface and replay

`make_matched_gaussian(...)` returns `.loglike(theta)` and `.covariance(theta)`. Use P2.7 tables and either P2.7 `P_csd` or P3.3 `G_matched_csd`. Supply the tracked P3.3 `unweighted_left_csd_by_band` as `band_csd_fft`. Select the P1.5 band intervals and catalogue powers in the order of `populated_band_index`. Pass the P1.5 reference frequency and quadrature order. The fitting path uses only the tracked grouped cache. Independent verification also requires the P3.3 `source-quadratures.npz` archive. Regenerate it via the P3.3 command if needed and pass its path with `--quadratures`.

Run from the repository root with a fresh ignored output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python -W error::RuntimeWarning \
  scripts/research/route-a/verify-p3-4-matched-likelihood.py \
  --output runs/route-a/p3.4-matched-likelihood-replay
```
