# Route B P4.2 — Analytic VP Gaussian reference

P4.2 passed on the local ARM64 CPU in float64. This stage implements the VP marginal and the normalized Gaussian score, divergence and log density for the equal-arm `fit_081` engineering reference. It uses the fixed P4.1 controls and preserves the A-matched physical covariance and the ten-parameter contract.

[Configuration](../../../../configs/research/route-b/p4.2-vp-reference.json) · [Verifier](../../../../scripts/research/route-b/verify-p4-2-vp-reference.py) · [Numerical evidence](verification.json) · [P4.1 controls](../p4.1-analytic-controls/README.md)

## Interface and coordinates

- [VPSchedule](../../../../src/sgwb_diffusion/models/vp.py) supplies the instantaneous rate, the signal multiplier, signal variance and noise variance. Its exact marginal kernel accepts a caller-provided standard-normal draw. The configured engineering schedule is beta(t) = 0.1 + 99.9 t on [0, 1]. The noise variance uses `expm1` near zero.
- [prepare_matched_reference](../../../../src/sgwb_diffusion/likelihoods/gaussian_reference.py) prepares one candidate from the A-matched covariance provider, prior bounds, FFT factor and VP schedule. A fixed affine map can be supplied. The prepared object's `transform_observation` maps packed `[6, day, frequency]` data to `[day, frequency, 6]` and stores the summed log absolute determinant. Add that determinant once when converting a normalized raw-time density from model coordinates back to the stored FFT coordinates.
- `prepared.gaussian.evaluate(x, t)` returns the score in the same coordinates as `x`, its summed divergence and the normalized log density of the noised blocks. The noised mean is alpha(t) times the time-zero mean. The covariance is alpha(t) squared times the time-zero covariance plus the VP noise variance times the identity. P4.3 can use the same `GaussianVPReference` with a small dense correlated target.
- Physical evaluation retains the six-coordinate blocks. A scaled Cholesky factor followed by a square-root SVD constructs the spectral basis once per candidate. The time updates reuse the basis and adjust its variances.
- Candidate failures expose an explicit `ReferenceError.status`. The tests separate `outside_prior` and `invalid_parameter` from `invalid_covariance` and `numerical_failure`. Invalid candidates are detected before calling the physical covariance provider.

## Findings and acceptance

| Check | Result |
| --- | --- |
| VP coefficients and marginal kernel at seven times | Passed an independent 70-digit decimal calculation. At t = 1e−12, the noise variance stays nonzero. |
| Null and correlated 12-dimensional Gaussian controls | Maximum score difference against JAX differentiation 8.44e−15. Maximum divergence difference against the automatic Hessian trace 1.78e−15. |
| Physical moments, score and divergence | Four observations × 33 in-prior candidates × seven times, 924 checks. The largest scaled score difference was 9.20e−8 and the largest relative divergence difference was 4.40e−10. |
| Backward error of the score equation | Largest scaled residual 5.03e−15, with a 1e−12 gate. |
| Direct A-matched log density at t = 0 | Maximum discrepancy 2.32e−7 log units, below the 1e−5 gate. Both raw and nonzero-centered affine coordinates pass. |
| Prior and failure outcomes | Outside-prior and malformed input, singular, indefinite and non-Hermitian covariances, and density overflow all receive the expected status. |

The largest observed transformed block condition number was 1.45e9 near a Galactic-prior edge. The score and divergence comparisons use the pointwise threshold `min(1e-5, max(1e-8, 8 × eps × condition))` with IEEE float64 machine epsilon. The verifier also checks the score equation in every block with the fixed backward-error gate. The absolute log-density tolerance is independent of conditioning. The report retains the measured condition, threshold and errors for every evaluated time and parameter. These checks cover the registered engineering cases.

The fixed affine map is the P4.1 test transform. The production whitening map, diffusion terminal approximation for learned densities and the probability-flow solver have later acceptance gates.

## Replay

Run from the repository root with the pinned CPU environment and a fresh output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p4-2-vp-reference.py \
  --output runs/route-b/p4.2-vp-reference-replay
```
