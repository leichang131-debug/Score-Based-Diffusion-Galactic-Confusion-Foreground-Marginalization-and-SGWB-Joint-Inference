# P4-TDCII.4 — Probability flow and normalized likelihood

The existing DOP853 probability-flow implementation passed known-answer checks on the two-day equal-arm TDC II pilot. The tests start at the clean observation and use exact Gaussian terminal densities. They verify the normalized raw-coordinate density, the residual log ratio, the affine determinant and a second density calculation from the path integral. [Residual-score verification](../p4-tdcii-residual-score/README.md)

## Results

| Control | Coverage | Result |
| --- | --- | --- |
| Linear velocity and divergence sign | Exact exponential transport in two dimensions | Maximum state, integral and density error `1.29e-14` |
| One-dimensional mass | Numerical integration in stored coordinates over ±8 target standard deviations | Mass `1.0000000000015994`. Analytic mass outside the range `1.24e-15` |
| Correlated Gaussian and affine mapping | 16 cases using 12 coordinates, zero or nonzero residual, and exact terminals at 0.1 and 1 | Maximum log-density error `1.15e-11` |
| Known posterior grid | 99 correlation and mean pairs with trapezoid weights | Total variation distance `8.40e-13` |
| Finite-window Gaussian comparison | Four TDC II observations, each with the same 60 real coordinates in its two likelihoods | Maximum log-ratio error `1.78e-10` |
| Full-grid inference entry point | 32 zero-residual and 8 known shifted/scaled Gaussian controls across the four frozen 4,740-coordinate G/P observations | Maximum raw log-density error `1.47e-4`. Maximum path-identity error `1.49e-4`. Both pass the `1e-3` absolute gate |

The full-grid controls reuse the stable A-matched reference and the fixed per-day/per-frequency engineering affine map. For the eight nonzero controls, the target shifts its mean and scales its covariance in those coordinates. The direct oracle evaluates that target with a separate Cholesky solve. Four nonzero cases exercise `RouteBTarget.log_posterior` with the normalized local uniform prior included once. The largest raw density difference occurs in the primary P realization at `joint_low_noise_1`. The corresponding inference run required 962 RHS evaluations. The case table preserves the parameter label, absolute errors and evaluation counts.

The negative controls detect reversed divergence, omitted affine Jacobian and a second addition of the Gaussian reference. The stored-observation likelihood rejects a positive starting time. A separate test recovers the clean density after transporting the state to positive time and including the prefix Jacobian. The solver also reports distinct statuses for invalid score shape, a nonfinite terminal value and integration failure.

Physical checks use the exact terminal at `T=0.1`, with the strict settings previously used in the TDC II interface preflight. The selected full-grid candidates include joint low noise, zero OMS, a Galactic corner, the sound-wave stress direction and a peak-frequency tail. P4.5 covers terminal approximation, tolerance selection and pairwise likelihood-difference budgets under the full candidate registry. Learned-score likelihoods require later validation.

## Evidence and replay

- [Frozen configuration](../../../../configs/research/route-b/tdcii-p4-probability-flow.json)
- [Verification and negative controls](verification.json)
- [Full-grid inference cases](physical-flow.csv)
- [Analytic and ODE posterior masses](posterior-grid.csv)
- [Byte-identical replay hashes](replay.json)

Run from the repository root using the P2.8 fixture and a new output directory.

```sh
export PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
"$python_bin" scripts/research/route-b/verify-tdcii-p4-probability-flow.py \
  --fixture "$fixture" --output runs/route-b/tdcii-p4-4-new-replay
```
