# Route B P4.4 — Normalized probability-flow likelihood

P4.4 passed on fixed analytic controls in CPU float64. The forward VP solver consumes the prepared score and scalar divergence from P4.3. An explicit normalized terminal density is required for each candidate. The frozen configuration uses the P4.2 schedule and P4.1 affine and correlated Gaussian fixtures.

[Configuration](../../../../configs/research/route-b/p4.4-probability-flow.json) · [Verifier](../../../../scripts/research/route-b/verify-p4-4-probability-flow.py) · [Numerical evidence](verification.json) · [99-point posterior grid](posterior-grid.csv)

## Implementation

[probability_flow.py](../../../../src/sgwb_diffusion/likelihoods/probability_flow.py) integrates from the fixed data state at time zero to the requested terminal time with DOP853. The velocity is `v = -beta(t) * (x + score) / 2`. The augmented scalar integrates `div(v) = -beta(t) * (D + div(score)) / 2`. The initial model-coordinate density equals the normalized terminal log density plus the forward integral of that divergence.

The stored-coordinate interface adds the same fixed affine log absolute determinant to Gaussian and flow log densities. It returns `log_g`, `log_r`, `log_b`, status, function evaluations, accepted steps and measured wall-clock time. The common determinant cancels from `log_r`. An optional second integral independently accumulates the derivative of the standard-Gaussian log density and the velocity divergence along the path. For an exact Gaussian terminal that differs from the standard normal, the identity also includes their terminal log-density difference.

The solver uses separate absolute tolerances for the state and scalar accumulators. The high-dimensional accuracy and endpoint budget are addressed in P4.5 and the stabilized runtime is measured in P4.6. Failures report their status and function evaluation count. Float64 results in this report cover the analytic reference configuration.

## Acceptance

There are 16 comparisons from the null and cross-block Gaussian cases at two probes, in stored and nonzero-centered affine coordinates, with exact terminal densities at T = 0.1 and T = 1. They also check the terminal trajectory, the signed divergence integral and the independent path identity.

| Control | Result |
| --- | --- |
| Exact null | Largest absolute log R was 4.18e−12. |
| Known cross-block correction | Largest absolute log R error was 1.22e−11. |
| Flow Jacobian and coordinate transform | Largest divergence-integral error was 1.57e−11. Largest path-identity log-density error was 1.86e−11. |
| Independent linear-flow sign | Signed integral +0.7 was recovered within 8.89e−16. |
| Two-parameter grid | Passed all 99 points. Largest log-density error was 6.67e−11. Posterior total variation was 8.40e−13 with independent bivariate Gaussian densities and trapezoid weights. |
| Failure controls | Wrong field shape, nonfinite terminal density and an ODE that blows up before the terminal time produced the expected distinct statuses. |

At T = 0.1, substituting the standard Gaussian for the known exact terminal in these controls changed the result by as much as 1.48 natural log units. This is a negative control for the endpoint choice. The tested density calculations start at t = 0. The acceptance thresholds were 1e−8 for absolute errors and 1e−9 for the total-variation distance. Each grid weight and deterministic solver count is retained in the CSV. Wall time remains a runtime return value and is omitted from the deterministic evidence artifacts.

## Replay

Run from the repository root with the pinned environment and a new output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p4-4-probability-flow.py \
  --output runs/route-b/p4.4-probability-flow-replay
```
