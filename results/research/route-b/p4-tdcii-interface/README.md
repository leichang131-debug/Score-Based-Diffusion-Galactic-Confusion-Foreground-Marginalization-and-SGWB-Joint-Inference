# P4-TDCII preflight — Shared Gaussian reference for inference and DSM

The two-day equal-arm P3.8 reference now runs through the Route B inference and DSM example entry points. The TDC II factory binds one registered E3 or E4 observation, its local ten-parameter domain and its stable A-matched covariance calculation. The original constructor remains available for the historical engineering and analytic fixtures. [P3.8 handoff](../p3-tdcii-handoff/README.md)

## Entry points

- `RouteBTarget.from_tdcii(matrix, fixture, cache, experiment_id, ...)` loads the P3.8 SHA-256-pinned inputs, checks the parameter order and whitening dimensions, and uses the local TDC II bounds for both prior evaluation and network conditioning. Supply the shared parameter contract for names and unit conversions, a fixed whitening transform, the VP schedule, ODE settings, a residual binder and an explicit terminal density. The optional `selection` chooses the primary or secondary registered realization.
- `target.prepare_reference(theta)` supplies the conditioned reference to `target.evaluate(theta)` and `prepare_target_dsm_example(target, theta, noise, time)`. The latter returns the noised state, time, network condition, Gaussian score, diffusion standard deviation and sampled noise. Both paths use `target.initial_state` in `[day, frequency, feature]` order and the same fixed affine map.
- `target.evaluate(theta)` returns the raw-coordinate `log_g`, `log_r` and `log_b`. `target.log_posterior(theta)` adds the normalized local uniform prior once. Candidates outside the local box give negative infinity in the posterior and raise `outside_prior` during DSM preparation. In-prior numerical failures surface as errors.

[Inference implementation](../../../../src/sgwb_diffusion/inference/route_b_target.py) · [DSM implementation](../../../../src/sgwb_diffusion/models/residual_training.py)

## Verification

Both registered injections (1000 and 1127), each with its G/P pair, exercise the complete grid of 4,740 real coordinates. The test uses a non-diagonal engineering affine map with a nonzero center determined from the analytic anchor. It does not use the regression observations to fit training whitening. The ODE control uses zero residual, an exact Gaussian terminal at `T=0.1`, and float64.

| Check | Cases | Maximum error |
| --- | ---: | ---: |
| Clean normalized Gaussian density versus frozen A-matched | 32 | `1.93e-7` absolute, including zero OMS |
| Low-noise normalized density versus independent P3.8 oracle | 16 | `3.28e-7` absolute |
| DSM analytic score versus an independent positive-time covariance solve | 24 | `1.87e-11` relative |
| Full zero-residual ODE density versus the frozen answer | 8 | `9.26e-5` absolute |
| Posterior including one normalized uniform prior | 8 | `9.26e-5` absolute |

The verifier also rejects a point just outside the local box but inside the broader shared bounds, a nonfinite parameter vector, a misordered parameter contract and incompatible whitening dimensions. The old P5 preflight passes again, including data checks, affine and non-Gaussian controls, and training and sampler checkpoint recovery. The two TDC II reports agree byte for byte. [Verification](verification.json) · [Legacy regression](legacy-regression.json) · [Replay receipt](replay.json)

An initial run with `rtol=1e-11` and absolute tolerances of `1e-13` exceeded the strict `1e-3` density gate at the first tested zero-ACC/OMS case by returning an error of about `1.91e-3`. The accepted interface control uses `rtol=1e-13` and absolute tolerances of `1e-15`. These settings support this short exact-terminal check. P4 still needs its independent ODE endpoint and tolerance budget, full likelihood-difference scan and timing acceptance.

## Replay

Use the full local engineering archive identified by the P3.8 input hash. Run from the repository root and select a fresh output filename.

```sh
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-tdcii-p4-interface.py \
  --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --output runs/route-b/tdcii-p4-interface/new-replay.json
```

The [historical P5 replay instructions](../p5-interface-preflight/README.md) reproduce the compatibility check. The active TDC II regression does not run a training update or fit an affine transform on a new cohort.
