# P4-TDCII.2 — Analytic VP reference and Route B interfaces

The variance-preserving (VP) Gaussian reference passed on the two-day equal-arm TDC II pilot. The validation uses the frozen P4.1 matrix of four G/P observations, 40 candidate points, three fixed affine modes and seven diffusion times from 0 to 1. It calls the actual `RouteBTarget.from_tdcii`, `target.prepare_reference` and `prepare_target_dsm_example` interfaces. These use the stable P3.8 Gaussian path with the same ten-parameter bounds, affine transform and VP schedule. [Frozen matrix](../p4-tdcii-analytic-controls/README.md) · [Inference and DSM preflight](../p4-tdcii-interface/README.md)

## Independent checks

- Evaluate the linear VP schedule against 70-digit decimal arithmetic. Compute time-dependent mean and covariance directly and compare every 6-by-6 block. Recover the normalized clean density in raw FFT coordinates with the affine log determinant.
- Construct a Gaussian marginal root by QR of the stacked signal and diffusion noise factors. Use triangular-system solves for the score, precision trace and normalized density. This check shares the registered physical covariance in the stable common-mode basis and uses different Gaussian linear algebra from the Route B evaluator. The raw clean density also has the independent P4.1/P3.8 oracle, including adaptive-quadrature boundary results.
- Exercise shared, per-frequency and per-day/per-frequency transforms with a nonzero center and channel mixing. The transforms use the analytic midpoint covariance. The observations do not contribute to whitening fits. Check the actual DSM input, noise, schedule coefficients, score and network-scaled ten-parameter condition at positive times.
- Read all 28 frozen dense Gaussian reference/target evaluations, including the correlated nonzero-mean target. Check zero score at the mean and reject invalid times, nonfinite parameters, out-of-prior parameters and DSM at time zero.
- Replay the eight full inference entry-point evaluations with zero residual and exact Gaussian terminal density from the interface preflight. The report is byte-identical to the pinned evidence.

| Check | Result |
| --- | ---: |
| Physical VP matrix | 3,360 cases |
| DSM examples at positive times | 2,880 cases |
| Mean, max absolute error | `3.49e-15` |
| Covariance, max block-relative error | `1.37e-13` |
| Score, max relative error | `2.85e-11` |
| Score, max normalized linear-system residual | `1.31e-13` |
| Divergence, max relative error | `7.83e-14` |
| Raw FFT log density at t = 0, max absolute error against frozen answer | `4.62e-7` |

The largest positive-time log-density difference was `1.77e-4`, at t = `1e-12` on a joint low-ACC/OMS candidate with a log density of roughly `-6.85e7`. The relative error was `2.59e-12`, inside the registered absolute-plus-relative gate. The clean-end joint low-noise comparisons pass the separate `1e-6` absolute gate. At T = 1 the Gaussian control has a maximum mean norm below `8.60e-11` and maximum entrywise covariance deviation from identity below `3.00e-15`. The learned endpoint, pairwise likelihood-difference budget and ODE tolerances require their own later checks.

## Replay and evidence

- [Configuration](../../../../configs/research/route-b/tdcii-p4-vp-reference.json)
- [Summary with errors, gates and input hashes](verification.json)
- [Per-case CSV](vp-cases.csv)
- [Independent replay hashes](replay.json)

From the repository root, use the pinned P2.8 archive. Two independent runs reproduced the report and CSV byte for byte.

```sh
export PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
"$python_bin" scripts/research/route-b/verify-tdcii-p4-vp-reference.py \
  --fixture "$fixture" --output runs/route-b/tdcii-p4-2-new-replay
"$python_bin" scripts/research/route-b/verify-tdcii-p4-interface.py \
  --fixture "$fixture" --output runs/route-b/tdcii-p4-2-interface-new-replay.json
```
