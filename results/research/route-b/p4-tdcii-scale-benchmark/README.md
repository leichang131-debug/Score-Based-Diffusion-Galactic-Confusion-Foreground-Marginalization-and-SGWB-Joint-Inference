# P4-TDCII.6 — Analytic likelihood scaling on TDC II window sizes

This CPU benchmark measures the prepared analytic likelihood, from candidate covariance construction through the density evaluation. It uses two likelihood controls: zero residual and the P4.5 known Gaussian mean shift. The benchmark spans registered equal-arm TDC II windows and an additional eight-day narrow-band comparison that separates the cost of longer duration from the cost of more frequencies.

## Inputs and scope

| Window | Retained FFT bins per day | Real coordinates | Timed observation and covariance |
| --- | ---: | ---: | --- |
| Two days, 1–5.6 mHz | 395 | 4,740 | Frozen controlled TDC II G realization and its parameter-dependent A-matched cache |
| Four days, 1–5.6 mHz | 395 | 9,480 | Same-size proper Gaussian draw with a deterministic extension of the two-day conditioned covariance |
| Eight days, 1–5.6 mHz | 395 | 18,960 | Same-size proper Gaussian draw on the narrow band |
| Eight days, 1–12 mHz | 946 | 45,408 | Same-size proper Gaussian draw on the registered wide band |

The official equal-arm HDF5 is checked in all four windows. The audit checks the published SHA-256, TCB time samples, retained rFFT indices, agreement in overlapping windows, and Fourier component closure. The wide eight-day window includes the registered sound-wave injection peak. The official release has its own physical injection metadata. Only the controlled two-day observation has a matching accepted A-matched cache in this benchmark. The longer results test computational scaling with synthetic Gaussian inputs. Their engineering covariances repeat the donor days and reuse the donor frequency blocks deterministically. The synthetic windows draw from a shared latent array to keep the overlapping bins and days comparable.

## Benchmark protocol

Each combination of size, solver and control runs in a fresh process. After fixture setup and construction of the reference affine map at the anchor, it records the first timed likelihood, one warm-up pass, and three steady passes over the same eight P4.5 candidates with rotated order. The steady table reports wall-time quantiles, accepted steps and RHS evaluation counts. Per-call timing separates covariance construction, reference preparation, score and divergence, terminal density and remaining integrator work. RSS is the process high-water mark. The first timed call follows fixture setup, which can initialize the JAX covariance path. The report records setup separately.

The numerical gate uses all 28 candidate pairs per timed group for this scale regression. Direct evaluations use a conditioned Gaussian solve and are checked against an independent QR result. The strict ODE uses the exact Gaussian terminal. The trial methods use the standard normal terminal and must keep the maximum absolute likelihood-difference error below 0.1 against both controls. Two-day results also replay the earlier P4.5 likelihood table within the stated absolute tolerance. The P4.5 report retains the full 40-point tolerance audit for the original two-day scope.

## Results on the Apple M5 CPU

All 1,122 calls across 34 isolated workers returned finite densities. The maximum relative official FFT component-closure error was `2.77e-15`. The registered wide window retains 548 bins per day above the signal peak. The three narrow-band windows end at 5.5885 mHz, below the 5.6234 mHz peak.

The table lists the fastest registered tier that passes both numerical controls. Timing values are steady medians for zero residual and the known mean shift respectively. The maximum pairwise error is the largest across the two controls and across both numerical references.

| Window | Passing relative tolerance | Maximum log-likelihood-difference error | Direct density | Strict ODE | Selected ODE | Selected peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two days | `1e-9` | 0.09032 | 0.52 / 0.52 ms | 56.60 / 120.05 ms | **22.01 / 47.14 ms** | 236 MiB |
| Four days | `1e-10` | 0.02240 | 0.89 / 0.88 ms | 106.43 / 239.90 ms | **46.63 / 103.41 ms** | 296 MiB |
| Eight days, narrow | `1e-10` | 0.04550 | 1.64 / 1.62 ms | 185.26 / 437.39 ms | **86.27 / 193.77 ms** | 425 MiB |
| Eight days, wide | `1e-11` | 0.01762 | 3.73 / 3.73 ms | 418.11 / 980.41 ms | **236.14 / 534.35 ms** | 817 MiB |

Each trial runs from t = 0 to T = 1 with a standard normal terminal and absolute tolerances two orders below the relative tolerance. The previous two-day tier of `1e-9` gives maximum pairwise errors of about 0.148, 0.301 and 0.831 on the four-day, eight-day narrow and eight-day wide controls. The `1e-10` tier still gives 0.1266 on the wide control, so both wide-band controls were also benchmarked at `1e-11`. The initial sweep stopped at the wide-band accuracy gate after completing the four original methods. The final configuration registers the extra wide-band method explicitly and preserves every rejected numerical tier.

At a fixed narrow band and `1e-10`, doubling the window from four to eight days increases selected median time by about 1.85–1.87 times. The eight-day wide versus narrow comparison changes both the number of retained bins and the accepted solver tolerance. Its elapsed-time ratio includes both effects. The full evidence includes the same-tolerance timings to distinguish them.

These are single-process CPU measurements of analytic score fields. The longer windows have size-matched controls and pass the official-input audit. Controlled 4/8-day physical runs require separately validated source response and A-matched caches. Learned-score throughput and GPU memory remain separate measurements.

## Evidence

The [P4.6 follow-up audit](../p4-tdcii-scale-followup/README.md) checks an independent synthetic draw across the full candidate registry, published XYZ under a window-specific analytic model, and the original timing accounting.

- [Benchmark configuration](../../../../configs/research/route-b/tdcii-p4-scale-benchmark.json)
- [Official release input and window audit](input-audit.json)
- [Benchmark verification and selected solvers](verification.json)
- [Per-call timing and overhead](timings.csv)
- [Numerical outputs, statuses and evaluation counts](numeric-cases.csv)
- [Independent numerical replay](replay.json)

## Replay

The independent numerical check reproduced all 1,122 statuses, log densities and evaluation counts across 34 workers. It compares the 32 groups present in both sweeps and repeats the two extra wide-band workers in fresh processes. CPU timing and RSS are machine measurements. The stored timing CSV is from the accepted run.

Use the pinned release HDF5 and the controlled P2.8 fixture. Run from the repository root with a new output directory.

```sh
export PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
"$python_bin" scripts/research/route-b/benchmark-tdcii-p4-scale.py \
  --fixture "$fixture" --output runs/route-b/tdcii-p4-6-new-replay
```
