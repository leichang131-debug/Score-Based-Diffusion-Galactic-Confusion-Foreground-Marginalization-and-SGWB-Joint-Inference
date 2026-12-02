# P3-TDCII.2 — A-original sampling and checkpoint recovery

E1 (G) and E2 (P) completed ten-parameter Bilby/Dynesty smoke runs on the frozen two-day equal-arm inputs. The pair uses realization 1000 at `box_midpoint`, seed 260311, the P3.1 parameter domain and 395 XYZ bins per day. The notebook-independent JAX likelihood uses CPU float64.

[Sampler configuration](../../../../configs/research/route-a/tdcii-p3-sampling-smoke.json) · [Runner](../../../../scripts/research/route-a/run-tdcii-p3-sampling-smoke.py) · [Verification](verification.json) · [Sampler events](sampling-events.txt) · [Portable weighted samples](smoke-samples.npz) · [Same-seed replay](replay.json) · [Replay events](replay-events.txt)

## Sampling and recovery

| Experiment | Dead-point iterations | Dynesty likelihood calls | Sampler-recorded time | Process wall time | Pre-finalization Δlog Z | Weighted ESS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 G, stop and resume | 653 | 9,515 | 1.012 s | 2.991 s in two processes | 4.9632 | 16.56 |
| E2 P, fresh run | 607 | 8,812 | 0.784 s | 1.949 s | 4.9953 | 10.21 |

The driver waited until Bilby wrote an active E1 checkpoint with 63 dead points and 186 likelihood calls, then sent SIGTERM. The stopped process exited with signal status and had no final result. A fresh process loaded the checkpoint and advanced both counters. All 63 saved parameter vectors and log-likelihoods exactly match the corresponding prefix of the final E1 chain. The replay used a separate output directory and reproduced every stored sample array and both sets of call counts.

Both runs used 48 live points, 16 native Dynesty random-walk steps, a multi-ellipsoid bound and Δlog Z = 5. Both finalized their live points. The first synchronized likelihood call took 80–94 ms and the primary per-process median steady rates were 7,466–8,018 calls/s on the Mac CPU. Process wall time includes startup, compilation, likelihood benchmarking and I/O. The reported sampler calls exclude the separate numerical checks and benchmarks. The relaxed stopping criterion and low ESS limit the products to engineering validation of the sampling path.

## Likelihood checks

The [P2.8 replay](p2-likelihood-replay.json) checked all 12 frozen cases. The maximum absolute JAX–NumPy difference was 4.66 × 10⁻¹⁰.

For each of E1 and E2, the runner changed one parameter at a time around the interior truth. It tested 20 endpoints and 20 immediately adjacent interior values, and rejected the 20 adjacent exterior values. The maximum absolute difference across the regular boundary checks was 7.57 × 10⁻¹⁰. At the zero-OMS lower endpoint and its immediately adjacent interior float, the maximum covariance condition number was about 6.47 × 10⁶. The maximum absolute log-likelihood difference was 6.61 × 10⁻⁷, with relative difference below 3.56 × 10⁻¹² for these observed log-likelihoods. These two inputs alone use the combined absolute 10⁻⁷ and relative 10⁻¹¹ tolerance. The paper parameter bounds, A-original likelihood and P2.8 absolute tolerance are unchanged.

## Replay locally

Use the [P2.8 frozen fixture](../p2-tdcii-handoff/README.md) and a fresh ignored output directory:

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-tdcii-p3-sampling-smoke.py \
  --archive runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --output runs/route-a/tdcii-p3/smoke-new
```

The portable archive contains finalized nested samples, their log-likelihoods and normalized weights, the posterior draws and the saved E1 prefix. The full logs, Bilby JSON, Dynesty results and checkpoints remain under `runs/route-a/tdcii-p3/tdcii-p3-2-primary` locally. Their SHA-256 digests and byte counts are in the verification report.
