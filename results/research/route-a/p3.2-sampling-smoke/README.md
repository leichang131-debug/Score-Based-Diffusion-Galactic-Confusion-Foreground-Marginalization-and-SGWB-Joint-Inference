# Route A P3.2 — A-original sampling and restart

**P3.2 passed on the four-day `fit_081` engineering inputs.** E1 (G) wrote a Bilby checkpoint after 65 dead-point iterations and exited with code 130. A distinct process loaded the checkpoint and completed the short run. All 65 saved parameter vectors and corresponding log-likelihoods match the prefix of the completed nested samples exactly. E2 (P) completed on the same ten-parameter entry point. For both observations, all nine P2.7 reference likelihood values matched in CPU float64.

[Configuration](../../../../configs/research/route-a/p3.2-sampling-smoke.json) · [Verification](verification.json) · [Checkpoint and completion log excerpt](sampling-events.txt) · [Portable weighted samples](smoke-samples.npz)

| Experiment | Dead-point iterations | Sampler likelihood calls | Cumulative sampler wall time | Process wall time | Pre-live Δlog Z | Weighted ESS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 G, stop and resume | 864 | 12,816 | 1.44 s | 3.48 s (0.90 + 2.58) | 4.9518 | 18.42 |
| E2 P, fresh run | 858 | 12,802 | 1.56 s | 2.75 s | 4.9781 | 14.86 |

Process wall time includes interpreter startup, warm-up, benchmarking and I/O. Dynesty call counters describe the sampling run and exclude the separate likelihood benchmark. The first synchronized likelihood call, including JIT compilation and execution, took 79–82 ms across the three processes. After warm-up, five batches of 64 synchronized evaluations gave median rates of about 7,850–7,873 calls/s. These figures are for the macOS ARM64 CPU and 396-bin frozen inputs.

The smoke configuration uses one worker, 48 live points, 16 native Dynesty random-walk steps, a multi-ellipsoid bound and a relaxed Δlog Z target of 5. A preliminary G restart with the Bilby ACT walk took about 66 s of sampler time, so the final smoke configuration uses the native fixed-walk implementation to keep the restart check short. Both smoke runs crossed the relaxed evidence threshold and finalized the live points. The weighted ESS and evidence uncertainties (about 2.10 and 2.19 in log units) are recorded as diagnostics. Use stricter, separately registered settings and repeated seeds for the P3.5 inference comparisons.

The portable archive stores nested parameters, likelihoods, normalized weights, evidence trajectories and Bilby posterior draws in the frozen parameter order. It includes the interrupted G sample prefix for direct replay of the resume check. The native Bilby JSON, Dynesty pickles, checkpoints and full logs are retained under the ignored run directory and are identified by SHA-256 in the report. The tracked log excerpt replaces the absolute repository path with `<repo>`.

A second run with the same settings in a fresh directory passed. All arrays in its portable archive matched the accepted run exactly.

From the repository root, use a fresh ignored output directory:

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p3-2-smoke.py \
  --output runs/route-a/p3.2-smoke-new
```
