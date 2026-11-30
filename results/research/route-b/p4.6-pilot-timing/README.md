# Route B P4.6 — Four- and eight-day CPU timing

This benchmark measures the end-to-end cost of one prepared-candidate likelihood in the four-day P observation and the eight-day expanded observation. It includes the analytic A-matched null and the original marginal-axis mean-shift stress test from the P4.5 follow-up. The benchmark uses the archived physical blocks, observations and five registered parameter points, including an ill-conditioned Galactic edge, a noise edge, a sound-wave ridge and a peak-frequency tail.

[Configuration](../../../../configs/research/route-b/p4.6-pilot-timing.json) · [Benchmark driver](../../../../scripts/research/route-b/benchmark-p4-6-pilot.py) · [Raw timing and likelihood table](timings.csv) · [Verification report](verification.json)

## Method

- The direct method invokes the existing synchronized JAX A-matched likelihood. The strict ODE uses the exact Gaussian terminal and P4.5 reference tolerances. The fast ODE uses DOP853 from t = 0 to T = 1, the standard Gaussian terminal, rtol = 1e−6 and absolute tolerances 1e−8. All calculations use float64.
- Each of ten method, observation and control combinations runs in a fresh subprocess with the JAX persistent compilation cache disabled and the numerical library thread settings fixed to one. The first likelihood times the injection after fixture and model setup. Its cost can include the first JAX compilation for that path. It is followed by a five-point warmup and five timed passes over the five points with rotated ordering.
- Each ODE call includes candidate-dependent covariance evaluation, Gaussian basis preparation, observation transformation and integration. The basis is reused within that call. The report separates covariance evaluation, factorization and transformation, score plus divergence, terminal density and the rest of the solver. The direct JIT is timed as one call.
- Peak memory is the OS process RSS high-water mark, including imports, input loading and the full group. The report retains both the high-water mark before timed calls and the final high-water mark. RSS is reported separately per subprocess.
- Each timed likelihood is compared with the pinned P4.1 or P4.5 evidence. The run records all failures and the candidate associated with each. Time statistics are machine-dependent.

These results apply to analytic CPU score fields in the two engineering configurations. A trained network and its accelerator implementation will have separate timing profiles.

## Results

The benchmark ran on an Apple M5 MacBook Air with 16 GB of memory. All 310 calls passed the archived likelihood gate. The table reports milliseconds per call. Each steady median and P10–P90 use 25 evaluations per row. RSS is in MiB.

| Scope | Method and control | First call | Steady median | P10–P90 | Median RHS calls | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Four days, 9,504 coordinates | A-matched direct | 105.93 | 0.515 | 0.513–0.525 | 0 | 212 |
| Four days | Strict ODE, null | 140.01 | 101.95 | 95.80–112.76 | 722 | 262 |
| Four days | Fast ODE, null | 76.69 | 37.75 | 37.53–39.18 | 242 | 252 |
| Four days | Strict ODE, stress | 274.48 | 241.61 | 230.65–249.57 | 722 | 280 |
| Four days | Fast ODE, stress | 128.37 | 91.54 | 87.93–91.88 | 254 | 265 |
| Eight days, 28,896 coordinates | A-matched direct | 115.26 | 1.360 | 1.330–1.369 | 0 | 266 |
| Eight days | Strict ODE, null | 314.65 | 277.45 | 260.47–285.97 | 734 | 455 |
| Eight days | Fast ODE, null | 147.26 | 102.01 | 101.69–105.52 | 242 | 460 |
| Eight days | Strict ODE, stress | 720.21 | 670.57 | 650.15–701.63 | 734 | 509 |
| Eight days | Fast ODE, stress | 297.68 | 250.69 | 240.39–253.81 | 254 | 505 |

The fast settings reduce median ODE time by 2.64–2.72 times across the four comparisons. Median score and divergence time is 24–65 ms for the fast null and 73–199 ms for the fast stress controls. This phase dominates the measured ODE costs. Ratios obtained from group medians are descriptive, and component medians are computed separately.

The two physical shapes are assessed as full registered inputs with different day and frequency counts. The timings support the measured four- and eight-day comparison. Extending to larger observations or a neural score requires a new benchmark.

## Replay

From the repository root with the pinned environment, choose a new output directory.

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/benchmark-p4-6-pilot.py \
  --output runs/route-b/p4.6-pilot-timing-replay
```
