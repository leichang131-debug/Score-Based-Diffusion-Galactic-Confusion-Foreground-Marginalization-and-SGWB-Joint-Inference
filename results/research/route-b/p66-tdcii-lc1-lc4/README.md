# P6.6.6 likelihood calibration on observation 000001

This audit applies the v1.7 LC1 and LC4 protocols to the two-day equal-arm
time-domain observation in the frozen P6 local prior. The inputs are the
archived observation-only FFT bundles, target qualification receipts and
full-chain verification receipts from commit `695eb97`.

## LC1 · Numerical checks

[The probe registry](probes.json) records the seed, exact coordinates, source
chain indices, all input bindings and the registration script hash. The
sampling frame contains all four retained chains per method. Central and
radial-tail draws are sampled uniformly over distinct candidate states within
the defined strata. Boundary probes use the nearest retained draw to each prior
edge. The bridge points connect observed peak-frequency strata and the two
vectors of marginal medians. The registered joint directions vary all ten
coordinates according to the mean within-method covariance in prior units.
The G B-linear failed draws contribute only development stress points.

[The numerical audit](lc1.json) evaluates the frozen conditional model at each
distinct point with DOP853. It compares the production and strict-comparison
tolerances at (T=1), checks the intermediate strict tolerance, and probes the
terminal sensitivity at (T=0.95). The comparison operates on the difference
in `log_r` since the analytic base is common. The audit stores row-wise
errors, extrema, NFE, timing, and failures. It applies the P6.6 (0.1) nat
parameter-pair threshold and the existing P5 strict-comparison and terminal
sensitivity thresholds of (0.01) nat. These are fixed-observation numerical
checks on the registered points.

| Frozen target | Unique coordinates / probe IDs | Failures | Production vs tight (nat) | Strict vs tight (nat) | Terminal sensitivity (nat) | Median NFE production / tight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G B-linear | 216 / 251 | 0 | 3.8784e-8 | 4.3251e-9 | 1.8640e-8 | 410 / 674 |
| P B-linear | 217 / 251 | 0 | 3.1957e-8 | 4.6709e-9 | 1.9252e-8 | 410 / 674 |

Both frozen B-linear targets pass the registered LC1 grid. The results support
rebuilding the G B-linear MH proposal for the same numerical target. The failed
G chain remains proposal-development material. The new proposal still needs the
registered pilot, exact recovery, formal mixing checks and fresh confirmation.
The [failed-chain audit](../p66-tdcii-first-fit/G-B-linear-retry-20261208-tail/formal/audit.json)
already passes the regional crossing checks. Priority in the new proposal
is the joint mixing of OMS, the Galactic slopes and the AST amplitude/slope.
The failed chain can guide the proposal together with the accepted G A-matched
chain. Candidate pilot performance and the frozen acceptance rules determine
the selection.

## LC4 · Same-observation attribution

[The P attribution record](lc4.json) uses every retained draw from the accepted
000001/P A-matched and B-linear chains. FFT values, frequency grid and prior
match exactly across the two fits. The audit evaluates the independent
A-matched implementation at the same coordinates used in LC1 and verifies
`log_b = log_a + log_r`. The figures report:

- [Ten joint directional scans](joint-scans.pdf) around each method's
  marginal-median vector, with the full ten-coordinate path recorded.
- [The line joining both centers](between-centers.pdf), measured relative to
  the A-matched median vector.
- [Two-dimensional posterior marginals](marginals.pdf) computed from the
  retained joint draws. Contours use 38 bins per axis and a one-bin Gaussian
  smoothing kernel.
- [Component spectra and instrument noise](spectra-noise.pdf). GB is the
  inferred energy-density template. Noise curves are the XYZ trace of the
  calibrated ACC/OMS PSD tables at the joint posterior parameter draws.
- [Prior-edge occupancy](boundary-mass.pdf) in the lowest and highest 5%
  of each parameter's prior interval. This is a descriptive diagnostic.

Along the line from the A-matched median vector to the B-linear median vector,
the Gaussian base changes by **−20.326 nat**, the correction by **+168.726 nat**,
and the corrected likelihood by **+148.400 nat**. These are differences between
two registered joint points. The independently evaluated A-matched log
likelihood agreed with the base in all 251 scan records.

| SGWB parameter | A / B median absolute error | A / B 95% width | Injection inside A / B 95% interval |
| --- | ---: | ---: | --- |
| `log_Omega_ast` | 0.571 / 2.079 | 1.994 / 1.312 | yes / no |
| `alpha_ast` | 0.407 / 1.594 | 2.605 / 0.644 | yes / no |
| `log_Omega_0` | 0.133 / 1.258 | 2.742 / 0.590 | yes / no |
| `log_fp` | 0.696 / 0.065 | 2.310 / 0.841 | yes / yes |

The correction favors lower AST amplitude, lower AST slope and lower sound-wave
amplitude in this observation. B assigns 68.4% of retained `alpha_ast` draws and
60.6% of `log_Omega_0` draws to the lowest 5% of their priors, compared with
0.60% and 4.72% for A. The joint-draw spectra show reduced AST and sound-wave
power, an upward ACC shift and very similar OMS curves. The GB template curves
overlap substantially even though the Galactic shape parameters move. Carry
the result forward as evidence of a likelihood calibration concern on this
pair, with LC2 and LC3 addressing the source of the bias.

[Independent artifact checks](verification.json) rederive the numerical gates
and check the density identity, spectral arrays and PDF hashes.

The single observation supports a within-observation account of the
likelihood shifts. Population coverage and attribution to non-Gaussianity
require additional controls and independent observations.

## Replay

From the repository root use the pinned P6 CPU environment with
`PYTHONPATH=src`, `JAX_PLATFORMS=cpu`, and a writable `MPLCONFIGDIR`.
The registered engineering fixture must be present at the location from
[`p5-interface.json`](../p4-tdcii-b2-handoff/p5-interface.json). The script
verifies its frozen hash through the qualified likelihood binding.

```sh
output=runs/route-b/p66-lc1-lc4-replay
script=scripts/research/route-b/run-tdcii-p66-lc1-lc4.py
python "$script" register --output "$output"
python "$script" lc1 --output "$output"
python "$script" lc4 --output "$output"
```
