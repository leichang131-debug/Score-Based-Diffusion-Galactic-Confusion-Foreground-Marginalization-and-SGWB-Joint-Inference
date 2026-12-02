# P4-TDCII.6 — Follow-up acceptance audit

The original P4.6 run established isolated CPU timing on one analytic draw for each longer shape. This follow-up checks whether the selected settings survive a fresh realization and the complete registered set of parameter points. It also exercises the published equal-arm data directly with a separate analytic likelihood and independently reads back the original timing artifacts. [Original scale benchmark](../p4-tdcii-scale-benchmark/README.md)

## Tests and scope

- **Fresh synthetic realization.** The three longer shapes use a new PCG64 seed and a nested latent draw. Each shape and each of the two residual controls covers all 40 P4.1 candidate points and 780 pairs against an independent QR Gaussian density. Exact-terminal strict ODE runs cover the midpoint and all four joint low-noise sentinels. Fast settings are also compared with this strict subset. The likelihood-difference limit remains 0.1.
- **Published XYZ.** The actual four-day, eight-day narrow and eight-day wide `TDCII2.8_EQ.h5` observations are reprocessed and matched to the hashes from the original test. New day-specific Triangle midpoint responses and ACC/OMS transfer matrices use the native frequency grid, the verified equal-arm orbit, the same sky quadrature as P2.8 and the polarization-sum convention. The narrow eight-day result is a frequency restriction of the wide result and agrees with the registered narrow official FFT hash. Separate four- and eight-day response calculations agree in the overlapping days and bins.
- **Analytic diagnostic model.** The official XYZ check uses A-original with the daily midpoint tables on five registered ordinary-noise candidates and two residual controls. It compares direct and ODE density arithmetic, including all ten candidate pairs within each window and control. This is a comparison for a common specified likelihood. Publication parameters, calibration or recovery need a model for the released components and their noise configuration.
- **Timing evidence.** All original cold, warm and steady rows are aligned with the numerical table. Component times reconcile with wall time, reported steady quantiles are independently recomputed, and RSS high-water marks and the zero-ODE direct path are checked. The cold metric is the first call after setup. Setup-plus-first-call is reported separately, excluding interpreter imports. Follow-up case tables retain elapsed measurements, useful for diagnostics, while the original isolated run supplies the timing table used for B2.
- **Replay.** The official FFT and response archive was rebuilt independently. The numerical audit also evaluates each case twice and requires exact agreement of density, step and RHS-evaluation values. Large intermediate archives remain in ignored run directories.

The outstanding qualification is physical controlled 4/8-day **A-matched**. It requires independently generated controlled G/P pairs, matching source catalogs and day/frequency covariance caches, plus the wider-band source-support and convergence tests. A800 and learned-score performance are separate follow-up experiments. The analytic P4.6 acceptance can be used in P4.7 with these scopes stated in figure labels.

## Results

All 1,740 follow-up evaluations returned finite log densities and reproduced their numerical results on repetition. The existing window-specific settings pass both controls in both scenarios.

| Window | Passing rtol | Independent draw max pair error vs QR, 780 pairs per control | Official XYZ diagnostic max pair error vs QR, 10 pairs per control |
| --- | ---: | ---: | ---: |
| Four days | `1e-10` | 0.02425 | `6.07e-8` |
| Eight days, narrow | `1e-10` | 0.04775 | `1.76e-7` |
| Eight days, wide | `1e-11` | 0.01936 | `6.06e-9` |

The timing readback covers 34 workers and 1,122 original calls. The largest setup-plus-first-call time in the original recorded run is 1.083 s. The overlapping published response and noise-transfer matrices agree exactly, and the independently rebuilt official archive matches byte for byte.

- [Acceptance summary and hashes](acceptance.json)
- [Independent-seed gates and per-case records](synthetic-verification.json) · [CSV](synthetic-cases.csv)
- [Published-XYZ gates and per-case records](published-verification.json) · [CSV](published-cases.csv)
- [Published fixture and response provenance](published-fixture.json)
- [Frozen follow-up configuration](../../../../configs/research/route-b/tdcii-p4-scale-followup.json)

## Replay

Build the published window fixture in the Triangle environment, then run the independent-seed and published-XYZ audits in the CPU JAX environment. The PyCBC dependency emits a deprecation warning for `pkg_resources` during the Triangle import.

```sh
export MPLCONFIGDIR=/tmp/tdcii-scale-audit-mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
driver=scripts/research/route-b/audit-tdcii-p4-scale.py
run=runs/route-b/tdcii-p4-6-followup-new
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
PYTHONWARNINGS=error,ignore::DeprecationWarning environments/tdc/.venv/bin/python \
  "$driver" --build-official "$run/official.npz"
export PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
"$py" "$driver" --fixture "$fixture" --output "$run/synthetic"
"$py" "$driver" --fixture "$fixture" --official "$run/official.npz" --output "$run/published"
```
