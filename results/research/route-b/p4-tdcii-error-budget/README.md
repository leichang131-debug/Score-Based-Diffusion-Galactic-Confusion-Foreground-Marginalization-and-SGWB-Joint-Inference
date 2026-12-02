# P4-TDCII.5 — Probability-flow error budget and solver selection

This audit uses the four frozen G/P observations on the two-day equal-arm TDC II grid. Each observation contributes all 40 candidates to both the zero-residual control and a known mean-shift Gaussian control, for 320 observation/control/candidate cases. The known shift is defined as a fixed fraction of each candidate's marginal standard deviation. The physical prior, TDC II fixture, A-matched cache and per-day/per-frequency engineering affine map follow the earlier validation. [Frozen matrix](../p4-tdcii-analytic-controls/README.md) · [Normalized probability-flow checks](../p4-tdcii-probability-flow/README.md)

## How the errors are isolated

| Component | Measurement |
| --- | --- |
| Strict reference | Compare exact-terminal ODE results at two tolerances with normalized direct Gaussian answers. For the nonzero control the independent Gaussian calculation uses QR and triangular solves in the frozen model coordinates. |
| Terminal approximation | At each of three end times, evaluate the exact Gaussian and standard normal on the same analytically transported state. The density difference isolates the terminal approximation. |
| Positive start | Evaluate the untransported state at four positive times. Repeat after analytic transport with the prefix Jacobian, and explicitly integrate the remaining ODE at registered restart sentinels. |
| Solver tolerance and combined setting | Integrate from the clean observation for every trial. Compare the exact and standard-Gaussian terminal variants on the same trajectory. Both must satisfy the pairwise gate against strict ODE and direct Gaussian answers. |

Each comparison uses all 780 registered pairs within the same observation and control group, giving 6,240 pairwise comparisons per audit. The report identifies the worst pair for each group. The acceptance gate is a maximum absolute error below 0.1 in the log-likelihood difference. The reference additionally requires each absolute log-density error below 0.001 and a maximum strict/refined/direct pair comparison below 0.002.

## Selected setting

The first passing tier is **precise**, with DOP853 from **t = 0** to **T = 1**, a standard normal terminal, `rtol = 1e-9`, `state_atol = 1e-11` and `integral_atol = 1e-11`. Its maximum combined pairwise error is **0.0902585** against the strict ODE and **0.0903210** against the direct oracle. The worst pair is `joint_low_noise_0` versus `joint_low_noise_2` in the primary G realization with zero residual. A separate rerun used the standard-normal callback directly for both points and reproduced the combined-scan densities and RHS counts exactly.

| Solver tier | Relative tolerance | Max combined pair error vs direct | Median RHS evaluations | Median CPU flow time |
| --- | ---: | ---: | ---: | ---: |
| Coarse | `1e-4` | 1,451.81 | 74 | 11.7 ms |
| Base | `1e-6` | 19.98 | 98 | 18.4 ms |
| Tight | `1e-8` | 0.56740 | 182 | 31.9 ms |
| **Precise** | `1e-9` | **0.09032** | **230** | **38.7 ms** |
| Very precise | `1e-10` | 0.01335 | 290 | 52.4 ms |

The strict ODE and refined ODE show maximum absolute errors of `1.48e-4` and `1.68e-4` against the direct densities. Their maximum pairwise disagreement is `2.02e-5`. Refinement does not monotonically reduce the worst direct-density error at this float64 limit. Both references pass the registered `1e-3` absolute and `2e-3` pair gates.

On the registered sentinels, replacing the exact terminal with a standard Gaussian gives maximum absolute shifts of approximately `4.20e7`, `250.77` and `1.64e-7` at T = 0.1, 0.5 and 1, respectively. Starting the same untransported state at positive time can change the log density by 1.32 even at `1e-12`. The analytic restart with transport and prefix Jacobian recovers the clean density within `4.18e-7`, and the explicitly integrated restart cases agree within `1.68e-4`.

The strict solver uses a median of 614 RHS evaluations and 111.2 ms of flow time in this CPU run. The selected configuration reduces median flow time by about 2.87 times on these controls. Timing excludes the separately recorded reference preparation and is sampled within the tolerance sweep. P4.6 will measure cold and steady timings by observation size. The selected tolerance has a narrow margin on the registered low-noise pair. The `very_precise` settings provide a tighter comparison point for later engineering runs. These results apply to the two-day known Gaussian controls. Longer windows, the learned score and final posterior calibration require their own acceptance checks.

## Evidence

- [Frozen configuration](../../../../configs/research/route-b/tdcii-p4-error-budget.json)
- [Acceptance and worst pairs](verification.json)
- [Exact strict and refined ODE comparisons](strict-reference.csv)
- [Terminal-only scan](terminal-scan.csv)
- [Same-state and transported start scan](start-scan.csv)
- [Exact and approximate terminal solver scan](solver-scan.csv)
- [CPU integration timings](timings.csv) · [Timing summary](timing-summary.json)
- [Direct standard-terminal callback check](terminal-callback-crosscheck.json)
- [Replay hashes](replay.json)

## Replay

Run from the repository root with the same P2.8 fixture and a fresh output directory.

```sh
export PYTHONWARNINGS=error JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=environments/taiji-sgwb-time-domain/.venv/bin/python
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
"$python_bin" scripts/research/route-b/verify-tdcii-p4-error-budget.py \
  --fixture "$fixture" --output runs/route-b/tdcii-p4-5-new-replay
```
