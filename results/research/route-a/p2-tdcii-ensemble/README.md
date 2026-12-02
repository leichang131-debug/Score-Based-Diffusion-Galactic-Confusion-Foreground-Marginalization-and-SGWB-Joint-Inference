# P2-TDCII.7 — ensemble statistics and official-product comparison

The [configuration](../../../../configs/research/route-a/tdcii-p2-ensemble.json) registers three calibrated Galactic points and 128 paired draws per point. It uses the same nominal ACC/OMS amplitudes, AST/SW injections, corrected two-polarization PSD, 218,547 source rows and two-day equal-arm model as the preceding physical scope audit. Phase and Gaussian streams are independent between laws, points and realizations. An original source's coefficients stay fixed across both days. The four non-Galactic draws are independent between pairs and shared exactly within each pair.

The batch solver evaluates the registered Triangle envelope and Hann projection once per source and day. It accumulates separate population and Gaussian draws by matrix multiplication. The analytic per-bin covariance is independently compared with the archived P2.5 reference at all three points. The P2.6 single-pair artifact is scanned by SHA-256 to prevent accidental use of the historical half-power data. The ensemble uses new seed namespaces and intentionally produces distinct draws from that single pair.

## Acceptance results

| Check | Measured result |
| --- | --- |
| Draws and shape | 384 independent G/P pairs. Each law has FFT shape `(3, 128, 2, 395, 3)`. |
| Deterministic checks | Maximum relative CSD difference from P2.5 is 1.04e-14 across three points. G-minus-P closure is 1.87e-16. |
| Registered means | All 1,998 comparisons pass the nominal 99% family interval check. The largest standardized departure is 3.45 MCSE. The worst G or P band auto-power interval half-width is 9.88%, within the 30% budget. |
| Probe precision | The largest simultaneous half-width for an individual cross-frequency, cross-day or pseudo-covariance entry is 0.763 in analytic auto-power units. Compatibility at these coordinates leaves room for small residuals and supports limited empirical precision. |
| Fourth-moment diagnostics | Probe power-effective source counts range from about 21.55 to 1,086.35. The analytically predicted P/G power-variance ratio spans 0.954–0.999 in the foreground-only probes. |
| Replay | A same-seed synthesis replay agreed in all arrays within a relative peak residual of 2.72e-13. The four common component FFT arrays and both published products' PSD matrices were bitwise identical. [Replay evidence](replay.json) |

The archived run took about 64 seconds on this host. The complete machine-readable results are in [verification.json](verification.json).

## Statistical checks

The registered feature summaries cover XYZ auto spectra and real and imaginary cross spectra in three bands, adjacent-bin covariance, same-bin cross-day covariance and diagonal, adjacent-bin and cross-day probe pseudo-covariances. Means for G and P are checked against the independent-source moment formula, and G-minus-P moments are checked against zero with paired errors. Scale factors are fixed by the analytic foreground auto power. Near-zero off-diagonal expectations are handled in these units. The report gives a standard error and two-sided Bonferroni-adjusted t interval for each registered mean. The nominal 99% family level is a Monte Carlo diagnostic using the sampling distribution of the mean. The band auto-power half-width is the pre-registered precision gate. Probe covariances and pseudo-covariances have their own reported intervals.

The G/P covariance model retains cross-day, cross-bin and complex pseudo-covariance. This acceptance concerns the measured second moments. The report also gives power-effective source counts and the analytic and empirical fourth-moment power-variance ratio at the probe coordinates. These are descriptive diagnostics. They do not establish a detectable difference in the full noisy observation or any posterior shift.

## Official-product comparison

The local, pinned `TDCII2.8_EQ.h5` and `TDCII2.8.h5` are separately read and passed through the same crop, mean removal, Hann window and FFT mask. The released foreground, instrumental noise, SGWB and total XYZ are checked for Fourier-component closure. The report stores each day's complex band-averaged spectral matrices and foreground trace ratios relative to the controlled Figure 8 population ensemble.

Each release provides one observed realization for its geometry. The released population, injected backgrounds and instrument parameters have their own physical definitions. These ratios characterize the datasets and sit outside the matched G/P acceptance condition. In the 1–3.2 mHz comparison band, the released foreground trace is about 13.86–16.56 times the controlled Figure 8 population mean for the two equal-arm days and 13.63–16.35 times for the unequal-arm days. The ratio is a band statistic for the fixed window and may vary across frequency and time.

## Replay

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
environments/tdc/.venv/bin/python scripts/research/route-a/run-tdcii-p2-ensemble.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --convergence runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --pair runs/route-a/tdcii-p2-paired/first-pair-sgwb-v2.h5 \
  --archive runs/route-a/tdcii-p2-ensemble/observations.npz \
  --output results/research/route-a/p2-tdcii-ensemble/verification.json
```

The NPZ is kept under the ignored run directory. It includes both total FFT arrays, both foreground FFT arrays, the four shared component FFT arrays, ten-parameter vectors, time/frequency axes, the FFT PSD factor, realization IDs and analytic covariance diagnostics.

The [P2-TDCII.8 handoff](../p2-tdcii-handoff/README.md) freezes representative cases and verifies the P3 loader and likelihood interface.
