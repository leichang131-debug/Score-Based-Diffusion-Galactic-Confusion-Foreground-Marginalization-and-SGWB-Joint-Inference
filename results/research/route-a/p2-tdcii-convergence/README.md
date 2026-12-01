# P2-TDCII.5 — controlled time padding and population convergence

This check uses the P2-TDCII.4 two-day equal-arm controlled population and the P1 two-day FFT preset. The analysis frequency mask has 395 retained bins per day in the requested 1–5.6 mHz band. The registered source-frame range is wider, so changing a carrier guard changes the contributing sources while leaving the analysis mask, Hann taper and ten-parameter convention fixed.

## Comparisons

- **Time guard.** For the 256-source two-day test, compare 32, 64, 128 and 256 samples of padding at 5 s cadence with the same-sparse-grid whole-window reference. The response uses global TCB throughout. Check the complete time series and the 32-point windows around each computational block seam and physical midnight.
- **Carrier guard.** Compare half-widths of 0, 50, 150, 300, 450 and 600 µHz on both sides of the fixed requested analysis band. Apply the full P2.4 band weights throughout this comparison. Expanding the source carrier range then measures the effect of adding projected sources with no accompanying rescaling.
- **Source population.** Rank sources by unweighted source-frame power within each calibration band, using the original row ID to break ties. Retain nested pools targeting 90%, 97%, 99.5%, 99.95% and 100% of each band's base power, with a floor of 100 sources where available. Recompute each pool's uncut band powers and its corresponding Galactic amplitude weights. Verify the effective-count and post-reweighting A/E screening thresholds at the maximum-power corner of the P2.4 parameter box. Compare spectra at the largest measured carrier guard.
- **Joint setting.** Check guard and source reduction together against the largest tested guard with the complete source pool inside that guard. Allow only a guard followed by two or more measured, passing enlargements at the selected source level. Select the passing combination with the fewest guarded rows.

For both population sequences, require the final two successive expansions to pass the 1% tolerance in the low edge, core and high edge at each test point. Measure both days separately and the change between days. The complex cross-spectrum residual is normalized by the corresponding auto-power norm because near-zero complex mutual spectra can otherwise give unstable ratios.

## Measured acceptance

| Check | Result |
| --- | --- |
| Time halo | All four widths pass. Maximum whole-window residual relative to the XYZ channel peaks is 8.47e-15. Use 64 samples, or 320 s, on each side of an interior block. |
| Carrier guard | The largest 0→50 µHz expansion changes a regional spectrum by 1.773%. The 50→150 µHz expansion changes it by at most 6.80e-7 in relative units. The final two expansions are below 1%. |
| Source-count convergence | The 99.5%→99.95% and 99.95%→100% power-target expansions change the compared spectra by at most 0.403% and 0.048%. The 90% and 97% settings also exceed the permitted screening SNR after reweighting. |
| Joint recommendation | Use a 50 µHz carrier halo on either side and the 99.5% per-band power target. The resulting 218,547 original rows in 0.95–5.65 mHz differ from the widest-guard/full-pool spectral reference by at most 0.448%. |
| Numerical spectral checks | Maximum relative residual to the direct waveform CSD is 2.44e-6 across the 60 probes. The fitted-model bound for the omitted FFT bins is at most 2.74e-6 relative to the regional auto-power norm. |
| Resources | Spectral aggregation took 118 s, with total wall time of 142 s and process-wide peak RSS of 4.35 GB. These are local pilot timings. |

The recommended spectra are in raw FFT-coefficient covariance units with the P1 left-conjugated convention. Dividing by the frozen daily FFT factor (645.4875) gives the corresponding periodogram normalization. A separate readback checks the archive and row hashes, the 395-bin axis, and the Hermitian positive-semidefinite matrices at all three parameter points. [Archive validation](artifact-check.json)

## Spectral calculation

For each source and day, fit a slow complex response envelope from 16 samples of the pinned finite-arm Triangle waveform. Evaluate the corresponding amplitude on the actual daily FFT grid using the discrete Hann transform and the finite-window mean-removal term. Include both positive and negative complex branches in the uniform-phase average of the left-conjugated XYZ outer product. Cross-source terms vanish under the independently uniform phase model. The reported matrices therefore quantify a second-moment convergence criterion.

A retained probe set spanning both carrier shells and all three analysis regions is checked against direct real waveforms at phases 0 and π/2, processed with the unchanged P1 time-domain FFT. For the fitted model, the report also bounds the covariance omitted by limiting each source to nearby bins. The bound uses the discrete Hann third difference and includes the mean-removal term. These checks quantify approximation error in the registered short pilot, including the modelled tails within the largest carrier guard. The finite guard itself is evaluated by the nested expansions rather than a bound on the entire 13 mHz catalogue span.

The full P2.4 input archive stays in the ignored run directory. The new ignored numerical archive contains the daily spectral comparisons, the chosen original row IDs before and after the carrier cut, and the uncut band-power normalization needed by P2.6. The [verification report](verification.json) pins code, configuration, pool and artifact fingerprints. The scope covers the two-day equal-arm window, three Galactic parameter points, the recorded noise reference and the tested second moments. The 8-day/12 mHz and 90-day cases require their own convergence tests. The [first P2.6 G/P pair](../p2-tdcii-paired/README.md) uses the accepted joint setting. The P2.7 phase-ensemble tests address the statistics of multiple realized pairs.

## Replay

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
environments/tdc/.venv/bin/python scripts/research/route-a/verify-tdcii-p2-convergence.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --pool runs/route-a/tdcii-p2-calibration/controlled-pool.npz \
  --artifacts runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --output results/research/route-a/p2-tdcii-convergence/verification.json

environments/tdc/.venv/bin/python scripts/research/route-a/check-tdcii-p2-convergence-artifact.py \
  --artifacts runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --output results/research/route-a/p2-tdcii-convergence/artifact-check.json
```
