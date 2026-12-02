# P3-TDCII.7 — A1–A5 and pilot acceptance

**Accepted scope.** Two-day equal-arm time-domain TDC II engineering pilot, 395 retained Fourier bins per day and a separately registered 60-real-coordinate joint Gaussian diagnostic. The five figure groups cover verification of the source/grouped response, diagnostics of the controlled draws, and the accepted ten-parameter baseline posteriors. Figure and source-data hashes are in the [render manifest](verification.json) and the [readback report](acceptance.json).

| Figure | PDF and figure data | Caption and interpretation |
| --- | --- | --- |
| **A1 — Source calibration and detector spectra** | [PDF](A1_component_spectra.pdf), [PNG](A1_component_spectra.png), [data](a1_spectral_inputs.npz) | Compare integrated source-frame target strain power with the calibrated source pool. At detector level use XYZ channel means for the Galactic foreground, ACC, OMS, AST and SW, computed per realization and averaged over the two days. The line is the mean of 128 independent realizations, light shading is the realization 16–84% interval, and dark shading is mean ±1 Monte Carlo standard error. The Galactic reference uses finite-window blocks, and the other four references use the local PSD approximation. Source strain power and channel PSD have separate axes. |
| **A2 — Day-frequency structure and whitening** | [PDF](A2_finite_window_diagnostics.pdf), [PNG](A2_finite_window_diagnostics.png), [data](a2_diagnostic_inputs.npz) | The two maps show foreground power relative to its expected power for the registered G/P pair. Correlations, QQ curves and absolute tails use the complete G/P observations at the five probes per day. Whitening uses the P3.4 finite-window real covariance, fixed independently of the empirical sample correlation. The coordinate order is real then imaginary, each in day, probe and XYZ order. Pooled QQ ordinates are descriptive and do not create independent realizations. |
| **A3 — Joint ten-parameter posterior** | [PDF](A3_joint_posterior.pdf), [G](A3_joint_posterior_p1.png), [P](A3_joint_posterior_p2.png), [60-coordinate panels](A3_joint_posterior_p3.png), [quantiles](a3_posterior_quantiles.csv) | Compare E1/E3 on the registered G observation and E2/E4 on the paired P observation at midpoint ID 1000. Display ranges are common across the full-grid figures. Contours mark 68% and 95% smoothed weighted histogram mass within the display window. The third page shows selected pairs from E5/E6 on their separate probe grid. E1 uses the full final importance-weighted archive and E3 uses the validated native-refit archive. |
| **A4 — Individual injection diagnostics** | [PDF](A4_injection_diagnostics.pdf), [PNG](A4_injection_diagnostics.png), [intervals](a4_injection_intervals.csv) | Show medians and equal-tailed 68% and 95% intervals as offsets from each injection, scaled by the respective prior width. The two midpoint realizations and one separate Figure 8 boundary realization appear explicitly. G/P share the nonforeground draw within each realization. A-correlated uses 60 real coordinates, while A-original and A-matched use the entire retained grid. The source table records that distinction and flags parameters whose truth is on a prior edge. |
| **A5 — Component spectrum recovery** | [PDF](A5_spectrum_recovery.pdf), [PNG](A5_spectrum_recovery.png), [data](a5_spectrum_bands.npz) | Re-evaluate the smooth GB ensemble envelope, AST and SW spectra on each weighted joint posterior draw. Show medians and pointwise 68% and 95% bands. The SW panels include the prior 95% band and the injected spectrum. Gray background marks frequencies outside the retained band. The annotated zoom displays the injected peak at 5.623 mHz and the last retained bin at 5.588 mHz. |

## Acceptance findings

- **A1 input-to-output relation.** The maximum relative source-frame integrated power residual is 1.13 × 10⁻¹³. Across the five components the median per-bin absolute detector-PSD ratio deviation is 2.56–3.22%. The data preserve the displayed realization quantiles and Monte Carlo errors separately.
- **A2 covariance and higher-order scope.** The figures use the same 128 independent pairs as P2.7 and the same five probe positions as P3.4. P3.5 still sets the sensitivity limit for four-moment G/P differences. The PN instrument-perturbation control has a separate future data requirement.
- **A3 and A4 sampling.** The [P3.6 acceptance](../p3-tdcii-diagnostic-fits/README.md) verified 24 native fit records and six final seed gates. A3 publishes 60 marginal-quantile rows. A4 publishes 180 individual intervals for six experiments across three physical realizations. This is a per-injection diagnostic. A frequentist coverage estimate requires a larger independent injection ensemble with its own failure denominator.
- **A5 component spectra.** In the registered midpoint pair, the median absolute in-band `log10` GB spectrum error changes from 0.312 to 0.025 in G and from 0.329 to 0.069 in P from A-original to A-matched. These are descriptive comparisons of these observations. AST and SW uncertainties remain important, and the injected SW peak lies outside the retained band.
- **Evidence still needed for the paper.** Formal independent-injection coverage, PN robustness if claimed, and a matched-coordinate comparison with B are separate evidence. Attribution to higher-order structure requires the matched two-point reference. Claims at longer windows, wider bands or additional controlled geometries require validation at those settings.

## Replay

The [independent render replay](replay.json) reproduced all 12 PDF/PNG files byte for byte and exactly reproduced the numeric arrays and CSV tables. All seven PDF pages were rasterized with Poppler and inspected.

Run from the repository root with the P2.8 fixture, the P2.7 ensemble and the full E1 importance archive produced by the P3.6 replay. The plotting script verifies those archives and the accepted chain hashes. Use a fresh output directory. The flags retain exact joint draws for A5.

```sh
export MPLCONFIGDIR=/tmp/tdcii-fig-a-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=environments/taiji-sgwb-time-domain/.venv/bin/python
out=runs/route-a/tdcii-p3/figures-new
"$py" scripts/research/route-a/plot-tdcii-p3-results.py \
  --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz \
  --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz \
  --e1 runs/route-a/tdcii-p3/e1-importance-final/primary/samples.npz \
  --output "$out"

"$py" scripts/research/route-a/check-tdcii-p3-results.py \
  --input "$out" --output "$out/acceptance.json"
```

The plots use the repository's LaTeX rendering style. Matplotlib, Corner, LaTeX and its PNG rendering tools are required. The readback also uses Poppler `pdfinfo`. The underlying P2 ensemble and the full E1 importance archive remain in the local run directories, with their hashes in the [render manifest](verification.json).
