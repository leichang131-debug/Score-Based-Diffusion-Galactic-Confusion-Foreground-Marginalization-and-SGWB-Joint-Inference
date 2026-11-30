# Route A P3.6 — Independent injections and scale verification

The [P3.6 follow-up](../p3.6-follow-up/README.md) closes the four flagged repeat-seed checks and adds an expanded high-frequency source convergence test. This directory retains the original uniform-budget evidence.

**The registered engineering campaign and scale checks are complete.** All 28 observation pairs and 69 scheduled sampler attempts returned valid weighted posteriors, including 63 primary fits and six seed repeats. All primary fits passed the ESS threshold. Four of the six repeat comparisons exceeded the P3.5 quantile stability limits. Sampling variability is a material limitation of this short configuration.

[Configuration](../../../../configs/research/route-a/p3.6-independent-injections.json) · [Coverage and seed checks](verification.json) · [Per-injection posterior statistics](posterior-diagnostics.csv) · [Run and seed index](run-index.json) · [Run log excerpts](sampling-events.txt)

## Independent observations

The four-day equal-arm `fit_081` engineering ensemble uses the frozen 384-source response and 396 retained bins. The 20 fixed-truth observations use the Figure 8 injection. The 8 prior-predictive observations use independent uniform draws from the original ten-parameter prior. The two cohorts have distinct random streams and statistics.

Each observation pair resamples ACC, OMS, astrophysical and sound-wave backgrounds, source phase offsets and Gaussian source latents. Only the two members of a pair share the realized non-Galactic contributions. The foregrounds use the verified time-domain source quadratures through TDI, Hann taper and FFT. The other components use independent proper-complex frequency-domain blocks drawn from the author's unchanged response tables and the candidate physical spectra. This hybrid generator tests the inference pipeline with fresh total observations. It conditions on the selected catalogue and uses the nominal non-Galactic covariance model.

Each population observation is fitted by A-original and A-matched on the same data and prior. Every fourth injection also fits the paired Gaussian control with A-matched. Sampling receives the XYZ observation and original prior. The fixed compile anchor is independent of the prior-predictive draw. Truth is joined to the weighted posterior after fitting. The sampler uses 128 live points, 16 native Dynesty random-walk steps and pre-live Δlog Z below 0.5. Two preselected observations are fitted again with independent sampler seeds for a stability audit.

The report gives central 68% and 95% marginal interval coverage with exact 95% binomial intervals, mean signed median bias, interval width and failure denominators for each cohort and method. The primary analysis includes completed fits with weighted ESS at least 100. A sensitivity analysis excludes cases that explicitly failed the repeat audit. Untested single-seed fits remain in both summaries. Fixed-truth frequency estimates and prior-predictive averages answer different questions. The weighted posterior CDF at the injected value is included as a diagnostic. The small prior-predictive group is insufficient for a formal simulation-based calibration rank test.

### Fixed-truth population comparison

Both likelihoods use the same 20 independent population observations. Bias is the mean posterior median minus the injected value in code units.

| Parameter | Likelihood | Mean signed bias | Covered by 68% interval | Covered by 95% interval |
| --- | --- | ---: | ---: | ---: |
| N_acc_amp | A-original | −1.263 | 0 / 20 | 3 / 20 |
| N_acc_amp | A-matched | +0.044 | 15 / 20 | 19 / 20 |
| log_fp | A-original | +0.067 | 15 / 20 | 18 / 20 |
| log_fp | A-matched | +0.401 | 16 / 20 | 19 / 20 |

The exact 95% binomial intervals for the 68%-interval coverage of N_acc_amp are [0%, 16.8%] and [50.9%, 91.3%], respectively. The acceleration-amplitude effect is present under the sensitivity analysis that excludes flagged repeat audits. The two point biases for log_fp illustrate the difference between direction of bias and interval coverage. This experiment measures this conditional population and the assumed non-Galactic generator. The prior-predictive group is reported separately in the numerical file.

## Time-domain bridge and larger configuration

- [Time-domain bridge](time-domain-bridge/verification.json) uses the original time-domain TDI generator for fresh ACC, OMS, astrophysical and sound-wave realizations before the common FFT preprocessing. It combines them with independently redrawn time-domain-response Galactic foregrounds. The two pilot likelihoods are run on the same population case. This is a separate single-realization integration check.
- [Expanded response evidence](scale/verification.json) records timings, catalogue rows, response tables and orbit hashes for days 1–8. It extends the frozen 384-source cohort to 512 and replays the prior source quadratures on the overlap. The analysis band extends from about 1 to 8 mHz and includes the high side of the injected sound-wave peak. The wider cohort is a numerical scaling trial. Its sensitivity to the additional sources is reported.
- [Expanded likelihood control](expanded-control/verification.json) samples one proper-complex Gaussian block observation from the expanded covariance and checks the same ten-parameter likelihood entry point. The fixed-parameter Fisher diagnostic measures local conditional sensitivity to `log_fp` when the other nine parameters are fixed. Marginalized identifiability and scientific coverage at expanded scale require further independent injections.

The expanded basis used **512 sources, eight days and 602 bins**, including 204 above the 5.623 mHz injected peak. The overlap with the frozen quadratures replayed exactly. Generation took 247.4 s with peak RSS about 1,297 MiB on the local CPU while other tasks were running. Adding the extension sources changed the high-band foreground covariance by up to 36.0% relative to the expanded norm. The expanded band is suitable for a scale trial and needs a further source-selection convergence study. On the same eight-day covariance the wider grid increased the conditional peak-frequency Fisher diagnostic by about 8.6%. The single expanded-block fit reached weighted ESS about 625. Full 90-day calibration and publication-scale coverage remain future work.

The repository includes hashes of the regenerated observations and portable posterior products, deduplicated seed records, diagnostics and selected sample archives. The native full campaign output remains under the ignored run tree.

## Replay

Rebuild the verified P3.3 source-quadrature archive if necessary. The ensemble takes `--quadratures` for a different local path. Run once for each shard from 0 through 3, with a common new ignored output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p3-6-injections.py \
  --output runs/route-a/p3.6-injections-replay --shard 0 --shards 4

environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/summarize-p3-6-injections.py \
  --injections runs/route-a/p3.6-injections-replay --output runs/route-a/p3.6-report-replay
```

Run `run-p3-6-scale.py --output <new-directory>` for the eight-day response trial. Then run `probe-p3-6-expanded-likelihood.py --scale <scale-directory> --output <new-directory>`. The full time-domain check uses `run-p3-6-time-domain-bridge.py --output <new-directory>`. Use the same CPU thread settings as above. The larger-scale and bridge scripts also require the pinned orbit files. The scale script uses the pinned Sangria catalogue and author response archive.
