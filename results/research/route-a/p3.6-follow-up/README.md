# Route A P3.6 — Seed audit and expanded-population follow-up

**All six registered repeat-seed checks pass.** The two checks that passed in the uniform-budget campaign retain their original results. The four flagged checks use the follow-up results below.

[Original uniform-budget campaign](../p3.6-independent-injections/README.md) · [Follow-up configuration](../../../../configs/research/route-a/p3.6-follow-up.json) · [Final seed audit](seed-audit/verification.json) · [Source convergence](high-band/verification.json) · [Expanded paired trial](expanded-injections/verification.json) · [Log excerpts](sampling-events.txt)

## Sampling audit

The first campaign had 69 completed sampler runs and four flagged repeat audits. This follow-up reuses the exact original population or matched Gaussian observation, numerical data and sampler seeds for each flagged audit. The common larger budget has 512 live points, 32 native Dynesty random-walk steps and a stopping target of Δlog Z below 0.2. The original thresholds remain 0.35 for the median shift, 0.50 for either interval endpoint, each relative to the mean 68% width, and ESS at least 100.

The direct high-budget refit for fixed-00 A-original left a borderline shift in the sound-wave peak median. The additional [partition run](fixed00-partition/verification.json) splits the original uniform peak-frequency prior at `log_fp = −2.5` and uses the same data and ten-dimensional likelihood. Each conditional posterior is recombined with weight proportional to its original prior mass times its evidence. The other nine prior factors are shared. The mixed-budget sensitivity summary uses the recombined samples if the partition passes the original gate. Keep the uniform-budget summary as the record of the first campaign.

| Follow-up case | Maximum median shift | Maximum endpoint shift | Verdict |
| --- | ---: | ---: | --- |
| fixed-00 / A-original | 0.168 | 0.079 | Pass after exact prior partition and recombination |
| fixed-00 / A-matched | 0.126 | 0.152 | Pass |
| fixed-00 / matched Gaussian control | 0.157 | 0.144 | Pass |
| prior-00 / A-matched | 0.093 | 0.054 | Pass |

The direct high-budget A-original comparison measured 0.353 against the 0.350 median gate. The archive preserves that result and all eight higher-budget chains and four conditional chains. The mixed-budget sensitivity summary still gives 0/20 versus 15/20 central 68% coverage for the fixed-truth population acceleration amplitude. The mean signed biases are −1.304 versus +0.044 in code units. For the sound-wave peak, the mean signed biases are +0.077 and +0.395. The acceleration result survives the sampling follow-up, and the peak-frequency median bias remains larger under A-matched for this pilot.

## Response convergence

The original 512-source selection is nested in the expansions. The 384 frozen core sources remain fixed. In each of the four high-frequency extension intervals from 5.6 to 8.6 mHz, 32, 64 and 128 sources are retained by the same deterministic ranking, up to the number available. The next variant includes all available rows in these intervals. The final two tests add all rows in 8.6–9.2 and 9.2–10.4 mHz. They preserve the injected amplitude weights and re-evaluate the grouped covariance at three previously registered Galactic parameter points.

The reported errors use the maximum across days of the relative Frobenius norm within each frequency region. The outer guards use the 1% P2.4 engineering tolerance. The convergence reference is conditional on the frozen core and the upper source bound. This design covers source completeness in the stated high-frequency interval. The daily covariance archives reproduce the combined report without rebuilding the time-domain quadratures.

| Source rule | Total sources | Added-band residual at Figure 8 truth |
| --- | ---: | ---: |
| 32 per extension interval | 512 | 94.20% |
| 64 per extension interval | 640 | 92.25% |
| 128 per extension interval | 896 | 89.02% |
| Complete extension through 8.6 mHz | 1,703 | 1.46e−13 |
| Complete extension through 9.2 mHz | 1,803 | 1.17e−14 |
| Complete extension through 10.4 mHz | 1,950 | Reference |

The maximum incremental guard residuals across tested points, days and regions are 1.37e−13 and 1.17e−14 as fractions. Both pass the frozen 1% gate. This isolates the error from thinning the high-frequency catalogue. The result retains the original low-frequency cohort and the same eight days, 602 frequency bins and response tables.

The expanded-population fits use the completed eight-day response and independent phase and Gaussian latent streams. Each pair redraws the non-Galactic components from the nominal frequency-domain tables and shares only the realized non-Galactic components within that pair. A-original and A-matched are compared on the same new population observation. For the first pair, A-matched also fits the paired Gaussian control. All four pairs and nine fits completed, with weighted ESS at least 617.4. The portable archives retain both observed XYZ vectors for each pair and all weighted fits. These are engineering checks on the expanded data model with descriptive bias and interval diagnostics.

## Replay

Use the CPU environment and a fresh output directory. For a target audit, run `run-p3-6-audit-refit.py --job <0–3> --output <audit-dir>`. For the fixed-00 partition, run `run-p3-6-fixed00-partition.py --parent <0-or-1> --output <partition-dir>` for both seeds and then use `--merge`. Rebuild the final audit with `summarize-p3-6-audit-refits.py --runs <audit-dir> --partition <partition-dir> --output <report-dir>`.

Use `run-p3-6-source-convergence.py --output <response-dir> --prepare`. Compute each day once with `--days <day-list>`, then use `--combine`; all commands use the same output directory. Run `run-p3-6-expanded-injections.py --source-run <response-dir> --index <0–3> --output <fit-dir>` for each expanded injection. The response expansion requires the verified local Sangria catalogue and orbit archive.

Independent 90-day time-domain coverage, low-frequency and full-catalogue convergence, and publication-scale prior-predictive calibration remain outside the measured pilot. The two initial seed checks that passed and the follow-up checks all reuse fixed observations and measure sampling repeatability.
