# Route A P3.7 — A3–A5 figures and acceptance

**P3.7 passes the engineering figure and evidence checks.** The figures and tables are derived from the accepted P3.5 and P3.6 archives. Each figure uses the paper's ten-parameter order and LaTeX Computer Modern text. [Numerical verification and file hashes](verification.json) · [Plot configuration](../../../../configs/research/route-a/p3.7-results.json) · [Plot script](../../../../scripts/research/route-a/plot-p3-7-results.py)

| Figure | Vector PDF | PNG | Plot data |
| --- | --- | --- | --- |
| A3 · Joint ten-parameter posterior | [PDF](A3_joint_posterior.pdf) | [PNG](A3_joint_posterior.png) | [Marginal quantiles and axes](a3_posterior_quantiles.csv) |
| A4 · Independent injection bias, coverage and width | [PDF](A4_bias_coverage.pdf) | [PNG](A4_bias_coverage.png) | [Cohort statistics and sensitivity](a4_cohort_statistics.csv) |
| A5 · Model component spectra and sound-wave peak detail | [PDF](A5_component_spectrum_recovery.pdf) | [PNG](A5_component_spectrum_recovery.png) | [Spectral quantiles and fitted-band mask](a5_component_spectra.csv) |

## Figure captions and interpretation

**A3.** E2 and E5 fit the identical frozen four-day population observation with A-original and A-matched, respectively. The comparison uses the registered primary seed and the accepted E2 refinement. The diagonal shows weighted marginal histograms and the off-diagonal panels show 68% and 95% mass contours of smoothed weighted histograms over common plotting limits. The black guides mark the injection. The Galactic turnover, astrophysical amplitude–slope and sound-wave amplitude–peak panels show how the likelihood changes the inferred parameter relationships. The ACC amplitude median is 0.636 for A-original and 2.758 for A-matched, with injection 3 in the paper's code units. The four-day observation was fixed before the comparison. [Accepted P3.5 evidence](../p3.5-e3-stratified/README.md)

**A4.** The main panels use the original uniform-budget independent-observation campaign. The two columns show fixed-truth and prior-predictive cohorts separately. A-original and A-matched fit the same population observations. The accompanying matched-Gaussian control uses the registered subset. Error bars are exact 95% binomial intervals around empirical marginal coverage. Dashed vertical lines indicate the nominal interval probabilities on the coverage panels. The bias is the mean posterior median minus the truth. Bias and interval widths are divided by parameter prior width for display. The CSV retains code units, denominators and failure counts, and it includes the mixed-budget follow-up and the repeat-audit sensitivity selection.

For the 20 fixed-truth population observations, central 68% coverage of the ACC amplitude is 0/20 for A-original and 15/20 for A-matched. This comparison is unchanged in the follow-up sensitivity table. The mean signed error in `log_fp` is +0.067 versus +0.401 in the uniform-budget campaign, so its result is parameter-specific. The independently drawn prior sample has eight population observations and two Gaussian controls. Its coverage intervals are consequently wide. [Uniform-budget campaign](../p3.6-independent-injections/README.md) · [Sampling follow-up](../p3.6-follow-up/README.md)

**A5.** Both likelihoods are compared on the same injected population realization within each column. The left column uses the A3 sample archives. The right column uses the first registered expanded observation, `expanded-00`, with 1,950 sources. Each joint posterior row is propagated through the three original spectral templates before calculating weighted pointwise 68% and 95% intervals. The Galactic quantity is the parametric ensemble envelope. The sound-wave prior band is based on 8,192 reproducible draws from the original prior. The bottom panels show the ratio to the injected sound-wave spectrum on the peak window. Shaded background indicates extrapolation beyond the data band. The displayed curves are model energy-density spectra in `Omega(f)`.

The fitted frequency bounds are 1.001–5.600 mHz and 1.001–7.998 mHz for the four-day and eight-day observations. The injected peak is 5.623 mHz. At that frequency the median sound-wave ratios A-original/A-matched are approximately 0.983/0.148 in the four-day case and 0.023/0.530 in the eight-day case. The latter is a single expanded example. It helps diagnose component allocation and does not quantify expected peak recovery across observations. [Expanded observation and fit validation](../p3.6-follow-up/expanded-injections/verification.json)

## Acceptance checks

| Item | Result |
| --- | --- |
| Same-data comparison | For each A3/A5 pair, the two likelihoods have identical archived XYZ CSD hashes and the same ten-parameter prior. |
| Weighted posterior integrity | Four posterior archives match the source manifests, with finite samples, normalized nonnegative weights, and matching effective sample sizes. |
| Coverage evidence | Coverage counts, eligible denominators, bias and width summaries reproduce the archived per-injection tables. Exact binomial intervals are recalculated. |
| Spectral evidence | All densities are positive and finite, quantiles are ordered, and A5 uses joint sample weights at every frequency. |
| Figure review | The three one-page vector PDFs render correctly. Legends, labels, injections, coverage counts and fitted-band boundaries are visible at review size. |
| Replay | All three PDFs, three PNGs, source CSVs and the verification manifest reproduced byte-for-byte in the recorded local environment. |

The deliverables support engineering comparisons in the four-day and eight-day equal-arm settings. Larger-scale scientific claims require 90-day independently generated observations, low-frequency catalogue convergence, and a larger prior-predictive ensemble. A3–A5 document Route A. Route B inference and calibration are separate experiments.

## Replay

Run from the repository root with LaTeX and `dvipng` on PATH and an unused output directory.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/route-a-p37-mpl OPENBLAS_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/plot-p3-7-results.py \
  --output runs/route-a/p3.7-results-replay
```
