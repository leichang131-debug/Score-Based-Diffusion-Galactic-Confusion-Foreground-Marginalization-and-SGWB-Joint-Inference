# Route A P2.7 — P2 acceptance and P3 engineering handoff

**P2 is accepted for the four-day equal-arm engineering pilot. P3 can start its A-original fitting checks on the frozen G/P pair.** The package contains the two observation CSDs, the exact shared frequency grid and indices, response and noise tables, the likelihood normalization and the original ten-parameter order, priors and injection. The verification report links the existing P2 evidence by SHA-256 and records the 384 catalogue rows, component seed schedule and shared time-series hashes. [Handoff configuration](../../../../configs/research/route-a/p2.7-p3-handoff.json) · [Locked P3 input](p3-engineering-inputs.npz) · [Verification](verification.json)

| Stage | Accepted engineering result |
| --- | --- |
| [P2.1](../p2.1-pilot-configuration/README.md) | Fixed Sangria selection, nested 64/256 subsets and source band weights |
| [P2.2](../p2.2-64-source-day/README.md) | One day's coherent XYZ, FFT and CSD pass the whole-list and grouped comparison |
| [P2.3](../p2.3-256-source-multiday/README.md) | Four daily responses share one source clock and pass the phase and orbit boundary checks |
| [P2.4](../p2.4-frequency-guard/README.md) | Four-day pilot mask of 396 bins and a ±600 μHz source guard |
| [P2.5](../p2.5-paired-observations/README.md) | G/P pair shares ACC, OMS, astrophysical and sound-wave contributions |
| [P2.6](../p2.6-ensemble-validation/README.md) | 256 foreground realizations per model and parameter point, checked against analytic moments at three points, with a wider guard test |
| P2.7 | Both observations read by A-original and the pinned upstream likelihood, with exact input archive readback |

## Likelihood handoff evidence

The observation frequency array matches the P2.4 mask, P2.5 coefficients, P2.6 statistics and selected entries of the author `fit_081` response grid exactly. The response tables are from the individually hashed author HDF5 archived for Figure 8. This check runs locally with JAX CPU float64. The exact A800 production input remains the separate reference checked in P1.6.

Each observation CSD has shape `(4, 396, 3, 3)`; each shared table has shape `(396, 3, 3)`. All values are finite, and both CSDs passed the Hermitian check. The kept endpoints are 1.001164 and 5.599534 mHz.

| Observation | A-original log likelihood at injection | Largest absolute difference from upstream across 9 points | Largest absolute difference in the relative-to-injection log likelihood |
| --- | ---: | ---: | ---: |
| G | 398398.9853773973 | `2.33e-10` | `2.91e-10` |
| P | 399431.1856318661 | `2.91e-10` | `2.33e-10` |

The tolerance for either comparison is `1e-5`. The table entries are numerical smoke checks for two different observations. They should not be used as a Bayes factor.

To pass the package to the shared Gaussian implementation, read `frequency_hz` as `frequency`, either `G_csd` or `P_csd` as `data/obs_csd_star`, and prefix the three response keys `response`, `acc_transfer` and `oms_transfer` with `tables/`. Also read the stored scalar `likelihood_factor` and `hubble_s_inv`. The package contains the original numerical prior bounds, and the likelihood receives parameters in the archived order.

## P3 comparison design

1. Run A-original on both G and P to check the shared workflow. These posteriors can characterize the effect of the full foreground substitution in this engineering pair. The P2.5 population foreground in the band had about 2.49% of the realized isotropic Gaussian foreground auto power, so both power and distributional changes enter this comparison.
2. Prepare a registered additional control, `G_matched`, by combining the same archived non-Galactic realization with an independent Gaussian foreground draw from the P2.6 source quadratures. This holds the population foreground second-order moments fixed for the chosen cohort. This control is specified in the configuration and awaits generation in P3.
3. For an A-matched block likelihood, explicitly match the within-day, within-frequency XYZ covariance. The simulator-side Gaussian control shares correlations across days and frequencies and may have nonzero complex pseudo-covariance. A product of proper-complex per-bin likelihoods retains only the corresponding Hermitian within-block covariance. Record that choice when attributing posterior changes.

The four-day band is suitable for fitting smoke checks and diagnostic posterior runs. Band-wide scientific validation, multiple full-observation realizations and robust ten-parameter constraints remain separate steps.

Rebuild from the repository root with the author data unpacked. Choose a new ignored output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/freeze-p2-7-handoff.py \
  --output runs/route-a/p2.7-p3-handoff-replay
```
