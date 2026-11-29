# Route A P2.6 — Multi-realization foreground statistics

**Passed for the engineering ensemble.** The four-day equal-arm, 396-bin setup uses the P2.5 population of 384 selected Sangria binaries. It compares 256 independent phase draws with 256 independent covariance-matched Gaussian draws at each of three Galactic parameter points. The cases are the exact Figure 8 injection, one interior numerator-amplitude change and one interior turnover-slope change. Each source's latent phase is shared across days. The phase draws are reused across the three parameter cases and across guard sizes for paired comparisons. [Configuration](../../../../configs/research/route-a/p2.6-ensemble-validation.json) · [Verification](verification.json) · [Mean spectra and Monte Carlo errors](ensemble-moments.npz)

## Response and matched control

The pipeline stores two response quadratures for each source before applying the trial Galactic amplitude weights. At arbitrary phase offset, each complex frequency coefficient is a linear combination of these quadratures with cosine and sine weights. The batched projector uses the pinned Triangle link response and noise-free second-generation TDI with precomputed Lagrange delay operators. At the catalogue phases, it reproduced the four-day P2.5 population spectra with a maximum discrepancy of `1.04e-15` relative to the spectral peak. A direct time-domain test with three nonzero phase offsets agreed to `1.03e-13`. Both are below the `1e-10` response gate.

The matched Gaussian control replaces both phase weights of each source by independent zero-mean real Gaussian values with variance one half. Its full second-order moments match the population by construction, including correlations across days and frequencies and the complex pseudo-covariance. The archive stores the analytic same-bin XYZ cross-spectral matrices and their Monte Carlo estimates. This control is separate from the original isotropic Gaussian foreground G generated in P2.5 and from a later A-matched likelihood implementation.

## Statistical results

| Diagnostic | Largest value across the cases | Gate or interpretation |
| --- | ---: | --- |
| Source-frame mean power error / MCSE | 1.94 | 4 |
| Population mean XYZ auto or complex cross error / pooled MCSE | 1.46 | 4 |
| Matched Gaussian mean XYZ auto or complex cross error / pooled MCSE | 1.09 | 4 |
| Population / Gaussian relative pooled MCSE | 3.09% / 7.68% | Largest by day, region and spectral entry group |
| Guard ±600 → ±900 μHz, analytic CSD relative change | `2.70e-10` | 1% |
| Guard ±600 → ±900 μHz, paired MC mean relative change | `1.80e-6` | 1% |

The pooled MCSE is the norm of the elementwise errors of the estimated mean. The ratios are descriptive engineering checks. They are not p-values because frequency and channel entries are correlated. The source check compares the ensemble mean to the analytic power of the retained subset. A1 shows the full-catalogue target separately. A2 displays the magnitude of the averaged XY element for illustration, while the gate compares the full complex XY, XZ and YZ entries. [A1 source-frame power draft](a1-source-power.png) · [A2 XYZ moments draft](a2-xyz-moments.png)

At the largest analytic day-1 XX bin, 1.001164 mHz, the population power variance at the injection was 20.5% of the matched Gaussian power variance analytically and 23.1% in the samples. This is a single foreground-only fourth-moment diagnostic selected by the analytic mean power. It demonstrates why matching second moments can leave different fluctuations. It does not measure the higher moments of the total observation or establish posterior improvement.

The widest guard adds 32 power-ranked rows to make 416 sources. The two added shells include about 2.83% and 76.01% of their full catalogue power, respectively. Keep the ±600 μHz guard and 396-bin mask for this pilot cohort. Wider or more complete catalogues and the full Figure 8 band need their own check. The ensemble does not regenerate full-band instrument noise, astrophysical backgrounds or P2.5 total observations on each draw.

The verified run used the macOS ARM64 CPU. Four-day basis generation took about 77.6 s of the 84.5 s total. Peak process RSS was about 1.12 GiB. The compact numeric file passed exact readback. Run from the repository root with the pinned catalogue and orbit archive available.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p2-6-ensemble.py \
  --output runs/route-a/p2.6-ensemble-replay
```
