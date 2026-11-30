# Route A P3.3 — Matched Gaussian observation and source response

**P3.3 passed.** The accepted run generated the registered observation `fit081-p33-matched-gaussian` on the same four-day equal-arm time-domain `fit_081` grid as G and P. It uses the 384 ascending zero-based Sangria catalogue rows in the P2.5 base cohort and the same 396 frequency bins and P1.5 injection weights. PCG64 seed `260083` produces one Gaussian cosine/sine pair per source, with independent entries of variance `1/2`. The same pair multiplies that source's quadratures across days, frequencies and XYZ channels.

The uniform-phase pair `(cos φ, sin φ)` and the Gaussian pair each have zero mean and second-moment matrix `I/2`. The two foreground ensembles therefore have the same second moments conditional on the selected catalogue and injection under the common linear response. This includes cross-day and cross-frequency terms and complex pseudo-covariance. The realized power of an individual draw can differ from its ensemble mean. The baseline's per-bin proper-complex likelihood retains a smaller set of these moments. The numerical probe checks the conversion from augmented real moments to both complex conventions. Its pseudo-covariance residual is reported on the ordinary covariance scale to account for cancellation between nearly equal real blocks.

[Configuration](../../../../configs/research/route-a/p3.3-matched-control.json) · [Verification](verification.json) · [Matched observation](matched-observation.npz) · [Band covariance](band-covariance.npz)

## Numerical acceptance

| Check | Accepted result |
| --- | --- |
| Catalogue-phase replay against P2.5 | Relative peak error `1.04e-15` |
| Grouped covariance against P2.6 at three Galactic parameter points | Maximum relative peak error `3.36e-15` |
| Pseudo-covariance convention, 48-coordinate cross-day and cross-frequency probe | Residual `3.35e-16` on the ordinary covariance scale |
| A-original against the pinned upstream likelihood on the new observation | Nine finite points, maximum absolute and relative-to-injection log-likelihood discrepancies `1.75e-10` in log units |
| Archive readback | Grid, deterministic latents, shared complex sum, and CSD reconstructed exactly |
| Local runtime and peak process RSS | 72.9 s wall, about 1,001 MiB on macOS ARM64 CPU |

The foreground draw has about 80.6% of the ensemble mean selected-band auto power. The accepted draw uses the registered seed and no realization-dependent amplitude renormalization. The band cache has eight populated source bands and shape `(8, 4, 396, 3, 3)`. The observed CSD has shape `(4, 396, 3, 3)`.

## Use in later stages

- Use `G_matched_csd` from `matched-observation.npz` for E3/E4. The archive also contains the shared grid, day indices, selected source rows, latents, foreground and total complex XYZ coefficients. For E3, use the unchanged response, noise-transfer tables, FFT likelihood factor and parameter contract in the [P2.7 handoff](../p2.7-p3-handoff/README.md). The common ACC, OMS, astrophysical and sound-wave realization is taken directly from the P2.5 `shared` archive entry. The foreground is added in complex coefficient space before taking the left-conjugated outer product.
- For P3.4, `unweighted_left_csd_by_band` in `band-covariance.npz` is ordered as populated source-frame band, day, frequency, XYZ, XYZ. The matrix for each band is one half the sum of left-conjugated outer products of its unweighted cosine and sine quadratures. Use `populated_band_index` to select the squared P1.5 amplitude weights at the candidate Galactic parameters. Divide the weighted sum by the P2.7 likelihood factor once to obtain the covariance in A-original's model convention. The cache represents the selected cohort and the validated band support.
- The local `source-quadratures.npz` contains the unweighted per-source coefficients in source, cosine/sine, day, frequency, XYZ order. The raw file is retained under the ignored run directory and its SHA-256 is recorded in the verification report. The tracked band cache is sufficient for the P3.4 per-block covariance calculation. The tracked data and caches contain no new posterior chains.

The P3.3 handoff makes E3 ready for A-original diagnostics. E4 and E5 require P3.4. The previously frozen P3.1 matrix remains the registration record.

## Reproduce

Run from the repository root with the pinned local Sangria catalogue and orbit files in place. Use a fresh output directory. Pass `--catalogue` if the verified catalogue is stored elsewhere.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p33-mpl \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/build-p3-3-matched-control.py \
  --output runs/route-a/p3.3-matched-control-replay
```
