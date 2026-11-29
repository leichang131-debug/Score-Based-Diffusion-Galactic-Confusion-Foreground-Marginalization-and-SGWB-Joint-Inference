# Route A P2.5 — First paired Gaussian and population observations

**Passed.** A four-day time-domain G/P pair was generated on the equal-arm `fit_081` orbit with the exact Figure 8 injection coordinates. Both observations share the 396-bin P2.4 analysis mask covering nominally 1.0–5.6 mHz. [Run configuration](../../../../configs/research/route-a/p2.5-paired-observations.json) · [Verification and seed schedule](verification.json) · [Paired complex coefficients](paired-coefficients.npz)

| Data | Construction |
| --- | --- |
| Common signal and noise | Generate ACC, OMS, astrophysical SGWB and sound-wave SGWB separately. Reuse the sum of those four arrays in G and P. |
| Gaussian observation G | Add the original isotropic Gaussian Galactic template simulated by the pinned upstream time-domain generator. |
| Population observation P | Add the 384-source Sangria pilot with the ±600 μHz guard, P1.5 full-catalogue weights and frozen catalogue phases. |

The instrument paths use the upstream nominal ACC/OMS amplitudes and readout allocation. The three Gaussian gravitational-wave components use the original upstream HEALPix time-domain generator. Each call activates one spectrum, with the other two amplitudes set to zero. A root seed of `250081`, the day number and an explicit component ID determine each of the 20 distinct uint32 seeds. ACC, OMS and the three Gaussian gravitational-wave components are drawn independently by day, following the original daily simulation approach. The population uses the same initial phases over all days and evolves them on a continuous SSB time axis.

The Galactic replacement check uses both the time series and complex FFT coefficients. The two observations are summed coherently before forming their cross-spectral matrices.

| Verification | Maximum relative residual across days |
| --- | ---: |
| Population spectra against the P2.4 archived coherent response | `3.97e-15` |
| P minus G versus the foreground difference in time | `1.44e-16` |
| P minus G versus the foreground difference in complex coefficients | `6.44e-14` |
| Shared-component FFT linearity | `9.13e-14` |
| Hermitian residual of either observation's XYZ CSD | `6.78e-17` |

Each result is within the preselected relative tolerance of `1e-10`. Both raw XYZ arrays have shape `(4, 34560, 3)`, the complex coefficients have shape `(4, 396, 3)`, and the XYZ CSDs have shape `(4, 396, 3, 3)`. All arrays passed the finite-value checks and exact HDF5 readback. The run used macOS ARM64 CPU, took 200.46 s and reached peak RSS of 1,298.66 MiB. The three Gaussian sky responses accounted for about 41.1 s per day in total.

This is an engineering pair. For this realization, the sum of squared Galactic coefficients over the retained bins, days and channels is about 2.49% as large for P as for G. The 384-source subset keeps the full-catalogue amplitude weights. Consequently, raw differences in the pair include a difference in Galactic power as well as the waveform-population structure. Later statistical comparisons need an explicit power or covariance control and independent phase realizations.

The full HDF5 with component time series and both CSDs stays in ignored run storage at `runs/route-a/p2.5-paired-20261129/paired-observations.h5`. The tracked compact archive includes each component, the shared sum and G/P in the common complex representation. The file hashes and per-day component hashes are in the verification report. Reconstruct either CSD from its coefficients using `z.conj()[..., :, None] * z[..., None, :]`.

Run from the repository root with the pinned catalogue and orbit archive unpacked. Use a fresh output path.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p2-5-paired.py \
  --output runs/route-a/p2.5-paired-replay
```
