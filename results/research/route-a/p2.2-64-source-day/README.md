# Route A P2.2 — 64 sources on one equal-arm day

**Passed.** The frozen 64-row Sangria subset from P2.1 produced a nonzero, finite noise-free DWD response on day 1 of `fit_081`. The run verified the catalogue digest, the shared configuration hashes, all six day-1 orbit files and the retained frequency-index hash. It used the Figure 8 injection weights from the full catalogue and preserved the selected sources' initial phases. The four weighted subset powers were recomputed and matched the expected values from P2.1. [Frozen selection](../p2.1-pilot-configuration/README.md) · [Run evidence](verification.json)

| Output | Shape |
| --- | --- |
| Raw second-generation XYZ in Hz | `(34560, 3)` |
| Retained frequencies | `(3419,)` |
| Likelihood-scaled complex XYZ coefficients | `(3419, 3)` |
| Left-conjugated cross-spectral matrices | `(3419, 3, 3)` |

The test ran the complete 64-source list and four groups of 16 on the same orbit and time grid. It summed the four groups' time series before calculating their CSD. Whole-list and grouped results agreed with maximum discrepancies relative to their reference peaks of `1.90e-15` for XYZ, `8.90e-16` for the complex coefficients and `2.75e-16` for the matrices. The grouped FFT also matched the sum of the four group FFTs. The Hermitian check passed. The relative tolerance was `1e-10`.

As a diagnostic, summing the four groups' CSDs directly produced a 12.26% relative L2 difference from the coherent CSD. The binwise trace ratio in the lower panel shows the effect of including the cross terms between groups. This is a diagnostic for this one realization. [Spectrum figure](pilot-spectra.png) · [Compact spectral arrays](pilot-spectra.npz)

The run used the local macOS ARM64 CPU environment. The 64-source response took 1.69 s, the full run took 17.39 s including input hashing and plot generation, and peak process RSS was 231.81 MiB. These measurements apply to this local run. For a server scaling comparison in P2.3, run the 64-source control on the same server configuration as the 256-source case.

The raw XYZ HDF5 was written under ignored storage at `runs/route-a/p2.2-64x1-20261129/pilot-xyz.h5`. Every dataset passed exact readback. The Git evidence retains the complete compact spectra and their SHA-256 values. This run tests the DWD-only path. The paired Gaussian/population observations and cross-day checks have their own later steps.

Run from the repository root with the pinned catalogue and orbit archive available. Choose a fresh output directory.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p2-2-pilot.py \
  --output runs/route-a/p2.2-64x1-replay
```
