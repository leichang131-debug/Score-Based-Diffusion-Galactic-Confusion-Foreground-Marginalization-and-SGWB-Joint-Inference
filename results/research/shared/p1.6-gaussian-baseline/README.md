# Route A P1.6 — Original Gaussian baseline comparison

**P1.6 passed on the exact `fit_081` production bundle.** The A800 run used JAX CPU float64 in the existing production environment and confirmed the bundle SHA-256 from P1.1. The upstream source and comparison configuration hashes match the local verification. [Production verification](production-verification.json) · [Local synthetic verification](synthetic-verification.json) · [P1.1 input evidence](../p1.1-figure-8-provenance/fit_081-a800-readability.json)

The comparison checks the DWD, astrophysical and sound-wave energy-density spectra, the full complex XYZ covariance, the absolute log likelihood and its change from the Figure 8 injection. Points cover the injection, four internal variations and four points near prior boundaries. The new implementation takes the same ten upstream code parameters and shares the no-refit, segment-independent response of `fit_081`. It uses scaled Cholesky and triangular solves. The pinned upstream likelihood uses a scaled determinant and linear solve. Both sum the observations over segments and retain the complex Gaussian normalization with the same likelihood factor. [Implementation](../../../../src/sgwb_diffusion/likelihoods/gaussian.py) · [Pinned upstream likelihood](../../../../external/taiji-sgwb-time-domain/infer.py) · [Points and tolerances](../../../../configs/research/shared/gaussian-baseline-check.json)

| Check | Maximum production error | Acceptance tolerance |
| --- | ---: | ---: |
| Component spectra | 0 | `1e-12` relative |
| XYZ covariance | `4.44e-16` | `1e-12` relative to the largest matrix entry within each frequency bin |
| Total log likelihood | `6.56e-7` | `1e-5` absolute |
| Log likelihood change from injection | `7.75e-7` | `1e-5` absolute |
| Shared implementation at the injection vs. historical reference | `5.36e-7` | `1e-5` absolute |

The shared implementation gives an injection log likelihood of `299390489.14521074`, compared with the historical reference `299390489.1452113`. The separate local synthetic experiment checks the same nine points with the author's response tables and a reproducible full-size draw. The acceptance result uses the actual production observation.

Run from the repository root with the reproduction environment. With no bundle argument, the local path uses the unpacked author archive.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-gaussian-baseline.py
```

To run the formal gate, use the A800 production Python environment and append `--bundle /path/to/the/fit_081_bundle.h5`. If the pinned upstream code is in a separate checkout, also pass `--upstream-root /path/to/taiji-sgwb-time-domain`. The script reads the input without modifying it and prints a JSON report. It does not start a sampler.
