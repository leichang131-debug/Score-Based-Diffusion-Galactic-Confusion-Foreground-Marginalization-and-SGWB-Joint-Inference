# P1-TDCII.7 — three-configuration likelihood smoke

**Pass.** The [configuration](../../../../configs/research/shared/tdcii-p1-likelihood-smoke.json), [verification report](verification.json) and [resource measurements](runtime.json) record the input path to the Route A Gaussian likelihood and the Route B analytic reference at diffusion time zero. All three configurations pass Cholesky checks at the registered reference coordinates. The Route B check uses a fixed non-identity affine transform, including its log Jacobian.

| Configuration | Observations and covariance | Maximum absolute log-density difference from direct complex Cholesky |
| --- | --- | ---: |
| Static equal-arm FD | Four retained bins from the `fit_079` archives with seeded complex Gaussian coefficients and the archived factor 6912 | 8.87e-12 |
| Equal-arm TD | Published `TDCII2.8_EQ.h5`, two days × 395 bins, day-midpoint XYZ tables and factor 645.4875 | 1.31e-9 |
| Unequal-arm TD | Published `TDCII2.8.h5`, same windows and bin grid, day-midpoint unequal-arm XYZ tables and factor 645.4875 | 1.46e-10 |

The TD runs read the TCB axis and total XYZ only. Their FFT hashes match P1-TDCII.6. The ten-parameter vector sets an engineering covariance candidate for those released observations. The official noise and signal injections have their own parameterization. Route A evaluates the existing shared-table likelihood once per day with that day's table. The Route B reference consumes the stacked day/frequency tables. Both use the same left-conjugated covariance, with one PSD-to-raw-FFT scaling.

The 128-point deterministic sky rule generates fractional-frequency midpoint tables. The SGWB diagonal agrees with the pinned Triangle response for the same sky rule. The ACC and OMS full matrices agree with independent directed-link PSD formulas. The projection into the SGWB convention of the official combination notebook multiplies the polarization-averaged response by two. This is separate from the Hann FFT factor. Component-level physical calibration on newly simulated ACC, OMS and SGWB belongs to the generation stage.

[Official EQ combination notebook](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8_EQ/Combination.ipynb) · [P1-TDCII.6 preprocessing](../p1-tdcii-preprocessing/README.md)

## Known coloured Gaussian control

A real stationary three-channel MA(1) process with delayed cross-channel drivers passes through the frozen midnight crop, mean subtraction, Hann window and rFFT. The verifier independently propagates the finite linear map from the independent time-domain drivers. For two adjacent retained bins, it constructs the exact covariance and pseudo-covariance of the complex `u = conj(D)` coordinates.

- The exact joint density from SciPy in 12 real coordinates is **−43.4960527805194**. The joint complex calculation using the augmented covariance agrees within 1.5e-14.
- Treating the same data as two proper, independent XYZ blocks gives **−48.6585056740887** in both the complex calculation and the existing six-real covariance lift.
- The adjacent X-bin correlation has modulus about **0.668**. The failure controls that omit or double-apply the FFT factor shift the block log density by about **−145.64** or **−7.15**, respectively.

These comparisons distinguish matching coordinates and normalization from propagating the window-induced inter-bin covariance. This fixture provides a regression case for the later correlated Gaussian control.

## Replay

Two clean table builds and likelihood runs produced byte-identical verification JSON. From the repository root, run the table step in the pinned Triangle environment and the likelihood step in the Full-Covariance environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/tdcii-p17-mpl
script=scripts/research/shared/verify-tdcii-likelihood-smoke.py
environments/tdc/.venv/bin/python "$script" tables runs/tdcii-p17/tables.npz
environments/taiji-sgwb-time-domain/.venv/bin/python "$script" verify runs/tdcii-p17/tables.npz
```
