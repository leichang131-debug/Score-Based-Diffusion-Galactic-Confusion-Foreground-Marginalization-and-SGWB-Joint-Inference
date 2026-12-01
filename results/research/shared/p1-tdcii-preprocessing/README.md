# P1-TDCII.6 — shared preprocessing and FFT scaling

**Pass.** The [shared entry point](../../../../src/sgwb_diffusion/data/tdcii_preprocessing.py) consumes finite real fractional-frequency XYZ shaped `[segment, raw_sample, 3]` in the [P1-TDCII.5 layout](../p1-tdcii-observation-windows/README.md). The [verification report](verification.json) contains the analytic controls, white-noise experiments, published input file hashes and output array hashes for both orbits.

## Observation and covariance convention

For each segment, crop 33 samples from each end, subtract the mean of the retained samples, apply the symmetric Hann window and compute an unscaled forward rFFT. Select the frozen interior positive-frequency bins. The input is already fractional frequency. Apply any Hz-to-fractional-frequency conversion at the upstream simulation interface.

- `fft_xyz[j,k,i]` stores the raw complex coefficient `D_i`.
- `obs_csd_star[j,k,i,l]` stores `conj(D_i) * D_l`.
- `packed_xyz` follows the existing Route B helper in shape `[6, segment, bin]`, ordered as `Re(X,Y,Z), -Im(X,Y,Z)`. It is exactly invertible on the tested data.
- `fft_psd_factor` is `q_w = (f_s/2) * sum(w**2)`. For an interior positive-frequency bin, multiply a one-sided fractional-frequency PSD covariance by this factor to move to raw FFT coordinates in the locally flat approximation. Divide the measured outer product by it to express the periodogram in PSD units. Apply the factor once. The previous Figure 8 PE scaling belongs to its archived preprocessing.

| Layout | Retained time samples per segment | Hann energy | q_w |
| --- | ---: | ---: | ---: |
| Midnight smoke | 446 | 166.875 | 16.6875 |
| Daily | 17,214 | 6,454.875 | 645.4875 |

For white noise and subtraction of the unweighted time-domain mean before tapering, the exact finite-sample factor at a bin is `q_w * (1 - abs(sum(w * exp(-2j*pi*k*n/N)))**2 / (N*sum(w**2)))`. The verifier uses this expression for the white-noise control. Coloured spectra require the window convolution or a separately validated local approximation. The pack/realification test assumes proper complex Gaussian blocks, as in the existing Route B analytic reference.

## Acceptance evidence

| Test | Measured result |
| --- | --- |
| Phase-shifted tones and direct DFT | Peak bin correct in all three tested layouts, maximum relative peak difference below 9.3e-14. The imaginary XY sign checks the left-conjugation orientation. |
| One-sided Parseval | Maximum relative peak difference below 7.4e-15, with DC and Nyquist weighted by half in this verification integral. |
| Correlated white noise | 512 seeded segments per tested layout. The pooled measured PSD differs from the injected matrix by 1.44% for the smoke layout and 1.57% for a daily segment, both within the registered 7% check. |
| Published EQ and UNEQ arrays | All five presets ran on both HDF5 products. FFT of total XYZ agrees with the sum of the three component FFTs to a maximum relative peak difference of 3.76e-15. All frequency hashes match P1-TDCII.5, and all pack/unpack checks are exact. |

Both runs used the Full-Covariance Python environment with one BLAS thread and yielded identical JSON. The highest validated output shapes are `[8, 946, 3]` for FFT, `[8, 946, 3, 3]` for the outer product and `[6, 8, 946]` for the real coordinates. The next stage connects these arrays to the likelihood input checks under the three configurations.

## Replay

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-tdcii-preprocessing.py
```
