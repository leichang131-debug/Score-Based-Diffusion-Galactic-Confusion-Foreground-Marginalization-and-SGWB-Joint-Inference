# Route A P1.3 — Observation and preprocessing contract

The three Figure 8 reference configurations use second-generation XYZ TDI, 360 one-day segments, a nominal sampling rate of 0.4 Hz, and full complex covariance. The table records the distinction between how the observations are generated and how they are fit. [Executable configuration](../../../../configs/research/shared/observation.json) · [Verification report](verification.json)

| Case | Observation generation | Response/noise table |
| --- | --- | --- |
| `fit_079` | Draw complex Gaussian AET coefficients under static equal-arm geometry, rotate to XYZ, form the left-conjugated outer product | Shared across segments, `(3419, 3, 3)` |
| `fit_081` | Generate time-domain TDI using one equal-arm orbit directory per day and the upstream PN order 0 | Shared across segments, `(3419, 3, 3)` |
| `fit_083` | Generate time-domain TDI using one unequal-arm orbit directory per day and the upstream PN order 2 | Varies by segment, `(360, 3419, 3, 3)` |

For both time-domain cases, the upstream simulator converts the interferometer measurements from proper time to TCB before applying the second-generation Michelson combinations. The daily orbit reader uses an input spacing of one day and its local start time of zero. The campaign orders directories by `seg1` through `seg360` and records nominal segment midpoints at day 0.5 through day 359.5 relative to the campaign origin. The data products used here give a relative time convention. They do not establish an absolute calendar epoch for a future DWD catalogue. The two orbit directory sets were checked against the upstream author data manifest, covering 2,160 position and velocity files per set. [Campaign driver](../../../../external/taiji-sgwb-time-domain/scripts/astro/ch33_sw10_fullxyz_20260531.py) · [Time-domain generator](../../../../external/taiji-sgwb-time-domain/py_code/lisa_generate.py)

## Time-domain representation

1. Read one raw daily stack of `X2, Y2, Z2` with 34,560 samples per channel. Discard 100 samples at each edge and divide by the laser frequency, `2.816e14 Hz`, to obtain fractional-frequency streams.
2. Detrend each channel by subtracting its mean. Apply a symmetric Hann window to the 34,360 remaining samples and compute the unscaled forward real FFT with its negative-exponent convention. There is one periodogram per day and no bin averaging.
3. Form the one-sided cross-spectral density with denominator `fs * sum(window**2)`. Double interior positive-frequency bins, keep unit weight at Nyquist, and exclude DC. The left-conjugated cross product is `conj(FFT_I) * FFT_J`.
4. For the likelihood's representation, multiply the CSD by `F / U(f)`, where `F = (86400 s) * fs**2 / 2` and `U(f) = (2*pi*f*L/c)**2`. Use the nominal day in the likelihood factor and the cropped length in the FFT bins. The adapter returns complex coefficients scaled by the square root of the corresponding factors, so their left-conjugated outer product equals the matrix supplied to the likelihood. The upstream Gaussian likelihood uses `F` in both its quadratic scaling and its normalization. [Preprocessing code](../../../../src/sgwb_diffusion/data/preprocessing.py) · [Upstream FFT helper](../../../../external/taiji-sgwb-time-domain/vendor/Triangle-Simulator/Triangle/FFTTools.py) · [Upstream likelihood](../../../../external/taiji-sgwb-time-domain/infer.py)

Apply the inclusive 0.1–150 mHz band, then remove every retained bin within 10 mHz of each nominal notch centre `n*c/(4*L)`, including the notch edges. The full positive grid has 17,180 bins including Nyquist, with spacing about 11.64144 microhertz. After the band and notch cuts there are 3,419 bins from 0.104773 to 139.895227 mHz, in a common observation tensor of shape `(360, 3419, 3, 3)`.

## Acceptance evidence

- Reconstructed the full positive-frequency grid exactly from the sample rate and cropped length. Every mask bit and notch centre matched the pinned upstream implementation. The retained values matched the independently archived `fit_079` and `fit_081` frequency arrays exactly. The `fit_083` author posterior preserves fitting metadata without an embedded frequency array.
- Compared all nine matrix entries against the upstream daily CSD on a synthetic segment with a nonzero XY phase and edge outliers. The maximum discrepancy relative to each bin's largest reference entry was about `1.19e-13`, below the `1e-11` tolerance. The sign of the XY imaginary term, Hermitian symmetry, the diagonal powers and the Parseval energy check all passed.
- Linked the exact `fit_081` A800 bundle hash and readable dataset shapes from P1.1. P1.3 reconstructed the mask locally and compared it with the author's HDF5 frequency values. Reading the stored mask directly from the A800 production bundle is an additional check available with `--fit-081-bundle`. [A800 readback evidence](../p1.1-figure-8-provenance/fit_081-a800-readability.json)

Run with the existing reproduction environment and the author dataset unpacked.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-observation-contract.py
```
