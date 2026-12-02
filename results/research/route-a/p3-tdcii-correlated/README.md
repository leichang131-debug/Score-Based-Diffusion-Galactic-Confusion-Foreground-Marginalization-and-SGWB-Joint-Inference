# P3-TDCII.4 — finite-window Gaussian reference and A-correlated

[Coordinate configuration](../../../../configs/research/route-a/tdcii-p3-correlated.json) · [Build report](cache-build.json) · [Finite-window cache](finite-window-cache.npz) · [Verification](verification.json) · [Gaussian reference and calibration arrays](gaussian-reference.npz) · [Replay](replay.json)

The pilot reuses retained-bin positions 0, 1, 197, 198 and 394 from the P2.7 probe list on both frozen equal-arm time-domain days. Both registered G/P pairs retain the same underlying observations and ten-parameter prior as E3/E4. Each comparison takes all XYZ channels, with 30 complex coordinates represented by 60 real coordinates. The real vector concatenates all real coefficients and then all imaginary coefficients, each in day, bin and XYZ order.

## Model

For the stationary ACC, OMS, AST and sound-wave components, construct the real linear map of the registered crop, segment-mean removal, Hann and FFT. Project the one-sided XYZ CSD from the same 17,279 positive interior bins used by the two-day P2 generator. Global DC and Nyquist coefficients are zero. ACC and OMS projected matrices are cached per squared code-unit amplitude. AST and sound-wave spectra are reevaluated at every candidate on the global grid and projected through the same map. The detector for these stationary components is fixed at the two-day midpoint, as in the controlled generator.

For the Galactic component, the pinned Triangle calculation gives both complex branches per source on the selected probes. The same random amplitude or phase applies across days, so each source contributes a joint left-conjugated covariance and a pseudo-covariance. Sum by carrier band and reweight the bands at each candidate with the registered target spectral power divided by uncut catalogue power. Convert both moments to the real covariance of the stacked observations. The joint normalized real Gaussian uses a diagonally scaled Cholesky factor and the corresponding log determinant.

| Mode | Common ACC/OMS/AST/SW | Galactic component | Off-block terms |
| --- | --- | --- | --- |
| `local_psd_diagonal` | Local PSD at each probe times the Hann FFT factor | Same finite-window within-bin blocks, including within-bin pseudo-covariance | Zero |
| `finite_window_diagonal_blocks` | Exact stationary window projection | Same finite-window within-bin blocks | Zero |
| `finite_window_correlated` | Exact stationary window projection | Full selected-coordinate covariance and pseudo-covariance | Retained |

A block consists of the six real values from one day and one bin. Holding the Galactic within-bin model fixed in the first two columns isolates the stationary-window correction. Keeping the coordinates fixed across all modes isolates the off-block terms in the second comparison. This design uses a subset of the day/bin grid and applies to the frozen two-day model. The previous full-bin A-matched results use their original proper-complex prescription.

## Low-noise stability follow-up

The original XYZ computation lost numerical precision when the common channel became nearly null. The evaluator now assembles each covariance component in the integer basis `(X−Y, X+Y−2Z, X+Y+Z)` before adding parameter-dependent components. It applies the same transform to the observation, scales the covariance by its diagonal and restores the raw XYZ log-density with the exact Jacobian. The public `covariance(theta)` still returns raw XYZ blocks. No diagonal jitter, noise floor, prior adjustment or dataset change is required.

The [boundary audit](boundary-audit.json) compares all three modes and the four stored observations with an independent reference. It uses Decimal basis sums and 60-digit Cholesky and independent NumPy Fourier projection on the frozen float64 tables. A 6 × 6 ACC/OMS grid at the reference spectrum and 12 off-anchor spectra at both zero and small nonzero noise give 720 density comparisons. The original simultaneous-zero case agrees to 2.37 × 10⁻⁸. Across the expanded test the maximum absolute difference is 4.84 × 10⁻⁸, within the existing 10⁻⁷ tolerance. These tests measure likelihood arithmetic for the cached moments.

The audit also tests the full whitened covariance of 128 independent P2.7 G realizations against 1,024 Gaussian controls of matching size. The correlated result falls at the 51.66th percentile of the control Frobenius error. Both block models exceed the largest error among these controls. The test supplements the original scalar Mahalanobis check. The loader verifies the exact stationary frequency grid and calibrated band powers, and the optional `expected_cache_sha256` binds inference to a frozen cache. Wrong-hash, wrong-grid and zero-power negative controls all fail as expected. See the [regular regression after the fix](verification-conditioned.json) and [new process replay](boundary-audit-replay.json).

For the independent low-noise check, use the published cache or its verified rebuild:

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1   environments/taiji-sgwb-time-domain/.venv/bin/python   scripts/research/route-a/audit-tdcii-p3-correlated-boundary.py   --fixture runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz   --cache results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz   --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz   --output runs/route-a/tdcii-p3/boundary-audit-new.json
```

## Original acceptance


- Grouped Galactic moments reproduce the three frozen P2 anchor covariances and pseudo-covariances. The largest relative covariance error is 4.16 × 10⁻¹⁵. On the same bins, the independent P3.3 diagonal cache agrees to 1.31 × 10⁻¹⁵.
- Six explicit real time-domain FFT controls agree to 1.17 × 10⁻¹³. A single-mode complex XYZ covariance projected through real waveforms agrees to 1.47 × 10⁻¹⁴.
- The 84 regular checks cover both primary observations at the truth and twelve off-anchor candidates, plus both secondary observations at the truth, under all three modes. Independent matrix assembly and eigenvalue-based density give maximum errors of 6.47 × 10⁻¹⁶ in relative covariance and 5.84 × 10⁻⁸ in absolute log likelihood. All regular covariance matrices are positive definite.
- The exact ACC = OMS = 0 corner is reported separately. The scaled matrices remain positive definite with a minimum eigenvalue of 4.60 × 10⁻¹², but the two double-precision density evaluations differ by up to 44.03 in log likelihood. This is the original preconditioning diagnostic. The follow-up above uses the stabilized basis and an independent high-precision reference at this corner and nearby points.
- At the primary truth, the peak off-block entry is 11.92% of the largest diagonal entry. With the coupled likelihood, mean squared Mahalanobis distance is 59.88 for 4,096 reference Gaussian draws and 60.13 for 128 existing P2.7 G realizations, versus 60 expected. Their central 90% fractions are 89.14% and 91.41%. The P realization diagnostics are recorded separately for later inference comparisons.
- On the local Mac CPU, the two finite-window modes average about 7 ms per synchronized likelihood call on these probes. The cache is about 6.3 MB. These costs apply to the selected coordinates and this implementation.

## Rebuild and verify

Run from the repository root with the registered P2.5 convergence, P2.7 ensemble and P2.8 fixture archives. Use a fresh output directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu
run=runs/route-a/tdcii-p3/correlated-new
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
environments/tdc/.venv/bin/python scripts/research/route-a/build-tdcii-p3-finite-window.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --fixture "$fixture" \
  --matched-cache results/research/route-a/p3-tdcii-matched/band-csd.npz \
  --convergence runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --cache "$run/finite-window-cache.npz" --output "$run/cache-build.json"

environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/route-a/check-tdcii-p3-correlated.py \
  --fixture "$fixture" --cache "$run/finite-window-cache.npz" \
  --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz \
  --build-report "$run/cache-build.json" --output "$run/verification.json" \
  --evidence-array "$run/gaussian-reference.npz"
```

`load_tdcii_correlated(matrix, fixture, cache, "E5")` and `"E6"` return the registered case and all three mode evaluators. Each evaluator exposes `loglike(theta)` and `covariance(theta)` in raw FFT real-coordinate units. The public loader defaults to the primary pair. Pass `secondary_interior_pair` for the other registered realization.
