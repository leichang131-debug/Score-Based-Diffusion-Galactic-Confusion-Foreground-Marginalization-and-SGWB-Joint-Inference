# P3-TDCII.5 — fourth-moment convergence and official release diagnostics

[Configuration](../../../../configs/research/route-a/tdcii-p3-higher-order.json) · [Analytic convergence](convergence.json) · [Fourth-moment arrays](fourth-moments.npz) · [Monte Carlo and official diagnostics](diagnostics.json) · [Bootstrap arrays](bootstrap-precision.npz) · [Reproduction check](replay.json) · [Acceptance and failure controls](acceptance.json)

## Fourth-moment convergence

Use the three P2.7 Galactic spectra and the existing five probe frequencies per day, with both days and all XYZ channels. The source power ranking, the uncut band-power normalization and the finite-window Triangle basis come from P2. Compare 99.5%, 99.95% and 100% ranked source-power layers and carrier guards of 50, 150, 300, 450 and 600 µHz per edge. The probe calculation also compares response radii of 28 and 56 FFT bins. All axes, the prior pilot and the fixed whitening map remain common to the comparisons.

For a source with FFT contribution `a z + b conj(z)`, the unit-phase and proper-complex Gaussian coefficients have matching second moments. In one complex direction, let `C = |a|² + |b|²` and `P = 2ab`. The source contributes `C² + |P|²/2` to the deficit of the population power variance relative to the Gaussian one. Sum these fourth-order terms over independent sources. The square of the catalogue-to-target power ratio enters the numerator. For any real whitened coordinate, with variance `v_s` from one source, its fourth cumulant is `−3v_s²/2`. The analytic Gaussian power variance in each denominator uses the full second moments of that feature. Adding the independent Gaussian noise and SGWB increases the complete-observation denominator.

Require at most 0.005 absolute change in the normalized fourth deficit. Also require at most 10% relative change for reference deficits of at least 0.01. The registered cohort passes against the widest guard, full power target and wider response radius. The largest absolute changes are 0.000533 for foreground complex power, 0.000108 for total complex power and 0.0000641 for whitened real power. The registered foreground deficits range from approximately 0.092% to 4.64%. They reach 0.544% in the total complex power and 0.349% in the whitened real power. The numerator is evaluated analytically over independent phases, with no phase-seed Monte Carlo error.

## Acceptance summary

The builder retains its scientific report and exits with code 1 if any convergence check fails. The diagnostic command requires a passing report with all 21 checks present and marked as passed. A failed or incomplete analytic report stops the pipeline before the diagnostic products are written. The diagnostic report records the SHA-256 of the convergence report it accepted.

The table isolates each expansion. Values are the largest absolute changes in the normalized deficit across the registered spectra and probe coordinates.

| Expansion | Foreground complex power | Total complex power | Whitened real power |
| --- | ---: | ---: | ---: |
| Source power 99.5% → 100%, with guard 50 µHz and radius 28 bins | 5.33 × 10⁻⁴ | 1.08 × 10⁻⁴ | 6.40 × 10⁻⁵ |
| Guard 50 → 600 µHz per edge, with source power 99.5% and radius 28 bins | 3.96 × 10⁻⁸ | 1.82 × 10⁻⁸ | 8.22 × 10⁻⁸ |
| Radius 28 → 56 bins, with guard 600 µHz and source power 100% | 9.59 × 10⁻¹¹ | 1.49 × 10⁻¹¹ | 4.55 × 10⁻¹¹ |

Each comparison uses its own expanded setting as the reference for the relative gate. All three expansions pass the existing absolute gate and the applicable relative gate. The precision finding carries forward to P3-TDCII.6. The 128 pairs characterize the pilot's sensitivity, and mixed cross-day or cross-bin fourth moments remain outside this acceptance scope.

## Measured sensitivity

Use the existing 128 independent G/P pairs per spectrum and 4,000 paired bootstrap resamples. Resample whole G/P pairs, retaining each observation's days, bins, channels and shared non-Galactic components. The sample variance difference is divided by a fixed analytic Gaussian power variance. Report simultaneous 95% bootstrap intervals across the 360 selected features. None of the 360 intervals excludes zero, and all contain the corresponding analytic expectation. The smallest half-width is 0.672 for foreground complex power, 0.216 for total complex power and 0.00351 for whitened real power. The analytic effect is smaller than its interval half-width at every selected feature. This records the resolution of the current sample count. No posterior change or performance gain is inferred from this diagnostic.

## Official release diagnostics

Open and hash the local `TDCII2.8_EQ.h5` and `TDCII2.8.h5` files separately. Read their original `data/parameters` metadata and reproduce the archived FFTs for the first two-day window exactly. Apply the same crop, mean removal and Hann FFT mask to three more two-day windows, starting at offsets 90, 180 and 270 days. Report daily XYZ auto powers, real and imaginary cross spectra, band-averaged coherence magnitudes and total cross-component interference in the three registered bands. Across both files, the largest Fourier-component closure residual is about 5.82 × 10⁻¹⁵.

Foreground trace in the first 1–3.2 mHz band is 13.79–16.14 times the controlled midpoint P mean for the initial equal-arm window and 13.56–15.93 times for the initial unequal-arm window. The relative levels vary across the later windows. This comparison uses each product with its own released foreground and link-noise amplitudes. The released SGWB has the astrophysical power law and the controlled comparison has AST plus sound waves. The report preserves the original metadata, labels every ratio denominator, and uses repeated windows to describe temporal variation in each release. Static equal-arm frequency-domain remains an analytic control.

## Replay

An independent process reproduced the official diagnostics exactly and the archived numeric arrays to 6.38 × 10⁻¹⁶ relative peak difference.

Run from the repository root with the existing P2.4 pool, P2.5 convergence, P2.7 ensemble, P2.8 fixture and both official HDF5 files. Use a fresh output directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run=runs/route-a/tdcii-p3/higher-order-new
fixture=runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz
environments/tdc/.venv/bin/python scripts/research/route-a/build-tdcii-p3-higher-order.py \
  --fixture "$fixture" \
  --cache results/research/route-a/p3-tdcii-correlated/finite-window-cache.npz \
  --pool runs/route-a/tdcii-p2-calibration/controlled-pool.npz \
  --convergence runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --archive "$run/fourth-moments.npz" --output "$run/convergence.json"

environments/tdc/.venv/bin/python scripts/research/route-a/check-tdcii-p3-higher-order.py \
  --fixture "$fixture" --ensemble runs/route-a/tdcii-p2-ensemble/observations.npz \
  --analytic "$run/fourth-moments.npz" --analytic-report "$run/convergence.json" \
  --precision-archive "$run/bootstrap-precision.npz" --output "$run/diagnostics.json"
```
