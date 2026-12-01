# P2 TDC II simulator acceptance and catalogue support

**The engineering response pilot passes. The full-band physical injection and P3 handoff are blocked at P2-TDCII.4 by the support of the registered bright-excluded source pool.** The run used the pinned Triangle Simulator, original TDC II catalogue files and P1 time/frequency contracts. The archived observations were used for the separately labelled release diagnostic.

| Gate | Finding | Evidence |
| --- | --- | --- |
| P2-TDCII.1 | Frozen geometry, catalogue, source selection, seeds, presets and tolerances. The pilot source-selection strata cover 1–3.2 mHz. FFT evaluation still covers the original 1–5.6 mHz window. | [Configuration](../../../../configs/research/route-a/tdcii-p2-pilot.json) |
| P2-TDCII.2 | One and two sources across midnight pass in both arm geometries. Direct and blocked samples agree across the tested seam, and the single-source sum agrees with the two-source batch. | [Response report](response.json) |
| P2-TDCII.3 | Equal-arm 64 sources × 1 day and 256 sources × 2 days pass. The daily FFT and matrix dimensions are 395 × 3 and 395 × 3 × 3. Time blocks retain global TCB and source batches preserve phase keyed by original catalogue row. | [Response report](response.json) |
| P2-TDCII.4 | The three configured Galactic parameter vectors pass the source-frame polarization and independent power-integral checks over supported calibration bands. Several high-frequency bands lack sufficient or any carriers. | [Calibration and full-catalogue scan](calibration.json) |
| P2-TDCII.5 | The engineering time-halo comparison passes. Scientific frequency-halo and source-pool convergence are pending a physical source-pool definition for the target band. | [Response report](response.json) |
| P2-TDCII.6–.8 | The formal G/P pair, multi-realization G/P tests and P3 physical cohort remain gated. The published-product slice and per-band self/cross spectra are available for comparison. | [Release diagnostic](released-foreground.json) |

## Engineering measurements

The largest normalized peak error for the two-day blocked run against the whole-window reference on the same sparse grid was 8.47e-15. Against the finer 5 s reference on the 256-sample center slice, it was 4.71e-11. Changing both halo and batch size gave a peak error of 3.44e-16 or less over all cases. Production-like blocked waveform calls on this host took about 0.49 s for the 64-source case and 3.8 s for the 256-source case. The response report records wall time for each waveform path and process-wide peak RSS for the combined verification. These timings are engineering measurements at fixed source counts and short observing times.

## Source-pool support

The full scan checks the original 45,798,127 rows and removes the 18,984 matched bright rows before accumulating source-frame power. The highest surviving carrier in the scanned range is approximately 3.515 mHz. The source-count and power-effective-count gates support calibration bands up through 3.2 mHz under this partition.

| Carrier band (mHz) | Full rows | Bright rows | Surviving rows |
| --- | ---: | ---: | ---: |
| 2.8–3.2 | 5,627 | 2,579 | 3,048 |
| 3.2–3.5 | 2,919 | 2,906 | 13 |
| 3.5–4.0 | 3,315 | 3,314 | 1 |
| 4.0–5.6 | 5,193 | 5,193 | 0 |
| 5.6–12.0 | 3,602 | 3,602 | 0 |

On the supported bands, amplitude weights recovered the target powers to a maximum relative discrepancy of about 1.01e-14 against independent quadrature. Positive target power in an empty carrier band cannot be enforced with finite multiplicative amplitudes. Changing the upper FFT edge also changes the experiment, including access to the sound-wave peak near 5.62 mHz.

The two official products have finite nonzero foreground periodograms in the 4.0–5.6 mHz band of the first two registered windows. For example, the equal-arm band-averaged trace is approximately 9.12e-43 and 5.76e-43 in one-sided fractional-frequency PSD units for the two days. These observed finite-window spectra can contain power from outside the inspected carrier band. They do not establish the equal-arm simulation's exact source membership, phase prescription or source-frame target powers. The [official unequal-arm foreground notebook](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8/Foreground.ipynb) describes the bright-list subtraction for its one-year setup. A shorter-window detectability-based source pool would be a separately documented controlled model, with a reference noise model, source-selection rule and post-reweighting detectability validation. A model extending the usable analysis band with a distinct high-frequency foreground prescription also requires an explicit choice and new validation.

## Replay

From the repository root, use the frozen P1 bright-row mapping or recreate it with the [P1 verifier](../../shared/p1-tdcii-acceptance/README.md).

```sh
python=environments/tdc/.venv/bin/python
report=results/research/route-a/p2-tdcii-pilot
bright=runs/route-a/tdcii-p2-handoff/bright-full-rows.npy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
"$python" scripts/research/route-a/verify_tdcii_p2_pilot.py --bright-map "$bright" --output "$report/response.json"
"$python" scripts/research/route-a/verify-tdcii-p2-calibration.py --bright-map "$bright" --output "$report/calibration.json"
environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/route-a/check-tdcii-p2-release.py --output "$report/released-foreground.json"
```
