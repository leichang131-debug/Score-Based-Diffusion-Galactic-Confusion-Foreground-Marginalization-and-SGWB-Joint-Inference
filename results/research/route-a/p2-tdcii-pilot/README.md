# P2 TDC II simulator acceptance and catalogue support

**P2-TDCII.1–.3 pass the frozen engineering acceptance gates. The release-style bright-excluded source pool still lacks carrier support at the high end. [P2-TDCII.4 passes on the separately registered two-day controlled pool](../p2-tdcii-calibration/README.md). The P3 handoff still requires the G/P checks.** The run used the pinned Triangle Simulator, original TDC II catalogue files and P1 time/frequency contracts. The archived observations were used for the separately labelled release diagnostic.

| Gate | Finding | Evidence |
| --- | --- | --- |
| P2-TDCII.1 | Frozen geometry, catalogue, source selection, seeds, presets and absolute/relative tolerances. The run manifest collects input, RNG and artifact fingerprints. Pilot carrier selection spans 1–3.2 mHz and FFT evaluation spans 1–5.6 mHz. | [Configuration](../../../../configs/research/route-a/tdcii-p2-pilot.json) |
| P2-TDCII.2 | One and two sources across midnight pass in both arm geometries. Direct and blocked samples agree across the tested seam. The single-source sum agrees with the two-source batch. Deliberately resetting source phase at midnight is detected in both geometries. | [Response report](response.json) |
| P2-TDCII.3 | Equal-arm 64 sources × 1 day and 256 sources × 2 days pass. The daily FFT and matrix dimensions are 395 × 3 and 395 × 3 × 3. Time blocks retain global TCB. Reversed source order preserves phases and the aggregate response within tolerance. All seams, stage timings and artifact readback are recorded. | [Response report](response.json) |
| P2-TDCII.4 | The release-mask audit below diagnoses empty carrier bands. The separate two-day controlled pool passes the source-frame mapping and response checks across its 12 calibrated bands. | [Release-mask audit](calibration.json) · [Controlled calibration](../p2-tdcii-calibration/README.md) |
| P2-TDCII.5 | The time-halo, carrier-guard and source-count comparisons pass for the registered two-day equal-arm pilot. | [Convergence report](../p2-tdcii-convergence/README.md) |
| P2-TDCII.6 | The corrected first controlled G/P pair passes the absolute AST/SW PSD, component closure, matched second-moment and HDF5 readback checks. | [Paired observations](../p2-tdcii-paired/README.md) |
| P2-TDCII.7 | Three 128-pair ensembles and the official-product window comparison are archived. | [Ensemble evidence](../p2-tdcii-ensemble/README.md) |
| P2-TDCII.8 | The two-day controlled cohort, official diagnostics and P3 smoke fixture are frozen and verified. | [P3 handoff](../p2-tdcii-handoff/README.md) |

## Acceptance rule and run manifest

For each channel, let the reference peak be the largest absolute sample in the comparison window. Accept the maximum absolute residual when it is at most the larger of the absolute tolerance and the relative tolerance times that peak. The absolute floor is `1e-38` in fractional-frequency units. The relative limits are `1e-12` for superposition, `2e-8` for the same-grid, halo, source-order and seam comparisons, and `2e-5` for the dense-grid comparison. For peaks at or below the absolute tolerance divided by the relative tolerance, the report uses the absolute check alone and omits the ill-conditioned relative error. A zero-reference control verifies that residuals above the floor are rejected.

[`response.json`](response.json) is the run manifest. It records validated P1 hashes, the Triangle revision and source hashes, this pilot's script and configuration hashes, catalogue and orbit fingerprints, RNG streams, original row IDs, time/frequency fingerprints, numerical checks and artifact hashes. The pilot uses catalogue amplitudes. The separately registered official comparison products and controlled ten-parameter definition are both identified in the manifest.

## Engineering measurements

In both single/dual-source geometries the nominal midnight seam residual was zero, and the dual-source result equalled the sum of the two single-source calculations. The intentional phase-reset fault gave a relative peak residual of about 0.727 in each geometry. The two-day engineering comparison checks all seven block seams and the physical midnight. The aggregate blocked result, FFT and left-conjugated cross spectra reproduce the original pilot's array hashes for all six cases.

| Equal-arm case | Selected rows read | Blocked waveform and TDI | FFT and cross spectrum | NPZ write and sync |
| --- | ---: | ---: | ---: | ---: |
| 64 sources × 1 day | 0.48 ms | 0.501 s | 0.74 ms | 0.66 ms |
| 256 sources × 2 days | 2.13 ms | 3.769 s | 1.44 ms | 0.94 ms |

These are local engineering measurements. Source selection and input verification are shared run-level timings. Each orbit-load measurement is shared within its geometry and preset. Peak RSS was about 777 MB for the complete six-case verifier, including the reference calculations. All six archives were re-opened and their arrays checked. The archives also carry the sample-by-sample three-channel seam residuals and their time axes.

## Historical release-mask support audit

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

The default numerical artifact directory is `runs/route-a/tdcii-p2-pilot`. Use `--artifacts-dir` to replay elsewhere. The arrays are kept under the ignored run directory. The tracked manifest contains the per-seam peak residuals and SHA-256 values for the individual arrays and NPZ archives.
