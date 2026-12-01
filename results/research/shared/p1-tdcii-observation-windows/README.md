# P1-TDCII.5 — observation windows and frequency masks

The [window configuration](../../../../configs/research/shared/tdcii-observation-windows.json) and [verification report](verification.json) freeze the short, four-day and eight-day presets for the TDC II migration. The static FD reference continues to use the archived Figure 8 grid and mask. The two TDC II TD cases share the same indices, cadence, tapers and frequency masks within each preset.

| Preset | Raw start (TCB s) | Segments × raw samples | FFT samples per segment | Requested band | Retained bins per segment |
| --- | ---: | ---: | ---: | --- | ---: |
| Midnight interface smoke | 85,120 | 1 × 512 | 446 | 1–5.6 mHz | 10 |
| P2 one-day injection | 180 | 1 × 17,280 | 17,214 | 1–5.6 mHz | 395 |
| P2 two-day injection | 180 | 2 × 17,280 | 17,214 | 1–5.6 mHz | 395 |
| P3 four-day engineering pilot | 180 | 4 × 17,280 | 17,214 | 1–5.6 mHz | 395 |
| P3 eight-day sound-wave diagnostic | 180 | 8 × 17,280 | 17,214 | 1–12 mHz | 946 |

## Time and response checks

Data use the published 5 s TCB grid. Every registered raw sample time was read from both official HDF5 files and matched to its expected absolute sample index. The windows stay inside the verified equal- and unequal-arm text-orbit guards. Raw daily windows are contiguous. Cropping 33 samples from each raw edge removes 165 s per side; the first retained day therefore starts at TCB 345 s. XYZ stays in fractional-frequency units. The order is crop, subtract the retained mean, apply a symmetric Hann window, take the unscaled forward rFFT and select frequency bins. P1-TDCII.6 checks the normalization and output coefficients with this layout.

The full-span HDF5 orbit remains available for the separately validated long unequal-arm case. Its long-window crop is outside the scope of these presets. Source selection beyond the pilot bands and the final 90-day configuration follow source-support and convergence tests.

[Text-orbit and TDI guards](../p1-tdcii-detector/README.md) · [Unequal-arm HDF5 endpoint follow-up](../p1-tdcii-hdf5-orbit/README.md)

## Frequency checks

- Both TD runs share a daily frequency spacing of about 11.61845 microhertz and Nyquist of 0.1 Hz. DC and Nyquist are excluded. Inclusive bands use the nominal second-generation TDI null exclusion rule. The chosen bands are below the first null and more than 10 mHz from the conservative single-arm null proxy in either geometry. The proxy is a clearance check for these bands.
- The reference FD calculation recovers all 3,419 retained frequencies exactly from the archived `fit_079` setup. The same requested TD bands can be used for FD comparisons, with each configuration keeping its own native FFT bin centers. The report records the resulting FD counts in those bands.
- The four-day pilot's last retained bin is 5.5885 mHz, below the 5.6234 mHz sound-wave injection peak. The eight-day diagnostic includes 548 bins above the peak per segment and reaches 11.9902 mHz, where the injected energy-density template is about 0.382 of its peak. This establishes band coverage. Parameter recovery is tested in later inference.

The report includes raw and cropped time limits, sample and bin counts, and hashes of the start indices, masks and retained frequency vectors. Two local replays produced identical reports.

## Replay

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/shared/verify-tdcii-windows.py
```
