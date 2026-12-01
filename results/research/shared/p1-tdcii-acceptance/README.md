# P1-TDCII.8 — acceptance and P2 handoff

**P1 is complete for the registered TDC II input, detector, preprocessing and likelihood interface scope. The short P2 controlled-injection pilot is ready.** The [acceptance manifest](acceptance.json) records SHA-256 values for the audited source, configuration and evidence files against the pinned P1 revision. The [machine-readable P2 handoff](../../../../configs/research/shared/tdcii-p2-handoff.json) identifies the entry points, configurations, first source rows and expected output fields.

| Gate | Accepted evidence |
| --- | --- |
| **P1-TDCII.1** | The three Figure 8 configurations map to the common ten-parameter order, truth and prior. The official TDC II products have a separate truth contract. [Configuration and parameter replay](../p1-tdcii-input-contract/README.md) |
| **P1-TDCII.2** | Mac and A800 agreed on both published observations, the actual 128-point read slices, catalogues, orbit files and annual transfer tables. [Cross-host validation](../p1-tdcii-input-contract/cross-host-comparison.json) |
| **P1-TDCII.3** | Both official nine-column catalogues map to the same eight TDIFlyGB inputs. The controlled waveform uses the relative TCB epoch at 0 s and retains continuous phase across blocks. [Field and epoch checks](../p1-tdcii-catalogue/README.md) |
| **P1-TDCII.4** | Static response and nulls, directed XYZ signs and nested delay, guarded text-orbit windows and segment responses passed. The separately validated HDF5 adapter can cover the unequal-arm release tail for TDIFlyGB and midpoint spectra. [Detector checks](../p1-tdcii-detector/README.md) · [HDF5 extension](../p1-tdcii-hdf5-orbit/README.md) |
| **P1-TDCII.5** | Both TD products share the registered 5 s grid, 33-sample per-edge crop and retained bins. The four-day engineering case uses 395 bins per day. The eight-day diagnostic uses 946 bins and covers the reference sound-wave peak and its descending side. [Frozen windows](../p1-tdcii-observation-windows/README.md) |
| **P1-TDCII.6** | Direct DFT, tone and Parseval checks, correlated-channel white-noise tests, HDF5 component closure and exact complex packing passed. The daily PSD-to-raw-FFT factor is 645.4875 with the frozen Hann window. [Shared preprocessing](../p1-tdcii-preprocessing/README.md) |
| **P1-TDCII.7** | The static reference and the two TD inputs passed the Route A and Route B analytic Gaussian reference comparison. The known coloured Gaussian case preserves adjacent-bin covariance and pseudo-covariance. [Likelihood input validation](../p1-tdcii-likelihood-smoke/README.md) |

## P2 starting configuration

Use the official TDC II full and bright catalogues and the pinned Triangle text orbits. The primary run uses the equal-arm orbit. Use a short unequal-arm run as a response control. The waveform mapping is `tdifly_parameters` followed by `TDIFlyGB` with XYZ in the second-generation channel order. Supply global TCB seconds throughout and use an explicit positive `drop_points` in the pinned TD path. Use the frozen crop and the fractional-frequency input convention for `tdcii_spectra`.

| Order | P2 task | Evidence to collect |
| --- | --- | --- |
| 1 | Run one and then two sources with `midnight_smoke`. Start with original full-catalogue rows **1312** and **77854**. | Finite nonzero XYZ, scalar/batched superposition and global-phase continuity across the boundary, with a nonzero waveform reference. Check a short unequal-arm response with the chronological TCB grid. |
| 2 | Expand to **64 sources for one day**, then **256 sources across two days** with frozen P1 windows. | Source IDs, deterministic phase handling, output hashes, timing and peak RSS. Compare a suitably overlapping blocked run against a direct reference. Record the tolerance and compare retained interiors. |
| 3 | Freeze the controlled source pool and calibrate the four-parameter Galactic spectrum. Verify source power at the reference truth and representative prior points. | Unit/polarization checks, nonempty calibration bands, amplitude-weight range, effective source counts, strongly reweighted sources, guard-band and source-count convergence, and response-level self/cross spectra with Monte Carlo uncertainty. |
| 4 | Generate the first controlled **G/P pair** with the same ten-parameter truth, observing window and ACC, OMS, AST and SW realizations within each pair. Use independent registered streams across pairs. | Shared `theta`, raw FFT, left-conjugated outer product, frequency/time axes, `fft_psd_factor`, source/seed/configuration hashes, and reproducible generation commands. Measure ensemble agreement of the matched Gaussian covariance and benchmark the actual simulator. |

### Bright-source selection

The verifier rescans both exact archive members. Each of the 18,984 bright rows has one exact nine-field match in the 45,798,127-row full catalogue. The saved mapping is in original bright-catalogue order and stores zero-based full-catalogue row indices. The controlled pilot excludes those rows before calibrating its source pool. The two older P1 full-table probe rows 2984 and 4334 appear in the bright set. They remain waveform regression cases. The two P2 probe rows in this handoff passed the exclusion check.

## Scope of the handoff

- The released EQ foreground selection, absolute phase epoch and exact time-series reconstruction remain unverified. Keep the published benchmark and the controlled ten-parameter observations separately labelled.
- The new daily FFT reference applies the Hann factor once. Colour, cross-bin correlation and pseudo-covariance still need physical validation on simulated populations. Carry the P1.7 known-answer fixture into the representative correlated-Gaussian comparison in P3.
- The first P2 run is an engineering pilot. P3 needs a verified physical G/P cohort and calibrated covariance. P4 needs new-domain probability-flow checks. The formal training cohort and calibration scale depend on those results.

## Replay

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/shared/verify-tdcii-p1-handoff.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy
```

The map stays in the run directory. The verifier checks the pinned file hashes, current catalogue SHA-256 values, full bright-subset relation, same-data FFT hashes and likelihood coordinate agreement. The report contains the SHA-256 of the reproducible mapping payload.

The [TDC II P2 pilot](../../route-a/p2-tdcii-pilot/README.md) records the response replay and the full-band carrier-support gate.
