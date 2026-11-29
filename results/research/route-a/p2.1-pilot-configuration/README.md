# Route A P2.1 — Frozen equal-arm small-pilot configuration

**P2.1 passed.** The launch input for P2.2 is a fixed 64-source subset evaluated on day 1 of the `fit_081` equal-arm time-domain reference. A nested 256-source subset is available for a same-day scaling comparison. The run uses the exact Figure 8 injection, second-generation XYZ TDI, the pinned day-1 orbit and P1.3's preprocessing. [Pilot configuration](../../../../configs/research/route-a/p2.1-equal-arm-pilot.json) · [Launch manifest and source rows](manifest.json)

## Source selection and power

The four half-open intervals below are complete P1.5 calibration bands. Within each band, rank the zero-based Sangria row IDs with SplitMix64 using seed `210081`. Select the first 16 or 64 rows by rank, then order the coherent sum by ascending catalogue row ID. All 64 rows are included in the 256-source set. Both use the catalogue phases and the same campaign-relative SSB time origin.

| Initial carrier band (mHz) | Pinned catalogue rows in band | 64-source subset share of band target | 256-source subset share of band target |
| --- | ---: | ---: | ---: |
| 1.0–2.0 | 155,622 | 0.00561% | 0.01127% |
| 2.0–2.8 | 17,836 | 0.09875% | 0.17245% |
| 2.8–4.0 | 7,676 | 0.23012% | 0.44391% |
| 4.0–5.6 | 2,860 | 0.24616% | 0.89470% |

The shares use source-frame phase-averaged powers. Each selected row keeps the full catalogue's Figure 8 band weight. The verifier scales the actual catalogue amplitudes and checks that the subset's weighted power equals its original power times the squared band weight. The values above are engineering-pilot reference levels. Detector response, the absolute population level and pass-band selection for a science comparison belong to later P2 steps.

## Verification and next run

- Bound the four shared JSON inputs to the P1.8 acceptance hashes, checked the full Sangria SHA-256 and checked the six day-1 orbit files against the upstream archive manifest.
- Scanned the catalogue, matched the P1.5 per-band source counts, and checked memberships, unique rows and nesting. Repeated the scan with a different HDF5 block size and obtained byte-identical evidence.
- Pinned the retained FFT indices to P1.3 and recorded expected arrays for the next run. Raw XYZ has shape `(34560, 3)`, retained complex coefficients `(3419, 3)`, and the daily CSD `(3419, 3, 3)`.
- P2.2 will use the 64-row list to generate a DWD-only engineering observation and compare whole-list versus grouped coherent sums before evaluating their CSDs.

Reproduce the manifest from the repository root with the pinned Sangria file and upstream archive unpacked. The repository stores catalogue indices and compact summaries. The original HDF5 remains in ignored storage.

```sh
OPENBLAS_NUM_THREADS=1 environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/freeze-p2-1-pilot.py
```
