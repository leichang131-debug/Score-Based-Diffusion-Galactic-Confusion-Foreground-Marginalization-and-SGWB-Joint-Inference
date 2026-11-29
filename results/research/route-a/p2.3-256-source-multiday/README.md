# Route A P2.3 — 256 sources across four equal-arm days

**Passed.** The pinned 256-source Sangria subset ran on day 1 alone and on days 1–4 of the `fit_081` relative orbit. The 64-source day-1 control was rerun in the same macOS ARM64 CPU process and reproduced the P2.2 complex coefficients exactly. The 256-source standalone day 1 matched the day 1 of the four-day run exactly in both coefficients and CSD. [Frozen input](../p2.1-pilot-configuration/README.md) · [Verification and four-day timings](verification.json) · [Complete complex spectra](multiday-coefficients.npz)

| Check | Result |
| --- | --- |
| Orbit inputs | All 24 day-1 through day-4 position and velocity files matched the upstream archive hashes |
| Three orbit joins | The day-end and next-day-start position and velocity knots for all spacecraft matched exactly |
| Adjacent source phase | For all 256 sources at each of the three boundaries, phase phasors and both polarizations matched at the same global SSB times |
| Independent phase calculation | Reanchoring each waveform at the boundary using the evolved frequency agreed within `2.37e-12` in the complex phase phasor, with tolerance `1e-10` |
| Daily spectral products | All four days retained the exact same 3,419 frequency bins and finite, nonzero, Hermitian XYZ CSDs |

The phase comparison samples equal SSB times with offsets of `-500, -1, 0, 1, 500` seconds around each boundary. This checks each waveform's phase through a retarded-time buffer. The orbit comparison checks the archived position and velocity knots. Each day still goes through its own TDI processing, edge cropping and window. This is a phase-continuous source pilot with four daily spectra. It makes no sample-level continuity claim for the cropped detector series.

| Local CPU workload | Response time |
| --- | ---: |
| 64 sources × 1 day | 1.66 s |
| 256 sources × 1 day | 4.87 s |
| 256 sources × 4 days | 19.61 s total, 4.87–4.93 s/day |

The full verification including the two controls took 28.01 s wall time. Peak process RSS was 221.22 MiB. Increasing the source count fourfold increased the measured one-day response time by about 2.93× on this host. These three workloads are engineering measurements and do not establish A800 or million-source throughput.

The raw HDF5, including XYZ `(4,34560,3)`, coefficients `(4,3419,3)` and CSD `(4,3419,3,3)`, passed exact readback and remains under ignored run storage at `runs/route-a/p2.3-256x4-20261129/pilot-four-days.h5`. The compact Git artifact stores all four daily spectra and their frequency grid. Reconstruct a CSD as the left-conjugated outer product `coefficients.conj()[..., :, None] * coefficients[..., None, :]`. P2.4 will test source-frequency guard bands and examine leakage to the kept analysis bins.

Run from the repository root with the pinned archives available and a fresh output directory.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/sgwb-p13-mpl OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/run-p2-3-multiday.py \
  --output runs/route-a/p2.3-256x4-replay
```
