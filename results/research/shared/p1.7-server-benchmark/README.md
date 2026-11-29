# Route A P1.7 — Bounded server benchmark

Completed on the A800 server on 2026-11-29. The benchmark was pinned to one CPU core and used float64 JAX for covariance and likelihood. It evaluates the original Gaussian case, hashes the exact `fit_081` production bundle, checks its frequency grid against P1.3, and compares the injection likelihood to the historical reference. No parameter sampler was started. [Server timings and resource snapshots](a800-benchmark.json)

| Operation | First call | Steady median |
| --- | ---: | ---: |
| One equal-arm day, 1 DWD source | 2.562 s | 2.333 s |
| One equal-arm day, 2 DWD sources | 2.426 s | 2.408 s |
| One equal-arm day, 4 DWD sources | 2.708 s | 2.831 s |
| One equal-arm day, 8 DWD sources | 3.030 s | 3.013 s |
| One day of XYZ preprocessing | 18.949 ms | 11.313 ms |
| Covariance across 3,419 bins | 108.496 ms | 1.356 ms |
| Full `fit_081` log likelihood | 274.129 ms | 3.394 ms |

The response trial uses the same waveform and TDI path as the P1.4 two-source verification. Each timing includes setup of a fresh interferometer response for the requested sources, with the day 1 orbit already loaded. The first covariance and likelihood calls include JAX compilation. The likelihood has a separate 128 ms initialization for input validation and the shared-table sufficient statistic. Loading and decompressing the production HDF5 after the file hash took 0.910 s. The covariance and likelihood time are separate trials. A likelihood call already builds the covariance. Forty steady calls were measured for each of these two operations, alongside five repeats for each response size and twenty for preprocessing.

| HDF5 payload | Compressed size | Median write with file sync | Median cached read |
| --- | ---: | ---: | ---: |
| One day's raw XYZ, frequency, coefficients and CSD | 1.45 MB | 36.66 ms | 9.36 ms |
| Eight actual production CSD segments | 3.23 MB | 84.60 ms | 18.93 ms |

Both payloads use gzip level 2 and passed exact readback. The read measurements use the server's page cache. Peak process RSS was 516 MiB, with about 301 MiB reached during response timing. The initial snapshot showed 1.44 TiB host memory available, 485 GiB free on the working filesystem, and 4,155 MiB already used on the 80 GiB GPU. Those are snapshots on a shared server. Memory and CPU limits from the cgroup v2 paths were unavailable. The benchmark did not use CUDA.

For P2, start with 64 sources for one day, repeat at 256 sources on the same day, then repeat the larger run across four days with continuous source phase. Measure the change in response time, peak RSS and serialized size at each increase before choosing a production batch. With the benchmarked layouts, linear size projections for 360 days are about 523 MB for daily XYZ plus spectra and 145 MB for CSD alone. Actual sizes depend on the realization, array selection and compression. The 1–8 source results show substantial per-day overhead and do not establish million-source throughput. A large direct source sum needs a separate scaling study.

For reproducibility, generate the eight-row fixture from the pinned local HDF5 using `benchmark-server-p17.py --export-catalogue <catalogue.h5>`. On the server, use the existing production Python environment and run the same script with `--upstream-root`, `--bundle`, `--sources` and `--scratch`. Set `JAX_PLATFORMS=cpu` and pin to one allowed CPU with `taskset` for a comparable timing. The scratch directory must be on the filesystem being measured. The benchmark stores fixture row indices and hashes in the report. [Benchmark script](../../../../scripts/research/shared/benchmark-server-p17.py)
