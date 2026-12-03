# P5.6 A800 and same-server CPU timing

This benchmark uses the first frozen G/P validation pair and the selected 20,000-update EMA for each architecture. Both backends use float64 and the selected fast DOP853 settings, with one first call, three warmup calls and 12 retained end-to-end likelihood calls per model. The Gaussian reference preparation inside each likelihood call is included. A separate timing field covers the flow call. The [comparison](comparison.json) checks ordered call identity, likelihood agreement and the GPU memory record.

| Model | Server CPU median / P95 | A800 median / P95 | Median NFE on both |
| --- | ---: | ---: | ---: |
| A-matched | 0.108 / 0.112 s | 0.113 / 0.119 s | 290 |
| B-affine-VP | 0.399 / 0.404 s | 2.424 / 2.510 s | 338 |
| B-affine-VP + nonlinear | 0.595 / 0.600 s | 2.553 / 3.483 s | 338 |

The maximum same-server CPU/GPU absolute log-likelihood difference was 4.46e-11 nat. The maximum discrepancy in a parameter-pair log-likelihood difference was 6.51e-11 nat. The GPU allocator reported 76.85 MiB of peak live allocations and a 126 MiB peak pool. There were zero failed likelihood calls in the completed timing reports.

The A800 was shared and showed 98% GPU utilization in the device snapshots. Timings therefore describe that server and workload under the recorded load. [Server resources](resources-before.txt) · [CPU calls](cpu-timing.json) · [GPU calls](gpu/gpu-timing.json)

The initial GPU pass completed its likelihood calls. The host process monitor collected no samples for the container PID, so the identical workload was repeated with JAX's internal allocator counters enabled. The allocator peak describes live JAX allocations. CUDA context and other process overhead may add to that value. [Initial monitor](gpu-initial/gpu-memory.json) · [Allocator and process report](gpu/gpu-memory.json)

The [input manifest](SHA256SUMS) covers the code, selected EMA, first validation pair, fit-only manifest, training whitening and fixed response context. The [initial file check](input-verification.txt) and [allocator replay file check](input-verification-allocator.txt) preserve both verifications. The locked test and the other validation archives were excluded from staging.

## Replay

From the local repository root, stage the exact workload in a fresh directory.

    python3 scripts/research/route-b/stage-tdcii-p5-a800-timing.py "$scratch/input"

Transfer that directory to a fresh directory under the server's data volume, and run the server driver against the isolated JAX CUDA environment. The same Python environment is used on CPU and GPU.

    bash scripts/research/route-b/run-tdcii-p5-a800-timing.sh "$remote_stage" "$python_bin"

Run the comparison script after retrieving the output directory. Supply it with the local validation evidence and the frozen timing protocol.

    python3 scripts/research/route-b/summarize-tdcii-p5-a800-timing.py "$retrieved" \
      --validation-dir results/research/route-b/p5-tdcii-validation-timing \
      --protocol configs/research/route-b/tdcii-p5-validation-timing.json
