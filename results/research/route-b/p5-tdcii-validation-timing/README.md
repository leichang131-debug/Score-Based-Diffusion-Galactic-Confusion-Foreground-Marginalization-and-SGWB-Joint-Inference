# P5.6 physical validation and timing

The [protocol](../../../../configs/research/route-b/tdcii-p5-validation-timing.json) compares the affine and nonlinear architectures on the frozen TDC II fit cohort. Training uses 64 P members. Both models share each of the two new initialization and data streams, with recorded EMA checkpoints at 1,000, 5,000 and 20,000 updates. The 16 validation pairs are the units for paired descriptive intervals. The locked test set remains sealed.

The [physical selection report](validation.json) contains training and observation-level scores, parameter scans, and the selected EMA hashes. The [contrast report](contrasts.json) records the original 1,000-step reference scores, the paired difference between architectures for each stream and budget, and the changes in the Gaussian reference and learned log ratio for each one-parameter perturbation. Model selection uses the mean P log score across the two new streams to choose a budget. The lower-scoring stream at that budget supplies a representative checkpoint for each architecture. These are validation candidates for further physical calibration.

The [CPU timing](cpu-timing.json) uses float64 and the complete likelihood evaluation, including construction of the parameter-dependent reference. It records the first call, warmup, and 12 timed calls per model on the same six observations and parameters. It also records the inner flow duration separately. Before A800 measurement, verify the input hashes, available resources and GPU backend. The GPU wrapper samples process-level allocated memory. The same script runs a CPU comparison on the server.

## Results and server measurement

Both architectures selected the 20,000-update budget on the mean P log score. The across-stream mean gains relative to A-matched were 1532.77 nat (affine) and 1566.43 nat (hybrid). At that budget the hybrid-minus-affine paired 95% intervals include zero for both streams on P and for the P-minus-G interaction. The highest solver discrepancy across the selected first-pair scans was 3.24e-06 nat. Each selected model also has three complete G/P parameter scans. The two representative EMA files accompany this report. Intermediate weights and final optimizer checkpoints are kept in the ignored local run directory and can be regenerated.

Median CPU wall time was 26.9 ms for A-matched, 104.4 ms for affine and 128.1 ms for hybrid. The [initial A800 access record](server-access.json) documents the interrupted session. The [A800 benchmark](a800/README.md) records the completed GPU and same-server CPU comparisons after reconnection. The validation results support candidate selection for further physical calibration.

## Replay

Run from the repository root. Use a fresh work directory and the existing frozen fit cohort.

    export PYTHONPATH=src JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    py=environments/taiji-sgwb-time-domain/.venv/bin/python
    scratch=$(mktemp -d)
    out=results/research/route-b/p5-tdcii-validation-timing
    cohort=runs/route-b/tdcii-p5-cohort-64-16
    "$py" scripts/research/route-b/run-tdcii-p5-validation-timing.py --cohort "$cohort" --run-dir "$scratch/training"
    "$py" scripts/research/route-b/run-tdcii-p5-validation-timing.py --cohort "$cohort" \
      --benchmark-selection "$out/validation.json" --benchmark-output "$scratch/cpu.json" --backend cpu
    "$py" scripts/research/route-b/monitor-tdcii-p5-gpu-timing.py --cohort "$cohort" \
      --selection "$out/validation.json" --output-dir "$scratch/gpu"

The [timing and ranking follow-up](followup/README.md) checks the two additional pairs at strict tolerance, compares peak-frequency rankings, and records direct Gaussian and JIT split timing.

The [P5.6 closeout](../p5-tdcii-closeout/README.md) records the final EMA numerical checks and the physical same-basis linear control.
