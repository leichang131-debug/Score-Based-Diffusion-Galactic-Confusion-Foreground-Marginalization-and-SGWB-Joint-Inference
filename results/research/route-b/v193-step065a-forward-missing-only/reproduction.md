# Reproduction of the TDC II 06.5a historical forward replays

Use the frozen TDC II catalogue, the original two-day equal-arm observation grid, the archived Triangle dependencies and the existing source recovery directory. From the repository root, set the Python environment used in the execution receipt. Large arrays should live outside Git. The two replay output directories must be distinct and unset before the commands.

```bash
scripts=scripts/research/route-b
plan=configs/research/route-b/v193-step065a/triangle-forward-missing-only.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1

common=(--protocol "$plan" --spatial "$BASE_SPATIAL" --witnesses "$WITNESSES"
        --registration "$RUN/replay/registration.json")
mkdir -p "$RUN/replay" "$RUN/banks"
python "$scripts/replay-tdcii-v193-step065a-forward-missing.py" "${common[@]}" --freeze

for lane in first second; do
    python "$scripts/replay-tdcii-v193-step065a-forward-missing.py" "${common[@]}" \
        --run-id "$lane" --out "$RUN/replay/$lane"
    if [ "$lane" = first ]; then
        bank="$BASE_SPATIAL/path-a"
        fine="$BASE_FINE_A"
    else
        bank="$BASE_SPATIAL/path-b"
        fine="$BASE_FINE_B"
    fi
    options=(--trial "$lane" --base "$bank" --prior-fine "$fine" --witnesses "$WITNESSES"
             --triangle "$RUN/replay/$lane" --triangle-registration "$RUN/replay/registration.json"
             --registration "$RUN/banks/$lane-registration.json" --out "$RUN/banks/$lane")
    for operation in freeze assemble refine; do
        python "$scripts/build-tdcii-v193-step065a-triangle-forward-hybrid-bank.py" "$operation" "${options[@]}"
    done
done

python "$scripts/verify-tdcii-v193-step065a-forward-missing-repeat.py" \
    "${common[@]}" --first "$RUN/replay/first" --second "$RUN/replay/second" \
    --out "$RUN/independent-repeat.json"

bands=(--recovered "$ORIGINAL_RECOVERY" --first "$RUN/banks/first" --second "$RUN/banks/second"
       --replay "$RUN/replay" --registration "$RUN/band-registration.json" --out "$RUN/bands")
python "$scripts/verify-tdcii-v193-step065a-historical-forward-bands.py" "${bands[@]}" --freeze
python "$scripts/verify-tdcii-v193-step065a-historical-forward-bands.py" "${bands[@]}"

banks=(--first "$RUN/banks/first" --second "$RUN/banks/second"
       --first-waves "$RUN/replay/first/receipt.json" --second-waves "$RUN/replay/second/receipt.json"
       --first-bank-custody "$RUN/banks/first/assembly-receipt.json"
       --second-bank-custody "$RUN/banks/second/assembly-receipt.json")
for center in a-010 a-012 a-013 a-040; do
    python "$scripts/replay-tdcii-v193-step065a-forward-missing-canary.py" --mode freeze \
        "${banks[@]}" --center "$center" --out "$RUN/$center"
    python "$scripts/replay-tdcii-v193-step065a-forward-missing-canary.py" --mode run \
        "${banks[@]}" --center "$center" --out "$RUN/$center"
done
```

`BASE_SPATIAL` is the directory containing the preceding `path-a` and `path-b` source banks. `BASE_FINE_A` and `BASE_FINE_B` contain their three-plane fine Gram bundles. `WITNESSES` contains the two prior Triangle witness runs. Set `ORIGINAL_RECOVERY` to the archive-matched input recovery directory. `RUN` is a fresh working directory.

Independent repeat details live in [the phase-coefficient comparison](independent-repeat.json). Native libraries and FFT routines can alter low bits. Archive digests identify these two particular executions. The protocol registers both numerical comparisons and exact archival custody.

For independent post-hoc verification of the archived evidence, run the summarizer with `--evidence results/research/route-b/v193-step065a-forward-missing-only`. Specify `--bands-only` for the earlier covariance and weak-coordinate handoff.
