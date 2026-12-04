# P5.6 final EMA and physical ablation handoff

The two [selected 20,000-update EMA checkpoints](../p5-tdcii-validation-timing/README.md) passed the inherited trace, split-start and terminal gates on the first G/P pair at the injection and the lower sound-wave peak-frequency perturbation. The trace check sums independent JVP diagonal entries over all 4,740 coordinates at three times. Split-start integration transports the state and applies the prefix divergence. Terminal sensitivity compares standard-normal endpoint evaluations at times 0.95 and 1.0 on the same fixed field. [Per-point numerical evidence](selected-ema.json)

The physical same-basis linear control keeps the hybrid's conditioning, projection bases, parameter count and initialization. Its extra branch is the first-order tangent of the hybrid branch at zero state. Each architecture uses the same 64 P training members, frozen training-only whitening, two matched initialization/data seed pairs and the 1,000, 5,000 and 20,000 update budgets. Full training stream digests match for each seed across architectures. Validation uses the same 16 independent G/P pairs. Reported intervals use a whole pair as the unit and are descriptive because the validation set also informs model assessment. [Linear training and scores](linear-validation.json) · [G/P paired contrasts](paired-contrasts.json)

## Results

Both selected EMA models passed all registered checks. Maximum trace discrepancy was 1.82e-12, split-start recovery differed by at most 2.33e-10 nat, and maximum terminal-induced parameter-pair error was 6.42e-10 nat. A second process reproduced every reported numerical value after excluding timing. [Acceptance receipt](acceptance.json)

The following paired contrasts use the two independently trained 20,000-update checkpoints and the 16 validation pairs. Positive values favor the same-basis linear control.

| Comparator | Seed | G mean, nat | P mean, nat | P-minus-G mean and paired 95% interval, nat |
| --- | ---: | ---: | ---: | ---: |
| Affine | 2605681 | 139.89 | 140.77 | 0.87 [-2.06, 3.81] |
| Affine | 2605683 | 131.56 | 132.24 | 0.68 [-2.28, 3.65] |
| Hybrid | 2605681 | 98.30 | 102.11 | 3.80 [-1.98, 9.59] |
| Hybrid | 2605683 | 100.23 | 103.57 | 3.33 [-2.17, 8.84] |

The linear control improves the conditional log score for both G and P at the injection. The interactions include zero. The two 20,000-step linear exports accompany the evidence, and the representative linear export passed the first pair fast-versus-strict gate at 3.38e-6 nat. Carry the linear control into the P6 pilot comparison alongside the original two candidates.

## Handoff scope

- The selected EMA checks and the full physical ODE comparisons establish numerical consistency for the documented two-day, 4,740-coordinate settings and candidate points. The 20,000-step affine and hybrid exports are available for calibration pilots. The added linear model is a physical ablation control.
- The generic learned residuals missed the additional 60-dimensional correlated Gaussian and 12-dimensional matched-mixture learning thresholds. The structured control-specific fits passed. These results establish recovery within the specified control families. Physical likelihood calibration awaits independent injection posteriors. [Original learning gates](../p5-tdcii-error-separation/README.md) · [Structured repairs](../p5-tdcii-error-followup/README.md)
- Keep the peak-frequency ranking differences and their uncertainty visible in the P6 calibration. The 60-coordinate Gaussian probe gives a separate same-coordinate reference comparison. The model ranking, parameter bias and coverage in the physical posterior remain open. [Peak-frequency audit](../p5-tdcii-validation-timing/followup/README.md)
- The next P6 experiments cover independently generated G/P calibration, chain save and recovery, and the PN noise contract and simulations. The 16 locked test pairs remain sealed until the model, solver and evaluation protocol are frozen. The original A800 benchmark was on a shared device and the low-load timing remains conditional on availability.

## Replay

Use the frozen physical cohort in the repository and two fresh work directories.

    export PYTHONPATH=src JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    py=environments/taiji-sgwb-time-domain/.venv/bin/python
    scratch=$(mktemp -d)
    for mode in qualify linear; do
      "$py" scripts/research/route-b/close-tdcii-p5-validation.py \
        --cohort runs/route-b/tdcii-p5-cohort-64-16 --run-dir "$scratch/$mode" --mode "$mode"
    done
