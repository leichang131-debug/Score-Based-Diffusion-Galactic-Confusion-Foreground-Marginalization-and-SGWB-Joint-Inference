# P6.4 PN training, whitening and likelihood qualification

The [frozen protocol](../../../../configs/research/route-b/tdcii-p6-pn-training.json) qualifies two separate likelihood laws for the two-day equal-arm TDC II pilot. The fixed OMS envelope is known. The random OMS law marginalizes the realized modulation path at its registered nominal hyperparameters. Neither the network condition nor the inference observation includes a realized modulation path.

## Data, reference and models

- Generate the registered 64 PN train and 16 PN validation realizations using the P6.1 namespaces, local ten-parameter prior, frozen source pool, and exact pre-TDI OMS injection. Within each realization, fixed and random laws share the same astrophysical components and base noise. The stronger OU law is generated for validation IDs as an explicitly out-of-law stress test. Training input files carry complex XYZ FFTs, frequencies and IDs. The true physical parameters live in separate condition files.
- Rebuild the conditional non-OMS reference over the full code-parameter vector. The DWD covariance is a sum over the fixed source-band basis with parameter-dependent squared amplitudes. The basis includes pseudo-covariance. ACC and AST/SW use the exact finite-grid covariance after demeaning and symmetric Hann taper of the shared stationary simulator. The three OMS reference blocks come from the P6.3 archive and scale by squared physical displacement amplitude. At the original anchor, the block matrices agree with the P6.3 evidence to 6.35e-15 in relative peak error.
- Fit independent day/frequency whitening with shrinkage 0.05 using each law's 64 training members only. The models use the same ten physical conditions, priors, representation and analytic reference as their corresponding train/validation data. Affine, same-basis Linear and Hybrid use equal budgets and matching batches within each seed and law. Compare the 1,000/5,000 EMA budgets on native validation log scores; choose one representative checkpoint per architecture and law by the frozen rule. The stronger law never enters selection.
- Evaluate frozen normalized densities on the 16 held-out native realizations, ten-axis parameter scans, and the covered peak-frequency/amplitude perturbations. Compare fast, strict and tighter ODE evaluations; audit the vector-field trace via independent JVP diagonal summation. Base Gaussian density checks include the transformation Jacobian. For the stronger random law, evaluate the nominal learned model and separately compute the analytic high-strength matched baseline on the same data.

## Acceptance

The completed local run generated 80 independent parameter/foreground groups (64 train and 16 validation), with both noise laws on every group and stronger-noise validation on the 16 validation IDs. Maximum paired component closure was 1.87e-16. Foreground covariance reconstructed from the band basis agreed with the separate per-condition accumulation to 1.18e-15 relative. Both whitening transforms passed reverse-order refitting and raw-coordinate inverse replay. The export replay rejected a whitening map from the other law and rejected held-out-strength inputs in the training entry point.

| Selected EMA | Fixed gain over matched | Random gain over matched | Stronger random gain over its matched reference |
| --- | ---: | ---: | ---: |
| affine | 331.11 | 328.11 | 326.96 |
| linear | 869.82 | 860.05 | 856.54 |
| hybrid | 706.24 | 699.20 | 696.97 |

Scores are average log-density differences in nats per two-day observation at its generating condition. Each entry uses the selected 5,000-update EMA. The stronger column uses the nominal random model on stronger paired observations and the matching stronger-law Gaussian baseline. The two training streams are matched across architectures within each law. [Paired contrasts](paired.json) show Linear ahead of Hybrid for both seeds in both laws at the common 5,000 budget.

The maximum fast-vs-tight parameter-pair error was **1.27e-07 nat** against 0.1 nat; the strict-vs-tight maximum was 1.12e-08 nat and the terminal-sensitivity maximum was 1.82e-11 nat. The JVP trace discrepancy was at most 5.68e-13. A second process read the six exported checkpoints and re-evaluated the independent inference interface. The maximum normalized likelihood replay error was 0 nat and the maximum learned probability-flow identity error was 4.3e-10 nat.

[Acceptance and export identities](acceptance.json) · [Generation provenance](generation.json) · [Per-run training, validation, condition perturbations and solver results](training.json)

## Follow-up handoff

The [P6.4 follow-up](followup/README.md) adds the joint peak-frequency/amplitude scan, prior-edge stress tests and validated observation-only posterior interface. Use the stabilized sampler-facing method documented there for later PN chains.

## Scope and replay

These are small-cohort trained likelihood candidates for P6.7. The empirical score contrasts from the 16 validation observations are descriptive and reflect model selection. They do not calibrate the posterior. The per-bin Gaussian references do not incorporate all joint cross-bin covariance, and a learned score gain alone does not establish higher-order non-Gaussian recovery.

The full FFT and training checkpoint archives stay in the ignored runs directory. The evidence export contains both whitening maps, six chosen EMA weights, the parameter-dependent reference inputs, and hashed generation/validation receipts.

Use the repository's Triangle environment for physical generation and the Route B environment for fit and numerical replay.

    work=runs/research/route-b/p6-tdcii/p6.4
    route=scripts/research/route-b
    MPLCONFIGDIR=/tmp/sgwb-mpl-oms PYTHONPATH=src:external/triangle-simulator \
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      environments/triangle-gb/.venv/bin/python "$route/run-tdcii-p6-pn-training.py" \
      generate --cohort "$work/cohort"
    export PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    py=environments/taiji-sgwb-time-domain/.venv/bin/python
    "$py" "$route/run-tdcii-p6-pn-training.py" qualify \
      --cohort "$work/cohort" --output "$work/qualified"
    "$py" "$route/archive-tdcii-p6-pn-training.py" \
      --cohort "$work/cohort" --qualified "$work/qualified" --archive "$work/evidence"
