# P5.6 follow-up on numerical coverage and known-answer learning

This follow-up closes the validation-matrix coverage gap and adds two successful, structured known-answer repairs. The [original audit](../p5-tdcii-error-separation/README.md) records the generic residual networks' failures.

- **Physical ODE coverage.** The [remaining validation evaluation](remaining-fast-vs-strict.json) covers the 15 remaining G/P pairs with the original physical EMA weights. Together with the first pair it covers 546 observation–model–parameter combinations. The three scan pairs use 26 points each. The 13 injection-only pairs receive absolute ODE comparisons because they have no parameter pair. Both strict settings were compared on each remaining observation and parameter. Across the three scan pairs the maximum fast-versus-strict pair discrepancy was 3.82e-06 nat. Across the injection-only pairs the largest absolute discrepancy was 5.59e-07 nat.
- **60-dimensional finite-window Gaussian.** The fitted operator uses a dense covariance for the same probe coordinates. At each training condition, the empirical covariance is the clean-time Gaussian score-matching optimum. A quadratic fit across the five conditions supplies interpolated covariances. The fitted VP score and its divergence follow from the diffused covariance. Positive definiteness is checked before each evaluation. The legacy-state pair RMSE range is 0.115–0.162 nat, and the new holdout range is 0.112–0.118 nat.
- **12-dimensional matched mixture.** The known constant projection uses a symmetric Gaussian mixture with tied component variance. Clean-time score matching fits the component separation from simulator samples at each training condition, then a linear fit interpolates the separation. The analytic VP score and divergence retain the moment match. The legacy-state pair RMSE range is 0.00081–0.00487 nat, and the new holdout range is 0.00075–0.00380 nat.

Both repairs use three training seeds and the existing 0.5 and 0.1 nat thresholds with the original relative-to-zero controls. The new holdout has four unseen conditions and 128 independently sampled fixed states. The recovered likelihood is compared directly with the true normalized density. A separate strict ODE check on three states per condition and seed compares with the fitted model's own normalized density, with a maximum difference of 7.96e-11 nat. An independent replay reproduced the structured-control report and fitted files byte for byte. [Learning report](structured-learning.json) · [Frozen repair protocol](../../../../configs/research/route-b/tdcii-p5-structured-learning-repair.json)

The structured repairs exploit the known control families. Their results establish recoverability on these controls and provide reference models for further learning diagnostics. Qualification of a corrected physical density at 4,740 dimensions, A800 timing and posterior calibration remain separate. The locked test set remains sealed.

## Replay

Run from the repository root. The original strict record and controlled learning results are read from the repository.

    export PYTHONPATH=src JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    py=environments/taiji-sgwb-time-domain/.venv/bin/python
    scratch=$(mktemp -d)
    "$py" scripts/research/route-b/verify-tdcii-p5-fast-ode.py --remaining-matrix \
      --cohort runs/route-b/tdcii-p5-cohort-64-16 --output "$scratch/remaining.json"
    "$py" scripts/research/route-b/verify-tdcii-p5-structured-learning-repair.py --run-dir "$scratch/structured"

The [expanded physical validation](../p5-tdcii-validation-timing/README.md) records the subsequent training budget comparison and timing.
