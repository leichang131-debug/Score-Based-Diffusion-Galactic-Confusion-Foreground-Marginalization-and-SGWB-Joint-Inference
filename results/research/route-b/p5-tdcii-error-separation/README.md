# P5-TDCII.6 numerical and learning error separation

The [registered protocol](../../../../configs/research/route-b/tdcii-p5-error-separation.json) sets separate decisions for fast physical integration and known-answer learning. The error for a parameter pair holds the observation fixed and subtracts the errors at the two parameter values.

| Check | Result | Evidence |
| --- | --- | --- |
| Fast physical ODE with frozen EMA weights | All six first-pair model and observation groups passed. The maximum parameter-pair discrepancy was 3.8243e-6 nat against the 0.1 nat engineering limit. | [Fast versus strict](fast-vs-strict.json) |
| 60-dimensional finite-window Gaussian learning | All nine runs missed the 0.5 nat pair RMSE limit. Affine 3.195–3.285 nat, same-basis linear 3.294–3.365 nat, hybrid 3.569–3.709 nat. Zero correction was 4.064 nat. | [Learning results](known-answer-learning.json) |
| 12-dimensional moment-matched mixture learning | All nine runs missed the 0.1 nat pair RMSE limit. Affine 0.726–0.731 nat, same-basis linear 0.723–0.732 nat, hybrid 0.754–0.772 nat. Zero correction was 0.727 nat. | [Learning results](known-answer-learning.json) |
| Learned oracle solver refinement | The first of 24 fixed states was repeated at tighter tolerance for all conditions, models and seeds. The largest parameter-pair change was 1.63e-11 nat. | [Refined integration](oracle-solver.json) |

The fast comparison uses the 26 parameter points of the archived first G/P pair. It concerns the frozen physical models. The known-answer comparisons train new weights on controlled distributions with three independent seeds per model and case. Within each case and seed the three models see identical data and noise batches, and the score matching budget is 20,000 updates. Each evaluation uses 24 observations held fixed across three parameter conditions. Training and evaluation use distinct random streams. The held-out midpoint reuses a training condition with independent observation draws. The two off-midpoint conditions are unseen in training.

The Gaussian target uses the E5 finite-window covariance and its parameter-dependent local Gaussian reference on the same 60 real coordinates, with a fixed whitening at the midpoint. Conditioning explores a registered path through ACC and Galactic amplitude. The mixture projects onto the constant global mode. Its component means are ±μ and its component variance along that mode is 1−μ². Its total covariance equals the identity, with fourth cumulant −2μ⁴ along that mode. Both targets admit exact normalized densities and exact diffused scores. Exact oracle flow is tested at the first state for each condition and agrees with direct density evaluation within 5.6e-12 nat. The same-basis control uses the tangent of the hybrid's added potential gradient at zero, with the same parameter count and projection basis.

These gates establish fast-versus-strict agreement on the first physical pair and show that the tested training settings miss the learning thresholds. The other physical scans, A800 timing and scientific posterior validation remain open. The locked TDC II test set remains sealed. No model was promoted by these learning results.

## Replay

Run from the repository root with the existing Python environment and two-day cohort.

    export PYTHONPATH=src JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    py=environments/taiji-sgwb-time-domain/.venv/bin/python
    scratch=$(mktemp -d)
    "$py" scripts/research/route-b/verify-tdcii-p5-fast-ode.py \
      --cohort runs/route-b/tdcii-p5-cohort-64-16 --output "$scratch/fast.json"
    "$py" scripts/research/route-b/verify-tdcii-p5-learning-error.py --run-dir "$scratch/oracles"
    "$py" scripts/research/route-b/recheck-tdcii-p5-oracle-solver.py \
      --oracle-dir "$scratch/oracles" --output "$scratch/oracle-solver.json"

The [structured follow-up](../p5-tdcii-error-followup/README.md) records the remaining physical ODE scans and the controlled repairs.
