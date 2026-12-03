# P5-TDCII.6 strict ODE on frozen learned weights

The [frozen matrix](../p5-tdcii-likelihood-matrix/README.md) registers the first G/P pair for smoke evaluation. The [verification record](verification.json) covers each of its 26 parameter points for A-matched, B-affine-VP and the nonlinear hybrid. The other validation observations remain available for the registered follow-up comparisons.

- DOP853 compares the two registered strict tolerance tiers at the same observation and candidate. The maximum parameter-pair discrepancy is the range of per-point discrepancies within each model and observation. The 0.95 versus 1.0 endpoint comparison uses the same field and standard-normal terminal convention.
- For the Gaussian null, direct evaluation of the Gaussian at time zero supplies the oracle and its exact evolved density supplies the terminal. For the learned fields, both comparisons use the same fitted field. The checks isolate numerical consistency of normalized flow density.
- On the injection and the first perturbation, a split at diffusion time 0.001 verifies transported-state continuation with the prefix divergence integral. The clean-density entry point also rejects a positive start. For each learned model the full residual divergence is checked by exact autodiff diagonal accumulation at three diffusion times, on both G/P members.
- The initial attempt applied the auxiliary path-identity tolerance to every integration tier. Some discrepancies exceeded that auxiliary limit even though parameter-pair convergence passed. The final run records discrepancies at all original settings and applies the same 1e-8 nat path-identity limit to the strict reference, refining that reference at individual points when needed. The [initial attempt summary](initial-path-identity.json) records the earlier failures. The frozen parameter-pair gates and tolerances also remain in the raw report.
- Timing is from the local CPU and includes the instrumented flow. The candidate fast tier, A800 timings and learning error against additional oracles belong to later P5.6 tasks. The locked test set remains sealed.

## Measured results

All six model and observation combinations passed the final checks. Across 156 point evaluations, the maximum difference in parameter-pair log likelihood was 4.11e-7 nat between the strict tiers and 5.77e-9 nat between terminal times. The zero-residual exact Gaussian control stayed within 5.75e-8 nat in absolute log ratio. Split-start recovery agreed within 1.46e-10 nat and the learned residual traces agreed within 2.49e-14. Six strict-reference points required additional refinement for the auxiliary path identity. The two runs reproduced all shared-tier likelihood values, function evaluation counts and path-identity errors exactly.

## Replay

From the repository root, replay against the existing two-day validation cohort. Supply a fresh output directory.

    PYTHONPATH=src JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/route-b/verify-tdcii-p5-strict-ode.py \
      --cohort runs/route-b/tdcii-p5-cohort-64-16 --run-dir /tmp/tdcii-p56-strict-replay

The [separate error audit](../p5-tdcii-error-separation/README.md) compares the fast setting with this strict reference and quantifies learning error with two independent exact densities.
