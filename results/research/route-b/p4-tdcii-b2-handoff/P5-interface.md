# Route B P5 handoff for TDC II

P4-TDCII acceptance supports known-answer smoke checks and implementation of the P5 input path. The [machine-readable contract](p5-interface.json) records the scope, entry points, fingerprints, local parameter box, VP schedule and numerical gates.

The [v1.3 execution plan](../../../../docs/research-plan/route-ab/README.md) specifies the next known-answer training and model selection steps. The [B-small architecture audit](../residual-architecture-review/README.md) records the proposed affine and nonlinear comparisons and the scope of the reproducible rank probe.

[P5-TDCII.1](../p5-tdcii-experiment-matrix/README.md) records the frozen known-answer training matrix, model comparison and acceptance evidence.

[P5-TDCII.2](../p5-tdcii-affine/README.md) implements B-affine and versioned training and inference checkpoints. Its evidence covers the P5.1 controls, process restart, and the existing likelihood and DSM entry points.

[P5-TDCII.2 follow-up](../p5-tdcii-affine-followup/README.md) verifies full-grid EMA export and reload and checks the affine checkpoint identity against the whitening actually applied at inference.

[P5-TDCII.3](../p5-tdcii-fresh-pair/README.md) adds the realization-ID loader and verifies one freshly generated pair through DSM and probability flow. The pair is reserved for engineering checks.

[P5-TDCII.3 follow-up](../p5-tdcii-fresh-pair-followup/README.md) verifies the complete observation pair, its expected role and its seed namespace before attaching a fresh member to the likelihood.

[P5-TDCII.4](../p5-tdcii-cohort/README.md) freezes the 64/16 fit cohort, 16 locked-test pairs and training-only whitening. Use its fit-manifest and coordinate fingerprints for subsequent physical training.

[P5-TDCII.5](../p5-tdcii-learning/README.md) selects B-affine-VP after the known-answer confirmation. The physical pilot supplies a frozen EMA for learned-likelihood qualification.

[P5-TDCII.5 follow-up](../p5-tdcii-learning-followup/README.md) adds the paired nonlinear comparison and reports which models are ready for learned-likelihood qualification.

## Stable two-day engineering interface

| Step | Interface and expected result |
| --- | --- |
| Load inputs | Call `RouteBTarget.from_tdcii(matrix, fixture, cache, experiment_id, ...)` with the three SHA-256 values in the contract, an E3/E4 ID, a registered selection and a fixed `FixedWhitening`. The fixture holds raw Hann FFT values. Stored features are `[Re X, Re Y, Re Z, -Im X, -Im Y, -Im Z]` in `[feature, day, frequency]` order. Model inputs are `[day, frequency, feature]`. |
| Gaussian and DSM | `target.prepare_reference(theta)` uses the stable common-mode factorization. `prepare_target_dsm_example(target, theta, noise, time)` shares the observation, covariance, VP schedule, affine map and local ten-parameter normalization. Sample DSM times from the registered positive-time range. The time-zero likelihood uses the clean reference. |
| Residual | `ConditionalResidual.bind(weights, theta_net)` can supply a candidate-bound `ScoreField`. Return a score with the state shape and a scalar divergence across all coordinates. Compose with the Gaussian through `CorrectedScore`. Verify the trained implementation and any approximate divergence separately. |
| Likelihood and posterior | `target.evaluate(theta)` returns `log_b = log_g + log_r` in raw FFT coordinates. The affine Jacobian enters each raw-coordinate density once and cancels in `log_r`. `target.log_posterior(theta)` adds the local normalized uniform log prior once. Track prior rejection separately from numerical or solver errors. |

[Inference adapter](../../../../src/sgwb_diffusion/inference/route_b_target.py) · [DSM and model I/O](../../../../src/sgwb_diffusion/models/residual_training.py) · [Residual network](../../../../src/sgwb_diffusion/models/conditional_residual.py) · [Probability flow](../../../../src/sgwb_diffusion/likelihoods/probability_flow.py) · [Checkpointed MH](../../../../src/sgwb_diffusion/inference/checkpoint_mh.py)

The exposed analytic two-day smoke setting uses DOP853 from `t=0` to `T=1`, a standard normal terminal, `rtol=1e-9` and both absolute tolerances at `1e-11`. Compare with exact-terminal strict ODE and direct Gaussian controls. The `1e-10` relative tolerance provides a tighter comparison tier. A positive-time restart requires transport and the prefix Jacobian. Requalify the settings after changing the score, window or whitening.

## P5 gates

1. **Independent TDC II data.** Reserve namespaces `2603812` for training, `2603813` for validation and `2603814` for locked test. Keep each complete independent realization, with all its windows and tiles, in one split. Exclude the exposed P3/P4 regression data. Register the controlled generator, new loader and matching stable A-matched response and cache. Verify paired G/P preprocessing and likelihoods before creating the first 64/16 train/validation cohort. Register a positive locked-test count and fit and hash whitening using the training split only.
2. **Training and restart.** Preserve weights, EMA, optimizer, RNG, step, split, whitening and configuration identity. Compare a short interrupted continuation with the uninterrupted equivalent. The historical Sangria P5 preflight supplies tested patterns for restart and model export. The active `from_tdcii` factory binds the frozen E3/E4 fixture.
3. **Learned likelihood.** Recheck the residual, divergence, terminal approximation and start-time behavior on held-out cases. Use tightened settings to check parameter-pair log-likelihood errors near posterior support and in the registered tails. Use 0.1 as the engineering limit and check posterior stability after tightening. Record synchronized A800 timings, NFE, transfer overhead and peak GPU memory.
4. **Sampler qualification.** Verify a known-answer posterior and recovery. Fit any proposal proxy in warmup and freeze it before retained sampling. Apply MH correction using the full learned target and retain repeated states after rejection. For the first independent four-chain check require rank-normalized R-hat at most 1.01, bulk ESS at least 400 and tail ESS at least 200 per parameter. Review traces and Monte Carlo error. Report full-likelihood calls and worst-parameter ESS per hour.
5. **Publication scope.** Freeze the model, target, solver and reporting rules before unlocking test data. Compare A-matched and B with the same observation and prior. Use separate physical response, cache and convergence gates for controlled four-day, eight-day or 90-day claims. Existing longer-window timing comes from synthetic size controls. The official 4/8-day comparison qualifies A-original arithmetic on published XYZ.

[Historical restart and model-export tests](../p5-interface-preflight/README.md) · [TDC II input and scope follow-up](../p4-tdcii-scale-followup/README.md)

[P5-TDCII.6 matrix freeze](../p5-tdcii-likelihood-matrix/README.md) records the registered initial learned fields, validation scans and solver thresholds.
