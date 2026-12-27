# Route B execution

[06.5a paired stratified development](../../../results/research/route-b/v193-step065a/README.md). [Freeze the protocol and roster](freeze-tdcii-v193-step065a.py), [run the disjoint center blocks](run-tdcii-v193-step065a-physical.py), [recompute registered moments, scores and precision](verify_tdcii_v193_step065a_moments.py) and [verify the final disposition](decide-tdcii-v193-step065a.py). The registered executor accepts development A and checks the protected stream ledger.

[06.4 grouped density and training](../../../results/research/route-b/v193-step064/README.md). [Freeze the inputs](freeze-tdcii-v193-step064.py), [test the full conditional complement](verify-tdcii-v193-step064-projection.py), [build the D bank](build-tdcii-v193-step064-bank.py) and [compile the physical training panel](build-tdcii-v193-step064-training.py). [Fit the matched arms](train-tdcii-v193-step064-grouped.py), [build physical derivative stencils](prepare-tdcii-v193-step064-derivatives.py), [replay the Gaussian derivatives](replay-tdcii-v193-step064-covariance-stencils.py) and [verify the trained scores](verify-tdcii-v193-step064-fixed-y.py). [Validate the archived handoff](verify-tdcii-v193-step064.py).

[Build the 06.3 source bank](build-tdcii-v193-step063-source-bank.py), [compute fourth cumulant bounds](run-tdcii-v193-step063-tensor.py), [measure fixed and nuisance-adjusted sound information](measure-tdcii-v193-step063-information.py) and [verify the panel](verify-tdcii-v193-step063.py). [Replay guide](../../../results/research/route-b/v193-step063/README.md).

[Build the 06.2 covariance bank](build-tdcii-v193-step062-bank.py), [run exact and radius-128 Gaussian solves](run-tdcii-v193-step062.py) and [verify the frozen comparison](verify-tdcii-v193-step062.py). [Results and replay](../../../results/research/route-b/v193-step062/README.md).

[Run 02.8](run-tdcii-v191-step028.py) generates the frozen development inputs, trains the matched arms and assesses the likelihood, costs and power. [Explicit moment replay](tdcii_budget_explicit.py) runs before assessment. [Independent verifier](verify-tdcii-v191-step028.py) replays the experiment archive. [Reproduction and findings](../../../results/research/route-b/v191-step028/README.md).

[Run 02.7](run-tdcii-v191-step027.py) to rebuild the paired development observations and check fixed-y differences, amplitude caps and fourth- and sixth-order projections. [Summarize the layers](summarize-tdcii-v191-step027.py) and [verify the archive](verify-tdcii-v191-step027.py). [Reproduction and admission](../../../results/research/route-b/v191-step027/README.md).

[audit-tdcii-p66-lc3.py](audit-tdcii-p66-lc3.py) generates independent projected G/P cohorts and evaluates frozen-model directional stencils. [verify-tdcii-p66-lc3.py](verify-tdcii-p66-lc3.py) locks confirmation counts from pilot variances and independently recomputes the LC3 density and score verdicts. [LC3 protocol and replay](../../../results/research/route-b/p66-tdcii-lc3/protocol.md).

[audit-tdcii-p66-lc2.py](audit-tdcii-p66-lc2.py) builds the finite-window G oracle and computes same-coordinate marginals of the full frozen B-linear flow. [verify-tdcii-p66-lc2.py](verify-tdcii-p66-lc2.py) independently evaluates the stored Gaussian densities, learning gates and artifact hashes. [LC2 protocol, results and replay](../../../results/research/route-b/p66-tdcii-lc2/README.md).

[run-tdcii-p66-truth-grid.sh](run-tdcii-p66-truth-grid.sh) executes the frozen, chain-independent same-observation diagnostic. [scan-tdcii-p66-truth-grid.py](scan-tdcii-p66-truth-grid.py) registers and evaluates the grids, [verify-tdcii-p66-truth-grid.py](verify-tdcii-p66-truth-grid.py) independently audits their coordinates, data identities and numerical gates, and [plot-tdcii-p66-truth-grid.py](plot-tdcii-p66-truth-grid.py) renders strict-solver likelihood differences with LaTeX. [Protocol and results](../../../results/research/route-b/p66-tdcii-truth-grid/README.md). These commands do not start a sampler or retrain weights.

[plot-tdcii-p66-dual-axis.py](plot-tdcii-p66-dual-axis.py) reuses saved PF grids and accepted A-matched MCMC states for four same-observation, ten-parameter dual-axis figures. [verify-tdcii-p66-dual-axis.py](verify-tdcii-p66-dual-axis.py) independently checks normalization, grid values, common axes and artifact hashes. [Plots and interpretation](../../../results/research/route-b/p66-tdcii-truth-grid/dual-axis/README.md). These two commands are plotting/audit only; they do not evaluate likelihoods or start sampling.

[plot-tdcii-p66-dual-axis-20bin.py](plot-tdcii-p66-dual-axis-20bin.py) adds a 20-bin presentation version while retaining every axis limit and the original 80-bin artifacts. [verify-tdcii-p66-dual-axis-20bin.py](verify-tdcii-p66-dual-axis-20bin.py) checks the full-chain recount, 80-to-20 aggregation, unchanged PF curves and axes. [20-bin plots](../../../results/research/route-b/p66-tdcii-truth-grid/dual-axis-20bin/README.md).

[freeze-tdcii-p3-handoff.py](freeze-tdcii-p3-handoff.py) verifies the active TDC II A-matched reference, fixed affine transforms and independent low-noise controls. [Replay command and evidence](../../../results/research/route-b/p3-tdcii-handoff/README.md)

[verify-tdcii-p4-interface.py](verify-tdcii-p4-interface.py) verifies the shared TDC II reference through inference and DSM entry points. [Replay command and evidence](../../../results/research/route-b/p4-tdcii-interface/README.md)

[freeze-tdcii-p4-analytic-controls.py](freeze-tdcii-p4-analytic-controls.py) builds the frozen TDC II candidate registry, Gaussian oracles and same-coordinate probe comparison. [Replay and evidence](../../../results/research/route-b/p4-tdcii-analytic-controls/README.md)

[verify-tdcii-p4-vp-reference.py](verify-tdcii-p4-vp-reference.py) validates the VP schedule, analytic moments, score, divergence and likelihood through the TDC II adapters. [Validation and replay](../../../results/research/route-b/p4-tdcii-vp-reference/README.md)

[verify-tdcii-p4-residual-score.py](verify-tdcii-p4-residual-score.py) verifies the residual and total fields through the frozen TDC II reference, with independent divergence calculations and failure checks. [Validation and replay](../../../results/research/route-b/p4-tdcii-residual-score/README.md)

[verify-tdcii-p4-probability-flow.py](verify-tdcii-p4-probability-flow.py) validates normalization, known Gaussian densities and the actual likelihood entry point. [Verification and replay](../../../results/research/route-b/p4-tdcii-probability-flow/README.md)

[verify-tdcii-p4-error-budget.py](verify-tdcii-p4-error-budget.py) separates endpoint errors and audits solver settings on the full TDC II pair registry. [Results and replay](../../../results/research/route-b/p4-tdcii-error-budget/README.md)

[benchmark-tdcii-p4-scale.py](benchmark-tdcii-p4-scale.py) pairs an official-window FFT audit with isolated CPU timing and solver precision checks. [Results and replay](../../../results/research/route-b/p4-tdcii-scale-benchmark/README.md)

[audit-tdcii-p4-scale.py](audit-tdcii-p4-scale.py) extends the P4.6 benchmark with an independent full-parameter draw, published XYZ and a timing audit. [Results and replay](../../../results/research/route-b/p4-tdcii-scale-followup/README.md)

[build-tdcii-p4-b2-handoff.py](build-tdcii-p4-b2-handoff.py) verifies the P4 evidence and live interface replay, renders B2 and exports the TDC II P5 contract. [Evidence and replay](../../../results/research/route-b/p4-tdcii-b2-handoff/README.md)

[freeze-tdcii-p5-matrix.py](freeze-tdcii-p5-matrix.py) verifies the frozen learning controls against the Gaussian oracle and publishes the P5.1 matrix evidence. [Replay and output contract](../../../results/research/route-b/p5-tdcii-experiment-matrix/README.md)

[verify-tdcii-p5-affine.py](verify-tdcii-p5-affine.py) verifies the sparse affine model, exact trace, process restart and likelihood integration. [Evidence and replay](../../../results/research/route-b/p5-tdcii-affine/README.md)

[run-tdcii-p5-fresh-pair.py](run-tdcii-p5-fresh-pair.py) generates a new controlled G/P pair and verifies it through the Route B entry point. [Evidence and replay](../../../results/research/route-b/p5-tdcii-fresh-pair/README.md)

[run-tdcii-p5-cohort.py](run-tdcii-p5-cohort.py) generates each independent physical split and freezes fit inputs. [verify-tdcii-p5-cohort-replay.py](verify-tdcii-p5-cohort-replay.py) audits validation regeneration and a second freeze. [P5.4 evidence](../../../results/research/route-b/p5-tdcii-cohort/README.md)

[audit-tdcii-p5-cohort.py](audit-tdcii-p5-cohort.py) verifies all fit archive bindings, the sealed test commitment and a train-only whitening refit. [Audit evidence](../../../results/research/route-b/p5-tdcii-cohort-followup/README.md)

[train-tdcii-p5-known-answers.py](train-tdcii-p5-known-answers.py) runs the registered residual comparisons. [train-tdcii-p5-physical-smoke.py](train-tdcii-p5-physical-smoke.py) uses the frozen fit cohort. [summarize-tdcii-p5-learning.py](summarize-tdcii-p5-learning.py) checks replay and writes the selection evidence.

[audit-tdcii-p5-physical-ablation.py](audit-tdcii-p5-physical-ablation.py) replays the physical affine pilot and trains its matched nonlinear comparison. [Evidence](../../../results/research/route-b/p5-tdcii-learning-followup/README.md)

## Historical Sangria engineering commands

[verify-p3-8-handoff.py](verify-p3-8-handoff.py) validates the packed data, reference likelihood and locked pilot evidence. It writes test fixtures for P4 analytic density checks. [Verified handoff](../../../results/research/route-b/p3.8-handoff/README.md)

[verify-p4-1-analytic-controls.py](verify-p4-1-analytic-controls.py) replays P3.8, checks fixed Gaussian and affine controls, and records the registered physical candidates and pilot density regressions. [Replay command and evidence](../../../results/research/route-b/p4.1-analytic-controls/README.md)

[verify-p4-2-vp-reference.py](verify-p4-2-vp-reference.py) checks the VP marginal, normalized Gaussian score and divergence against independent calculations. [Replay command and evidence](../../../results/research/route-b/p4.2-vp-reference/README.md)

[verify-p4-3-residual-score.py](verify-p4-3-residual-score.py) replays P4.2 and checks the residual field and divergence against automatic differentiation. [Replay command and evidence](../../../results/research/route-b/p4.3-residual-score/README.md)

[verify-p4-4-probability-flow.py](verify-p4-4-probability-flow.py) checks probability-flow density and a normalized posterior grid against analytic controls. [Replay command and evidence](../../../results/research/route-b/p4.4-probability-flow/README.md)

[verify-p4-5-error-budget.py](verify-p4-5-error-budget.py) measures the endpoint, start-time and solver errors in sequence and checks the combined setting. [Replay command and evidence](../../../results/research/route-b/p4.5-error-budget/README.md)

[verify-p4-5-stress-audit.py](verify-p4-5-stress-audit.py) reruns the original P4.5 failures and checks all candidate-pair likelihood differences for each tested solver setting. [Replay command and evidence](../../../results/research/route-b/p4.5-stress-audit/README.md)

[benchmark-p4-6-pilot.py](benchmark-p4-6-pilot.py) measures isolated cold and steady likelihood evaluations for the four- and eight-day controls. [Replay command and evidence](../../../results/research/route-b/p4.6-pilot-timing/README.md)

[build-p4-7-b2-handoff.py](build-p4-7-b2-handoff.py) verifies P4 evidence, renders B2 and writes the P5 interface contract. [Replay command and evidence](../../../results/research/route-b/p4.7-b2-handoff/README.md)

[prepare-p5-observations.py](prepare-p5-observations.py) generates split-isolated paired pilot observations and fits the training-only affine transforms. [verify-p5-preflight.py](verify-p5-preflight.py) checks data replay, DSM inputs, analytic density, model export and recovery.

[freeze-tdcii-p5-likelihood-matrix.py](freeze-tdcii-p5-likelihood-matrix.py) authenticates the validation cohort and replays the [P5.6 acceptance matrix](../../../results/research/route-b/p5-tdcii-likelihood-matrix/README.md).

[verify-tdcii-p5-strict-ode.py](verify-tdcii-p5-strict-ode.py) performs the learned-field strict ODE qualification and writes per-candidate evidence.

The [P5.6 error separation evidence](../../../results/research/route-b/p5-tdcii-error-separation/README.md) links the fast ODE, known-answer learning and strict solver refinement commands.

The [P5.6 error follow-up](../../../results/research/route-b/p5-tdcii-error-followup/README.md) links the remaining-matrix ODE command and the structured known-answer repair driver.

The [P5.6 validation and timing report](../../../results/research/route-b/p5-tdcii-validation-timing/README.md) links the training, scoring and CPU/GPU benchmark commands.

The [P5.6 A800 timing evidence](../../../results/research/route-b/p5-tdcii-validation-timing/a800/README.md) links the staging, server and comparison drivers.

[close-tdcii-p5-validation.py](close-tdcii-p5-validation.py) requalifies the final EMA weights and verifies the physical same-basis linear control against the frozen validation runs.
