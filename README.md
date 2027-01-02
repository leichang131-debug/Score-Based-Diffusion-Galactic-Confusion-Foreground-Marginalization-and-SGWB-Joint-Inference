# Galactic Foreground and SGWB Joint Inference

Research on joint inference of the Galactic foreground, stochastic gravitational-wave background (SGWB), and instrument noise. The baseline is the full-covariance Taiji framework of Liang et al. The current two-day pilot compares Gaussian and score-based likelihoods on paired observations under the same ten-parameter model.

## Full-covariance reference baseline

The reference campaign reproduced Figure 8 of [Full-Covariance Bayesian Inference of Stochastic Gravitational-Wave Backgrounds with Time-Domain Simulations for Taiji-like Missions](https://arxiv.org/abs/2608.11276v2) using the [authors' code](https://github.com/Eric-Friedman-666/taiji-sgwb-time-domain/tree/e5ebd75639c3433717ff2cafe52e7f2f5a3f34bb). The paper and source have been reviewed. The complete upstream source is tracked in [`external/taiji-sgwb-time-domain/`](external/taiji-sgwb-time-domain/README.md). See the [local environment setup and checks](environments/taiji-sgwb-time-domain/README.md). The [archived Figure 8 replay](results/taiji-sgwb-time-domain/reference-replay/README.md) is complete. All three [formal ten-parameter fits and timing records](results/taiji-sgwb-time-domain/formal-sampling/README.md) are archived. Matched null runs remain pending.

The model combines two instrument-noise amplitudes, four effective Galactic double white dwarf foreground parameters, two astrophysical SGWB parameters, and two phase-transition sound-wave parameters. It uses complex XYZ spectral covariance and Bilby/Dynesty nested sampling.

| Configuration | Ten-parameter posterior | Eight-parameter no-sound-wave fit |
| --- | --- | --- |
| Static equal-arm frequency domain | `fit_079` | `fit_078` |
| Equal-arm time domain | `fit_081` | `fit_080` |
| Unequal-arm time domain | `fit_083` | `fit_082` |

The three full fits supply the joint posteriors. Each matched null fit supplies the reference evidence for the corresponding Bayes factor. The [baseline plan](docs/research-plan/full-covariance-baseline.md) defines the acceptance criteria. The [reproduction index](docs/reproduction/taiji-sgwb-time-domain/README.md) tracks progress.

## Active research program

**Read the [v1.9.6.1 errata and calibration supplement](docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.1.pdf) alongside v1.9.6.** Pages 2–10 separate moment limits from training failures and specify the proposed round 6 comparisons. The [corrected tail report](results/research/route-b/v196-first-parallel/tail/README.md) gives a 4.2661% joint count probability at ICC 0.01 and 58.1086% at ICC 0.001 for 1,058 centers × 512 repeats per stratum under the G reference assumptions. Physical power and the full 48 CPU-hour budget remain open. Pages 13–18 give the solver checks and conditional schedule.

[Supplement source](docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.1.tex) · [Evidence register](docs/research-plan/route-ab/v1.9.6.1-evidence.md) · [Replay and checks](docs/research-plan/route-ab/v1.9.6.1-audit/README.md) · [Release checks](docs/research-plan/route-ab/v1.9.6.1-verification.json)

The [Route A/B implementation plan v1.9.6](docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.pdf) asks how much score learning adds after accounting for finite-window covariance. The controlled TDC II study compares methods on identical observations, priors and preprocessing. Each of the three planned detector configurations requires its own validation.

**Current work in 06.5a.** The [A800 numerical handoff](results/research/route-b/v195-step065a-a800-handoff/README.md) covers all 52 centers, 312 directional endpoints and 1,248 model endpoints under the v1.9.5 budgets. The three original failures and the historical source-bank SHA-256 rejection remain recorded. The [v1.9.5 parallel batch](results/research/route-b/v195-first-parallel/README.md) contains the cache, FP64 and tail-cost engineering results. The [D2 round 4 screen](results/research/route-b/v194-step065a-d2-round4/README.md) and round 5 both failed. Only the numerical handoff qualifies toward the four D3 prerequisites. Development B and confirmations A and B stay sealed. The original LC5.9 and P6.6.6 chains are paused.

**D2 round 8.** The [six-arm evidence and C6.2a replay](results/research/route-b/v1961-d2-round8/README.md) cover 12,960 synthetic development updates and five open cache nodes. Both fit-initialized candidates passed the original effect and noninferiority gates. The confirmation-power gate withheld selection, and D3 remains closed. The five-node whitening and original-matrix residual checks passed. Historical C6.2a identity and curvature remain open.

**Independent D2 variance pilot.** The [three-arm pilot and C6.2a full replay](results/research/route-b/v1961-d2-variance-pilot/README.md) cover 800 fresh synthetic units and the 30-node current-bank panel. The initializer passed development gates. All preregistered confirmation designs fell short of 80% planning power. Synthetic confirmation and D3 remain closed, and the historical curvature failure remains recorded.

**January 4–7 execution window.** The [frozen development receipts](results/research/route-b/v1961-jan04-07/README.md) cover the 45-cell D2 initializer repair, development-only D3 axis and isolation checks, the C6.2a current-library reference, and the E1 cost replay. D2 reduced overcorrection in both weak layers. Sparse-layer undershoot and exact-zero protection still fail the original gates. Confirmation sizing, D3 fitting, and E2 remain closed.

**D2 sparse and exact-null initializer recheck.** The [new fixed-grid development comparison](results/research/route-b/v1961-d2-initializer-recheck/README.md) uses the two frozen sparse gains and a shared fit-only exact-null initializer. Both weak-layer effects and the original noninferiority and unit guards passed. The original uniform grid missed the power gate. The preregistered stratified design signs 2,336 units for sizing only, with worst-scenario power of 85.24%. Independent confirmation remains sealed.

**D2 independent synthetic confirmation.** The [registered confirmation](results/research/route-b/v1961-d2-independent-confirmation/README.md) uses the frozen 2,336-unit alternative allocation and three fixed arms. Both weak-layer effects, the pooled lower bound, all original noninferiority limits and the unit guards passed. The confirmation supplies the independent synthetic prerequisite for D3.

**D3 physical admission passed.** The [new three-role cohort](results/research/route-b/v1961-d3-admission/README.md) covers 39 centers and 624 G/P pairs. Independent role isolation and all 9,984 same-chart axis endpoints passed the original limits. The [four-gate decision](results/research/route-b/v1961-d3-admission/closeout.json) qualified physical fitting on the frozen two-day chart.

**D3 fixed-basis physical fit.** The [two-seed amplitude experiment](results/research/route-b/v1961-d3-physical-fit/README.md) passed the frozen selection and independent development retest gates. The feasible fixed-axis bound still leaves roughly half of the attainable mean fourth-tensor improvement on retest. The [closeout](results/research/route-b/v1961-d3-physical-fit/closeout.json) defers D4 rotation while the amplitude fit remains materially short of that bound.

**D3 fixed-basis follow-up.** The [new development protocol and replay instructions](results/research/route-b/v1961-d3-followup/README.md) cover 48 centers and 768 G/P pairs. Joint tensor and signed weak-axis feasibility passed all 48 centers. The five-arm, two-seed comparison finished, and no new candidate passed selection or qualified on the independent development retest. The [closeout](results/research/route-b/v1961-d3-followup/closeout.json) keeps D4 closed.

**D3 feasible-mass supervision.** The [five-arm comparison](results/research/route-b/v1961-d3-teacher/README.md) kept two fixed sets of 128 axes and a width-16 head. Thirty-two opened fit and selection centers passed independent numerical and joint feasibility checks. The mass-only arm passed the original pooled gates in both seeds, but no new arm passed every focal stratum. The [closeout](results/research/route-b/v1961-d3-teacher/closeout.json) records the empty selection lock, sealed independent retest, and D4 hold.

**D3 coverage and sign-budget replay.** The [six-arm experiment](results/research/route-b/v1961-d3-coverage/README.md) retained the width-16 head and two sets of 128 axes. Both fitting layouts and the common selection panel passed numerical certification on 66 centers. The targeted split-budget arm passed the pooled gates in both seeds, but each focal layer still had a signed weak-axis noninferiority failure. The [closeout](results/research/route-b/v1961-d3-coverage/closeout.json) records the empty selection lock and D4 hold.

**Next decisions.** Sections 112–133 separate model capacity from optimization, price the full tail experiment, and qualify the Gaussian and learned densities before scaling. Each old seed reduced directional error while increasing full fourth-tensor error at 12 of 52 centers. The [conditional schedule](docs/research-plan/route-ab/v1.9.6-audit/schedule.html) targets a February 2027 manuscript. The 90-day sample size and sustained throughput remain open.

**First v1.9.6 execution batch.** The [protocol and receipts](results/research/route-b/v196-first-parallel/README.md) cover the fixed-basis checks, D2 round 5, the same-chart C6 cache and the tail cost review. Round 5 produced no eligible candidate. D3 requires synthetic confirmation and signed evidence for the declared physical fit and retest domains.

[v1.9.6 LaTeX source](docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.tex) · [Evidence register](docs/research-plan/route-ab/v1.9.6-evidence.md) · [Diagnostic replay](docs/research-plan/route-ab/v1.9.6-audit/README.md) · [Build verification](docs/research-plan/route-ab/v1.9.6-verification.json) · [Plan history](docs/research-plan/route-ab/README.md)

**Earlier item 05 and 06 checks.** The [two independent sampling confirmations](results/research/route-b/v191-step05-acc-confirmations/decision.json) passed all four quartets and 76 comparisons for the same G/P pair at 60 real coordinates. The [06.0.1 direct-chain comparison](results/research/route-b/v193-step0601/decision.json) and [06.0.2 coherent foreground checks](results/research/route-b/v193-step0602/README.md) passed. The latter covers 218,547 sources at 4,740 real coordinates in the two-day equal-arm reference. The [06.0.3 matrix-free stationary covariance](results/research/route-b/v193-step0603/README.md) passed the two-day dense reference and adjoint checks. The [06.0.4 fixed-window prewhitening](results/research/route-b/v193-step0604/README.md) passed density conservation on the two-day observation and the matched compression diagnostic. The [06.0.5 full-rank Gaussian tree](results/research/route-b/v193-step0605/README.md) passed the 26-point paired error budget on the two-day observations. The [06.0.6 shared-solve and normalized-ratio checks](results/research/route-b/v193-step0606/README.md) passed both frozen 60-coordinate weights and the two-day 4,740-coordinate Gaussian interface. The [06.0.7 fixed-target delayed-acceptance audit](results/research/route-b/v193-step0607/README.md) completed the analytic, restart and same-observation comparisons. Both observation laws agreed with direct MH and improved the minimum tail ESS per hour, qualifying delayed acceptance for the frozen 60-coordinate B1. The evaluated fast approximations still require qualification. The [06.0.8 A800 resource audit](results/research/route-b/v193-step0608/README.md) qualified the two-day 60-coordinate D/B targets for 06.1 engineering and verified all 30 step-137 recoveries. The seven 2–90 day tiers have CPU stationary-operator timings.

The [06.0 handoff](results/research/route-b/v193-step060-handoff/README.md) preserves the full-band D numerical pass and runtime overrun. The [06.1 data closure](results/research/route-b/v193-step061/README.md) passed all fourteen windows and the joint 395-bin two-day equal-arm control. The [06.2 solver audit](results/research/route-b/v193-step062/README.md) qualifies the exact dense Gaussian for 06.3 engineering in fourteen frozen windows. The 395-bin radius-128 solve exceeds the far-pair and scaled-curvature limits. The [06.3 capacity and sound-information study](results/research/route-b/v193-step063/README.md) qualifies grouped, normalized model development in 06.4. Full-band physical fourth cumulants exceed the old single-active-axis B and E capacity. The [06.4 grouped density comparison](results/research/route-b/v193-step064/README.md) passed the development gate at 60, 192 and 4,740 real coordinates and qualifies both frozen seeds for 06.5 independent screening with E_group and the same-structure no-DSM control.

**Earlier screens.** The initial physical source and covariance checks passed, but both learned models missed the fourth-cumulant criterion. The [02.8 nonorthogonal redo](results/research/route-b/v191-step028-redo/README.md) repaired the full-tensor gap at rank 64. The [independent risk pilot](results/research/route-b/v191-step028-risk-calibration/README.md) then nominated the design for development B.

The [02.8 independent development B](results/research/route-b/v191-step028-risk-development-b/README.md) completed the preregistered physical-risk calibration. It issued the 512×32 and 64×16 formal 02.9 sample-size lock. At that handoff, the formal cohorts were still sealed.

The [formal 02.9 independent screen](results/research/route-b/v191-step029-formal/README.md) passed. The [02.10 handoff audit](results/research/route-b/v191-step0210-handoff/README.md) reproduced all formal gates. The [pressure supplement](results/research/route-b/v191-step0210-pressure/README.md) passed. The [independent item 03 extrapolation check](results/research/route-b/v191-step03-extrapolation/README.md) passed. The [Item 04 independent confirmation](results/research/route-b/v191-step04-confirmation/README.md) passed. Item 05 pilot and formal evidence are indexed below.

**Two-day equal-arm study.** Both data layouts use the same ten parameters. The full input retains 395 bins per day (4,740 real coordinates). LC5.9 uses five bins per day (60 real coordinates). The [Gaussian (G) retry and original discrete-source (P) pilot](results/research/route-b/p66-tdcii-lc59-g-retry/README.md) passed short-chain and restart checks. Those legacy pilots have separate targets and receipts. The [dense Gaussian reference](results/research/route-b/p66-tdcii-lc54/README.md) passed on both grids. Full-band transfer of the learned model and improvement over that reference remain open.

| Workstream | Scope | Configuration and evidence |
| --- | --- | --- |
| Shared | Coherent DWD simulation, the original ten-parameter contract, complex XYZ preprocessing and validation | [Configuration](configs/research/shared/README.md) · [Evidence](results/research/shared/README.md) |
| Route A | Original and covariance-matched Gaussian likelihoods on the new simulated observations | [Configuration](configs/research/route-a/README.md) · [Evidence](results/research/route-a/README.md) |
| Route B | Conditional residual score training, probability-flow likelihood and corrected posterior sampling | [Configuration](configs/research/route-b/README.md) · [Evidence](results/research/route-b/README.md) |
| Paired comparison | Posterior recovery, injection calibration, component spectra and compute cost | [Evidence index](results/research/comparison/README.md) |

**TDC II foundations (P2–P4).** [P2.8 has frozen the two-day equal-arm handoff](results/research/route-a/p2-tdcii-handoff/README.md), and [P3-TDCII.1 has frozen the experiment matrix and local parameter domain](results/research/route-a/p3-tdcii-experiment-matrix/README.md). [P3-TDCII.2 passed A-original short sampling and checkpoint recovery](results/research/route-a/p3-tdcii-sampling-smoke/README.md) for the controlled G/P pair. The [P3-TDCII.3 cache and matched likelihood](results/research/route-a/p3-tdcii-matched/README.md) provide a parameter-dependent block covariance for E3 and E4. The [P3-TDCII.4 finite-window reference](results/research/route-a/p3-tdcii-correlated/README.md) validates three same-coordinate modes for E5 and E6. [P3-TDCII.5](results/research/route-a/p3-tdcii-higher-order/README.md) records fourth-moment convergence, measured sensitivity and the official release diagnostics. [P3-TDCII.6](results/research/route-a/p3-tdcii-diagnostic-fits/README.md) records the six diagnostic fits, solver checks and independent injection comparisons. [P3-TDCII.7](results/research/route-a/p3-tdcii-figures/README.md) provides the A1–A5 pilot figures and their acceptance report. [P3-TDCII.8](results/research/route-b/p3-tdcii-handoff/README.md) freezes the normalized A-matched Gaussian reference and its verified Route B adapter for the two-day equal-arm TDC II pilot. The [P4-TDCII interface preflight](results/research/route-b/p4-tdcii-interface/README.md) connects that stable reference to inference and DSM and verifies both entry points. [P4-TDCII.1](results/research/route-b/p4-tdcii-analytic-controls/README.md) freezes the TDC II validation matrix and known Gaussian answers. [P4-TDCII.2](results/research/route-b/p4-tdcii-vp-reference/README.md) validates the analytic VP reference through the inference and DSM interfaces. [P4-TDCII.3](results/research/route-b/p4-tdcii-residual-score/README.md) verifies the residual score interface and divergence on Gaussian and nonlinear controls. [P4-TDCII.4](results/research/route-b/p4-tdcii-probability-flow/README.md) validates the normalized probability-flow likelihood through the TDC II inference entry point. [P4-TDCII.5](results/research/route-b/p4-tdcii-error-budget/README.md) audits the full candidate-pair error budget and selects a fast analytic control solver. [P4-TDCII.6](results/research/route-b/p4-tdcii-scale-benchmark/README.md) benchmarks analytic likelihood scaling across the two-day controlled input and longer synthetic window controls. [P4-TDCII.7](results/research/route-b/p4-tdcii-b2-handoff/README.md) publishes B2, the analytic acceptance record and the P5 engineering handoff.

**Historical Sangria engineering evidence.** Route A passed P3 on the earlier equal-arm pilot using `fit_081`. The [P3.8 handoff](results/research/route-b/p3.8-handoff/README.md) freezes the A-matched reference for Route B. The [P4.1 analytic controls](results/research/route-b/p4.1-analytic-controls/README.md), [P4.2 VP Gaussian reference](results/research/route-b/p4.2-vp-reference/README.md), [P4.3 residual score and divergence](results/research/route-b/p4.3-residual-score/README.md), [P4.4 probability-flow likelihood](results/research/route-b/p4.4-probability-flow/README.md), [P4.5 error budget](results/research/route-b/p4.5-error-budget/README.md) and [P4.6 pilot timing](results/research/route-b/p4.6-pilot-timing/README.md) are verified. The [P4 acceptance and B2 figure](results/research/route-b/p4.7-b2-handoff/README.md) complete the analytic and CPU pilot stage. The [P5 handoff](results/research/route-b/p4.7-b2-handoff/P5-interface.md) records the independent-data and learned-model gates. The [P5 interface preflight](results/research/route-b/p5-interface-preflight/README.md) verifies the data, affine scaling, model export, likelihood and restart interfaces. [Research execution](scripts/research/README.md) lists the reproducible checks.

## Repository layout

| Location | Purpose |
| --- | --- |
| [`external/`](external/README.md) | Pinned upstream source and attribution |
| [`environments/`](environments/README.md) | Independent component environments |
| [`configs/`](configs/README.md) | Experiment definitions and execution settings |
| [`scripts/`](scripts/README.md) | Project-owned reproduction and cluster tools |
| [`src/`](src/README.md) | Project-owned research implementation |
| [`docs/`](docs/research-plan/README.md) | Research plans, methods, references, and reproduction reports |
| [`data/`](data/README.md) | Dataset and cache documentation |
| [`results/`](results/README.md) | Curated figures, summaries, and artifact records |
| [`notebooks/`](notebooks/README.md), [`tests/`](tests/README.md), [`runs/`](runs/README.md) | Notebooks, validation, and local run storage |

Baseline-specific directories use `taiji-sgwb-time-domain`. The earlier Jiang TaijiSGWB study uses `taiji-sgwb`. See the [methodology](docs/methodology.md) and [roadmap](docs/roadmap.md) for the sequence from the current baseline to follow-up experiments.

## Prior reproduction work

| Component | Completed locally | Remaining limits and evidence |
| --- | --- | --- |
| Score-SDE | Original network: 200 updates, typed optimizer/EMA recovery and four finite EMA sampling calls | Previews remain saturated noise; 214k quality and standard image metrics are not reproduced. [Final report](docs/reproduction/score-sde/final-report.md) |
| Triangle-Simulator | All four in-scope tutorials executed at original default scales, with unchanged source/Markdown and local outputs | Tutorial 5 excluded by teacher guidance. [Tutorial index](notebooks/reproduction/triangle-simulator/README.md) |
| Triangle-GB | All five example notebooks executed with original defaults; Sangria and Fisher prerequisites prepared | Core verification: 22/28 pass, six retained failures; orbit-coverage and posterior-calibration limits remain. [Reports](docs/reproduction/triangle-gb/README.md) |
| TaijiSGWB | Original 2.8 data/orbit, both preprocessing entries, response cache, both likelihood interfaces, template recovery and full 5200-transition template schedule | Six formal plots re-render exactly; convergence unconfirmed (2/14 diagnostic flags pass). EQ/RJ sampling and full-paper reproduction remain incomplete. [Current status](docs/reproduction/taiji-sgwb/status-and-cluster-handoff.md) |

Score-SDE (including its nested original source), Triangle-Simulator, Triangle-GB and Triangle-BBH retain pinned submodules. TaijiSGWB is an unmodified 19-file fixed source snapshot at `4afaad4044b08721e7f1ce29cba3b0d912636dce`, included directly in ordinary clones; [its source lock](configs/upstream/taiji-sgwb.json) records the upstream tree and file hashes. See [source integration](external/README.md) and [the reproduction roadmap](docs/reproduction/README.md).

Jiang and Huang's [TaijiSGWB study](https://arxiv.org/abs/2601.00169) remains a reference for spectral reconstruction. Earlier [Route B and research plans](docs/research-plan/README.md) record the motivation for learned likelihood correction. The Liang baseline has its own [A800 acceptance and timing evidence](results/research/shared/p1.8-acceptance/README.md).

## Reproducibility

Track source revisions, inputs, effective settings, sampling seeds, run diagnostics, and artifact hashes. Put large data, response caches, sampler states, and posterior archives on research storage. Keep figures, compact summaries, and artifact inventories under `results/`.

## License and attribution

Project-owned material is distributed under the [MIT License](LICENSE). Referenced or later incorporated third-party code retains its original license and attribution; the root MIT license does not relicense it.

Maintained by [leichang131-debug](https://github.com/leichang131-debug). See [CONTRIBUTING.md](CONTRIBUTING.md) for collaboration and reporting conventions.

## Item 05 history in execution order

The decisions below apply at each recorded checkpoint. The last entry gives the current decision.

[Item 05 pilot and exact restart](results/research/route-b/v191-step05-short/README.md) is archived. The [first formal budget](results/research/route-b/v191-step05-formal/README.md) is archived. Confirmation remains sealed.

[Item 05 tail-aware retry](results/research/route-b/v191-step05-retry/README.md) passed development, pilot and exact restart. The new formal budget can be registered with a fresh production stream.

[Item 05 formal retry](results/research/route-b/v191-step05-formal-retry/README.md) passed P. G is eligible for the original extension after missing the ACC tail ESS gate. Both confirmation streams remain sealed.

[Item 05 G continuation](results/research/route-b/v191-step05-formal-retry-extension/README.md) passed the original gates and preserves the passing P result. The pair is eligible for confirmation registration.

[Item 05 independent confirmations](results/research/route-b/v191-step05-confirmations/README.md) are complete. The second G batch missed the formal mixing gates and the second P batch missed the ACC lower-quantile precision cap. Item 06 remains closed.

[Item 05 ACC-aware proposal redevelopment](results/research/route-b/v191-step05-acc-retry/README.md) passed both independent development replicas per law, the original short gates and exact restart. A fresh formal run can be registered.

[Item 05 ACC-aware formal budget](results/research/route-b/v191-step05-acc-formal/README.md) passed both laws and the ACC diagnostics. Two fresh confirmations are eligible for registration.

[Item 05 ACC-aware independent confirmations](results/research/route-b/v191-step05-acc-confirmations/README.md) passed all four chain groups and all 76 batch comparisons. Item 06 is eligible for the first frequency expansion. The original confirmation results remain archived.
