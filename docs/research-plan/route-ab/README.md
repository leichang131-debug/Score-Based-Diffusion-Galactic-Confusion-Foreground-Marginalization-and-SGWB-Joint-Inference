# Route A and Route B implementation plan

**Start with the [v1.9.6.1 errata and calibration supplement](route-ab-implementation-plan-v1.9.6.1.pdf).** Page 2 maps the parallel tasks. Pages 3–6 examine joint moment limits, pages 7–10 set out the next synthetic screen and the D3 decision, and pages 11–12 correct the ICC scenarios. Pages 13–18 cover C6, independent checks, the three configurations and resource planning. See the [current handoff](../../../results/research/route-b/v196-first-parallel/closeout.json).

[Supplement source](route-ab-implementation-plan-v1.9.6.1.tex) · [Evidence register](v1.9.6.1-evidence.md) · [Replay and checks](v1.9.6.1-audit/README.md) · [Release checks](v1.9.6.1-verification.json)

**[v1.9.6 main plan](route-ab-implementation-plan-v1.9.6.pdf).** Read the summary and printed pages 142–163 together with this supplement. Earlier sections preserve the physical model, full ten-parameter scope, statistical gates and historical snapshots. The [52-center numerical handoff](../../../results/research/route-b/v195-step065a-a800-handoff/README.md) applies to the [rebuilt reference](../../../results/research/route-b/v193-step065a-development-reference/README.md). The original three failed centers and [source-bank SHA-256 rejection](../../../results/research/route-b/v193-step065a-numerical-repair/input-rejection.json) remain recorded.

[Editable LaTeX](route-ab-implementation-plan-v1.9.6.tex) · [Evidence](v1.9.6-evidence.md) · [Diagnostic replay](v1.9.6-audit/README.md) · [Offline calculator](v1.9.6-audit/schedule.html) · [Verification](v1.9.6-verification.json)

## Decisions after the numerical handoff

| Sections | Next work | Evidence needed to proceed |
| --- | --- | --- |
| 112–114 | Audit 13 strata and schedule the four parallel efforts alongside manuscript writing. | Keep the [initial screen](../../../results/research/route-b/v193-step065a/README.md) and [D2 round 5 failures](../../../results/research/route-b/v196-first-parallel/d2-round5/README.md). The assigned dates are checkpoints. |
| 115–118 | Test whether fixed axes permit the required moment improvements. Separate weak-axis loss, gradient and initialization effects. | D3 requires independent synthetic confirmation, signed numerical checks, 256 physical labels with joint bounds and disjoint data registration. Revalidate any change of basis or density. |
| 119–121 | Validate streaming tail ranks, price all 48 CPU-hours and specify statistical power. | Development B, confirmation A and confirmation B require separate authorization in that order. The [corrected cost report](../../../results/research/route-b/v196-first-parallel/tail/README.md) still lacks a full physical cost bound. |
| 122–126 | Address the [remaining algebra and curvature failures](../../../results/research/route-b/v196-first-parallel/cache/README.md). Test assembly, determinant, coordinates and amortized sampling. | Same-domain full D and both B targets must meet original accuracy, mixing, restart and resource limits before replacement. |
| 127–130 | Confirm two-day full-band chains, test independent gains, then qualify successive durations, bandwidths and configurations. | Separate receipts for each domain. Compare methods on the same observation within each configuration. |
| 131–133 | Compare measured capacity with the 18 February 2027 data lock and 27 February manuscript targets. | Preserve all controls, two full ten-parameter three-configuration corner plots, independent coverage, power and failure reporting. |

Development B and confirmations A and B stay sealed. Original LC5.9 production and P6.6.6 long chains stay paused. This edition issues no physical sample size, fitted model or sampling approval.

## Research sequence

[Item 05](../../../results/research/route-b/v191-step05-acc-confirmations/README.md) passed four quartets and 76 comparisons on one fixed G/P pair at 60 real coordinates.

| Item | Work and decision |
| --- | --- |
| 06.0.1–06.0.2 | Freeze the computational protocol. Track each binary's source ID and phase across daily transforms and overlapping frequency bands. |
| 06.0.3–06.0.5 | Check the stationary FFT operator and invertible window prewhitening. Compare a frequency-first hierarchical solver against the dense Gaussian D, including the determinant, likelihood differences and derivatives. |
| 06.0.6–06.0.8 | Reuse D solves for normalized B projections. Test delayed acceptance against a fixed target and measure end-to-end cost on the A800. |
| 06.1–06.4 | Validate overlapping frequency supports, the dense Gaussian reference, fourth-order capacity and normalized grouped densities. |
| 06.5a–06.6 | Complete the stratified moment checks, then confirm the likelihood in 06.5b before posterior sampling and independent confirmations in 06.6. |
| 07 | Test unseen injections with the full Gaussian, linear, explicit and no-DSM controls. Separate score attribution from covariance improvements. |
| 08 | Qualify longer windows and the 90-day candidate. Run equal-arm TD, static equal-arm FD and unequal-arm TD in sequence. Keep both full ten-parameter corner plots in the paper body. |

**v1.9.1 evidence.** The [rank-64 redevelopment](../../../results/research/route-b/v191-step028-redo/README.md) addressed the original eight-axis failures. [Formal 02.9](../../../results/research/route-b/v191-step029-formal/README.md), [the pressure supplement](../../../results/research/route-b/v191-step0210-pressure/README.md), [extrapolation](../../../results/research/route-b/v191-step03-extrapolation/README.md) and [independent likelihood confirmation](../../../results/research/route-b/v191-step04-confirmation/README.md) passed in the registered projected domain.

**Historical v1.9 item 02.** The [independent 64-center comparison](../../../results/research/route-b/v19-step02/README.md) verifies the source sum and covariance. Both frozen learned seeds missed the diagonal fourth-cumulant gate. Those two original candidates were ineligible for item 03.

**v1.9 item 01 passed.** The [acceptance packet](../../../results/research/route-b/v19-step01/README.md) records the frozen source phase contract and the verified 4,740-to-60 projection.

The ten-parameter TDC II study asks whether score learning improves inference beyond a Gaussian with the same full second moments. It retains separate tests for the three detector configurations, time-varying instrument noise and the official data products.

| Scope | Evidence and next decision |
| --- | --- |
| Two days, 395 bins/day, 4,740 real coordinates | [LC5.1–3](../../../results/research/route-b/p66-tdcii-lc5/README.md) corrected the historical projection convention. The [LC5.4 dense Gaussian](../../../results/research/route-b/p66-tdcii-lc54/README.md) passed. The tested fast approximations missed at least one full-grid criterion. Validate each wider band and the learned density separately. |
| Two days, five bins/day, 60 real coordinates | [LC5.5 joint labels](../../../results/research/route-b/p66-tdcii-lc55/README.md) and [LC5.6 learning curves](../../../results/research/route-b/p66-tdcii-lc56/README.md) preceded the [eight-arm screen](../../../results/research/route-b/p66-tdcii-lc57/README.md). All eight missed the primary bound. The later [λ = 0.50 candidate](../../../results/research/route-b/p66-tdcii-lc57-shrink/README.md) passed noninferiority. Superiority over the dense Gaussian remains unproven. |
| Projected confirmation | [LC3](../../../results/research/route-b/p66-tdcii-lc58-lc3/README.md) passed 46 of 48 directional tests. An [independent repeat](../../../results/research/route-b/p66-tdcii-lc58-lc3-precision/README.md) resolved the two precision misses. The [LC4 grids](../../../results/research/route-b/p66-tdcii-lc58-lc4/README.md) use both receipts. |
| Sampling | The [G retry and original P pilot](../../../results/research/route-b/p66-tdcii-lc59-g-retry/README.md) passed short-chain and restart checks. The replacement item 05 target has separate receipts. Keep the [original P6.6.6 results](../../../results/research/route-b/p66-tdcii-first-fit/slot-outcomes.json) separate. Those chains remain paused. |

[06.4 grouped normalization and double-seed comparison](../../../results/research/route-b/v193-step064/README.md) passed the development gate. The 06.5a comparison retains both seeds, the grouped explicit control and the same-structure no-DSM control. The 4,740-coordinate resource overrun and the updated candidate’s pressure-layer residuals remain open.

## Versions

- [v1.9.6.1 errata and calibration supplement](route-ab-implementation-plan-v1.9.6.1.pdf) · [Supplement source](route-ab-implementation-plan-v1.9.6.1.tex) · [Evidence register](v1.9.6.1-evidence.md) · [Replay and checks](v1.9.6.1-audit/README.md) · [Release checks](v1.9.6.1-verification.json)
- [v1.9.6 model calibration, long-window computation and delivery (PDF)](route-ab-implementation-plan-v1.9.6.pdf) · [Source](route-ab-implementation-plan-v1.9.6.tex) · [Evidence](v1.9.6-evidence.md) · [Replay](v1.9.6-audit/README.md) · [Verification](v1.9.6-verification.json)
- [v1.9.5 full scientific scope, acceleration and production (PDF)](route-ab-implementation-plan-v1.9.5.pdf) · [Source](route-ab-implementation-plan-v1.9.5.tex) · [Evidence](v1.9.5-evidence.md) · [Replay](v1.9.5-audit/README.md) · [Verification](v1.9.5-verification.json)
- [v1.9.4 cumulative plan and 06.5a supplement (PDF)](route-ab-implementation-plan-v1.9.4.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.9.4.tex) · [Evidence register](v1.9.4-evidence.md) · [Diagnostic replay](v1.9.4-audit/README.md) · [Build verification](v1.9.4-verification.json)
- [v1.9.3 archived plan (PDF)](route-ab-implementation-plan-v1.9.3.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.9.3.tex) · [Evidence register](v1.9.3-evidence.md) · [Development replay](v1.9.3-audit/README.md) · [Build verification](v1.9.3-verification.json)
- [v1.9.2 archived plan (PDF)](route-ab-implementation-plan-v1.9.2.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.9.2.tex) · [Evidence register](v1.9.2-evidence.md) · [Development replay](v1.9.2-audit/README.md) · [Build verification](v1.9.2-verification.json)
- [v1.9.1 execution and acceptance plan (PDF)](route-ab-implementation-plan-v1.9.1.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.9.1.tex) · [Evidence register](v1.9.1-evidence.md) · [Audit replay](v1.9.1-audit/README.md) · [Build verification](v1.9.1-verification.json)
- [v1.9 historical plan (PDF)](route-ab-implementation-plan-v1.9.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.9.tex) · [Evidence register](v1.9-evidence.md) · [Audit replay](v1.9-audit/README.md) · [Build verification](v1.9-verification.json)
- [v1.8 historical plan (PDF)](route-ab-implementation-plan-v1.8.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.8.tex) · [Evidence and replay](v1.8-evidence.md) · [Build verification](v1.8-verification.json)
- [v1.7 historical plan (PDF)](route-ab-implementation-plan-v1.7.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.7.tex) · [Evidence register](v1.7-evidence.md) · [Build verification](v1.7-verification.json)
- [v1.6 historical plan (PDF)](route-ab-implementation-plan-v1.6.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.6.tex) · [Evidence and acceptance register](v1.6-evidence.md)
- [v1.5 historical plan (PDF)](route-ab-implementation-plan-v1.5.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.5.tex) · [Evidence and acceptance register](v1.5-evidence.md)
- [v1.4 historical plan (PDF)](route-ab-implementation-plan-v1.4.pdf) · [Historical LaTeX source](route-ab-implementation-plan-v1.4.tex) · [Historical register](v1.4-evidence.md)
- [v1.3 historical plan (PDF)](route-ab-implementation-plan-v1.3.pdf) · [Historical LaTeX source](route-ab-implementation-plan-v1.3.tex)
- [v1.2 historical plan (PDF)](route-ab-implementation-plan-v1.2.pdf) · [Historical LaTeX source](route-ab-implementation-plan-v1.2.tex)
- [v1.1 historical plan (PDF)](route-ab-implementation-plan-v1.1.pdf) · [Historical LaTeX source](route-ab-implementation-plan-v1.1.tex)

## Data migration and evidence

The [P6.1 frozen matrix and acceptance evidence](../../../results/research/route-b/p6-tdcii-matrix/README.md) register the two-day pilot, noise controls, posterior comparisons and data access protocol.

The [P2.8 handoff](../../../results/research/route-a/p2-tdcii-handoff/README.md) and [P3-TDCII.1 matrix](../../../results/research/route-a/p3-tdcii-experiment-matrix/README.md) fix the active two-day comparison and its local parameter domain. [P3-TDCII.2](../../../results/research/route-a/p3-tdcii-sampling-smoke/README.md) records the completed A-original smoke and restart check for E1 and E2. [P3-TDCII.3](../../../results/research/route-a/p3-tdcii-matched/README.md) records the rebuilt TDC II band cache and validated E3/E4 A-matched interface. [P3-TDCII.4](../../../results/research/route-a/p3-tdcii-correlated/README.md) validates the E5/E6 finite-window Gaussian comparison.

The [TDC II P1 acceptance and P2 handoff](../../../results/research/shared/p1-tdcii-acceptance/README.md) registers the equal-arm short pilot, unequal-arm response control and catalogue-selection checks.

| Area | Action under v1.9.6 |
| --- | --- |
| Data and catalogue | Retain the verified official `2.8_EQ` inputs, catalogue fields, short-window grid and response contract. Revalidate support and closure when extending the observation domain. See the [TDC II input verification and staging record](../../../results/research/shared/tdcii-training-inputs/README.md) and the [archived non-EQ 2.8 input check](../../../results/taiji-sgwb/data/README.md). |
| Route A | Reuse the [P3.8 frozen A-matched reference](../../../results/research/route-b/p3-tdcii-handoff/README.md) and the [A1–A5 pilot evidence](../../../results/research/route-a/p3-tdcii-figures/README.md). Compare the [finite-window reference](../../../results/research/route-a/p3-tdcii-correlated/README.md) with contiguous frequency blocks on new observations. |
| Route B | Start from the [TDC II analytic acceptance and P5 handoff](../../../results/research/route-b/p4-tdcii-b2-handoff/README.md). Use the [residual architecture audit](../../../results/research/route-b/residual-architecture-review/README.md) and [LC3 evidence](../../../results/research/route-b/p66-tdcii-lc3/README.md) to design matched linear and nonlinear comparisons with parameter-score supervision. |
| Release gate | The Sangria runs are archived engineering preflight evidence. The TDC II 64/16/16 cohort is frozen. The two-day P5.6 engineering closeout is archived. Freeze the model, solver and evaluation protocol before using the locked set. Physical posterior calibration is a P6/P7 deliverable. |

Sangria-based P1–P5 engineering evidence and the original Figure 8 reproduction remain archived. The [ten-parameter reference record](../../../results/research/shared/p1.2-ten-parameter-contract/README.md) documents the exact original injection. The controlled experiment retains that parameter definition. The official 2.8 and 2.9 products have their own injection and noise contracts.

[Official TDC II training release](https://zenodo.org/records/17538642) · [Official scripts](https://github.com/TriangleDataCenter/TDCII_Training_Sets)

## Rebuild and verify the supplement

Follow the [v1.9.6.1 instructions](v1.9.6.1-audit/README.md) to build the standalone supplement, check the two corrected reports and verify the original release fingerprints.

## Rebuild the main PDF

From the repository root, use XeLaTeX with Songti SC and Heiti SC. The source includes the figures. Compile three times to resolve the contents and page references.

```sh
build=$(mktemp -d)
plan=docs/research-plan/route-ab
(
  cd "$plan" || exit 1
  for pass in 1 2 3; do
    xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory="$build" \
      route-ab-implementation-plan-v1.9.6.tex || exit 1
  done
)
```

## Replay v1.9.6

Use the [reproduction instructions](v1.9.6-audit/README.md) to recount 52 archived centers, check whole-center tail intervals and algebraic bounds, and recompute the resource scenarios. Download the [calculator](v1.9.6-audit/schedule.html) to use it locally. All example workloads remain conditional.

## Replay v1.9.5

Run the [verification steps](v1.9.5-audit/README.md) from the repository root. The archive includes four historical chains as inputs through repository paths, paired two-day likelihood diagnostics, a stale-whitening counterexample and curvature data. The timing scenarios estimate work only. They do not qualify a production sampler. The optional seven-band replay needs a verified copy of the rebuilt source bank.

## Replay v1.9.4

Follow the [diagnostic instructions](v1.9.4-audit/README.md) to check the [30 December snapshot](../../../results/research/route-b/v193-step065a-formal-execution/a800-handoff/20261230-morning-evidence/README.md). The snapshot contains 20 terminal outcomes, including failures at `a-004`, `a-008` and `a-022`. Two further centers have direction records. The exploratory joint bound covers 132 direction endpoints across those 22 centers. It leaves the original decisions unchanged.

## Replay v1.9.3

The [development replay](v1.9.3-audit/README.md) compares time and frequency splits and tests prewhitening on 64 archived two-day Gaussian observations. The recursive tests cover seven parameter points and 21 pairs per observation. The 90-day benchmark times a single synthetic stationary covariance action on a CPU. Full item 06 acceptance, GPU throughput and 90-day production still require separate evidence.

## Replay v1.9.2

See the [development audit](v1.9.2-audit/README.md) for the single-injection capacity, Gaussian information and posterior sensitivity calculations. These results are exploratory. No new chain or confirmation cohort was opened.

## Replay v1.9.1

Use NumPy and Python 3.11 at the repository root. The [source-level replay](v1.9.1-audit/README.md) also requires the local TDC II files. The independent verifier checks the archived folds without drawing any new observations.

~~~sh
plan=docs/research-plan/route-ab
(cd "$plan/v1.9.1-audit" && shasum -a 256 -c SHA256SUMS)
python3 -B "$plan/v1.9.1-audit/verify.py"
~~~

### Historical v1.9 replay

Run the [v1.9 statistics verifier](verify-v1.9-statistics.py) from the same shell with the evidence revision available in Git.

```sh
python3 "$plan/verify-v1.9-statistics.py" --root . --output "$build/statistics.json"
cmp "$plan/v1.9-statistics.json" "$build/statistics.json"
```

The [audit instructions](v1.9-audit/README.md) list which checks can run from a clone and which need the local TDC II data or archived confirmation blocks. The [evidence register](v1.9-evidence.md) separates registered outcomes from exploratory checks. The [v1.8 evidence register](v1.8-evidence.md) preserves the previous analysis.

### Historical v1.8 replay

Use the P6 environment and a new build directory for the archived v1.8 calculations. See the [LC5.1–3 coordinate correction](../../../results/research/route-b/p66-tdcii-lc5/README.md) when interpreting historical LC3 values.

```sh
build=$(mktemp -d)
plan=docs/research-plan/route-ab
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$build" \
  "$plan/route-ab-implementation-plan-v1.8.tex"
python3 "$plan/verify-v1.8-statistics.py" --root . --output "$build/statistics.json"
cmp "$plan/v1.8-statistics.json" "$build/statistics.json"
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B "$plan/v1.8-exploratory/recompute.py" --output "$build/recalculation"
```
