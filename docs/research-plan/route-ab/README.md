# Route A and Route B implementation plan

**[v1.9.1 is the active plan](route-ab-implementation-plan-v1.9.1.pdf).** Sections 40–51 define items 02.1–02.10. The [02.6 direction and amplitude study](../../../results/research/route-b/v191-step026/README.md) reproduced the rank-eight failure on complete tensors and measured projected sixth-order and tail errors. The [02.7 coverage panel](../../../results/research/route-b/v191-step027/README.md) evaluates the registered stress strata. The registered full E panel passed. The [02.8 matched-budget development comparison](../../../results/research/route-b/v191-step028/README.md) found a full fourth-tensor gap in both seeds. Item 02.9 remains pending. The [02.8 nonorthogonal redo](../../../results/research/route-b/v191-step028-redo/README.md) selected rank 64 and repaired the fourth-tensor gap in both seeds. The final gate withheld 02.9 admission. Read the [evidence register](v1.9.1-evidence.md) and the [replay instructions](v1.9.1-audit/README.md) before interpreting the two rotation controls. LC5.9 production sampling and the original P6.6.6 long chains remain paused.

**Historical v1.9 item 02.** The [independent 64-center comparison](../../../results/research/route-b/v19-step02/README.md) verifies the source sum and covariance. Both frozen learned seeds missed the diagonal fourth-cumulant gate. Formal item 03 awaits an eligible candidate.

**v1.9 item 01 passed.** The [acceptance packet](../../../results/research/route-b/v19-step01/README.md) records the frozen source phase contract and the verified 4,740-to-60 projection.

The ten-parameter TDC II study asks whether score learning improves inference beyond a Gaussian with the same full second moments. It retains separate tests for the three detector configurations, time-varying instrument noise and the official data products.

| Scope | Evidence and next decision |
| --- | --- |
| Two days, 395 bins/day, 4,740 real coordinates | [LC5.1–3](../../../results/research/route-b/p66-tdcii-lc5/README.md) corrected the historical projection convention. The [LC5.4 dense Gaussian](../../../results/research/route-b/p66-tdcii-lc54/README.md) passed. The tested fast approximations missed at least one full-grid criterion. Validate each wider band and the learned density separately. |
| Two days, five bins/day, 60 real coordinates | [LC5.5 joint labels](../../../results/research/route-b/p66-tdcii-lc55/README.md) and [LC5.6 learning curves](../../../results/research/route-b/p66-tdcii-lc56/README.md) preceded the [eight-arm screen](../../../results/research/route-b/p66-tdcii-lc57/README.md). All eight missed the primary bound. The later [λ = 0.50 candidate](../../../results/research/route-b/p66-tdcii-lc57-shrink/README.md) passed noninferiority. Superiority over the dense Gaussian remains unproven. |
| Projected confirmation | [LC3](../../../results/research/route-b/p66-tdcii-lc58-lc3/README.md) passed 46 of 48 directional tests. An [independent repeat](../../../results/research/route-b/p66-tdcii-lc58-lc3-precision/README.md) resolved the two precision misses. The [LC4 grids](../../../results/research/route-b/p66-tdcii-lc58-lc4/README.md) use both receipts. |
| Sampling | The [G retry and original P pilot](../../../results/research/route-b/p66-tdcii-lc59-g-retry/README.md) passed short-chain and restart checks. Check P chain 4, outlying parameter combinations and fourth cumulants before formal sampling. Keep the [original P6.6.6 results](../../../results/research/route-b/p66-tdcii-first-fit/slot-outcomes.json) separate. Those chains remain paused. |

## Versions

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

| Area | Action under v1.9.1 |
| --- | --- |
| Data and catalogue | Retain the verified official `2.8_EQ` inputs, catalogue fields, short-window grid and response contract. Revalidate support and closure when extending the observation domain. See the [TDC II input verification and staging record](../../../results/research/shared/tdcii-training-inputs/README.md) and the [archived non-EQ 2.8 input check](../../../results/taiji-sgwb/data/README.md). |
| Route A | Reuse the [P3.8 frozen A-matched reference](../../../results/research/route-b/p3-tdcii-handoff/README.md) and the [A1–A5 pilot evidence](../../../results/research/route-a/p3-tdcii-figures/README.md). Compare the [finite-window reference](../../../results/research/route-a/p3-tdcii-correlated/README.md) with contiguous frequency blocks on new observations. |
| Route B | Start from the [TDC II analytic acceptance and P5 handoff](../../../results/research/route-b/p4-tdcii-b2-handoff/README.md). Use the [residual architecture audit](../../../results/research/route-b/residual-architecture-review/README.md) and [LC3 evidence](../../../results/research/route-b/p66-tdcii-lc3/README.md) to design matched linear and nonlinear comparisons with parameter-score supervision. |
| Release gate | The Sangria runs are archived engineering preflight evidence. The TDC II 64/16/16 cohort is frozen. The two-day P5.6 engineering closeout is archived. Freeze the model, solver and evaluation protocol before using the locked set. Physical posterior calibration is a P6/P7 deliverable. |

Sangria-based P1–P5 engineering evidence and the original Figure 8 reproduction remain archived. The [ten-parameter reference record](../../../results/research/shared/p1.2-ten-parameter-contract/README.md) documents the exact original injection. The controlled experiment retains that parameter definition. The official 2.8 and 2.9 products have their own injection and noise contracts.

[Official TDC II training release](https://zenodo.org/records/17538642) · [Official scripts](https://github.com/TriangleDataCenter/TDCII_Training_Sets)

## Rebuild the PDF

From the repository root, use XeLaTeX, latexmk, Songti SC and Heiti SC. The LaTeX source includes the figures.

```sh
build=$(mktemp -d)
plan=docs/research-plan/route-ab
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$build" \
  "$plan/route-ab-implementation-plan-v1.9.1.tex"
```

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
