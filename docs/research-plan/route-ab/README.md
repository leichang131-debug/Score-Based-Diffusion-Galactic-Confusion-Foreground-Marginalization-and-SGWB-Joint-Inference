# Route A and Route B implementation plan

**v1.8 is the active execution plan.** Start on printed page 5 for the same-observation likelihood slice. Sections 23–24 cover the evidence for a repeated directional bias and the exploratory covariance tests. Sections 25–27 give the training equations, controls, LC5 acceptance criteria and P6/P7 sequence.

At `341803b`, the two-day pilot has five accepted first-pair formal fits out of ten and three accepted core fits out of four. LC3 found shifts in 46 of 48 raw B-linear tests on the 60-coordinate projection. Two were inconclusive. The plan keeps the old chains paused and separates new candidate validation from historical acceptance. The [LC5.1–LC5.3 evidence](../../../results/research/route-b/p66-tdcii-lc5/README.md) qualifies the finite-window dense reference on the registered two-day grid and corrects the LC3 projection convention. [LC5.4](../../../results/research/route-b/p66-tdcii-lc54/README.md) qualified the stabilized full and 60D G reference and zero-residual path. The full-grid approximations and both P-trained migration weights remain outside the LC5.4 acceptance criteria. [LC5.5](../../../results/research/route-b/p66-tdcii-lc55/README.md) validates the joint-label gradient on a normalized mixture and measures the physical P label variance and isolation. [LC5.6](../../../results/research/route-b/p66-tdcii-lc56/README.md) provides the registered rank-10 parameter design and learning curves on independent simulated data. The two seeds retain excess risk relative to exact G on the projected held-out inputs. [LC5.7](../../../results/research/route-b/p66-tdcii-lc57/README.md) compares equal-budget projected models on independent G/P and a known mixture. No candidate passed the frozen advancement screen.

- [v1.8 execution and acceptance plan (PDF)](route-ab-implementation-plan-v1.8.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.8.tex) · [Evidence and replay](v1.8-evidence.md) · [Build verification](v1.8-verification.json)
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

| Area | Action under v1.8 |
| --- | --- |
| Data and catalogue | Retain the verified official `2.8_EQ` inputs, catalogue fields, short-window grid and response contract. Revalidate support and closure when extending the observation domain. See the [TDC II input verification and staging record](../../../results/research/shared/tdcii-training-inputs/README.md) and the [archived non-EQ 2.8 input check](../../../results/taiji-sgwb/data/README.md). |
| Route A | Reuse the [P3.8 frozen A-matched reference](../../../results/research/route-b/p3-tdcii-handoff/README.md) and the [A1–A5 pilot evidence](../../../results/research/route-a/p3-tdcii-figures/README.md). Compare the [finite-window reference](../../../results/research/route-a/p3-tdcii-correlated/README.md) with contiguous frequency blocks on new observations. |
| Route B | Start from the [TDC II analytic acceptance and P5 handoff](../../../results/research/route-b/p4-tdcii-b2-handoff/README.md). Use the [residual architecture audit](../../../results/research/route-b/residual-architecture-review/README.md) and [LC3 evidence](../../../results/research/route-b/p66-tdcii-lc3/README.md) to design matched linear and nonlinear comparisons with parameter-score supervision. |
| Release gate | The Sangria runs are archived engineering preflight evidence. The TDC II 64/16/16 cohort is frozen. The two-day P5.6 engineering closeout is archived. Freeze the model, solver and evaluation protocol before using the locked set. Physical posterior calibration is a P6/P7 deliverable. |

Sangria-based P1–P5 engineering evidence and the original Figure 8 reproduction remain archived. The [ten-parameter reference record](../../../results/research/shared/p1.2-ten-parameter-contract/README.md) documents the exact original injection. The controlled experiment retains that parameter definition. The official 2.8 and 2.9 products have their own injection and noise contracts.

[Official TDC II training release](https://zenodo.org/records/17538642) · [Official scripts](https://github.com/TriangleDataCenter/TDCII_Training_Sets)

## Rebuild the PDF

From the repository root, use XeLaTeX, latexmk, Songti SC and Heiti SC. The two vector figures are embedded in the source. Printed page numbers exclude the cover.

```sh
build=$(mktemp -d)
plan=docs/research-plan/route-ab
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$build" \
  "$plan/route-ab-implementation-plan-v1.8.tex"
```

## Replay the tables

With the pinned revision available in the Git history, use Python 3.9 or later. The first replay uses the standard library, Git and the two published figures in the LaTeX source.

```sh
python3 "$plan/verify-v1.8-statistics.py" --root . --output "$build/statistics.json"
cmp "$plan/v1.8-statistics.json" "$build/statistics.json"
```

The separate exploratory replay reads the working tree. Use the P6 Python environment and verify the input fingerprints in [checksums.json](v1.8-exploratory/recomputed/checksums.json). Choose a fresh output directory. Minor floating-point differences are possible across BLAS implementations.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 -B "$plan/v1.8-exploratory/recompute.py" --output "$build/recalculation"
```

Both replays use archived inputs only. The [evidence register](v1.8-evidence.md) explains which conclusions remain open.
