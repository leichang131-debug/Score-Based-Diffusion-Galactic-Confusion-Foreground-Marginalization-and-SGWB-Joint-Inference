# Route A and Route B implementation plan

**v1.7 is the active execution plan.** It retains v1.6 physical models, ten-parameter notation, residual-network equations and the three detector configurations. It adds a likelihood calibration diagnosis/repair/confirmation workflow, independent final sampling streams, mandatory verification receipts and the P6/P7 execution order. The new tasks remain pending; this release does not change any running chain or its original acceptance thresholds.

The pinned `561599ca` snapshot contains 5/10 accepted first-pair formal fits and core acceptance of 3/4. An accepted P B-linear fit improves peak-frequency error while worsening three other SGWB errors and narrowing intervals. This motivates additional calibration, without turning a single realization into a coverage-rate estimate.

- [v1.7 execution and acceptance plan (PDF)](route-ab-implementation-plan-v1.7.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.7.tex) · [Evidence register](v1.7-evidence.md) · [Build verification](v1.7-verification.json)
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

| Area | Action under v1.7 |
| --- | --- |
| Data and catalogue | Retain the verified official `2.8_EQ` inputs, catalogue fields, short-window grid and response contract; revalidate support and closure when extending the observation domain. See the [TDC II input verification and staging record](../../../results/research/shared/tdcii-training-inputs/README.md) and the [archived non-EQ 2.8 input check](../../../results/taiji-sgwb/data/README.md). |
| Route A | Reuse the [P3.8 frozen A-matched reference](../../../results/research/route-b/p3-tdcii-handoff/README.md) and the [A1–A5 pilot evidence](../../../results/research/route-a/p3-tdcii-figures/README.md). Maintain paired observations, priors and preprocessing for the new physical cohort. |
| Route B | Start from the [TDC II analytic acceptance and P5 handoff](../../../results/research/route-b/p4-tdcii-b2-handoff/README.md). Use the [residual architecture audit](../../../results/research/route-b/residual-architecture-review/README.md) to register model variants and reproduce the rank probe. |
| Release gate | The Sangria runs are archived engineering preflight evidence. The TDC II 64/16/16 cohort is frozen. The two-day P5.6 engineering closeout is archived. Freeze the model, solver and evaluation protocol before using the locked set. Physical posterior calibration is a P6/P7 deliverable. |

Sangria-based P1–P5 engineering evidence and the original Figure 8 reproduction remain archived. The [ten-parameter reference record](../../../results/research/shared/p1.2-ten-parameter-contract/README.md) documents the exact original injection. The controlled experiment retains that parameter definition. The official 2.8 and 2.9 products have their own injection and noise contracts.

[Official TDC II training release](https://zenodo.org/records/17538642) · [Official scripts](https://github.com/TriangleDataCenter/TDCII_Training_Sets)

## Rebuild the PDF

Run from the repository root with XeLaTeX, latexmk and the CJK fonts specified in the source.

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=/tmp/route-ab-v1.7 \
  docs/research-plan/route-ab/route-ab-implementation-plan-v1.7.tex
```

Recompute the descriptive calibration table from the pinned Git revision (this does not rerun or certify a sampler):

```sh
python3 docs/research-plan/route-ab/verify-v1.7-statistics.py --repo . --output /tmp/v1.7-statistics.json
```
