# Route A and Route B implementation plan

**v1.3 is the active execution plan.** It specifies the P5 B-small, symmetric affine and nonlinear comparisons, with analytic divergence and separate learning and solver error gates. It uses the official TDC II training release, the associated Galactic binary catalogue and the Triangle simulation toolkit. The official data benchmark retains the released foreground. The controlled ten-parameter experiment builds source-level foreground realizations with the official catalogue and injects the two SGWB components and ACC/OMS under the Full-Covariance parameter contract.

- [v1.3 execution and acceptance plan (PDF)](route-ab-implementation-plan-v1.3.pdf) · [Editable LaTeX source](route-ab-implementation-plan-v1.3.tex)
- [v1.2 historical plan (PDF)](route-ab-implementation-plan-v1.2.pdf) · [Historical LaTeX source](route-ab-implementation-plan-v1.2.tex)
- [v1.1 historical plan (PDF)](route-ab-implementation-plan-v1.1.pdf) · [Historical LaTeX source](route-ab-implementation-plan-v1.1.tex)

## Data migration and evidence

The [P2.8 handoff](../../../results/research/route-a/p2-tdcii-handoff/README.md) and [P3-TDCII.1 matrix](../../../results/research/route-a/p3-tdcii-experiment-matrix/README.md) fix the active two-day comparison and its local parameter domain. [P3-TDCII.2](../../../results/research/route-a/p3-tdcii-sampling-smoke/README.md) records the completed A-original smoke and restart check for E1 and E2. [P3-TDCII.3](../../../results/research/route-a/p3-tdcii-matched/README.md) records the rebuilt TDC II band cache and validated E3/E4 A-matched interface. [P3-TDCII.4](../../../results/research/route-a/p3-tdcii-correlated/README.md) validates the E5/E6 finite-window Gaussian comparison.

The [TDC II P1 acceptance and P2 handoff](../../../results/research/shared/p1-tdcii-acceptance/README.md) registers the equal-arm short pilot, unequal-arm response control and catalogue-selection checks.

| Area | Action under v1.3 |
| --- | --- |
| Data and catalogue | Verify the official `2.8_EQ` candidate product, corresponding catalogue entry, observation grid, orbit support, units, and component closure. See the [TDC II input verification and staging record](../../../results/research/shared/tdcii-training-inputs/README.md) and the [archived non-EQ 2.8 input check](../../../results/taiji-sgwb/data/README.md). |
| Route A | Reuse the [P3.8 frozen A-matched reference](../../../results/research/route-b/p3-tdcii-handoff/README.md) and the [A1–A5 pilot evidence](../../../results/research/route-a/p3-tdcii-figures/README.md). Maintain paired observations, priors and preprocessing for the new physical cohort. |
| Route B | Start from the [TDC II analytic acceptance and P5 handoff](../../../results/research/route-b/p4-tdcii-b2-handoff/README.md). Use the [residual architecture audit](../../../results/research/route-b/residual-architecture-review/README.md) to register model variants and reproduce the rank probe. |
| Release gate | The Sangria runs are archived engineering preflight evidence. Register the TDC II 64/16 physical cohort after source-level injection and the new-domain baseline pass. Split complete independent observations and fit whitening on training data. |

Sangria-based P1–P5 engineering evidence and the original Figure 8 reproduction remain archived. The [ten-parameter reference record](../../../results/research/shared/p1.2-ten-parameter-contract/README.md) documents the exact original injection. The v1.3 controlled experiment retains that parameter definition. The official 2.8 and 2.9 products have their own injection and noise contracts.

[Official TDC II training release](https://zenodo.org/records/17538642) · [Official scripts](https://github.com/TriangleDataCenter/TDCII_Training_Sets)

## Rebuild the PDF

Run from the repository root with XeLaTeX, latexmk and the CJK fonts specified in the source.

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=/tmp/route-ab-v1.3 \
  docs/research-plan/route-ab/route-ab-implementation-plan-v1.3.tex
```
