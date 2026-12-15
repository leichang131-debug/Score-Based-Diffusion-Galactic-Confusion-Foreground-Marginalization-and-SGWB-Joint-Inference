# LC5.8 · Independent LC3 precision replication

**Both registered replications passed the unchanged v1.8 tests. The supplementary evidence criterion for the LC4 fixed-observation grids is met.** The original LC3 receipt still records 46 equivalence passes and two precision misses. The existing LC4 entry enforces that original result. A separate LC4 entry must validate both receipts before running the grids. The LC4 grids and original P6.6.6 chains have not started in this replication.

[Preregistered plan](plan.json) · [Supplemental protocol](protocol.md) · [Original formal LC3](../p66-tdcii-lc58-lc3/README.md)

## Design

The single repeat covers the original sound-wave interior G center and the ACC–AST direction for both physical EMA weights at lambda 0.50. The plan fixed 3,200 new G observations in seven blocks with namespace 261268621. Both weights used the same new observation bytes. The old cohort provided a variance estimate for planning. Each new confidence interval uses only the new cohort. The maximum one-sided 95% planning SD was 3.93534 nat/u, the rounded design minimum was 2,784 and the selected count gave a planning half-width of 0.23232 nat/u. The sample count was frozen before generation. [Preregistration commit](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/commit/a7b5ce5a392764bdcc75cd044916e17177b0687a)

The original 48-test adjustment is used in each repeated interval, at per-tail alpha 0.05/96. The test uses the mean signed B score from the central half-step likelihood differences. All 3,200 rows receive the h versus h/2 and analytic score checks. The first and largest whitened-norm observations are checked using the original strict and tighter analytic-terminal probability flow. The measured step and ODE buffers enter each interval.

## Result

| Frozen seed | Mean (nat/u) | Buffered interval (nat/u) | Buffered half-width (nat/u) | Detection power |
| --- | ---: | --- | ---: | ---: |
| 261267571 | −0.025350 | [−0.245625, 0.194925] | 0.220275 | 0.99998963 |
| 261267572 | −0.024350 | [−0.244544, 0.195844] | 0.220194 | 0.99998977 |

Both intervals lie inside ±0.5 nat/u and both half-widths are ≤0.25 nat/u. The minimum power exceeds 0.80. The maximum step sensitivity was 0.00270030 nat/u, the maximum analytic-versus-half-step difference was 0.00090004 nat/u, and the largest ODE buffer was 3.4925e−10 nat/u. Terminal sensitivity was at most 4.0515e−11 nat. All numerical gates passed.

The replication addresses the two original precision gaps as a separate inference. The LC4 decision combines the intact original 46 passes with the two independent results using the preregistered supplementary admission rule. It does not replace the original one-shot 48-test outcome or apply a single simultaneous confidence statement to the pooled evidence. The LC4 decision covers only the registered fixed-observation grids of the two-day equal-arm projection.

## Evidence and reuse

- [Frozen executor](run-retest.py), [manifest](run.json), [raw score arrays](retest/retest-scores.npz), [receipt](retest/receipt.json) and [stage marker](stage-committed/retest/receipt.json).
- [Independent statistical replay](acceptance.json) recomputes the two interval decisions. [Custody review](custody.json) verifies all input and score blocks, the two ODE witness identities and the preserved original LC4 gate. New observation, noise and foreground fingerprints have zero overlaps with both the original cohort and the executor rehearsal.
- [Process measurements](environments.json) record 78.43 s for generation and 2.99 s for scoring and finalization on the local CPU. Original and new physical observation files remain in their separate local run directories. GitHub carries the consolidated unrounded score arrays and block digests.

Replay from the repository root with the pinned likelihood environment.

```bash
base=results/research/route-b/p66-tdcii-lc58-lc3-precision
"$jax_python" "$base/verify-statistics.py" --plan "$base/plan.json" \
    --scores "$base/retest/retest-scores.npz" --receipt "$base/retest/receipt.json"
"$jax_python" "$base/verify-custody.py" \
    --live runs/research/route-b/tdcii-lc58-lc3-precision --replay "$base/acceptance.json"
```
