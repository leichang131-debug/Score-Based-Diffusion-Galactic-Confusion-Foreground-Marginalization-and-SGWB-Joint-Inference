# LC5.9 · Independent G tail and ACC–AST proposal retry

**The independent G retry passed the original pilot gates. The preserved P pilot also passes. The pair can enter separate production registration.** This retry preserves the original projected ten-parameter target, the code-coordinate uniform prior, the main seed `261267571`, the eight original LC4 probe files and the accepted P pilot. Only the injection-center G observation is re-sampled for qualification. The first G pilot verdict stays recorded. No formal LC5.9 or original P6.6.6 chain ran.

[Frozen retry plan](plan.json) · [Frozen proposal](G/proposal.json) · [Proposal freeze receipt](G/proposal-freeze.json) · [Original G/P pilot](../p66-tdcii-lc59/README.md)

## Joint proposal

The original fourth G chain made no retained visit below −2.95 and spent more of the pilot on the low astrophysical-amplitude wing. The original mixture centers clustered away from that wing. The retry uses a joint Student-t mixture combining the original components and empirical centers split by astrophysical amplitude and three frequency regions. A separate fixed-size importance fit used 4096 valid points from an independent proposal-fitting stream, with importance ESS 312.78. A defensive component and fixed weight floors preserve support. The global proposal assigns 8.649% to the low-frequency region versus 3.240% in the original proposal.

A list-to-array conversion error interrupted the first proposal-fit implementation before it saved a proposal or opened the pilot stream. Commit `b472c31` corrected the coercion before proposal freeze. The planned target, sample counts and stream identifiers were retained.

The three state-independent branches have probabilities 0.36, 0.36 and 0.28. They are full-vector independent MH, five-axis conditional mixture MH over ACC and the AST/SW parameters, and a one-dimensional peak-frequency proposal with fixed physical region weights. The full joint mixture density ratio, the conditional ratio and the exact physical-to-logit proposal ratio enter their respective Hastings corrections. Every branch evaluates the same frozen B likelihood and prior. The two block branches are counted under the existing pooled local gate. Branch-specific acceptance and crossings are also reported.

## Pilot result and checkpoint replay

Each new G chain has 1,024 transitions with the first 128 discarded. The independent short-chain transition and initialization keys are disjoint from the first G and P keys and the proposal-fitting stream. The resumed outcome from step 137 independently matches all nine non-wall checkpoint fields, the complete interrupted prefix and the three-way branch labels.

| Pilot | Local / global acceptance | Crossings at −2.95 | Crossings at −2.8 | Crossings at −2.5 | Decision |
| --- | --- | --- | --- | --- | --- |
| Original G | 0.5536 / 0.1362 | 6, 6, 8, 0 | 14, 30, 28, 14 | 34, 64, 37, 20 | fail |
| Independent G retry | 0.5062 / 0.3563 | 18, 27, 28, 16 | 50, 65, 76, 58 | 103, 147, 163, 126 | pass |
| Preserved P | 0.5487 / 0.2884 | 16, 12, 14, 2 | 50, 44, 50, 4 | 110, 95, 75, 18 | pass |

| G retry branch | Retained acceptance | Crossings at −2.95 by chain |
| --- | ---: | --- |
| conditional_ACC_AST_SW | 0.4042 | 7, 5, 7, 4 |
| fp_region | 0.6426 | 6, 15, 8, 10 |
| global_joint | 0.3563 | 5, 7, 13, 2 |

The G retry region below -2.95 has indicator ESS 2005.22 and MCSE 0.0029. The G retry region below -2.5 has indicator ESS 592.98 and MCSE 0.0172. These short-run summaries describe the pilot. Production uses its own four-chain convergence and regional thresholds.

## Evidence and formal handoff

- [Independent paired-pilot replay](acceptance.json) verifies the preserved P receipt, all chain states and branch-label sidecars. [Hastings and numerical replay](moves-replay.json) reproduces target values and proposal ratios and audits each branch.
- [Checkpoints and branch histories](G) · [Timings](timing.json) · [Formal handoff](handoff.json)
- Formal generation uses the reserved, previously unused independent production streams, frozen G/P proposal hashes and the unchanged v1.8 thresholds. The first budget remains 12,288 per chain. The two independent confirmation streams require separate qualification. The original P6.6.6 target remains paused.

Replay from the repository root with the pinned diagnostics and likelihood environments.

```bash
base=results/research/route-b/p66-tdcii-lc59-g-retry
"$diagnostic_python" "$base/verify-g-retry.py" --plan "$base/plan.json" "$base"
"$jax_python" "$base/verify-moves.py" "$base"
```

[Peak-frequency traces](peak-frequency.png) compare the new G pilot with the preserved P pilot.
