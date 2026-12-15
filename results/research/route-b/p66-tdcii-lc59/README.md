# LC5.9 · Projected pilot and exact restart

**The projected pilot qualification did not pass for both targets. The paired formal run is not admitted.** The frozen main physical EMA seed is `261267571` at shrinkage `lambda = 0.50`. The two ten-parameter targets use the registered LC4 injection-center G and P observations in the two-day equal-arm, five-bin, 60-real-coordinate projection. Neither formal LC5.9 sampling nor original P6.6.6 sampling ran.

[Frozen plan, prior and random streams](plan.json) · [LC4 handoff](../p66-tdcii-lc58-lc4/lc59-handoff.json)

## Numerical target and qualification

The sampler evaluates the normalized analytic B endpoint already accepted on the LC4 grids, including the raw-coordinate whitening determinant. The prior is uniform in the ten registered physical code coordinates. Sampling takes place in the logit of each prior fraction, with the exact Jacobian. A deterministic frequency-stratified Student-t proposal was fitted separately for each fixed observation before drawing pilot states. Independent proposals use the full normalized mixture Hastings ratio. The other transition uses a symmetric random walk with a fixed branch probability. No short-chain transition was used to fit the proposal. The production and two replication namespaces remain reserved.

Each law used four chains, 1,024 steps each, discarding the first 128 for the diagnostic. Two chains started below `log_fp = -2.95` and two above `-2.5`. Exact restart was tested from step 137 against an uninterrupted run with identical streams. The restarted chains reproduced every checkpoint field except elapsed time. The complete stopped prefix and the subsequent chains are archived. The original pilot gates are local acceptance ≥0.08, global acceptance ≥0.05 and at least two crossings per chain of −2.95. The preregistered high-end supplement requires at least two crossings per chain of −2.5, nonempty occupancy on both sides and finite region ESS/MCSE at both ends.

| Law | Exact restart | Local acceptance | Global acceptance | Crossings at −2.95 | Crossings at −2.8 | Crossings at −2.5 | Pilot |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| G | pass | 0.5536 | 0.1362 | 6, 6, 8, 0 | 14, 30, 28, 14 | 34, 64, 37, 20 | fail |
| P | pass | 0.5487 | 0.2884 | 16, 12, 14, 2 | 50, 44, 50, 4 | 110, 95, 75, 18 | pass |

## Tail mixing in the retained pilot draws

| Law | ESS at the 5% / 95% peak-frequency quantiles | Region ESS below −2.95 / below −2.5 | Region MCSE at −2.95 / −2.5 |
| --- | --- | --- | --- |
| G | 97.24 / 86.91 | 144.6 / 93.56 | 0.01213 / 0.04308 |
| P | 549.3 / 204.5 | 472.7 / 69.24 | 0.006878 / 0.05151 |

G chain 4 had zero retained visits below −2.95. Its high-side traversal and acceptable pooled per-kernel acceptance do not establish low-tail mixing. In the pilot, the largest ten-parameter Rhat and the lowest bulk and tail ESS for G occur for `log_Omega_ast`. Those diagnostics indicate that future proposal qualification should cover the ACC–AST joint ridge as well as the low sound-wave-frequency tail.

The pilot ESS, MCSE and Rhat are descriptive. The formal gates apply to the separate production chain, including eight crossings per chain at each of the three cuts, region ESS ≥200, region MCSE ≤0.05, ten-parameter rank Rhat ≤1.01, bulk ESS ≥400 and tail ESS ≥200. [Peak-frequency traces](log-fp-traces.png) · [Full diagnostics and side dwell](short-acceptance.json)

## Evidence and formal decision

- [Pilot replay](verify-short.py) independently checks streams, both complete checkpoints, the reserved prefix, acceptance, all regions and the pilot decision. [Target replay](target-replay.json) recomputes the analytic LC4 values and rechecks the saved terminal target and proposal log densities.
- [G proposal and checkpoints](G) · [P proposal and checkpoints](P) · [Environment and timings](environment.json)
- [Handoff](handoff.json) records the formal admission decision and all receipt identities. The pilot uses the frozen projected experiment. Cosmological posterior calibration and full-band inference require their own evidence.

Replay the saved short-chain audit from the repository root with the pinned diagnostics environment.

```bash
base=results/research/route-b/p66-tdcii-lc59
"$diagnostic_python" "$base/verify-short.py" --plan "$base/plan.json" "$base"
"$jax_python" "$base/verify-target.py" "$base"
```

A changed proposal belongs to a separate attempt with fresh pilot streams and a new replay. Preserve these chains and frozen thresholds.
