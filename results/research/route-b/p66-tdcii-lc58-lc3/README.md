# LC5.8 · Formal LC3 directional-score confirmation

**Formal LC3 was evaluated and did not pass. The formal LC4 gate stays closed.** The frozen `lambda = 0.50` target and both EMA weights were evaluated once on all 19,200 registered observations. The complete score denominator covers four parameter centers, G and P, three directions and two seeds. LC4 has not started. The original P6.6.6 chains remain paused.

[Frozen confirmation plan](../p66-tdcii-lc58-prep/confirmation-plan.json) · [LC1](../p66-tdcii-lc58-lc1/README.md) · [LC2](../p66-tdcii-lc58-lc2/README.md) · [v1.8](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.tex)

## Registered test and result

| Center | G | P |
| --- | ---: | ---: |
| Injection | 2528 | 3360 |
| Galactic interior | 2464 | 3616 |
| ACC–AST interior | 992 | 896 |
| Sound-wave interior | 2464 | 2880 |
| Total | 8448 | 10752 |

The two-day equal-arm representation uses five retained frequency bins and 60 real dimensions per observation. Each cell reuses its committed replicate zero from LC1. The 19,192 remaining rows were generated in the registered independent G/P streams. Both EMA weights use the same observations within each cell. The historical reserved namespace and the historical diagnostic center 61 are outside this execution.

The primary statistic is the **signed sample mean of the candidate's parameter score** at each fixed center and direction. The signed candidate-minus-Gaussian score and the Gaussian's own signed score are diagnostic. The P Gaussian provides the same-moment comparison. The frozen half-step central likelihood difference uses `h/2 = 1/256` and the coarse check uses `h = 1/128`. The simultaneous Student-t interval uses 48 two-sided Bonferroni tests at family alpha 0.05. Its half-width includes the observed step and ODE buffers. Equivalence requires the entire interval within ±0.5 nat/u, buffered half-width ≤0.25 nat/u, and power ≥0.80 for detecting a 0.5 nat/u shift. The separate step and ODE budgets are ≤0.05 nat/u.

| Decision | G | P | Total |
| --- | ---: | ---: | ---: |
| Equivalent | 22 | 24 | 46 |
| Material shift | 0 | 0 | 0 |
| Insufficient evidence | 2 | 0 | 2 |
| Numerical budget failed | 0 | 0 | 0 |
| Incomplete or invalid cohort | 0 | 0 | 0 |

The largest finite-difference step sensitivity was **0.00269508 nat/u**. The largest analytic-versus-half-step difference was **0.0008983181 nat/u**. The maximum probability-flow buffer over the registered witnesses was **1.967419e-08 nat/u**. The largest terminal sensitivity was **1.125642e-10 nat**. The ODE values apply to the first and maximum-whitened-norm witnesses in each cell for both EMA weights. The full cohort has finite-difference and analytic diagnostics. The minimum observed shift-detection power was **0.99924391** and the maximum buffered half-width was **0.256827 nat/u**.

| Center | Law | Seed | Direction | Mean (nat/u) | Buffered interval (nat/u) | Half-width (nat/u) | Decision |
| --- | --- | ---: | --- | ---: | --- | ---: | --- |
| sw_interior | G | 261267571 | acc_ast | 0.05863 | [-0.19820, 0.31546] | 0.25683 | Insufficient evidence |
| sw_interior | G | 261267572 | acc_ast | 0.05861 | [-0.19820, 0.31541] | 0.25680 | Insufficient evidence |

The two nonpassing rows belong to the G cohort at the sound-wave interior center on the ACC–AST direction. Both simultaneous intervals lie wholly within the equivalence band, and both powers exceed 0.999. Only the precision bound fails. The unbuffered half-widths were 0.25416 and 0.25413 nat/u. The observed score SDs were 3.843 and 3.842 nat/u, above the pilot's upper planning estimates of 3.707 and 3.704 nat/u. The corresponding Gaussian signed mean is 0.05947 nat/u. The paired candidate-minus-Gaussian means are −0.000842 and −0.000862 nat/u for seeds 261267571 and 261267572. Both results are classified as insufficient evidence under the fixed protocol. There are zero material-shift classifications. The fixed cohort ends here. A new formal precision test would require a separately registered independent cohort.

## Custody, runtime and replay

The [raw scores](lc3/lc3-scores.npz) retain scores in full precision, both finite-difference steps, analytic derivatives and observation fingerprints. The [formal receipt](lc3/receipt.json) and [stage marker](stage-committed/lc3/receipt.json) bind the accepted LC1 and LC2 receipts, all 40 input blocks and all 40 score blocks. The [custody audit](custody.json) checked each live block's bytes and marker, the consolidated score slices and all 32 ODE witness/seed records. The observation, stationary-noise and foreground fingerprints have zero overlap with the archived executor rehearsal. Observation and score-block files remain in the canonical local run. GitHub carries the consolidated scores and the per-block receipts and hashes.

The accounted compute time was 413.0 s under the registered 5400 s ceiling. The [environment and process timings](environments.json) record the measured host, package versions, wall-clock times and peak RSS.

The [independent replay](acceptance.json) rebuilds all 48 decisions from the archived scores. It integrates power against the chi-square density independently of the production quantile integration. The inputs and result can be checked from the repository root using the pinned likelihood environment.

```bash
base=results/research/route-b/p66-tdcii-lc58-lc3
"$jax_python" "$base/verify-statistics.py" \
    --plan results/research/route-b/p66-tdcii-lc58-prep/confirmation-plan.json \
    --scores "$base/lc3/lc3-scores.npz" --receipt "$base/lc3/receipt.json"
"$jax_python" "$base/verify-custody.py" runs/research/route-b/tdcii-lc58-confirmation
```

This decision applies to the registered directional score means on the projected TDC II design. Full-band calibration, posterior coverage and LC5.9 sampling have separate acceptance criteria.
