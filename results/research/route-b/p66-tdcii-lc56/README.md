# LC5.6 · Parameter coverage and physical learning curves

The [v1.8 plan](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.pdf) calls for new parameter centers along the three degeneracies and their neighborhoods, followed by ten-dimensional coverage and learning curves on independent simulations. The [protocol](protocol.md) and [configuration](../../../../configs/research/route-b/tdcii-p66-lc56.json) were frozen in commit `491f819`. The LC5.6 checks passed for the registered projection. The learned correction still has higher held-out risk than the exact G reference. P6.6.6 remains paused.

## Physical design

Two days of equal-arm TD data use the same TDC II DWD catalogue and Triangle response as LC5.5. The fixed catalogue has 218,547 guarded sources. Source response quadratures are evaluated at the registered five-bin projection with the validated leakage radius. Each P realization draws a new phase per contributing source, shared coherently across days and frequency bins within that realization. Each G control draws Gaussian quadratures with the same second moments. ACC, OMS, AST and SW each have a separate random stream. Instrument realizations use independent ACC and OMS draws under the same stationary noise law, with the amplitudes set by the parameter centers.

The observation has 60 real coordinates from two days, five bins and three complex TDI channels. Covariance and pseudocovariance determine its real covariance. The analytic reference is the marginal of the two-day LC5.4 dense G model in these coordinates. The inference parameter space retains all ten original v1.8 coordinates.

| Cohort | Centers | Realizations | Purpose |
| --- | ---: | ---: | --- |
| P training | 40 | 1,024 | 24 directional and neighboring centers, then 16 broad centers |
| P development | 40 | 80 | Same centers with independent phase and component streams |
| P seen-parameter test | 40 | 80 | Same centers with fresh phase and component streams |
| P unseen-direction test | 12 | 96 | Unseen offsets and neighboring points along the three directions |
| P unseen-ten-dimensional test | 16 | 64 | Unseen broad ten-dimensional centers |
| G control | 28 | 56 | Both sets of unseen centers with independent exact-G draws |

The active pairs are Galactic $\log_{10} A_2$–$\alpha_2$, ACC–AST and sound-wave amplitude–peak frequency. Four train offsets per direction and one neighbor per offset exercise six coordinates. Their affine rank is 6. The 16 broad train centers bring the training design to rank 10. The separate broad test design also has rank 10. Across the 68 distinct centers, the minimum prior-width-normalized distance is 0.01768, above the registered 0.014 gate. The [physical receipt](physical.json) gives every center, realized bounds and per-split hashes. The tested support is the interior of the prior in this projection, with the registered catalogue, orbit and instrument noise law.

## Fixed-budget training and evaluation

For $C_G(\theta)=L_\theta L_\theta^\mathsf{T}$ and $z=L_\theta^{-1}y$, the pilot learns a normalized three-component conditional Gaussian mixture $q_\phi(z\mid\theta)$. In the reference observation measure its log density includes $\log q_\phi(z\mid\theta)-\log\det L_\theta$ and the fixed change-of-basis term. A parameter derivative holds the physical observation fixed and includes the whitening derivative and determinant. The mixture has an analytic VP marginal with means $a_t\mu$ and diagonal variances $a_t^2\sigma^2+(1-a_t^2)$. This keeps the learning-curve measurements independent of ODE integration error.

Training uses per-coordinate DSM, normalized NLL and detached LC5.5 parameter-score label supervision in 13 directions. The directions include the three degeneracies and ten axes, each axis scaled by 0.1 of its prior width. Joint labels condition on simulator phases. Fits receive observations, parameter coordinates, training labels and deterministic reference moments. The fitting command opens only the training observation and label arrays. Test outputs play no role in model choice. Training uses nested subsets of 64, 256 and 1,024 physical realizations over the same 40 centers. A six-axis comparison uses 64 and 256 realizations over the 24 directional centers. Each arm uses two independent seeds and 20,000 updates with the same optimizer, batch size and EMA rule.

For P the plotted contrast estimates the paired score-risk difference
$$
  \mathbb E_P\!\left[
    \big(S_\phi(Y)-T\big)^2-\big(S_G(Y)-T\big)^2
  \right],
$$
where $T$ is the complete-data score. Its conditional variance cancels in expectation. The methods share each observation. Directional score units are nat per unit $u$ along $\theta+uv$. On G, the Gaussian score is the exact answer. Intervals are pointwise 95% cluster bootstrap intervals over parameter centers with 1,000 resamples for each seed and budget.

## Acceptance and learning curves

| Registered check | Verified result |
| --- | --- |
| Directional, expanded train and broad test ranks | 6, 10 and 10 |
| Center separation | 0.01768 with 0.014 minimum |
| Independent simulations | 1,400 observations and 7,000 unique active random stream keys |
| Exact G anchor log density | $9.09\times10^{-13}$ nat maximum difference |
| DWD covariance overlap against LC5.5 reference | $2.85\times10^{-16}$ relative |
| P joint-score finite differences, fixed observation and latent state | 884 checks, $4.29\times10^{-4}$ nat/$u$ maximum error |
| Whitened conditional-noise energy | 0.154 standard errors from the Gaussian expectation |
| Training and evaluation | 10 fits and 50 fit–split comparisons with finite predictions |

On the unseen ten-dimensional P cohort, excess NLL fell from 1.275–1.328 to 0.0293–0.0362 nat per coordinate from 64 to 1,024 training realizations. Excess DSM fell from 0.412–0.451 to 0.0112–0.0120. These ranges span both seeds. On the unseen directional P cohort, excess NLL fell from 0.2355–0.2458 to 0.0032–0.0045 nat per coordinate. At the two common budgets, the effect of expanding from six-axis to ten-dimensional coverage varies by metric and direction.

At 1,024 rows, the three excess squared-score risks on unseen ten-dimensional P centers are 19.0–21.3, 38.1–38.5 and 0.0616–0.0724 $(\mathrm{nat}/u)^2$, in direction order. The corresponding pointwise 95% intervals lie above zero for both seeds. ACC–AST is the largest remaining excess on these centers. Its same-observation likelihood differences depart from G by 0.057–0.058 nat RMS at the near probes and 1.24–1.40 nat RMS at the far probes. On P, this statistic measures departure from G. The exact P marginal likelihood is unavailable. Both seeds also show positive excess squared-score risk on the G controls at 1,024 rows. This experiment qualifies coverage and learning-curve execution in the 60-coordinate projection. Full-grid calibration, candidate selection and posterior validation require separate evidence.

- [Directional-score learning curves](learning-score-risk.png) and [density and denoising learning curves](learning-density-dsm.png).
- [Tidy metrics](learning-curves.csv), [evaluation receipt](evaluation.json) and [per-observation predictions](predictions.npz).
- [Physical receipt](physical.json), [Gaussian moments and derivatives](reference.npz), [near/far pair receipt](pairs.json) and [covariance probes](pairs.npz).
- [Training receipt](training.json) gives archives and checksums for each fit's raw and EMA weights, optimizer arrays, loss history and wall time.
- [Verification receipt](replay.json) records the replay of registered checks and archived metrics.

On the local arm64 CPU, physical generation took 53.43 s, the 408 covariance probes took 9.06 s, the 10 training runs took 126.38 s including setup, and evaluation took 1.63 s. The largest measured peak RSS was 3.32 GiB. The receipts record the generation-stage source digest, replayed against the matching prefix of the combined runner, and the complete runner digest for subsequent stages.

## Reproduce

Use the Triangle environment for generation and pair references, with the simulator setup and data paths in [LC5.5](../p66-tdcii-lc55/README.md). Use the project JAX environment for fitting, evaluation, plotting and verification. Make `src` importable in both environments, plus `scripts/research/route-a` and `external/triangle-simulator` for Triangle. Set `triangle_python` and `jax_python` to the two interpreters and `out` to a fresh output directory. Run from the repository root.

```bash
runner=scripts/research/route-b/run-tdcii-p66-lc56.py
"$triangle_python" "$runner" generate --out "$out/physical"
"$triangle_python" "$runner" pairs --physical "$out/physical" --out "$out/pairs"
"$jax_python" "$runner" train --physical "$out/physical" --out "$out/training"
"$jax_python" "$runner" evaluate --physical "$out/physical" \
  --pairs "$out/pairs" --training "$out/training" --out "$out/evaluation"
"$jax_python" scripts/research/route-b/plot-tdcii-p66-lc56.py \
  --folder "$out/evaluation" --out "$out/figures"
"$jax_python" scripts/research/route-b/verify-tdcii-p66-lc56.py
```

The verification command defaults to the repository's evidence directory and recomputes the archived metrics there. Regeneration on a different system can yield small floating-point differences.

[LC5.7 same-budget ablation](../p66-tdcii-lc57/README.md) uses a separate randomized physical cohort to isolate the remaining ACC–AST score risk.
