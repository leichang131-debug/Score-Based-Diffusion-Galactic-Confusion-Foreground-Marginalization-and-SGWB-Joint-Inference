# LC5.7 · Normalized shrinkage screen

The frozen primary, **lambda 0.50**, passed the LC5.7 screen on new physical and known-mixture data. It is eligible for LC5.8 target and protocol freeze at this representation. Lambda 0.75 missed the ACC–AST limit. The confirmation queue remains sealed and the historical P6.6.6 long chains remain paused.

[Protocol](protocol.md) and [configuration and weight hashes](../../../../configs/research/route-b/tdcii-p66-lc57-shrink.json) were committed at `0c24530` before simulation. The same two existing 20,000-update P-trained moment-Hybrid EMA weights and the corresponding two weights trained on the synthetic mixture were reused. No new training took place.

## Density and scores

At each VP time the model uses the normalized white-space density
$$
p_{\lambda,t}(z\mid\theta)=(1-\lambda)\varphi(z)+\lambda p_{\mathrm{MH},t}(z\mid\theta).
$$
Both terms have zero mean and identity covariance in white coordinates and share the candidate whitening and Jacobian at the physical endpoint. With learned-component responsibility $r$, the data score is $s_G+r(s_{\rm MH}-s_G)$. Its divergence includes $r(1-r)\|s_{\rm MH}-s_G\|^2$ alongside the responsibility-weighted divergences. Parameter scores have the same responsibility weighting at fixed observation. The parameter derivative includes the candidate whitening and Jacobian. The normalization, limiting cases $\lambda=0,1$, and first and second moments were independently checked on archived development probes. [Preflight](preflight.json)

## Screen results

The physical sample comprises 256 new broad centers with 32 G and 32 P draws each and 12 new stress centers with 16 draws per law, for 16,768 observations. The two domains share parameter centers and use separate phase and component random streams. The screen checks zero overlap of parameters, observations, noise and foreground fingerprints against LC5.6, LC5.7 and the repair cohorts. The known-mixture draws cover 44 independent centers and 704 observations with signed near/far likelihood pairs. [Physical independence check](physical/independence.json) · [Known-mixture generation](synthetic.json)

Risk is the seed-averaged, center-weighted paired ACC–AST excess squared score risk against exact G on broad P. Its unit is $(\mathrm{nat}/u)^2$. The upper bound uses the original one-sided 24-way Bonferroni bootstrap. The NLL columns report adjusted upper bounds in nat per coordinate.

| Model | ACC–AST risk [pointwise 95% interval] | Adjusted upper, limit 0.25 | P and G NLL upper, limit 0.01 each | Mixture pair RMSE for both seeds | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| Primary, lambda 0.50 | 0.06489 [0.02903, 0.10624] | 0.13043 | 0.000157 / 0.000196 | 0.03797 / 0.03817 nat | All gates pass |
| Comparison, lambda 0.75 | 0.15442 [0.09068, 0.22924] | 0.27289 | 0.000357 / 0.000418 | 0.02704 / 0.02821 nat | ACC–AST fails |

The original relative synthetic rule on this new set gives a limit of 0.04022 nat. The zero-residual Gaussian gives a pair RMSE of 0.05746 nat. On the new physical P sample, the descriptive unshrunk Hybrid gave excess risk 0.43973 and adjusted upper 0.71406. The primary's seed-specific upper bounds were 0.12301 and 0.14207. Its noninferiority result establishes compatibility with the registered positive margin. The mean excess risk remains positive against exact G. [Decision and numerical checks](screen-decision.json) · [Screen figure](shrinkage-screen.png)

The analytic endpoint supplies the main likelihoods. Numerical gates passed for both constants, including fixed-observation parameter stencils, analytic and automatic state scores and divergence, probability flow with exact VP terminal density and the Gaussian-terminal sensitivity check. The largest coarse-to-fine score change was 0.00304 nat per unit direction. The primary's strict-solver and terminal discrepancies were each below 4e−10 nat. The CPU full-call p95 was 9.22–9.30 ms for the primary, including covariance and whitening. Physical generation took 100 s and peaked at 4.77 GiB. No authenticated A800 control channel was available. These measurements apply to the two-day equal-arm 60-real-coordinate projection. Retiming before the first scalar-density probability-flow call was done on identical registered data and weights. The prediction archive was byte-identical before and after that change.

## LC5.8 handoff

The primary has passed LC5.7. Freeze the selected target identity, the two screened weights and seed-use rule, whitening, analytic likelihood path, probability-flow check settings, sample size, numerical budgets and statistical protocol before opening independent confirmation data. LC5.8 must independently rerun LC1–LC3 and the LC4 one- and two-dimensional likelihood grids. Under v1.8, LC3 requires simultaneous mean-score intervals inside ±0.5 nat per unit direction, buffered half-width at most 0.25 and planned power at least 0.8. The current screen supplies eligibility on the projected two-day equal-arm input. Full-band, other-geometry and posterior-calibration decisions require their own evidence.

## Replay

Run from the repository root with the existing Triangle environment for physical generation and the project JAX environment for other stages. Make `src` importable in both, with `scripts/research/route-a` and `external/triangle-simulator` in Triangle. Use a fresh `out` directory and the registered two-thread CPU setting.

```bash
runner=scripts/research/route-b/run-tdcii-p66-lc57-shrink.py
"$jax_python" "$runner" preflight --root "$out"
"$triangle_python" "$runner" generate-physical --root "$out"
"$jax_python" "$runner" generate-mixture --root "$out"
"$jax_python" "$runner" screen --root "$out"
"$jax_python" "$runner" verify --root "$out"
"$jax_python" scripts/research/route-b/plot-tdcii-p66-lc57-shrink.py "$out"
```

[Archive verifier](replay.json) recomputes the decision bounds and known-mixture errors from the published predictions, checks input digests, and verifies timed-call values. Earlier stage receipts retain the source digests at execution time. The published runner binds the final screening and replay receipts.
