# LC5.7 follow-up · ACC–AST conditional response repair

The experiment followed the registered order of diagnosis and repair, an independent variance pilot, and a one-shot screen. **No model qualifies for LC5.8.** The moment-preserving Hybrid improves the conditional response and passes every secondary gate in this experiment. Its primary excess ACC–AST score risk remains above the frozen margin. LC5.8 confirmation material and the original P6.6.6 long chains remain paused.

The [protocol](protocol.md) and [configuration](../../../../configs/research/route-b/tdcii-p66-lc57-repair.json) were committed at `2902196` before the refits. The [screen registration](screen-registration.json) was committed at `06f0df9` after the independent pilot and before screen simulation. The original [eight-arm comparison](../p66-tdcii-lc57/README.md) retains its original decisions.

## Diagnosis and repair

Write $z=L_\theta^{-1}y$ in the exact 60-real-coordinate finite-window G whitening and $S_\phi=\partial_u\ell_\phi(y;\theta+uv)|_{u=0}$, at fixed $y$. The ACC–AST direction $v$ changes the code coordinates of the ACC amplitude and the AST log amplitude by $+1.6u$ and $-2.35u$, respectively. The historical target's Gaussian expected score was calculated by integrating each cosine coordinate against the exact whitened G law, retaining the candidate whitening derivative and the explicit variation in network conditions.

The historical symmetric model's average G expectation on 16 broad centers was −0.224 nat per unit $u$. At center 61 its seed-averaged expectation was −1.140, with −1.512 from the AST-induced whitening term alone. For the historical Linear-full, the broad-center mean was −0.336. The signed ACC and AST terms add back to the joint response within the registered tolerance. The coarse-to-fine curvature change at the historical center was at most 0.00213 nat/$u^2$ on the four frozen observations in the joint direction. [Diagnosis](diagnosis.json)

The repair retains the normalized scalar likelihood and the existing cosine basis, using a conditional symmetric mixture on its first eight modes. Each active coordinate has means $\pm\delta_k(q)$ and variance $1-\delta_k(q)^2$ within either component. Its total whitened variance is exactly one, and its mean is zero. Under VP perturbation its displacement is $a_t\delta_k(q)$ and its within-component variance is $1-a_t^2\delta_k(q)^2$. Derivatives of this scalar density include the candidate Cholesky transform and the normalization Jacobian. Analytical first and second moments were verified on the pilot and screen conditions. Moment preservation still permits a nonzero Gaussian expected parameter score, which was evaluated on both cohorts.

Twelve fits use the original 1,024-row training inputs, three arms, two fresh optimizer seeds and separate fits for P and the known synthetic mixture. The two controls are a retrained same-basis Linear-full and a retrained symmetric-full with free total variance. All three arms share the optimizer, seed-specific mini-batch and perturbation streams, loss weights, 20,000 updates and EMA rule. The historical validation and screen rows are not fit inputs. No pilot rows enter the fits. The 1,000-, 5,000- and 20,000-update archives and equal-wall checkpoints are retained. All fits reached 20,000 within the eight-second equal-wall limit on this CPU. [Fit ledger and weight hashes](fits/fits.json)

## Independent pilot and power

The pilot uses 48 new broad centers with 32 G and 32 P draws each and 12 stress centers with 16 G and 16 P draws each, for 3,456 realizations. Predictions share observations within each law, and the G and P realizations at a common center use independent phase and component streams. The stress offsets cover the joint, ACC-only and AST-only directions near the historical center 61. The broad and stress cohorts are kept separate.

The primary risk difference uses the same P joint score label $T$ in both losses, with $D=S_B-S_G$. The contrast is $D^2+2D(S_G-T)$. Two control variates, $S_G$ and $T-S_G$, have zero expectation under P at each condition for this moment-matched generator. Four-fold, center-disjoint pilot cross-validation estimated variance reduction of 7.51% for Linear-full, 0.33% for symmetric-full and 0.05% for moment-Hybrid, below the registered 10% minimum. The frozen estimator is the raw paired risk contrast for every arm.

For moment-Hybrid, estimated within-center variance was 179.12 and between-center variance 12.81. With 32 repetitions, true excess risk zero, one-sided alpha $0.05/24$ and 80% target power, this pilot projects 4,047 broad centers. The ceiling of 256 was binding. The same model-based calculation projects about 2.7% power at that ceiling for true zero excess risk. This is a planning scenario. The observed risk interval on the independent screen remains the decision evidence. [Variance pilot](pilot-analysis.json) · [Frozen screen size and estimator](screen-registration.json)

## New screen and eligibility

The one-shot screen has 256 new broad centers with 8,192 P and 8,192 separate G realizations. Another 12 distinct stress centers contribute 192 P and 192 G, bringing the total to 16,768. Foreground, nuisance and observation hashes were checked for pilot overlap. The primary inference uses equal weights over broad centers and seed-averaged paired losses. The 24-comparison Bonferroni rule and all previous margins are retained.

| Model | Physical P ACC–AST risk difference [pointwise 95% CI] | Adjusted upper, limit 0.25 | P and G upper NLL, limit 0.01 each | Known-mixture pair RMSE over seeds, limit 0.03532 nat | Numerical and cost gates |
| --- | ---: | ---: | ---: | ---: | --- |
| Linear-full | 1.719 [1.367, 2.105] | 2.311 | 0.00850 / 0.00865 | 0.07466–0.07534 | Pass |
| Symmetric-full | 1.458 [1.167, 1.774] | 1.933 | 0.00476 / 0.00477 | 0.04013–0.04487 | Pass |
| Moment-Hybrid | 0.425 [0.287, 0.591] | 0.671 | 0.00092 / 0.00067 | 0.01668–0.02046 | Pass |

Risk units are $(\mathrm{nat}/u)^2$, and NLL is in nat per real coordinate. The synthetic gate was computed using the original relative rule on fresh known-mixture observations. Moment-Hybrid's paired difference against the same-basis Linear-full was −1.294, with pointwise 95% interval [−1.643, −0.977]. It improves on the trained linear control. Compared with the exact G likelihood, its ordinary two-sided interval lies above 0.25 and its registered adjusted upper bound also fails. The experimental decision is failure to establish noninferiority. A separate adjusted lower-tail calculation was exploratory and gave 0.231. The main result does not rely on a post hoc superiority test.

The repair shifts the exact G broad score expectation from −0.337 for the new symmetric control to −0.031 nat/$u$. At the predeclared stress points, individual seed scores for the repaired model range from −0.00529 to −0.00117. Two broad centers still have seed-averaged absolute exact G expectation above 0.5. On broad P, the mean score relative to G was −0.028 nat/$u$. The excess-risk terms averaged 0.407 and +0.019, respectively, for $D^2$ and the cross term. The risk during this screen is dominated in value by how much the correction changes individual scores, even where the mean shift is much smaller. The physical P score targets use joint labels. Exact P marginal log densities remain unavailable. [Complete decisions and diagnostics](screen-decision.json) · [Screen figure](repair-screen.png)

The registered numerical checks passed using near and far offsets, exact terminal probability flow and the standard-normal terminal sensitivity check. Across the matrix, score stencils moved by at most 0.00487 nat/$u$ from the coarse to finer step. The largest strict-versus-tighter ODE error was below 1e−9 nat. Full-call CPU p95 was 8.95–9.29 ms, including candidate covariance, whitening and density. Peak RSS was 4.78 GiB. Generation measured 34.82 s for the pilot and 91.39 s for the screen. No authenticated A800 control channel was available. The measurements and physics validation concern the two-day equal-arm, five-bin projection.

## LC5.8 gate

The screen required the adjusted ACC–AST upper bound at or below 0.25, both adjusted G/P NLL bounds at or below 0.01, both known-mixture seeds, the numeric checks and the cost caps. **All three learned models failed the primary requirement.** Accordingly no weight release or new inference target was frozen. The dense Gaussian remains the explicit comparator. Confirmatory preparation can be documented, and execution remains closed. An eligible future candidate still needs a frozen independent protocol and fresh LC1–LC3 and LC4 one- and two-dimensional checks at the actual tested representation. Under v1.8, the LC3 simultaneous intervals must lie within ±0.5 nat/$u$, including numerical buffering, with half-width ≤0.25 and planned power ≥0.8.

## Replay

Use the existing Triangle simulator environment for cohort generation and the existing JAX environment for fitting and evaluation. Set `src` on the module path in both environments. Triangle also needs `scripts/research/route-a` and `external/triangle-simulator` on that path. Run from the repository root with two CPU threads.

```bash
runner=scripts/research/route-b/run-tdcii-p66-lc57-repair.py
"$jax_python" "$runner" diagnose --root "$out"
"$jax_python" "$runner" fit --root "$out"
"$triangle_python" "$runner" generate-pilot --root "$out"
"$jax_python" "$runner" analyze-pilot --root "$out"
"$triangle_python" "$runner" generate-screen --root "$out"
"$jax_python" "$runner" analyze-screen --root "$out"
"$jax_python" "$runner" verify --root "$out"
"$jax_python" scripts/research/route-b/plot-tdcii-p66-lc57-repair.py "$out"
```

[Archive replay](replay.json) checks weight digests, stage inputs, forked random streams, timing outputs, and recomputes the registered bounds from the saved row-level predictions. Floating-point results and timing receipts can vary across systems. The sequential receipts retain the runner hashes at their respective execution times.

The separately registered [normalized shrinkage screen](../p66-tdcii-lc57-shrink/README.md) passed all LC5.7 gates at lambda 0.50 on independent data. The original results above retain their decisions.
