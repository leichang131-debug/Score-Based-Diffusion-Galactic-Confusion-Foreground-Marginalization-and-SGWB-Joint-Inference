# LC5.7 · Same-budget likelihood ablation

The registered comparison is complete. **No learned candidate passed all screening gates.** All eight models exceeded the frozen upper bound for physical ACC–AST risk. The LC5.8 confirmation material remains sealed and the original P6.6.6 chains remain paused.

The [v1.8 plan](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.pdf), §§25.7 and 26.1, specifies the same-moment control, physical Gaussian and per-source tests, and matched-budget loss ablations. The [protocol](protocol.md) and [configuration](../../../../configs/research/route-b/tdcii-p66-lc57.json) were frozen at `897d4b4` before model results were available.

## Physical observations and known answer

Each observation has 60 real coordinates from two days, five frequency bins and three complex channels in the equal-arm TD configuration. The analytic references are the original A-matched block covariance and A-correlated-dense, the exact finite-window Gaussian marginal on these coordinates. Their judgments use the same observations and identical raw FFT measure. Candidates use the dense whitening at each proposed parameter and include its Jacobian.

The 2,080 physical realizations use new phase and component streams. No physical noise, foreground or observation hashes overlap LC5.6. At each of the 28 unseen parameter centers, the experiment uses 16 G and 16 P realizations. The centers are shared between G and P. Their underlying random draws are independent. The 16 broad centers define the primary endpoints. The other 12 centers cover offsets and neighborhoods of the three degeneracies. A separate 40-center train/development design has 1,024 training draws and 80 development draws. ACC and OMS are new draws under the same instrument law. [Physical cohort](physical/cohort/physical.json) · [Independence audit](physical/generation.json)

The synthetic control has mean zero and covariance identity at every condition. On a shared unit cosine vector the equal-weight Gaussian components have means $\pm\mu(q)$ and variance $1-\mu(q)^2$. The orthogonal coordinates remain standard normal. The analytic oracle supplies the normalized density and exact parameter score. Physical P labels condition on simulator phases and synthetic labels condition on the mixture indicator. The conditional expectation of the complete-data score is the true marginal parameter score. Training uses labels only on the loss side. [Synthetic oracle](synthetic/mixture.json)

## Equal-budget fit and metric definitions

The affine VP arm uses diagonal Gaussian factors after physical whitening. Linear and Hybrid share a cosine basis, condition encoder and total-variance parameterization. Hybrid adds symmetric displacements on eight axes. For variance $v$, location $m$ and displacement $\delta$ at time zero, the VP component variance is $a_t^2(v-\delta^2)+1-a_t^2$ and the means are $a_t(m\pm\delta)$. If $x$ is the noised coordinate centered by its location and $s_t^2$ is the component variance, the nonlinear score term is $a_t\delta\tanh(xa_t\delta/s_t^2)/s_t^2$. The symmetric arm fixes the location to zero. These are new normalized projected models. The full-layout P5/P6 models retain their original weights and contracts.

The eight arms use 1,024 physical or synthetic training rows, batch size 32, common minibatch indices and VP noise within each seed, and 20,000 AdamW updates. The EMA is 0.99. Raw and EMA weights at 1,000, 5,000 and 20,000 updates and the equal-clock checkpoints are archived. This compares representation and loss under a common compute budget. The analytic VP endpoint keeps ODE integration out of the primary evaluation.

The primary ACC–AST contrast is the candidate's squared parameter-score error minus that of A-correlated-dense, in $(\mathrm{nat}/u)^2$. It uses the same P observation and same joint score label in both terms. The conditional label variance cancels in expectation. Average scores are computed across parameter centers, with the two fitted seeds averaged in loss space. Broad G and P excess NLL endpoints use nat per real coordinate. The adjusted upper bounds account for eight arms times three endpoints. The table shows pointwise intervals for the primary estimates and adjusted upper bounds for decisions. Positive values favor the reference. At issue is risk on an independent, finite set of simulated conditions. LC3 mean-score equivalence and posterior coverage require separate tests.

## Frozen screening result

| Arm | ACC–AST mean [95% CI] | Adjusted ACC–AST upper ≤ 0.25 | Adjusted P NLL upper ≤ 0.01 | Adjusted G NLL upper ≤ 0.01 | Mixture RMSE across seeds (nat) | Failed gates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| affine-dsm | 8.575 [4.948, 12.789] | 15.081 | 0.04986 | 0.05617 | 0.3147–0.3199 | terminal, mixture, ACC–AST, P NLL, G NLL |
| linear-dsm | 7.816 [4.421, 12.730] | 15.416 | 0.04707 | 0.06005 | 0.2904–0.3061 | terminal, mixture, ACC–AST, P NLL, G NLL |
| hybrid-dsm | 9.238 [5.718, 13.929] | 16.367 | 0.05093 | 0.06266 | 0.3034–0.3361 | terminal, mixture, ACC–AST, P NLL, G NLL |
| hybrid-nll | 24.661 [14.642, 36.667] | 42.555 | 0.09122 | 0.09970 | 0.5020–0.5110 | terminal, mixture, ACC–AST, P NLL, G NLL |
| hybrid-joint | 0.689 [-0.315, 1.731] | 2.280 | 0.01352 | 0.01740 | 0.0513–0.0542 | ACC–AST, P NLL, G NLL |
| hybrid-full | 0.422 [-1.927, 2.620] | 3.552 | 0.01075 | 0.01323 | 0.0486–0.0497 | ACC–AST, P NLL, G NLL |
| linear-full | 0.554 [-1.475, 2.605] | 3.550 | 0.01037 | 0.01316 | 0.0971–0.0985 | mixture, ACC–AST, P NLL, G NLL |
| symmetric-full | 0.400 [-1.359, 2.247] | 3.243 | 0.00481 | 0.00749 | 0.0363–0.0415 | ACC–AST |

The synthetic zero-correction likelihood-pair RMSE is 0.08294 nat and the registered limit is 0.05806 nat. Hybrid with joint score, Hybrid with both additional losses, and zero-location Hybrid passed at both seeds. Same-basis Linear with both losses failed this mixture gate. The known-mixture Hybrid-full minus Linear-full ACC–AST squared-risk difference was -0.462 with pointwise 95% interval [-0.865, -0.126]. It is evidence of nonlinear improvement on this controlled problem.

On physical P, A-matched has 22.15 excess ACC–AST risk and 0.1165 excess nat/coordinate relative to the dense reference. Joint-score supervision lowered the learned models' excess risk. Physical Hybrid-full minus Linear-full ACC–AST squared risk was -0.132 with pointwise 95% interval [-0.798, 0.404]. The interval crosses zero, so the incremental physical benefit of the nonlinear terms remains unresolved. The zero-location Hybrid passed both NLL gates, with the primary upper bound above the noninferiority margin. Its P-minus-G NLL gain is 0.00138 with 95% interval [-0.00042, 0.00319] nat per coordinate, where positive would favor the P-only gain. P likelihood-pair differences against G quantify deviation from the Gaussian. The exact P marginal is unavailable. The score-risk contrast on P uses independent simulator joint labels. [All metrics and pair contrasts](evaluation/evaluation.json)

## Numerical and compute checks

The learned densities were evaluated at their analytic clean endpoints. Probability-flow checks used each model's exact VP terminal log density. The largest strict-versus-tighter difference was 1.01e-09 nat. Fixed-observation parameter differences matched the analytic directions to 1.53e-05 nat/$u$. The standard-normal terminal shortcut exceeded the 0.01 nat sensitivity limit in 11 of 32 cases, with largest error 0.0207 nat. The exact and approximate terminal behaviors are archived separately. [Numerical and learning results](evaluation/evaluation.json)

The 32 fits completed. On the two-thread local arm64 CPU, post-compilation fit times were 3.29–6.85 s and every fit reached the 20,000-update cap within the eight-second equal-clock budget. The equal-clock and fixed-update checkpoints therefore coincide on this CPU. Full observed learned likelihood p95 was 8.81–9.76 ms across 24 cases per model and seed, including new covariance construction, the candidate Cholesky solve and the learned density. Peak stage RSS was 3.77 GiB. The A800 closed the SSH connection before a timing session was established. The local timing uses the registered CPU limit. The clock and memory evidence applies to this CPU and five-bin projection. [Timing](timing/timing.json) · [Online covariance kernel check](kernel/kernel.json) · [Decision](decision/decision.json)

## Evidence and replay

- [Screen figure](ablation-screen.png) · [CSV](ablation-screen.csv) · [Prediction arrays](evaluation/predictions.npz).
- [Physical weights and training ledger](fits-physical/fits.json) · [Mixture weights and training ledger](fits-mixture/fits.json) · [Independent archive check](replay.json).
- Evaluation files give scores, density errors, all checkpoint values, fixed-observation near/far likelihood differences, and the center-paired NLL gain and score-risk contrast between same-basis models.

Run from the repository root. `triangle_python` uses the existing Triangle environment with `src`, `scripts/research/route-a` and `external/triangle-simulator` importable. `jax_python` uses the project JAX environment with `src` importable. Use two CPU threads and a fresh `out` directory.

```bash
runner=scripts/research/route-b/run-tdcii-p66-lc57.py
"$triangle_python" "$runner" physical --root "$out"
"$jax_python" "$runner" matched --root "$out"
"$jax_python" "$runner" mixture --root "$out"
"$jax_python" "$runner" fit-mixture --root "$out"
"$jax_python" "$runner" fit-physical --root "$out"
"$triangle_python" "$runner" kernel --root "$out"
"$jax_python" "$runner" evaluate --root "$out"
"$jax_python" "$runner" timing --root "$out"
"$jax_python" "$runner" decision --root "$out"
"$jax_python" scripts/research/route-b/verify-tdcii-p66-lc57.py
```

The verifier checks archived hashes and recomputes decision metrics. The generation receipts record the earlier runner version before the synthetic fitting loader was restricted to open only the training arrays. All formal fits and comparisons use the published loader. Regenerating floating-point data or timed checkpoints on different hardware can change checksums.

The [LC5.7 follow-up](../p66-tdcii-lc57-repair/README.md) reports the moment-preserving model on a separate independent screen. Its ACC–AST primary gate also remains unmet.
