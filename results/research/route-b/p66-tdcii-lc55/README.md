# LC5.5 · Joint-score labels and phase isolation

Execution followed [v1.8](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.pdf), sections 25.6–25.7 and 26.1. The [protocol](protocol.md) and [configuration](../../../../configs/research/route-b/tdcii-p66-lc55.json) were committed in `c260a32`. The physical scope is the registered two-day equal-arm TD simulator, the LC5.4 interior center, 395 bins and 218,547 guarded DWD sources. P6.6.6 remains paused.

## Known normalized mixture

Two parameter conditions, six test observations, three latent components and two directions exercise parameter-dependent weights, component means and covariances. Log-sum-exp marginalization and automatic differentiation provide the marginal answer. The latent-class posterior weights give conditional means, variances and the expected joint-label regression loss.

| Check | Maximum absolute discrepancy |
| --- | ---: |
| Joint component score against central difference | 9.86e−9 |
| Marginal score against central difference | 4.69e−9 |
| Fisher identity against automatic differentiation | 3.33e−16 |
| Conditional squared-loss decomposition | 2.49e−14 |
| Analytic vs automatic weight gradient | 1.42e−14 |
| Extrapolated finite-difference weight gradient | 7.79e−11 |
| Label-side gradient | 0 |

The initial loss gradient central-difference error reached 7.96e−6. The [recorded refinement](gradient-refinement.json) applies Richardson extrapolation to the same original steps, with the 1e−7 tolerance unchanged. The normalized Gaussian student changes the whitening determinant with the candidate and trainable weights. Its stationary VP density agrees with the explicit density to 8.88e−16 nat. Omitting the parameter-dependent categorical term changes conditional scores by up to 0.730. [Initial receipt](mixture-initial.json) · [Final receipt](mixture.json) · [Mixture arrays](mixture.npz)

## Physical P and the G reference

At fixed observation $y$ and source phases $z$, evaluate the conditional Gaussian score in the normalized finite-window coordinates. If $C_n=L_nL_n^\mathsf T$, $r=L_n^{-1}(y-g_\theta(z))$, $u_i=L_n^{-1}\partial_i g_\theta(z)$ and $A_i=L_n^{-1}(\partial_i C_n)L_n^{-\mathsf T}$, the label is

$$
t_i=r^\mathsf T u_i+\tfrac12\left(r^\mathsf T A_i r-\mathrm{tr}\,A_i\right).
$$

For the frozen uniform phase law the latent-prior score is zero. The per-band mean derivative uses $\partial_i w_b=\frac12 w_b\,\partial_i\ln P_b^\mathrm{tar}$. Stationary covariance derivatives include both amplitudes and both spectral shapes in the noise/SGWB components. $C_n$ is only ACC, OMS, AST and SW. The total $C_G=C_n+C_\mathrm{DWD}$ supplies the independently checked G likelihood and phase-free predictor. The named directions match LC5.4.

| Scope and direction | Empirical label SD (nat/u) | Fisher SD (nat/u) | Conditional variance bound estimate ± MCSE ((nat/u)²) |
| --- | ---: | ---: | ---: |
| full · Galactic log A2–alpha2 | 34.99 | 37.27 | 1023.6 ± 94.85 |
| full · ACC–AST | 17.48 | 18.11 | 263.36 ± 24.56 |
| full · Sound wave amplitude–peak frequency | 3.741 | 4.065 | 7.9382 ± 0.7209 |
| marginal · Galactic log A2–alpha2 | 3.782 | 3.988 | 10.612 ± 1.023 |
| marginal · ACC–AST | 2.483 | 2.391 | 5.1696 ± 0.5142 |
| marginal · Sound wave amplitude–peak frequency | 0.4285 | 0.4191 | 0.051847 ± 0.004928 |

All registered physical gates passed on 256 fresh P draws. Across the three full directions and all projected axes, the maximum analytic-vs-fixed-observation finite-difference errors are 3.91e-07 nat/u and 7.68e-08 in the respective code-axis or direction units. The full empirical Fisher variance diagonal differs from its analytic expectation by at most 15.3%. The largest relative projected difference is 21.3%. At the shared center, re-evaluation on the archived LC5.4 G states matches the full G log likelihood to 3.55e-06 nat. The DWD overlap error is 2.85e-16 relative. An independent frequency-operator check gives a maximum conditional-noise or derivative action error of 1.38e-15 relative. [Operator receipt](noise-action.json)

The complete-data covariance follows from averaging the conditional mean term over the source phase law and using the real Gaussian fourth-moment identity for the covariance term. In the projected experiment all ten axes are checked at fixed $y,z$. The physical code order is `N_acc_amp`, `delta_x_amp`, `log_A1`, `alpha1`, `log_A2`, `alpha2`, `log_Omega_ast`, `alpha_ast`, `log_Omega_0`, `log_fp`. The first two scores are per scaled code unit. Dividing them by $10^{-15}\,\mathrm{m\,s^{-2}/\sqrt{Hz}}$ and $10^{-12}\,\mathrm{m/\sqrt{Hz}}$ respectively converts them to derivatives in physical amplitude units. Logarithmic axes remain in base-10 code coordinates. Each directional score is in nat per unit $u$, with dimensionless $u$ in $\theta+uv$. The sign and scale change in the 60D observation coordinate gives the same parameter labels within numerical tolerance.

For $T$ a joint label and $g(Y)$ the exact G score evaluated on the same P realization,

$$
\mathbb E_P[(T-g(Y))^2] =
\mathbb E_P[\mathrm{Var}_P(T\mid Y)] +
\mathbb E_P[(\mathbb E_P[T\mid Y]-g(Y))^2].
$$

The measured prediction risk estimates the right-hand side with finite-sample uncertainty. It is a population upper bound on the mean conditional variance and can include a nonzero approximation error from the G predictor. The measured physical label standard deviations describe the full joint law. No exact many-source conditional P variance is identified here.

## Phase isolation and resources

All 10 registered integration checks passed. With all other reads blocked, inference opened only `observations.npz`. The model received an explicit candidate different from the public generating condition. A phase/truth payload, reordered labels and a diagnostic batch presented as training input were rejected.

The observation loader checks a closed inference schema and takes candidate parameters explicitly. Teacher files are joined through ordered observation hashes. Diagnostic supervision is rejected at the training entrance and the loss detaches teacher labels. The public cohort is a diagnostic artifact. This schema test addresses the LC5 input path and is separate from deployment permissions. [Isolation receipt](phase-isolation.json)

The physical audit took 368.6 s on CPU and peaked at 5.04 GiB RSS. Catalogue response construction took 26.3 s, stationary draws took 11.7 s and dense covariance setup took 20.6 s. The full online label-plus-G-predictor times for the three directions were 4.54, 26.08, 26.84 s for 256 draws each. Those times include derivative projection and exclude finite-difference audits. This pilot measured CPU memory. GPU memory and learned-flow backpropagation remain unmeasured.

## Replay

Run from the repository root. Use the pinned P6 CPU environment for `mixture` and `isolation` and Triangle for `physical`. Include `src` in both environments and add `scripts/research/route-a` and `external/triangle-simulator` for the Triangle environment. The physical stage replays the pinned source catalog locally. The published observations and score arrays can be verified independently without that catalog.

```sh
work=$(mktemp -d)
driver=scripts/research/route-b/audit-tdcii-p66-lc55.py
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
"$p6_python" "$driver" mixture --out "$work/mixture"
"$triangle_python" "$driver" physical \
  --mixture-receipt "$work/mixture/mixture.json" --out "$work/physical"
"$p6_python" "$driver" isolation --physical "$work/physical" --out "$work/isolation"
"$triangle_python" scripts/research/route-b/verify-lc55-noise-action.py \
  --output "$work/noise-action.json"
"$p6_python" scripts/research/route-b/verify-tdcii-p66-lc55.py
```

[Physical receipt](physical.json) · [Phase-free observations](observations.npz) · [Diagnostic label sidecar](teacher-diagnostic.npz) · [Variance and finite-difference arrays](physical-label-audit.npz) · [Replayed gates](replay.json)

[LC5.6 coverage and learning curves](../p66-tdcii-lc56/README.md) extend this projected physical check to 68 distinct parameter centers.
