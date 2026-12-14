# LC5.4 · Known-answer validation on physical G

The v1.8 design was frozen in `0fdce8a` before the evaluation. A fresh 64-observation G cohort was simulated with the LC5.3 equal-arm time-domain configuration, two days of observations and 218,547 guarded DWD sources. At each of 26 points, all methods read the same fixed raw observation in each comparison. The matrix includes three signed directions at three step sizes, remote points on both sides of the peak-frequency cut and an interior stress point. [Protocol](protocol.md) · [Frozen configuration](../../../../configs/research/route-b/tdcii-p66-lc54.json)

The original Gaussian and A-matched enter as distinct frozen baselines. The dense answer includes cross-day frequency covariance and pseudo-covariance. The full representation has 4,740 real coordinates. The separate 60-dimensional representation is the exact marginal at the five registered bins. Normalized densities include the real FFT coordinate Jacobian. The full learned migration and zero-flow tests use the first eight G draws. The projected migration and all Gaussian likelihood comparisons use 64 G draws. The preexisting trained block-null check is reported separately.

## Reference and zero-residual validation

| Scope | Zero-flow absolute error (nat) | Cholesky/LU stable ratio gap (nat) | Richardson direction error (nat/u) | Coarse / fine scaled curvature refinement | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| 395 bins / 4,740 real | 5.82e-11 | 1.82e-12 | 8.79e-08 | 0.0058875 / 0.0017807 | Pass |
| 5 bins / 60 real | 4.55e-13 | 1.07e-14 | 7.21e-10 | 0.00071179 / 0.00014238 | Pass |

The initial full-grid comparison failed both the absolute zero-density and curvature gates. Its absolute density disagreement was 1.72e−6 nat and its scaled curvature step error was 0.04023. The registered refinement evaluates both exact density and zero-flow likelihood from center-relative covariance differences while retaining the candidate-dependent Jacobian. The full-grid stable zero-curvature error is 1.53e-05 nat/u², and all production, stricter and shortened-terminal parameter-pair spans for the zero flow are zero. The original $h$ step passes the separately frozen 0.01 scale. The initial values remain archived.

The LC5.3 overlap verified 13 shared nodes on archived G data. Its maximum parameter-pair span was 2.10e−7 nat within the 0.01 nat strict comparison budget. This replay used formerly disclosed observations. The primary acceptance table uses the new physical G cohort. [Development precheck](development-precheck.json)

The exact residual field is zero in the covariance-whitened G coordinates. The probability flow integrates the stationary standard-normal law, and candidate-dependent whitening supplies the determinant at each point. The archived trained zero-control low-noise score RMSE lies between 0.01124 and 0.01202 against the 0.05 limit. It measures the registered block-null training control. LC5.4 does not train weights on this physical cohort.

First derivatives use centered differences and the exact Gaussian covariance-derivative formula. Curvature uses a separate second-derivative formula. For center-whitened first and second covariance derivatives `C1` and `C2` and fixed `z`, the analytical curvature is

$$
H_v=\tfrac12[z^\mathsf T(C_2-2C_1^2)z+\operatorname{tr}(C_1^2)-\operatorname{tr}(C_2)] .
$$

The matrix derivatives use Richardson extrapolation at the two finest registered steps. In the follow-up calculation, differencing the physical covariance *before* whitening removes cancellation caused by separately transforming poorly conditioned full matrices. For $D=W(C-C_0)W^\mathsf T$, the log likelihood difference is $-\tfrac12\log\det(I+D)+\tfrac12 z^\mathsf T(I+D)^{-1}Dz$. The calculation checks this expression by Cholesky and LU. The original gate result remains in the primary receipt. [Curvature refinement registration](../../../../configs/research/route-b/tdcii-p66-lc54-curvature.json) · [Refinement receipt](curvature.json)

## Approximations and frozen model migration

| Model | Full pair RMSE (nat) | Full far max (nat) | Full max direction RMSE (nat/u) | Full max scaled curvature RMSE | 60D pair RMSE (nat) | Full / 60D gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A-original | 112.734 | 633.77 | 142.74 | 18.305 | 0.763927 | Fail / Fail |
| A-matched | 10.2929 | 84.9768 | 12.227 | 3.0607 | 0.747442 | Fail / Fail |
| Within-day dense | 1.77104 | 16.3925 | 1.3314 | 0.38196 | 0.0902775 | Fail / Fail |
| Dense proper | 0.0145693 | 0.156021 | 0.007451 | 0.0075076 | 2.27094e-08 | Fail / Pass |
| Across-day radius 64 | 0.064711 | 0.376593 | 0.037353 | 0.0092194 | 6.3625e-11 | Fail / Pass |
| Across-day radius 128 | 0.00886427 | 0.122311 | 0.0025622 | 0.0038502 | 6.3625e-11 | Fail / Pass |
| P-trained B, seed 2605683 | 85.363 | 392.15 | 49.791 | 2.4649 | 1.79542 | Fail / Fail |
| P-trained B, seed 2605681 | 52.8273 | 267.775 | 57.274 | 1.7729 | 1.69352 | Fail / Fail |

No structured approximation passes the full 4,740-coordinate gate. The radius-128 mode meets the global RMSE, direction and curvature controls there, with a 0.12231 nat remote maximum against the 0.1 nat requirement. The three passing 60D approximations apply only to the sparse marginal. In that marginal, the registered five frequencies are at most one bin apart within a retained group and at least 196 bins apart between groups. Radii 64 and 128 thus apply the same mask.

Both P-trained weights fail in both coordinate sets. Their stricter-versus-tightest full likelihood difference error spans are below 1.8e−9 nat. The frozen weights' migration errors remain much larger than their measured ODE errors. Use the stabilized exact dense reference as the qualified two-day G answer for the next experiment.

The RMSE limit is `min(0.5 nat, 0.5 E0)` with A-matched defining `E0` in the relevant coordinates and draw subset. The protocol also requires local and remote worst-pair errors ≤ 0.1 nat, directional RMSE ≤ 0.05 nat/u and pointwise-scaled curvature RMSE ≤ 0.01. Absolute density errors are archived for all candidates. These control and migration tests apply to the registered G simulator. The statistical calibration criteria, independent confirmation and candidate construction for P belong to later LC5 tasks. P6.6.6 remains paused.

[LC5.5](../p66-tdcii-lc55/README.md) reuses this accepted G reference to validate the physical conditional score labels.

## Evidence and replay

- [Primary verification](verification.json), [likelihood, derivative and G state arrays](known-answer.npz), [independent gate replay](replay.json).
- [Physical generator](generator.json) and [physical receipt](physical.json) with the G draw and matrix hashes. Dense caches and the P partner arrays remain scratch data. The committed G arrays and likelihoods are sufficient to replay all registered reported error metrics.
- [Projection receipt](models.json), [frozen model projection](models.npz), [migration receipt](migration.json) and [migration arrays](migration.npz).
- [Curvature recheck](curvature.json) and [relative likelihood and derivative arrays](curvature.npz).

Run from the repository root. Use the pinned Triangle environment for `physical` with `src`, `scripts/research/route-a` and `external/triangle-simulator` on `PYTHONPATH`. Use the pinned P6 CPU environment and `src` for the remaining stages. Set both to at most two BLAS threads. Commands below use paths to those interpreters.

```sh
work=$(mktemp -d)
driver=scripts/research/route-b/audit-tdcii-p66-lc54.py
"$triangle_python" "$driver" physical --out "$work/physical"
"$p6_python" "$driver" models --out "$work/models"
"$p6_python" "$driver" migration --physical "$work/physical" --models "$work/models" --out "$work/migration"
"$p6_python" "$driver" verify --physical "$work/physical" --migration "$work/migration" --out "$work/verification"
"$p6_python" scripts/research/route-b/verify-lc54-curvature.py \
  --physical "$work/physical" --reference "$work/verification" --out "$work/curvature"
"$p6_python" scripts/research/route-b/verify-tdcii-p66-lc54.py
```

The replay of the published arrays is deterministic for the pinned environment. Rebuilding the physical matrices may change final floating-point bits under a different BLAS execution. Compare the reported numerical bounds as well as provenance. The cohort uses its registered LC5.4 diagnostic stream, with P5 locked observations and the reserved confirmation stream held out.

The receipt serialization was corrected after the first calculation rejected NumPy Boolean values. The corrected receipt records the prior runner hash for the physical and migration stages. The calculation inputs and those stages were unchanged.
