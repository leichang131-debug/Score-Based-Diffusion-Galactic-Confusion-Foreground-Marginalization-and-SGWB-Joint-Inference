# LC3 protocol and replay

The scope is the two-day equal-arm TD G/P simulator, conditional on the frozen
218,547-source catalogue and the five retained bin indices from LC2. A physical
realization consists of both days and all three XYZ channels. LC3 works on the
60-real-coordinate marginal. B-linear's marginal is integrated from the full
4,740-coordinate affine flow with its original whitening, schedule, endpoint
law and physical weights (2605683 and 2605681). A-matched and G-star are evaluated
on the same selected data. G-star is the exact projected G law and a matched
Gaussian second-moment comparator on P.

The table of signed directions is inherited from the LC2 endpoints. Coordinates
are ten-parameter code units. Let u be dimensionless with
theta(u) = center + u (endpoint - truth). Scores have units of nat per u.

| Direction | Signed displacement on its two axes |
|---|---|
| Galactic log A2 and alpha2 | (-0.21, +0.29) |
| ACC and log Omega AST | (+1.6, -2.35) |
| log Omega 0 and log fp | (-1.37, -0.5) |

All three directions are evaluated at each of four centers. The centers are the
LC2 truth and the interior point 75% of the way to each registered endpoint.
Every stencil is inside the frozen parameter box. Compute centered differences
at h = 1/128 and h/2 at fixed observed data for each pair. Use h/2 as primary.
No prior term enters the derivative. The fixed raw coordinate transform has a
constant log Jacobian which cancels in the centered differences.

The simulation starts with the two detector response branches of each source
touching the five bins. Draw independent source phases on P and independent
complex Gaussian source amplitudes on G. The same coefficient propagates to both
days and all selected coordinates. The stationary ACC, OMS, AST and SW are drawn
from their exact finite-window projected component distributions with separate
physical RNG keys. Projecting the linear Gaussian stationary process in moment
form generates its exact marginal. The G and P observations share those
stationary components within a pair. The unit of replication is the entire pair.
Parameter conditions, realizations, and pilot versus confirmation use separate RNG
keys. The scope excludes the locked test set and keeps P6.6.6 jobs paused.

The 32 pairs per condition in the pilot are used for planning. For each
condition the largest pilot SD over the registered methods, paired differences,
directions and G/P determines confirmation N. Plan for 0.25 nat/u half-width
and 80% power to detect 0.5 nat/u from zero at the simultaneous critical level.
Round up to a multiple of 32 with a minimum of 64 and a maximum of 1,024. Freeze
this count before drawing confirmatory samples. If the cap leaves insufficient
precision, report that outcome. The single budget cap is a compute decision and
does not relax the scientific thresholds.

The simultaneous family contains 168 intervals (four conditions, three
directions, two laws, four scores and three same-observation differences from
G-star). Use two-sided Bonferroni Student-t intervals at family alpha 0.05 and
add the measured numerical differences to their half-widths. Each separate ODE
and step-size budget is 0.05 nat/u, one tenth of the preregistered 0.5 nat/u
effect. Differences include both ensembles and the Gaussian analytic mean
control. Passing requires the whole buffered interval in [-0.5, +0.5] nat/u,
combined half-width at most 0.25 and estimated power at least 0.8. A whole
interval beyond that equivalence band establishes a material shift. An
unresolved interval is insufficient evidence. The Student-t intervals refer to
Monte Carlo means of independent draws, and the power calculation is an
approximation. Report the pilot means separately and record sign agreement.

For every Gaussian likelihood used here, its log density is quadratic in the
data. G and P have matched means and covariances, so their **population mean
scores** against each such likelihood agree under the simulator assumptions.
The archived analytic expected finite difference is computed from those
moments and checked against the simulated estimates. Differences between the
two sample means can reflect Monte Carlo fluctuations and their pairing.
This protocol checks whether the score is centered. Physical P higher moments
and posterior coverage require the later nonlinear and posterior checks.

From the repo root use the pinned Triangle Python 3.11 environment with
`src:external/triangle-simulator:scripts/research/route-a` on PYTHONPATH for
`build`. Use the pinned P6 CPU Python 3.12/JAX environment with `src` and
P6.5 diagnostics dependencies for the rest. Use one BLAS thread.

```sh
run=$(mktemp -d)
driver=scripts/research/route-b/audit-tdcii-p66-lc3.py
verifier=scripts/research/route-b/verify-tdcii-p66-lc3.py
"$triangle_python" "$driver" build --out "$run"
"$p6_python" "$driver" models --out "$run"
"$p6_python" "$driver" pilot --out "$run"
"$p6_python" "$verifier" plan --out "$run"
"$p6_python" "$driver" confirmation --out "$run"
"$p6_python" "$verifier" verify --out "$run"
```

For independent recomputation from the archived data use the verifier's
`verify --out` on this directory and give a fresh `--receipt` path. CPU BLAS
and FFT library implementations can change rounding. Compare the numerical
tolerances and decisions on new replays rather than requiring bit-for-bit
identity of simulated floating-point arrays between environments.
