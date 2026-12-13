# LC3 · Independent directional parameter-score calibration

**Decision.** The numerical budgets passed. Both frozen B-linear weights failed
the LC3 mean-score screen on the registered 60-coordinate domain. Of 48 raw B
tests, 46 show a material shift and two are unresolved. All 46 confirmed
shifts have the same sign as their respective 32-pair pilot estimate. The
original P6.6.6 long-chain work remains paused.

**Coordinate follow-up.** The LC5 audit found an extra imaginary sign flip in the historical model-moment projection. A packed-coordinate replay preserves all 48 raw B classifications. The original table retains its historical ordinates. For corrected numerical values, see the [LC5 coordinate correction](../p66-tdcii-lc5/README.md#coordinate-correction-uncovered-by-the-adapter-check).

## Frozen experiment

The [protocol](protocol.md) and [machine configuration](../../../../configs/research/route-b/tdcii-p66-lc3.json)
fix one truth condition, three interior conditions, and the three signed
directions from LC2. The fixed scientific band ±0.5 nat/u is a local directional
tolerance. A score of 0.5 nat/u would produce a first-order 0.5 nat change over
one LC2 endpoint displacement if that slope stayed constant. The observed
score can vary along the path. The assay uses the two-day equal-arm simulator
and the same five frequencies, days and XYZ channels as LC2.

Each condition has 32 pilot pairs and 1,024 fresh confirmation pairs, for
128 pilot and 4,096 confirmation pairs in total. The precommitted sample-size
rule requested 6,688, 4,800, 2,624 and 5,664 pairs before the cap. The
[confirmation plan](confirmation-plan.json) was committed as `3ebe920` before
the fresh draws. G and P in a pair share the stationary process draws.
Physical random amplitudes and phases are new for each pair. The physical
source and transfer moments agree with LC2 within 3.87e-16 relative error.

## Results

All numbers are nat/u. Brackets show the familywise 95% simultaneous intervals
including the numerical buffer. The table shows the truth condition and both
physical laws. The other three conditions are in the independent receipt.

| Direction | Law | G-star | A-matched | B-linear 2605683 | B-linear 2605681 |
|---|---|---:|---:|---:|---:|
| Galactic log A2 / alpha2 | G | +0.083 [-0.169, +0.336] | +0.069 [-0.220, +0.359] | +3.169 [+2.763, +3.575] | +3.439 [+3.017, +3.861] |
| Galactic log A2 / alpha2 | P | +0.089 [-0.162, +0.340] | +0.169 [-0.129, +0.467] | +3.219 [+2.822, +3.616] | +3.481 [+3.070, +3.892] |
| ACC / AST amplitude | G | +0.172 [-0.216, +0.560] | +0.271 [-0.149, +0.691] | -3.383 [-3.901, -2.866] | -2.998 [-3.506, -2.491] |
| ACC / AST amplitude | P | +0.166 [-0.246, +0.578] | +0.220 [-0.223, +0.663] | -3.372 [-3.915, -2.828] | -2.990 [-3.526, -2.454] |
| SW amplitude / peak frequency | G | +0.046 [-0.075, +0.166] | +0.084 [-0.052, +0.221] | -1.619 [-1.796, -1.442] | -1.437 [-1.608, -1.265] |
| SW amplitude / peak frequency | P | +0.034 [-0.095, +0.164] | +0.050 [-0.096, +0.196] | -1.619 [-1.801, -1.437] | -1.429 [-1.605, -1.253] |

| Quantity | Equivalent | Material shift | Insufficient evidence |
|---|---:|---:|---:|
| G_star | 15 | 0 | 9 |
| A_matched | 11 | 0 | 13 |
| A_matched_minus_G_star | 24 | 0 | 0 |
| B_linear_2605683 | 0 | 24 | 0 |
| B_linear_2605681 | 0 | 22 | 2 |
| B_linear_2605683_minus_G_star | 0 | 24 | 0 |
| B_linear_2605681_minus_G_star | 0 | 22 | 2 |

The Galactic direction stays positive across all four conditions and both laws
(B estimates +2.545 to +3.591). The ACC/AST direction reverses at its own
interior condition. For seed 2605683, the G estimate goes from -3.383 at the
truth to +1.503 at that condition. This explains why a local derivative and
a remote endpoint comparison can point in different directions. For the
sound-wave direction the projected scores are negative, including at truth.
The two unresolved raw B tests are both from seed 2605681 at the SW interior
condition. Their means are around -0.53, with intervals crossing -0.5. These
five selected frequencies give a separate constraint from the full-data
endpoint preference in the earlier scan.

A-matched's paired difference from the exact G score passes equivalence on
all 24 comparisons, while the direct estimates are noisier. G-star's analytic
finite-difference means have magnitude below 0.000635 nat/u. Its nine
inconclusive direct tests reflect the registered precision/power requirement.
The analytic expectations lie inside 167 of the 168 buffered intervals. The
single miss is the direct A-matched estimate on G at the ACC/AST interior
condition in the Galactic direction. Its interval is [-0.4844, -0.0032],
compared with a moment expectation of +0.0120 and a paired A-minus-G-star
interval within the equivalence band. The comparison with analytic expectations
is descriptive and is not an additional pass/fail gate.

Since all the currently tested log densities are quadratic in the data and
the two simulated laws have the same moments, the analytic expected
finite-difference scores coincide under G and P. The repeated B shifts
therefore establish a problem within this projected mean/covariance test.
The experiment leaves full-dimensional, high-order P and posterior calibration
open. Both physical B-linear weights were trained on P. A G-trained candidate
would be a separate comparison.

## Verification and artifacts

Maximum h-versus-h/2 difference: 0.002736 nat/u. Maximum ODE strict-versus-tighter
difference: 1.16e-8 nat/u. Each budget is 0.05 nat/u. Independent SciPy
recomputation of every stored density differs by at most 2.28e-12 nat.
The oracle build and affine stencil solves took 28.6 s and 326.9 s on local
CPU. Pilot and confirmation cohort generation plus evaluation took 0.82 s
and 24.0 s. The raw arrays are compact projected simulation evidence and
include no original challenge time series or locked test data. The 47 MiB
per-source response cache is regenerable and retained locally. The committed
`simulator-moments.npz` stores all projected center and stencil covariances
required for independent likelihood and score verification.

- [Independent receipt](verification.json) contains all 168 comparisons, analytical means, pilot signs, CI, precision, power and artifact hashes.
- [Frozen model metadata](models.json) and [simulator metadata](simulator.json) bind the two EMA weights, whitening, source catalogue and LC2 oracle.
- [Pilot cohort](pilot-cohort.json), [confirmation cohort](confirmation-cohort.json) and their NPZ files retain the independent RNG mapping, projected draws and density stencils.
- [Confirmation count plan](confirmation-plan.json) records the prior pilot-driven planning decisions.
- [Random-stream replay](stream-replay.json) verifies byte-identical observations, likelihood stencils and confirmation plan from fresh local processes.
