# Route B P4.1 — Frozen analytic controls

P4.1 passed for the equal-arm `fit_081` engineering scope. The controls use the original ten parameters, prior bounds, likelihood-scaled FFT coordinates and four- and eight-day masks from P3.8. The P3.8 replay verified 24 inputs and exactly reproduced all 14 arrays in its portable archive. The proper-complex block-Gaussian draw reproduced its direct log density at the injection with zero observed error.

[Frozen configuration](../../../../configs/research/route-b/p4.1-analytic-controls.json) · [Verifier](../../../../scripts/research/route-b/verify-p4-1-analytic-controls.py) · [P3.8 handoff](../p3.8-handoff/README.md)

## Known answers

The 12-dimensional synthetic probes concatenate two six-channel blocks. The reference and correlated target share all marginal variances and all within-block entries. The target adds two disjoint correlations between the blocks. An independent scalar and bivariate Gaussian formula supplies the known answers. A dense linear solve verifies them at this small dimension.

| Control | Result |
| --- | --- |
| Target equals the reference | Both probes give exact direct log R = 0 |
| Correlated target, joint excursion | Known log R = +0.9505938384641135 |
| Correlated target, opposite excursion | Known log R = −2.1343084818394713 |
| Correct nonzero-center affine map | Maximum absolute log density error below 3e−15 in the toy controls |
| Omit the transformed reference mean | Absolute error at least 1.45 log units across both probes |
| Omit the affine log determinant | Absolute error about 0.340 log units for both probes |

The fixed transform uses `x = W(y - center)` with reference mean `-W @ center` in the transformed coordinates. Add the log absolute determinant to express log density in the original coordinates. The tests use a fixed engineering map. Production whitening statistics will be estimated from an independent training cohort. The exact null defines the same conditional density for target and reference. The simulated `G_matched` remains a regression observation with potential cross-block and pseudo-covariance structure.

## Registered physical candidates and regressions

The registry contains 33 distinct in-prior candidates. These include the injection anchor and eight P3.8 points, 20 single-coordinate points two percent inward from either prior edge, two sound-wave ridge points and two peak-frequency tail points. The ridge uses the weighted principal direction in the two prior-scaled sound-wave coordinates of the exposed E5 seed-260084 archive. The tail probes hold the other coordinates at the E5 weighted center. The separate outside-prior probe records the expected classification for the P4.2 likelihood interface.

The three P3.8 regression observations and the exact block-Gaussian draw were checked at all 33 in-prior points. The maximum absolute disagreement between the original complex A-matched density and the packed real or centered affine evaluations was 2.32e−7 natural log units over 132 observation–parameter evaluations. The registered tolerance is 1e−5. The report records pointwise results and each reference log likelihood relative to the injection anchor.

[Known-answer fixtures](analytic-fixtures.json) · [Candidate registry](candidate-points.json) · [Numerical evidence and hashes](verification.json)

## Replay

Run from the repository root with the pinned CPU environment. Choose a new output directory for each replay.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p4-1-analytic-controls.py \
  --output runs/route-b/p4.1-analytic-controls-replay
```

The command reruns the pinned handoff, then writes the fixtures, candidate registry and verification report. Use these artifacts for P4.2 analytic VP score and divergence checks. The probability-flow ODE, endpoint tolerances and fitted score model have their own later acceptance gates.
