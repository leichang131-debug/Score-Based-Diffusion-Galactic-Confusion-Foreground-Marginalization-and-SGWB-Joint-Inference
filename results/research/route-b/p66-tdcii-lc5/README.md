# LC5.1–LC5.3 · TDC II likelihood calibration diagnostics

The [v1.8 plan](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.pdf) governs this experiment. The [protocol](protocol.md) and [configuration](../../../../configs/research/route-b/tdcii-p66-lc5.json) were committed as `7e763e1` before the physical evaluations. P6.6.6 long-chain retries remain paused.

| Stage | Disposition | Evidence |
| --- | --- | --- |
| LC5.1 | Registered | [Frozen centers, stencils and random streams](registration.json) · [Protocol](protocol.md) |
| LC5.2 | Completed and passed numerical replay. Both B-linear seeds still exhibit conditional score shifts. | [Quadratic and log determinant terms](attribution.json) · [Frozen coefficients and solver record](model-moments.json) |
| LC5.3 | Stable dense reference passed on all 13 registered bands. Hard truncation at radii 2 and 8 failed positive definiteness on some bands. | [Scale and initial checks](scale.json) · [Stable dense verification](dense-stable.json) · [Recomputed approximation metrics and input hashes](verification.json) |

## Observations, coordinates and archived inputs

The generator uses the verified TDC II training source catalogue and the 218,547 guarded rows selected by P2/P3. The two-day equal-arm orbit, response, PSDs, Hann window, FFT normalization and source leakage radius are inherited from the frozen P6 G/P law. The new joint interior center has 13 evaluation points. The physical sample contains 64 independent pairs, with shared ACC/OMS/AST/SW draws within a pair and separate foreground random streams. The foreground phases or complex coefficients for a source stay coherent across days and frequencies.

The [generator receipt](generator.json) binds the source rows, [paired real observation arrays](diagnostic.npz), dense cache fingerprints and per-observation hashes. The dense operator contains across-day, across-frequency and nonzero pseudo-covariance terms. Each raw complex coefficient is stored in the conditioned basis as Re(U XYZ), −Im(U XYZ), in day/bin/coordinate order, with det U = 6. The likelihood arrays include the corresponding Jacobian. The DWD and noise projection checks reproduce the five LC3 frequencies and check the full-window matrix action. Both frozen B weights were evaluated at two solver tolerances. The 95% intervals and power thresholds in v1.8 remain the criteria for independent confirmation. The reserved stream was not drawn.

## Coordinate correction uncovered by the adapter check

LC3's archived model-moment conversion used diag(U, −U) on the output of inverse fixed whitening. The inverse already returns the representation with negative imaginary parts. Only diag(U, U) is needed there. When the original conversion was tested against the directly conditioned A blocks on fresh data, the five-frequency density differed by up to 1.091 nat. That initial comparison was rejected. The stored physical FFT observations and covariance from the signal generator were already in the correct convention.

The [LC3 replay](lc3-packing-recheck.json) corrects only model means and covariances. It reevaluates the original 48 raw B tests with their 168-test family critical value, refreshed numerical buffers and power. Mean scores change by up to 0.11243 nat/u. The original classification of each test survives (46 material shifts, 2 insufficient). The archived LC3 tables and v1.8 figures are historical values. Their exact plotted ordinates should be cited with this correction. The separate [LC2 replay](lc2-packing-recheck.json) checks 100 sets of reported densities, with maximum error 4.55e−13 nat. LC2 maps the oracle from raw [+Re, +Im] coordinates into fixed-whitened [Re, −Im] coordinates and needs that sign conversion. LC1 full-target and historical chains do not call the LC3 moment projection.

## LC5.2 · Which terms move the likelihood?

For each of the four original centers and the new joint interior center, the archive reports both seeds, three directions, two step sizes and six counterfactuals. Each row contains the derivative of the determinant term and the quadratic term. Sample means for G and P and their analytic expectation under shared moments are recorded separately. The archived LC3 means replay to 1.2e−10 nat/u before coordinate correction. All new step and solver differences are below the 0.05 nat/u numerical budgets.

The small-step moment expectations at the new center follow. The analytic expectation is the same in G and P for a Gaussian model with fixed first two moments.

| Direction | Learned B0 / B1 (nat/u) | Zero learned mean | Exact covariance across the stencil, retain learned mean |
| --- | --- | --- | --- |
| Galactic log A2–alpha2 | +3.064 / +3.149 | +2.937 / +3.031 | +0.071 / +0.047 |
| ACC–AST | +0.903 / +1.166 | +1.069 / +1.278 | −0.212 / −0.169 |
| Sound-wave amplitude–peak frequency | −0.949 / −0.748 | −0.812 / −0.644 | −0.139 / −0.127 |

Replacing only covariance derivatives while keeping the learned midpoint produces larger Galactic shifts, about +7.51 and +7.58 nat/u. Replacing the midpoint and preserving learned derivatives removes most of the mean shift at this center. That counterfactual sets the mean to the exact zero mean at the center and changes the values away from it via the learned derivative. Agreement of the mean derivative alone still permits errors in likelihood ratios and per-observation scores.

## LC5.3 · Contiguous bands and full two-day covariance

At 16, 32, 64 and 128 bins, low-edge, middle and high-edge windows were evaluated. The 395-bin window covers all 4,740 real coordinates. The initial diagonal-scaled Cholesky/LU comparison exceeded 1e−7 nat at low-edge 128 bins and full 395 bins. The follow-up applies a fixed Cholesky factor at the new center by congruence, retains its determinant, and rechecks Cholesky and general LU on every window, without diagonal loading. This keeps the observations, moments and thresholds fixed. The two factorization results agree on the 395-bin window to about 3e−11 nat. The original residuals are in `scale.json` and the center-whitened results in `dense-stable.json`. [Stable normalized densities](dense-stable-loglike.npz) · [Initial and structured densities](scale-loglike.npz)

| 395-bin mode | Parameter-pair RMSE on G (nat) | Largest of three G direction RMSEs (nat/u) |
| --- | ---: | ---: |
| Frozen A-matched | 0.08762 | 14.86 |
| Within-day dense | 0.009323 | 1.448 |
| Full covariance with pseudo-covariance removed | 0.0000342 | 0.00564 |
| Across-day, frequency radius 32 | 0.01293 | 2.520 |
| Across-day, frequency radius 64 | 0.000207 | 0.0379 |
| Across-day, frequency radius 128 | 0.0000160 | 0.00249 |

The full-window G screen uses `min(0.5, 0.5E0)`, approximately 0.04381 nat, with A-matched as the reference approximation and the stabilized dense finite-window covariance as the comparison answer. Each RMSE pools 78 parameter pairs across the same 64 G draws. P differences are quoted against the corresponding moment comparator. Retaining within-day off-diagonal frequencies removes much of the mismatch, while the cross-day blocks matter for the remaining direction error. Narrow radii can fail to be positive definite. The radius-128 and proper-dense results support the next numerical comparisons. They carry no acceptance finding for posterior calibration, and the plan's scale and likelihood checks still apply when the model or parameter domain changes.

The run used separate pinned CPU environments for Triangle waveform generation and JAX model evaluation. See the receipts for per-stage timings, memory, hashes, and inference solver metadata. In `scale.json` the wall entry for A-matched alone measures retrieval of precomputed likelihoods, so it should not be used for an efficiency comparison. It is included in the whole-window elapsed time.

The [LC5.4 follow-up](../p66-tdcii-lc54/README.md) validates the exact G reference and zero residual on nearby and remote nodes and reports the full-band approximation failures.

## Replay

Run from the repository root. Use the existing Triangle environment for `physical` with `src`, `scripts/research/route-a` and `external/triangle-simulator` on `PYTHONPATH`. For the other stages use the P6 CPU environment with `src` on `PYTHONPATH`. Below, `triangle_python` and `p6_python` are paths to the corresponding Python interpreters. The full matrices require local scratch space and are reproducible from the generator and pinned inputs. Their fingerprints are recorded in `generator.json`.

```sh
root=$(mktemp -d)
driver=scripts/research/route-b/audit-tdcii-p66-lc5.py
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
"$triangle_python" "$driver" physical --out "$root/physical"
"$p6_python" "$driver" models --out "$root/models"
"$p6_python" "$driver" attribution --physical "$root/physical" --models "$root/models" --out "$root/attribution"
"$p6_python" "$driver" scale --physical "$root/physical" --models "$root/models" --out "$root/scale"
"$p6_python" scripts/research/route-b/verify-tdcii-p66-lc5-dense.py \
  --physical "$root/physical" --scale "$root/scale" --out "$root/dense"
"$p6_python" scripts/research/route-b/verify-tdcii-p66-lc5.py
```

The archived verifier operates on the checked-in arrays and independently recomputes the structured likelihood and directional error metrics from the stable reference. The separate coordinate replay commands are `verify-lc2-coordinates.py` and `recheck-tdcii-p66-lc3-packing.py` in `scripts/research/route-b`. Triangle replay can exhibit last-bit variation across BLAS executions. Compare numerical bounds in addition to fingerprints.
