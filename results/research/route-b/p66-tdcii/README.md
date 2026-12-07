# P6.6.1–P6.6.4 independent G/P target qualification

**Qualified for P6.6.5 short-chain and restart checks.** The first new pair is
`tdcii-p6-gp-development-000001`, on the registered two-day equal-arm TD grid.
The [protocol](../../../../configs/research/route-b/tdcii-p66.json) and
[40-slot roster](registry.json) were committed in `c6ecaaa` before generation.
Execution order is indices 1, 2, 3, then the historical development index 0.
The roster represents the planned fits. The [slot status](slot-status.json)
separately records target qualification, short-chain acceptance and formal fit
status for all 40 slots. Ten first-pair targets are qualified for short-chain
tests. See the [first-pair sampling ledger](../p66-tdcii-first-fit/slot-outcomes.json) for subsequent restart and formal-fit outcomes.

- [Generation manifest](observation/generation.json) binds all ten observation-only
  NPZ files. Within G and within P, all methods receive identical FFT values.
  The independent replay used the same registered physical random streams.
  G/P component closure is about 1.5e-16, and FFT replay differs by at most
  1.31e-16 relative. Canonical input hashes are exact for the archived files.
  The separate evaluation archives remain local; their SHA-256 values appear in
  the two generation receipts. The P5 locked split was outside these runs.
- [Verification](verification.json) records shape, dtypes, closure, replay,
  failure on wrong hash/frequencies/run token/weights and forbidden truth fields,
  and reloading each of the ten qualified posteriors. The observations store
  unscaled complex XYZ FFT coefficients with factor 645.4875.
  The normalized uniform prior in code coordinates and the logit Jacobian are
  checked together. Both B-linear weight seeds are covered by the
  [admission manifest](admission.json). At launch, pass the receipt digest
  from this pinned manifest or the frozen slot status. The loader checks
  the digest, exact probe coordinates, consistency of saved likelihood
  values, recomputed gates and runtime target identity. Changing the
  digest alone does not admit a failed receipt.
  Generation requires an explicit evaluation path outside the inference root.
- The same 63 probe records (57 distinct points) per target include the SW amplitude–frequency grid, low
  peak-frequency tail, joint prior corners, both ACC/OMS zero, and AST, GB–AST
  and GB–instrument directional differences. The expanded set adds both
  directions on all ten axes and two inward steps plus anchors on both sides
  of the ACC, OMS and peak-frequency bounds. [Directional differences](directional-deltas.json)
  record the center-relative and one-sided boundary comparisons. The two B-linear weight seeds
  evaluated on the new pair are archived separately. The G and P comparisons use
  the same probe coordinates.

| Method | G error (nat) | P error (nat) | Metric |
| --- | ---: | ---: | --- |
| A-original | 1.48e-5 | 5.01e-6 | Max absolute real/complex arithmetic difference |
| A-matched | 2.38e-7 | 2.38e-7 | Max absolute raw/whitened density difference |
| B-affine-VP | 0.003177 | 0.001430 | Max production/reference log-likelihood difference error across pairs |
| B-linear | 0.008554 | 0.004340 | Same |
| B-linear, second weight seed | 0.003052 | 0.004760 | Same |
| Hybrid | 0.008584 | 0.006152 | Same, with tightened solver settings |

All learned targets pass 0.1 nat on the registered parameter pairs. The maximum
zero-residual discrepancy is 9.75e-9 nat. Initial Hybrid errors were 0.16296
and 0.23747 nat and are preserved in [initial-hybrid](initial-hybrid/).
Reduction of tolerances used the same probe set and data; this is numerical
qualification at these probes. Hybrid production uses DOP853 with relative
tolerance 1e-10 and both absolute tolerances 1e-12, compared with 1e-12 /
1e-14 / 1e-14. The other learned targets use the original adaptive tolerances.
Adaptive failures abort rather than changing the evaluated posterior.
The R1 development observation's RK4 threshold is not reused.

The [60-coordinate control](verification.json) evaluates finite-window correlated
and two block Gaussian references on the exact same reduced coordinates using
the existing finite-window cache. It is separate from the full-grid five-method
matrix. The archived learned likelihoods are full-grid densities and are not
treated as densities on the reduced representation.

## Replay

Use the Triangle environment for synthesis and the Full-Covariance environment
for likelihoods. The phase/carrier inputs required by synthesis are the existing
locally staged P1/P2 inputs. For target replay, the archived observation directory
and existing reference fixtures replace the need to rerun synthesis.

~~~sh
id=tdcii-p6-gp-development-000001
work=$(mktemp -d)
ev=results/research/route-b/p66-tdcii
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/p66-mpl
PYTHONPATH=src:external/triangle-simulator environments/triangle-gb/.venv/bin/python \
  scripts/research/route-b/generate-tdcii-p6-gp.py --observation-id "$id" \
  --output "$work/observation" --evaluation "$work/evaluation.npz"
sha=$(shasum -a 256 "$ev/observation/generation.json" | cut -d' ' -f1)
PYTHONPATH=src environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/prepare-tdcii-p66.py --id "$id" --cell P --method B-linear \
  --bundles "$ev/observation" --generation-sha "$sha" --output "$work/target.json"
~~~

`prepare-tdcii-p66.py` exposes `load_posterior` to bind the qualified observation
and method once for repeated log-posterior evaluations in P6.6.5. Pass the pinned digest as `expected_sha256`. Short-chain
mixing, restart on the new targets and physical parameter recovery are subsequent
acceptance steps.
