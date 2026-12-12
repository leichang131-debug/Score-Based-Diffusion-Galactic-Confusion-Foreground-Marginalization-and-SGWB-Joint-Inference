# LC2 · Same-coordinate known-answer likelihood audit

**Decision.** The numerical and generator identity checks passed. The two frozen
physical B-linear weights failed the registered G likelihood screen on these
60 coordinates. Keep the original P6.6.6 long chains paused. This is a
development result for one G/P pair, six directions and two P-trained weights.

| Known answer | Result | Frozen criterion |
|---|---|---|
| Block-Gaussian zero residual | Analytic control passed. Three fitted VP-affine seeds had low-time score RMSE 0.0112–0.0120 | Score RMSE ≤ 0.05 |
| Correlated Gaussian, generic candidates | 0/9 passed. Pair RMSE 3.195–3.709 nat | ≤ 0.5 nat and ≤ 50% of the zero-correction RMSE |
| Correlated Gaussian, structured controls | 6/6 passed across legacy and fresh splits. Pair RMSE 0.112–0.162 nat | Same Gaussian limits |
| Matched mixture, generic candidates | 0/9 passed. Pair RMSE 0.723–0.772 nat | ≤ 0.1 nat and ≤ 70% of the zero-correction RMSE |
| Matched mixture, structured controls | 6/6 passed across legacy and fresh splits. Pair RMSE 0.00075–0.00487 nat | Same mixture limits |
| Physical G, two B-linear weights | 0/2 passed. A-matched RMSE 0.372 nat. B-linear RMSE 1.461 / 1.562 nat | Inherited Gaussian screen gives 0.186 nat on these points |

The physical comparison covers **25 points** and has a maximum production–strict
parameter-pair error of 2.22e-9 nat. Independent SciPy evaluation of the G oracle
agrees within 9.00e-10 nat and recomputation from the stored B moments agrees within
4.55e-13 nat. The registered full-density B values agree on overlapping grid points.
The five generator components use 218,547 sources for DWD and frozen response and
window settings. The largest replay peak-relative error is 2.01e-16 and the DWD
left-covariance relative error versus the P6 moment calculation is 2.08e-15.
The physical path propagation and density evaluation took 163.4 s on local CPU,
following 41.7 s to build and verify the oracle.

The table gives changes in raw 60-coordinate log density from the truth point on
the observed G, in nat. Each row is the registered endpoint of its scan.

| Direction | A-matched | Exact G | B-linear 2605683 | B-linear 2605681 |
|---|---:|---:|---:|---:|
| Galactic log A2 | +1.171 | +0.779 | +2.084 | +2.178 |
| Galactic log A2 / alpha2 | +1.319 | +0.450 | +3.914 | +4.358 |
| SW amplitude / peak frequency | +0.318 | +0.348 | -0.218 | -0.056 |
| ACC / AST amplitude | +0.103 | -0.229 | +0.947 | +1.343 |
| AST amplitude / index | +0.920 | +1.010 | +0.830 | +1.235 |
| OMS amplitude | +0.166 | +0.294 | +0.984 | +1.042 |

In this projection, the exact Gaussian prefers the joint Galactic endpoint by
0.450 nat and B raises it by 3.914–4.358 nat. For ACC–AST, the exact reference
penalizes the endpoint by 0.229 nat, while both B weights favor it. Setting the
learned mean to the physical zero mean changes the endpoint-relative Galactic
joint score by less than 0.09 nat. The archived quadratic and determinant
components support further covariance attribution. The full-data SW corner has
a large learned preference in the earlier scan, and the 60-coordinate result
constrains only the selected bins. P results give descriptive differences from
the matched second moments. Prior-predictive and physical P calibration remain
open. LC3 can now check these directions across independent simulator draws.
A full-layout G-trained candidate was outside this audit's finite-coordinate
controlled training and remains a separate experiment.

[Independent receipt](verification.json) · [Physical results](physical.json) ·
[Oracle identity and timing](oracle.json) · [G covariance components](oracle.npz) ·
[Frozen B marginal moments](affine-marginals.npz)

This audit uses `tdcii-p6-gp-development-000001`, the two-day equal-arm time-domain
development observation, and both frozen P-trained B-linear weights (2605683 and
2605681). The [protocol](../../../../configs/research/route-b/tdcii-p66-lc2.json)
registers the truth and four points on each of six directions. Projection selects
retained bin indices 0, 1, 197, 198 and 394 on both days and all XYZ channels.
Both the phase population P and the Gaussian amplitude population G use the same
source catalogue and the same ACC/OMS/AST/SW realization.

The G oracle sums the finite-window stationary moments and the DWD moments with
the pseudo-covariance retained. Its construction uses the P6 generation inputs.
The builder checks the cached P3 moments, replays all five P6 components and
checks the saved FFT bundles. On P, this reference supplies a Gaussian
second-moment comparator.

For B-linear, write the full probability-flow ODE in A's moving eigen-coordinates
as `z' = L(t) z + b(t)`. For the selector S, integrate
`K' = -K L`, `c' = -K b`, with `K(0)=S`, `c(0)=0`.
Then the selected initial coordinates satisfy `S z(0)=K(T) z(T)+c(T)`.
The registered standard-normal endpoint in the model coordinates becomes a
Gaussian with diagonal covariance in the terminal moving coordinates. The
resulting selected mean and covariance define the marginal of the **full**
B-linear flow. All three densities use the same affine map at each parameter,
and the map's log absolute determinant is included to report raw FFT densities.
The reverse-flow check uses terminal probes and direct full-state integration.
The full 4,740-coordinate likelihood is replayed at overlapping grid points as a
separate identity check.

The three learning controls use the previously registered P5 thresholds.
Block-null checks the trained VP-affine control's score RMSE against 0.05, with a
separate analytic zero-residual PF check. For the correlated Gaussian, both the
0.5 nat pairwise RMSE bound and the 50% zero-correction bound apply. For the
matched mixture, the limits are 0.1 nat and 70%. Generic residual architectures
and control-specific structured fits have distinct verdicts. On the observed G,
the Gaussian learning gate is also reported as a finite-probe screen for the two
physical B-linear weights.

## Replay

Use the pinned Triangle Python environment for the oracle stage and the pinned
P6 CPU Python 3.12/JAX environment for the physical stage and learning controls.
Append `scripts/research/route-a` and `external/triangle-simulator` to `PYTHONPATH`
in the Triangle environment. Include `src` in both environments. Use one BLAS
thread. In the following commands `triangle_python` and `p6_python` name those
interpreters. The original evaluation-only component archive is local. Its
SHA-256 is bound by the published `observation/generation.json`. The scope
excludes the locked test data.

```sh
tmp=$(mktemp -d)
config=configs/research/route-b/tdcii-p66-lc2.json
driver=scripts/research/route-b/audit-tdcii-p66-lc2.py
"$triangle_python" "$driver" oracle --config "$config" --out "$tmp" \
  --evaluation "${LC2_ORIGINAL_EVALUATION_ARCHIVE:?set the original local P6 component archive}"
"$p6_python" "$driver" physical --config "$config" --out "$tmp"
"$p6_python" scripts/research/route-b/verify-tdcii-p5-learning-error.py --run-dir "$tmp/generic"
"$p6_python" scripts/research/route-b/verify-tdcii-p5-structured-learning-repair.py --run-dir "$tmp/structured"
"$p6_python" scripts/research/route-b/train-tdcii-p5-known-answers.py \
  --run-dir "$tmp/zero-replay" --followup configs/research/route-b/tdcii-p5-vp-affine-confirmation.json
mkdir "$tmp/block-null"
"$p6_python" - "$tmp" <<'PY'
import json
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1])
source, destination = root/"zero-replay", root/"block-null"
report = json.loads((source/"verification.json").read_text())
report["runs"] = [r for r in report["runs"] if r["identity"]["case"] == "block_null"]
for record in report["runs"]:
    seed = record["identity"]["seed_index"]
    shutil.copy2(source/f"block_null/B-affine/seed-{seed}/ema.npz", destination/f"seed-{seed}.npz")
(destination/"verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
PY
"$p6_python" scripts/research/route-b/verify-tdcii-p66-lc2.py \
  --archive "$tmp" --receipt "$tmp/verification.json"
```

The read-only receipt can also be generated from this committed archive
by selecting it with `--archive` and a fresh receipt path.
