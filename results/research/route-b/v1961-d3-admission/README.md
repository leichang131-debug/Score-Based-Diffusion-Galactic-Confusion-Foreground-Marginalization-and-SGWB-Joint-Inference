# D3 physical admission on the reconstructed two-day chart

The [frozen protocol](../../../../configs/research/route-b/v1961-d3-admission/protocol.json) implements the admission conditions in the [v1.9.6.1 supplement](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.1.pdf). The earlier [.3/.4 numerical handoff](../v195-step065a-a800-handoff/final/numerical-handoff.json) and [independent D2 confirmation](../v1961-d2-independent-confirmation/closeout.json) are bound as prerequisites.

## Fixed roster and physical data

| Role | Whole centers | Pairs per center | G/P pairs |
| --- | ---: | ---: | ---: |
| Fit | 13 | 16 | 208 |
| Selection | 13 | 16 | 208 |
| Independent development retest | 13 | 16 | 208 |
| Total | 39 | 16 | 624 |

One center per role in each of the original 13 strata is the development admission design. Every center and role was registered before the observations were drawn. Later population experiments have their own sample-size requirements. All roles use the original ten-parameter prior, a two-day equal-arm window with 395 bins per day, 4,740 real XYZ coordinates, and the original two groups of 128 axes. The checked reconstructed library contains 218,547 sources in 720 batches and seven foreground bands. The physical source roster, epoch, response and chart are common deterministic inputs. Within each pair, the G and P arms share their stationary realization.

The [registry](registry.json), [bank recheck](bank-recheck.json), [generation ledger](generation.json), per-center observation arrays and receipts, and [isolation audit](isolation.json) cover the complete new roster. The audit checks parameters, source phases, instrumental innovations, transformed common stationary realizations, raw observations and random keys at the whole-center level. The inherited stationary term combines ACC, OMS and SGWB in a single Gaussian draw. Historical open development A is checked through independently replayed draw fingerprints and its signed observation identities. The older 06.4 archive supplies an additional parameter and random-root denylist. Its original raw observations and the transformed stationary vectors of historical open development A were outside the replay scope.

## Physical labels and error budgets

The physical label is the negative fourth cumulant for each fixed axis. Two contractions use uniform-phase moments and four weighted rays. Each route uses outward arithmetic bounds and a positive endpoint lower bound in its relative error test. The arithmetic intervals must overlap. The proof binds each raw G/P pair to its registered full covariance D and the Cholesky chart defined by that covariance. The dominance of the foreground covariance by the full Gaussian covariance bounds the effect of whitening error on each label.

The per-axis limits are 4 × 10⁻¹¹ for arithmetic, 2 × 10⁻¹¹ for whitening, 4 × 10⁻¹¹ for source error, and 10⁻¹⁰ for their sum. Rebuilt binary64 coefficients define the numerical source target, so the source error term is zero for this target. The [historical SHA-256 rejection](../v193-step065a-numerical-repair/input-rejection.json) and the earlier three center failures remain in their original records. Tensor improvements, model capacity and physical inference are evaluated in subsequent tasks.

The [dense pilot proof](../../../../configs/research/route-b/v1961-d3-admission/axes-protocol.json) certifies the first two centers using a compensated full inverse. The [projected proof](../../../../configs/research/route-b/v1961-d3-admission/projected-axes-protocol.json) freezes the remaining 37 and solves for the 256 registered axis right-hand sides. The [projected bridge](axis-methods/d3-003-projected-bridge.json) budgets both residual forms and checks independent whiten-first projections from source coefficients. The [hybrid supplement](../../../../configs/research/route-b/v1961-d3-admission/hybrid-axes-protocol.json) assigns 23 of the remaining centers to an exact-leading-limb inverse-anchor check. The [same-center bridge](axis-methods/hybrid/hybrid.json) checks 256 labels and 4,096 sentinel projections. The accepted methods keep the fully compensated factor product and the same covariance target and error budgets. Lane failures permit the registered higher-precision fallback on the original center. The [method audit](axis-methods/hybrid/summary.json) also records an unsuccessful trial that weakened both anchor products. It failed all 256 axial checks and was excluded from the production proof.

## Final admission

The [joined decision](closeout.json) signs **4/4 D3 prerequisites**. Independent isolation found zero reused identities among the three new roles or against the 52 open development-A centers. All 39 centers and **9,984/9,984** same-chart endpoints passed without a production fallback. The two arithmetic contraction intervals overlap at every axis. The [axis table](axes/axis-bounds.csv), [formal audit](axes/formal-axis-audit.json) and [independent exact-rational reread](axes/execution-cost-audit.json) bind every endpoint to the registered observation and covariance. The maximum relative bounds were 1.459 × 10⁻¹² for arithmetic, 7.153 × 10⁻¹³ for whitening, zero for the defined source input, and 1.957 × 10⁻¹² in total.

The [terminal lane ledger](axes/terminal-lanes.json) records all 39 receipts. Median per-center wall times were 441.80 s for the full inverse, 241.35 s for the projected solve and 212.84 s for the hybrid route under the observed loads. The continuation took 47 min 12 s by the lane clock. The per-center work totaled 2.35 CPU hours. The [initial checkpoint](checkpoint/decision.json) is retained with its original partial denominator.

D3 may proceed with the registered two-day, 4,740-real-coordinate development cohort when the fitting phase is launched separately. The phase is still unopened. The original SHA-256 failure remains recorded. Development B, confirmation A and confirmation B remain sealed. The original LC5.9 and P6.6.6 chains remain paused.

## Initial checkpoint

The [independently joined checkpoint](checkpoint/decision.json) signs three of the four gates. Both dense controls, d3-000 and d3-001, passed all 512 of their 9,984 registered endpoints. The largest arithmetic, whitening and total relative bounds are 9.183 × 10⁻¹³, 7.153 × 10⁻¹³ and 1.634 × 10⁻¹². The pending denominator remains registered. Development B and confirmations A and B are sealed. The original LC5.9 and P6.6.6 chains remain paused. No physical fitting has started.

## Replay

From the repository root, use Python 3.11.14, NumPy 1.26.4, SciPy 1.13.1 and the inherited single-thread BLAS settings. The executors require fresh output files for new receipts. Archived observations and protocol pins support replay without opening any reserved stream.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=results/research/route-b/v1961-d3-admission
scripts=scripts/research/route-b
shasum -a 256 -c "$work/freeze.sha256"
python "$scripts/audit-tdcii-v1961-d3-formal-axes.py" known-answers
python "$scripts/audit-tdcii-v1961-d3-formal-isolation.py" --out /tmp/tdcii-d3-isolation-replay.json
cmp /tmp/tdcii-d3-isolation-replay.json "$work/isolation.json"
axis_replay=$(mktemp -d)
find "$work/axes" -maxdepth 1 \( -name '*-axes.npz' -o -name '*-axes.json' -o -name '*-projected-attempts.json' \) \
  -exec cp {} "$axis_replay/" \;
python "$scripts/audit-tdcii-v1961-d3-hybrid-axes.py" aggregate --out "$axis_replay"
cmp "$axis_replay/axis-bounds.csv" "$work/axes/axis-bounds.csv"
cmp "$axis_replay/formal-axis-audit.json" "$work/axes/formal-axis-audit.json"
python "$scripts/summarize-tdcii-v1961-d3-axis-execution.py" --out "$axis_replay/execution-cost-audit.json"
cmp "$axis_replay/execution-cost-audit.json" "$work/axes/execution-cost-audit.json"
python "$scripts/verify-tdcii-v1961-d3-admission.py" --out /tmp/tdcii-d3-closeout-replay.json
cmp /tmp/tdcii-d3-closeout-replay.json "$work/closeout.json"
```

To recompute a center, use `run-center --center CENTER --bank BANK --out OUTPUT` with the executable assigned in the three proof protocols. The [lane runner](../../../../scripts/research/route-b/run-tdcii-v1961-d3-axis-lanes.py) resumes across already closed centers and records interruption and execution status. Its `--plan-only` option reports the roster without computing labels.

The isolation audit replays the stationary transform from the pinned spectral and grid metadata. A different BLAS backend can change the binary covariance fingerprint and trigger rejection. The axis executor takes the rebuilt bank directory through its command-line option. Its aggregation checks both contraction methods, the full denominator and the covariance and observation pins.
