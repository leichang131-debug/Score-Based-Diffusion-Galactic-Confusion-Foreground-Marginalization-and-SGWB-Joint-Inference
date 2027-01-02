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

The physical label is the negative fourth cumulant for each fixed axis. Two contractions use uniform-phase moments and four weighted rays. Each route uses outward arithmetic bounds and a positive endpoint lower bound in its relative error test. The arithmetic intervals must overlap. The covariance chart uses the same positive-diagonal Cholesky as the registered observations. The dominance of the foreground covariance by the full Gaussian covariance bounds the effect of whitening error on each label.

The per-axis limits are 4 × 10⁻¹¹ for arithmetic, 2 × 10⁻¹¹ for whitening, 4 × 10⁻¹¹ for source error, and 10⁻¹⁰ for their sum. Rebuilt binary64 coefficients define the numerical source target, so the source error term is zero for this target. The [historical SHA-256 rejection](../v193-step065a-numerical-repair/input-rejection.json) and the earlier three center failures remain in their original records. Tensor improvements, model capacity and physical inference are evaluated in subsequent tasks.

The [dense pilot proof](../../../../configs/research/route-b/v1961-d3-admission/axes-protocol.json) certifies the first two centers using a compensated full inverse. The [projected proof](../../../../configs/research/route-b/v1961-d3-admission/projected-axes-protocol.json) freezes the remaining 37 and solves for the 256 registered axis right-hand sides. The [projected bridge](axis-methods/d3-003-projected-bridge.json) budgets both residual forms and checks independent whiten-first projections from source coefficients. The production proof retains the compensated covariance and factor construction. It changes the cost of applying the factor to these directions while preserving the same covariance target and error budgets.

## Initial checkpoint

The [independently joined checkpoint](checkpoint/decision.json) signs three of the four gates. Both dense controls, d3-000 and d3-001, passed all 512 of their 9,984 registered endpoints. The largest arithmetic, whitening and total relative bounds are 9.183 × 10⁻¹³, 7.153 × 10⁻¹³ and 1.634 × 10⁻¹². The pending denominator remains registered. Development B and confirmations A and B are sealed. The original LC5.9 and P6.6.6 chains remain paused. No physical fitting has started.

## Replay

From the repository root, use the project Python environment with the inherited BLAS settings. The executors require fresh output files for new receipts. Archived observations and protocol pins support replay without opening any reserved stream.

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
python "$scripts/audit-tdcii-v1961-d3-projected-axes.py" aggregate --out "$axis_replay"
# Compare a completed run to axes/axis-bounds.csv, or the two-center checkpoint
# to checkpoint/axis-bounds.csv when replaying exactly its two center payloads.
# Use the complete axes/formal-axis-audit.json for the final joined replay.
python "$scripts/verify-tdcii-v1961-d3-admission.py" --out /tmp/tdcii-d3-closeout-replay.json
```

The isolation audit replays the stationary transform from the pinned spectral and grid metadata. The axis executor takes the rebuilt bank directory through its command-line option. Its aggregation checks both contraction methods, the full denominator and the covariance and observation pins.
