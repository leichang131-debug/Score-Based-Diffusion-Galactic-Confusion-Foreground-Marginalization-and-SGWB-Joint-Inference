# P6.5 final batched-kernel follow-up

The [closure protocol](../../../../configs/research/route-b/tdcii-p6-closure.json) freezes datasets, RNG namespaces, budgets and gates before the follow-up. The physical data are the same first TDC II two-day, equal-arm G/P development pair. The B-linear weights, FFT layout, prior and adaptive tolerances are inherited from [the qualified P6.5 runs](../p6-tdcii-sampler-mixing/README.md). The repeat is independent in RNG streams and retains the original proposal for each fitted cell.

## Acceptance tests

1. **Final transition.** The production transition is reused directly with a Student-t independence proposal for a product Beta density and a two-component Beta mixture. Each test uses four chains and verifies analytic means and the mass below 0.5, with the Jacobian for the logit coordinate. Both estimates must agree within three MCSE, with absolute probability error at most 0.03. The split process must reproduce the full trace, actions, cached state and RNG exactly. The usual rank Rhat and ESS thresholds also apply.
2. **Fault recovery.** A nonfinite fixed-mesh result must trigger adaptive DOP853. For a successful fallback, the returned density must match a fresh strict evaluation. For an injected failure, the last valid checkpoint must keep its hash and the error receipt must record the solver failure separately. Restarting in a fresh process from that checkpoint must reproduce an uninterrupted 40-step run split after step 19. A floating-point prior-edge rejection must retain the state and bypass both ODE solvers.
3. **P fairness control.** Direct and delayed acceptance use the same archived proposal, same starting points, prior, observations, learned likelihood and final solver. Each executes 2,048 transitions per chain, including 256 warmup. The runs are executed sequentially on the same arm64 CPU. Both stages' acceptance, full likelihood evaluations, mesh and adaptive RHS calls, wall time and minimum parametric ESS/hour are reported. The ESS/hour numbers have a posterior-efficiency interpretation only if the prescribed convergence gates pass.
4. **Independent-seed repeats.** Each method runs four fresh chains with fixed budgets of 8,192 transitions per G chain and 12,288 per P chain. Acceptance requires max rank Rhat at most 1.01, minimum bulk ESS at least 400, minimum tail ESS at least 200, at least eight retained crossings per chain and region MCSE at most 0.05. The region estimate must also agree with the respective archived P6.5 chain within three combined MCSE. Failure does not change these gates. The cost records are timed loop measurements. They exclude separate proposal fitting and initialization.

A separate density check probes both sides of the switch from fixed RK4 to strict DOP853 and the registered 3 × 3 peak-frequency/amplitude grid. The tolerance is 0.1 nat on differences of log-likelihood errors between candidates.

## Executed controls

- The [known-answer receipt](oracle/oracle.json) records four passing cases and exact cross-process continuation at step 4,133. The largest mean error was 1.51 MCSE and the largest absolute region-mass error was 0.00985. All four repeated-trace checks include the actual rejection labels.
- The [physical fault receipt](failure/failure.json) records a nonfinite RK4 result, successful strict and screen fallbacks, a separate prior-edge rejection, and a deliberately failed strict fallback at step 20. The saved step-19 hash was preserved and the recovered 40-step trace matched the continuous trace exactly.
- The [numerical boundary receipt](boundary.json) contains 20 points spanning the RK4/adaptive switch and nine peak-grid points per law. The switch error was 0.00527 nat for G and 0.00567 nat for P. The grid error was at most 0.00036 nat. All are below 0.1 nat.
- The [P fixed-budget cost comparison](fair/P/audit.json) matched the proposal, four starts and all target identities. Delayed acceptance used 2,589 full evaluations versus 8,196 for direct MH, and 890,496 total ODE RHS calls versus 1,604,894. The stage-one pass fraction was 31.56% and the conditional stage-two acceptance was 93.23%. Timed loops took 138.3 s and 195.8 s respectively. A [second serial timing](fair-isolated/P/audit.json), started after the four repeat jobs ended, took 140.2 s and 208.8 s. The two timing trials reproduced the same draws, actions, terminal states and RNGs exactly. Neither fit passed the posterior gates at this budget, and the delayed chain mixed worse. This experiment establishes fixed-budget cost only.

## Independent-seed results

| Law and kernel | Steps per chain | Max rank Rhat | Min bulk ESS | Min tail ESS | Longest rejection streak | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| G direct MH | 8,192 | 1.00460 | 2,492.3 | 908.6 | 149 | Yes |
| G delayed acceptance | 8,192 | 1.00643 | 1,061.7 | 553.0 | 272 | Yes |
| P direct MH | 12,288 | 1.02009 | 164.4 | 52.7 | 1,504 | No |
| P delayed acceptance | 12,288 | 1.01677 | 241.2 | 52.1 | 1,523 | No |

The [G](repeat/G/audit.json) and [P](repeat/P/audit.json) archives retain every chain and every predeclared diagnostic checkpoint. Both P fits crossed the peak-frequency boundary hundreds of times per chain. For both methods the limiting tail ESS was the sound-wave peak frequency. Both agreed with their corresponding original estimates within three combined MCSE. The repeat still failed rank Rhat and both ESS gates. It establishes seed sensitivity on the first P development observation and does not qualify either frozen P kernel for unattended posterior production. The two longest rejection streaks occurred near the lower prior boundary for the peak frequency. Their log target-to-proposal ratios exceeded the median of 64 fresh proposal draws by 7.76 and 7.20 nat. This is consistent with insufficient proposal mass in that part of the joint posterior. The [rejection audit](repeat/P/rejection-audit.json) is descriptive. A better proposal or a different target-preserving sampler requires a separate frozen validation under a new seed. No failed chain was replaced or omitted from this follow-up.

## Replay

From the repository root, with the [pinned diagnostics overlay](../p6-tdcii-sampler-preflight/README.md):

```sh
work=runs/research/route-b/p6-tdcii/p6.5
py=environments/taiji-sgwb-time-domain/.venv/bin/python
out=$(mktemp -d /tmp/tdcii-p65-closure.XXXXXX)
export PYTHONPATH="src:$work/diagnostics-site"
export JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/tdcii-p65-mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
scripts=scripts/research/route-b
"$py" "$scripts/verify-tdcii-p6-final-kernel.py" validate --output "$out/oracle"
"$py" "$scripts/verify-tdcii-p6-failure.py" validate --output "$out/failure"
"$py" "$scripts/verify-tdcii-p6-boundary.py" --report "$out/boundary.json"
"$py" "$scripts/run-tdcii-p6-closure.py" fair P --output "$out/fair/P"
"$py" "$scripts/audit-tdcii-p6-closure.py" fair P --input "$out/fair/P"
for law in G P; do
  "$py" "$scripts/run-tdcii-p6-closure.py" repeat "$law" --output "$out/repeat/$law"
  "$py" "$scripts/audit-tdcii-p6-closure.py" repeat "$law" --input "$out/repeat/$law"
done
```
