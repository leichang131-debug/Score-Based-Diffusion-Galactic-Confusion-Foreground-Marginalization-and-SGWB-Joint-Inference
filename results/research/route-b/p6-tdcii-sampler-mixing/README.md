# P6.5 follow-up on G/P convergence and peak-frequency mixing

The experiment uses the same two-day equal-arm G/P development pair and the same frozen ten-parameter B-linear weights, preprocessing, whitening and uniform code prior as the [original P6.5 pilot](../p6-tdcii-sampler/README.md). Proposal fitting and acceptance runs use separate RNG streams and separate files. The inference inputs contain FFT coefficients, frequency and run identity. The injection truth and P5 locked observations were outside these runs.

## Frozen transition and numerical evaluator

Write a prior-box coordinate as `theta = lower + width * sigmoid(z)`. The chain density in `z` includes the Jacobian `prod(width * sigmoid(z) * sigmoid(-z))`. This keeps the original uniform prior in code coordinates and allows proposals to approach the bounds. An initial Student-t proposal uses a fitted mode and local Hessian, refined with importance-weighted moments. The refitted independence proposal uses eight Student-t components estimated from the earlier development traces and a defensive broad Student-t component with 4% mixture mass. The development archive hashes and consumed shapes are in each final proposal receipt.

For `r = log q(current) - log q(proposed)`, direct MH accepts with probability `min(1, exp(Δ log target + r))`. Delayed acceptance uses `min(1, exp(Δ log screen + r))` first and `min(1, exp(Δ log target - Δ log screen))` second. Both methods use the same final density for each observation in numerical tolerance. For G they used the same refitted proposal. For P the direct chain qualified with the refitted proposal and delayed acceptance qualified after extending the initial Student-t proposal run. The proposal was frozen within each run. No updating of the proposal or switching of target occurs during retained sampling.

Both stages evaluate the original moving-coordinate VP probability-flow equation and its divergence. The screen uses 12 fixed logarithmically spaced RK4 steps and the final evaluator uses 48, with strict adaptive DOP853 fallback below the registered base-density floor or when the fixed-mesh evaluation is nonfinite. The screen falls back to the finite Gaussian base. Fixed-mesh and strict DOP853 likelihood differences are checked over retained samples covering both peak-frequency regions, randomized prior points, and the original seven stress points. Prior faces have zero mass under the continuous prior and are checked with the original adaptive evaluator.

The acceptance thresholds are the original four-chain rank Rhat at most 1.01, bulk ESS at least 400 and tail ESS at least 200 for every parameter. Additional frozen checks require eight or more retained crossings of `log10(f_p/Hz) = -2.5` in each chain and region-mass MCSE at most 0.05. The two kernels' region masses are compared with the combined MCSE at a factor of three. Region masses describe the two sides of the registered boundary.

[Run configuration](../../../../configs/research/route-b/tdcii-p6-mixing.json) · [P6.1 thresholds](../../../../configs/research/route-b/tdcii-p6-matrix.json)

## Convergence and cost

| Observation and kernel | Transitions per chain | Max rank Rhat | Min bulk ESS | Min tail ESS | Retained crossings by chain | Full calls | Chain wall seconds |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| G direct MH | 3,584 | 1.00772 | 900.4 | 263.8 | 349, 355, 358, 354 | 14,340 | 1,511.8 |
| G delayed acceptance | 4,608 | 1.00835 | 560.3 | 207.7 | 475, 422, 430, 408 | 6,692 | 1,397.4 |
| P direct MH | 5,632 | 1.00705 | 780.4 | 223.4 | 392, 366, 390, 316 | 22,532 | 1,836.8 |
| P delayed acceptance | 9,728 | 1.00591 | 648.3 | 203.3 | 348, 368, 472, 353 | 9,630 | 1,392.0 |

The first 256 transitions per chain are warmup. Calls include initialization. Wall time is elapsed chain-process time on the local arm64 CPU and includes compilation and checkpoint writes during the timed loop. Parallel jobs shared the CPU, and the P comparison used different frozen proposals. These timings document the runs. They do not isolate a speedup from delayed acceptance. Both kernels passed the P exact split-run check over 48 transitions, with a fresh process loading the checkpoint after transition 19. See the [replay receipts](restart/) and the detailed [G](G/audit.json) and [P](P/audit.json) audits.

P delayed acceptance with the refitted proposal failed the convergence criteria at 8,192 transitions per chain. Its [receipt](development/p-delayed-original-budget.json) is retained. A local/global proposal trial also remained unqualified at the diagnostic snapshot before it was stopped. The final P delayed-acceptance chain used its original Student-t proposal and continued beyond the initial 8,192 budget under a recorded extension. This validates sampling on a development pair. Independent injections and broader detector settings are separate experiments.

## Replay

Use the [P6.5 diagnostics environment](../p6-tdcii-sampler-preflight/README.md). Run from the repository root. The proposals are archived and can also be refit from the archived development snapshots. Sampling output goes to a fresh run directory. For a split replay, run once with `--stop-after N` and continue with `--resume` after removing the stop offset or increasing it.

```sh
work=runs/research/route-b/p6-tdcii/p6.5
py=environments/taiji-sgwb-time-domain/.venv/bin/python
evidence=results/research/route-b/p6-tdcii-sampler-mixing
replay=$(mktemp -d /tmp/tdcii-p65-mixing.XXXXXX)
export PYTHONPATH="src:$work/diagnostics-site"
export JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/tdcii-p65-mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for law in G P; do
  mkdir -p "$replay/$law"
  cp "$evidence/$law/"*proposal.json "$replay/$law/"
  "$py" scripts/research/route-b/run-tdcii-p6-mixing.py direct_mh "$law" --output "$replay/$law"
  "$py" scripts/research/route-b/run-tdcii-p6-mixing.py delayed_acceptance_mh "$law" --output "$replay/$law"
  if [ "$law" = P ]; then
    "$py" scripts/research/route-b/run-tdcii-p6-mixing.py delayed_acceptance_mh P \
      --output "$replay/P" --resume --extend-to 16384
  fi
  "$py" scripts/research/route-b/verify-tdcii-p6-mixing.py \
    --input "$replay" --law "$law" --report "$replay/$law/audit.json"
done
```
