# P6.5 delayed acceptance and first G/P short chains

P6.5 completed the two-stage transition, known-answer validation and checkpoint replay, likelihood regression on a fresh controlled G/P pair, and a same-target cost and mixing comparison. The physical chains are engineering runs on the two-day equal-arm TDC II pilot. Each law uses the frozen P5 B-linear candidate as its corrected target and the normalized A-matched density as its inexpensive screen. The candidate and the proposal fractions were recorded in the [smoke configuration](../../../../configs/research/route-b/tdcii-p6-physical-sampler-smoke.json).

## Target and transition

For each observation, the fixed B-linear weights and whitening define the full log posterior
`log π(θ) = log p(θ) + log p_G(x|θ) + log R_B(x,θ)`.
The probability-flow ODE evaluates the final two terms in moving Gaussian coordinates. The Gaussian factor is evaluated in the same raw FFT units as the normalized corrected likelihood. The terminal correction retains the standard-normal terminal law. Prior bounds are identical for both methods.

The symmetric random walk first accepts a proposal with probability `min(1, exp(Δ log π̃))`, where `π̃` is the Gaussian posterior. A proposal that passes this screen is evaluated with the corrected target and accepted with probability `min(1, exp(Δ log π − Δ log π̃))`. Each difference is proposal minus current state. The reverse transition has the reciprocal density ratio, so the product of the two acceptance factors preserves the same target as direct MH. The screen and the full target are cached at the current state. The prior check precedes both density calls.

[Sampler implementation](../../../../src/sgwb_diffusion/inference/p6_delayed_mh.py)

## Analytic validation and recovery

Each row used four chains, 2,048 warmup transitions and 16,384 retained transitions per chain. Independent Python processes ran the uninterrupted chains and the chains interrupted at transition 7,331. States, rejection labels, cached densities, RNG state and counts matched exactly except wall time.

| Known target | Sampler | Max rank Rhat | Min bulk ESS | Min tail ESS | Mass of x < 0 |
| --- | --- | ---: | ---: | ---: | ---: |
| Correlated Gaussian | Direct MH | 1.000885 | 5,194 | 7,638 | |
| Correlated Gaussian | Delayed acceptance | 1.001442 | 4,465 | 5,938 | |
| Two-mode Gaussian mixture | Direct MH | 1.000862 | 4,660 | 6,741 | 0.36134 |
| Two-mode Gaussian mixture | Delayed acceptance | 1.001467 | 2,800 | 3,687 | 0.36366 |

All means passed the three-MCSE gate. Both mixture mass estimates passed the three-MCSE and 0.03 absolute gates against the exact value 0.364948. The analytic receipt also includes empirical covariance, per-chain mode-region mass and crossings, counts, and checkpoint hashes. The archive verifier reproduced diagnostics on all resumed chains and checked that an injected numerical failure surfaces as a failure, preserves the state and RNG, and retains the recorded solver cost. It also checked that prior rejection skips the target, a zero-support proxy is rejected, and a changed checkpoint identity cannot be loaded.

[Analytic receipt](oracle.json) · [Resumed chains](oracle-chains/) · [Archive verification](archive-verification.json)

## New observations and numerical gates

The registered development ID is `tdcii-p6-gp-development-000000`. G uses a Gaussian foreground draw and P uses a phase realization of the catalogued sources. ACC, OMS, AST and SW draws are shared between the pair, with independent registered streams across components. The observation difference closes against the foreground difference at a relative error of `9.36e-17`. The archived B-linear bundles contain only FFT data, the frequency axis and the registered run token. The synthesis receipt hashes the separate local evaluation archive. That archive and the P5 locked test set were outside the inference input.

The seven likelihood probes per law cover the bounded data-derived start, both peak-frequency regions, simultaneous zero ACC and OMS, and three joint prior corners. The maximum fast-minus-strict parameter-pair error is **0.004219 nat for G** and **0.001300 nat for P** against a 0.1 nat gate. With the residual disabled, the pair error is below **1.11e-7 nat** for each law against a 0.01 nat gate. At the data-derived center the older and stable learned evaluations agree within 1.7e-9 nat. The older zero-residual calculation shows discrepancies of up to 0.0328 nat at stress points. The stable evaluation is the target of both physical kernels. The bounded optimizer reached the configured evaluation endpoint without reporting convergence for either law, so its result is used only to place starts and probes.

[Generation receipt and FFT bundles](gp/) · [Per-probe and chain receipt](physical.json)

## Same-target short-chain costs and mixing

Both kernels used the same starts within each law, with two chains initialized on each side of `log10(f_p/Hz) = -2.5`. Each of the four chains per row recorded 72 transitions with 24 warmup transitions and reloaded its checkpoint at transition 31. The cached terminal target agreed with a fresh evaluation for all 16 chains. Counts include the initial density call. Summed per-chain wall time includes initialization and transitions on the local arm64 CPU. It excludes generation, the optimizer, checkpoint I/O, tail sweeps and terminal rechecks.

| Law | Sampler | Full calls | ODE RHS calls | Wall seconds | Accepted / 288 | Max rank Rhat | Min bulk ESS | Min tail ESS | Retained peak-band crossings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G | Direct MH | 278 | 113,512 | 36.69 | 77 | 3.663 | 5.21 | 5.00 | 1 |
| G | Delayed acceptance | 93 | 38,058 | 12.47 | 47 | 3.694 | 5.18 | 7.30 | 5 |
| P | Direct MH | 234 | 97,020 | 31.51 | 97 | 3.165 | 5.32 | 5.50 | 0 |
| P | Delayed acceptance | 87 | 36,018 | 11.87 | 41 | 4.578 | 5.04 | 6.46 | 3 |

The screen reduced full calls by **66.5% in G** and **62.8% in P**. Transition wall time fell by factors of **2.94** and **2.65**. The physical chains failed the registered formal diagnostics (`Rhat ≤ 1.01`, bulk ESS ≥ 400, tail ESS ≥ 200). The short-chain timing estimates cost per fixed transition count. Formal efficiency in effective draws per hour requires mixing validation. P6.6 should tune and freeze the proposal on development data, require convergence and reliable peak-region weights on independent G/P pairs, and retain direct MH as a same-target comparator. This pilot supplies no inference on injection recovery, coverage or performance across the three detector configurations.

[Physical checkpoints](physical-chains/) · [P6.1 registered acceptance matrix](../../../../configs/research/route-b/tdcii-p6-matrix.json)

The [P6.5 follow-up](../p6-tdcii-sampler-mixing/README.md) records longer runs with fitted joint proposals and a dedicated convergence assessment.

## Replay

From the repository root, use the base research environment and the [P6.5 diagnostics overlay](../p6-tdcii-sampler-preflight/README.md). The runs used Python 3.12.14, NumPy 1.26.4, SciPy 1.13.1, JAX/jaxlib 0.4.30 and ArviZ 0.21.0. The first G/P pair can be replayed directly from the two archived FFT bundles. Regenerating it uses the P1/P2 TDC II source inputs and Triangle environment already used by P6.3. Use a fresh output root for each replay.

```sh
work=runs/research/route-b/p6-tdcii/p6.5
py=environments/taiji-sgwb-time-domain/.venv/bin/python
evidence=results/research/route-b/p6-tdcii-sampler
replay=$(mktemp -d /tmp/tdcii-p65-replay.XXXXXX)
export PYTHONPATH="src:$work/diagnostics-site"
export JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/tdcii-p65-mpl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$py" scripts/research/route-b/run-tdcii-p6-sampler.py oracle --output "$replay/oracle"
"$py" scripts/research/route-b/run-tdcii-p6-gp-sampler.py \
  --gp "$evidence/gp" --oracle "$replay/oracle/oracle.json" --output "$replay/physical"
"$py" scripts/research/route-b/verify-tdcii-p6-sampler-evidence.py \
  --evidence "$evidence" --report "$replay/archive-verification.json"
# Optional regeneration from the fixed local TDC II and Triangle inputs
"$py" scripts/research/route-b/generate-tdcii-p6-gp.py --output "$replay/gp" --evaluation "$replay/evaluation.npz"
```
