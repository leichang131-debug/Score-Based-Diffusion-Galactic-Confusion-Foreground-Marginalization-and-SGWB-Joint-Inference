# P6.6.6 joint proposal retries

Run order is G B-linear, G B-affine-VP, P B-affine-VP, G Hybrid, P Hybrid.
The G B-linear reconstruction uses archived chains for proposal development.
The LC1-tested likelihood, priors, observations, solver and v1.7 sampling gates
are fixed. Each attempt derives separate fitting, pilot, production and two
confirmation streams. The sampler uses the original exact Hastings correction.

The global candidate is a full-support mixture of ten-dimensional Student-t
components. The local step conditions on the current peak frequency and updates
the other nine coordinates, including OMS, Galactic shape and AST parameters.
A full-dimensional independence step retains peak-frequency movement. Candidate
v1 fits the previous failed G B-linear chain and retains a defensive mixture
from that attempt and from the accepted G A-matched proposal. The latter is
used only in the proposal density.

## Run

Use the pinned P6 CPU environment and the frozen P6.6 evidence. For v1 supply
the default fitting plan and a directory named `G-B-linear-joint-v1`. The exact
source snapshot used for the recorded v1 fit is retained alongside its proposal.
Use the run-specific `proposal.json` and `rng-plan.json` for replay.

```sh
attempt=runs/route-b/p66-joint/G-B-linear-joint-v1
python scripts/research/route-b/fit-tdcii-p66-joint-retry.py --output "$attempt"
P66_RNG_PLAN="$attempt/rng-plan.json" \
  bash scripts/research/route-b/run-tdcii-p66-retry.sh G-B-linear "$attempt" "$attempt/proposal.json"
```

The runner compares the uninterrupted pilot with the pilot resumed at step 137
and verifies a receipt before a formal run can start. A formal run may extend
only through the original first-budget gate. Keep candidate, pilot and final
results as separate artifacts. Proposal selection uses the sampling diagnostics
and does not inspect the known injection value.

## First local screening and A800 deployment

The v1 local pilot ran all four chains for 1,024 steps and replayed exactly
after the registered step-137 split. The independent receipt reports local and
global acceptance of 0.4174 and 0.3874. The lowest-cut crossing counts were
0, 4, 2 and 4, so the pilot failed and no local formal budget was admitted.
The A800 run independently repeats the pilot in the existing pinned CPU
environment. Four target checks including boundary-near peak frequencies
agree with the historical qualification values. The active deployment is
under `/home/disk/sgwb-research/runs/p66-joint-20261209`.

Candidate v2 allocates 18% of the global proposal mass to the fitted lowest
peak-frequency region. The v1 allocation was 2.5%. The same nine-dimensional
conditional update remains in place. The v2 fitting plan requires the
verified v1 crossing failure and registers new master seeds. On A800 the
staged v2 runner waits for v1 to finish, and starts only if v1 independently
fails the same pilot gate. A formal run can start only from a passing pilot.

The completed v2 local replay matched exactly after step 137. All four
lowest-cut crossing counts meet the pilot rule (4, 2, 2, 2). Local and global
acceptance are 0.3441 and 0.2580. The 1,024-step pilot has its own independent
receipt. This admits the candidate as a pilot result. Formal convergence
still requires the original registered budget and diagnostics.

## A800 v2 formal result · 2026-12-09

The A800 v1 pilot independently failed the minimum peak-frequency crossing
rule. V2 passed its 1,024-step pilot and exact restart from step 137. Its
lowest-cut crossing counts were 4, 2, 2 and 2. The resumed pilot used 4,100
likelihood calls in 901.75 s.

The v2 formal attempt finished its first budget at approximately 21:39
China Standard Time. It ran four chains of 12,288 steps, discarded 256 steps
per chain for diagnostics, and used 49,156 full likelihood calls in
11,246.65 s (3 h 7 min 27 s, about 4.37 calls/s). The complete unthinned
checkpoint, logs and audit are indexed by [the archive manifest](G-B-linear-joint-v2/a800/archive.json).
The server and independent local receipts agree on the original decisions.

The formal chain passed the regional gates. Its minimum crossing counts
across chains at -2.95, -2.8 and -2.5 were 32, 192 and 744. The minimum
region ESS was 426.44 and the maximum region MCSE was 0.02276. Formal
acceptance failed on parameter mixing: maximum rank Rhat 1.02712
(`delta_x_amp`), minimum bulk ESS 131.90 (`alpha2`), and minimum tail ESS
20.87 (`alpha2`). The `alpha_ast` bulk/tail ESS were 231.21 / 27.29.
V2 also failed the first-budget extension gate. The confirmation runner
closed without starting either new stream. The failed attempt is indexed
in the first-fit ledger and excluded from the pairwise posterior summaries.

## V3 retry targeting the joint tail

In the v2 A800 formal chain, the second chain spent its last 1,758 retained
steps at one state. The run began with one accepted move and was followed
by 1,757 repeats. The same state was in the upper 5% of `alpha2`
(`-5.70226`) and at the pooled lower 5% boundary of `alpha_ast`
(`-0.994406`, inclusive under the quantile ESS definition). The upper and
lower tail ESS for those two coordinates were 20.87 and 27.29 respectively.
The opposite tails had ESS 6,307 and 8,230. This concentrates the proposal
work on the joint boundary neighborhood rather than the peak-frequency
crossing rule.

The v3 fit uses the v2 and earlier failed attempts as development data. It
balances the four source chains and caps the influence of repeated states
during proposal fitting. The full-support ten-coordinate Student-t mixture
includes dedicated components for the two problematic tails on both sides
of `log_fp=-2.5`, components for all four registered peak regions, and 20%
of the original v2 mixture. Its conditional update varies `alpha1`,
`log_A2`, `alpha2`, `log_Omega_ast`, and `alpha_ast` together. The global
update still varies all ten coordinates. Both updates retain the existing
Hastings correction. The [fit audit](G-B-linear-joint-v3/fit-audit.json)
records both tail ESS values, occupancy and longest visits per chain, and
the numerical check of the conditional Hastings ratio.

The [proposal](G-B-linear-joint-v3/proposal.json) and fresh
[random streams](G-B-linear-joint-v3/rng-plan.json) are frozen before the A800
short chain. The job runs in the existing P6 CPU environment under
`/home/disk/sgwb-research/runs/p66-joint-20261209/joint-retry-20261209/G-B-linear-joint-v3`.
The runner automatically proceeds to the 12,288-step formal budget only
after independent verification of the pilot and exact replay. The original
formal and extension rules apply.

A separately frozen v4 fallback preserves the v3 five-coordinate update and
uses a mixture weighted 80% toward v2, which previously passed the A800
crossing screen. It uses fresh registered trial and production seeds. Its
A800 runner activates only after the v3 independent pilot receipt confirms
a failure of the lowest-frequency crossing gate. See the
[v4 fitting receipt](G-B-linear-joint-v4/fit-audit.json).

## A800 v4 pilot result · 2026-12-09

V4 reached 1,024 steps on each of four chains. The independent verifier
reproduced the exact replay from step 137, excluding the cumulative wall timer.
The resumed pilot used 4,100 full calls in 916.94 s. Local and global acceptance
were 56.82% and 33.10%. Retained crossing counts at `log_fp=-2.95` were
0, 4, 4 and 4. The registered two-per-chain pilot rule therefore rejected
v4 and the runner did not start the formal budget.

During this short run the two targeted coordinates had tail ESS 447.21
(`alpha2`) and 464.26 (`alpha_ast`). Those estimates are for the pilot
and do not establish formal convergence. The complete pilot and replay
checkpoints, server and local receipts, timing and original logs are in
[the v4 archive](G-B-linear-joint-v4/a800/archive.json).

## Fresh-stream agreement

Before any fresh confirmation was run, the
[confirmation plan](../../../../configs/research/route-b/tdcii-p66-joint-confirmation.json)
registered marginal quantiles, three peak-frequency probabilities, five joint
events and a four-combined-MCSE agreement threshold. It supplements the
original separate formal-chain gates. The runner waits for an independently
verified production pass, then runs each reserved stream with its own
dispersed chains and files. The comparison verifies evidence and reports
undefined MCSE as unresolved. The metric calculation was exercised on the
historical accepted P B-linear draws. The new G confirmations are pending.
