# P6.6 new-pair sampling evidence

This archive records the first sampling attempts on registered observation
`tdcii-p6-gp-development-000001`. The fixed target permissions come from the
[qualification receipts](../p66-tdcii/admission.json). The
[slot ledger](slot-outcomes.json) separates pilots and formal attempts.
Only passing formal draws enter the posterior and component-spectrum summaries.

The exact reference-versus-resume comparison uses the uninterrupted chain and a
separate process restarted at step 137. The archive records the equality of all
NPZ fields except timing. Trial evidence includes failed acceptance or crossing
checks and failed formal mixing. The proposal remains fixed during each run.
A candidate change creates a distinct attempt directory and the failed draws
remain development evidence.

The tested bare fixed meshes at 48, 96 and 192 steps did not meet the 0.1 nat
parameter-pair limit in the extended probe set. The sampling entry point continues
to use the qualified adaptive target. Proposal fitting may use a surrogate; each
retained transition is still corrected by the admitted posterior.

## Final outcome of the five A800 retries

The five retries finished at the first registered budget and failed independent
verification of the sampling gates. The [final archive](retry-20261208/final-20261209/README.md)
contains complete chains, timings, logs and receipts. All titles and status
counts below describe their corresponding historical snapshots.

## Findings from the first pair

The [slot ledger](slot-outcomes.json) gives the current count of short-chain and
formal passes, failures and pending fits. The [paired-status report](paired-status.json)
shows which accepted fits share the same observation and the planned denominator
for each comparison. An ongoing attempt is listed separately from its completed
audit. Formal failures stay in the archive for diagnosis.

The first two G A-matched extensions reached 24,576 transitions per chain.
Their worst rank-normalized Rhat and minimum bulk/tail ESS were
1.01849 / 387.6 / 343.0 and 1.01347 / 267.9 / 131.0. The initial A-original
pilot passed on G and P, including the exact restart comparison. Both formal
runs reached 12,288 transitions per chain and failed the convergence checks.
The archive also preserves separate attempts with revised proposals.

The adapted P B-linear pilot passed with 24.82% global acceptance and 2, 6, 4
and 8 retained crossings of the lowest peak-frequency boundary. Its formal
run was resumed from the 6,400-transition checkpoint after the earlier
interruption. The revised G B-linear pilot resumed from its 137-transition
split. The [restarted pilot](G-B-linear-tail3/restart/audit.json) reproduced
the uninterrupted run exactly, with global acceptance 19.84%. The retained
crossings at the lowest boundary were 2, 4, 4 and 0, so the pilot failed the
per-chain crossing gate. A separate trial tests greater tail proposal mass.
[Resumption snapshot](resumption-20261207.json) records the checkpoint hashes,
call counts, and cumulative worker time.

The directional slice proposal keeps the same posterior and uses a frozen
Gaussian direction, randomized stepping-out and shrinkage for its local kernel.
Independence proposals retain their Hastings correction. In a ten-dimensional
correlated Gaussian control with four streams and 3,600 retained transitions
per stream, the maximum absolute mean and sample covariance errors were 0.0511
and 0.0821. Physical-target decisions use the original pilot and formal gates.

The first accepted formal fit was [G A-original](G-A-original-chain-fit/formal/audit.json).
The proposal used completed exploratory draws solely for fitting. The accepted
run restarted from independently initialized registered streams with the proposal
frozen. It completed 12,288 transitions per chain with maximum Rhat 1.00662,
minimum bulk ESS 830.3 and minimum tail ESS 536.0. The corresponding
[P attempt](P-A-original-chain-fit/formal/audit.json) achieved Rhat 1.01255,
bulk ESS 167.4 and tail ESS 59.7, below the formal and extension requirements.

The [P A-matched first budget](P-A-matched-slice-boost2.0/formal-first-budget/audit.json)
qualified for extension with Rhat 1.01443, bulk ESS 326.6 and tail ESS 130.9.
The [continued run](P-A-matched-slice-boost2.0/formal/audit.json) passed at
24,576 transitions per chain on the same target and frozen proposal. Its
worst Rhat was 1.00514, its minimum bulk ESS was 686.3 and its minimum tail
ESS was 258.4. All three peak-frequency regions passed their checks.

The [A800 host CPU preflight](a800-probe.json) compared the admitted posterior
at the center and `log_fp=-2.95` for all ten first-pair targets. The largest
absolute difference from the saved values was 2.91e-11 nat. Repeated calls
took about 0.0014–0.0019 s for Gaussian targets and 0.44–0.85 s for learned
targets. [Host resources](a800-resources.txt) and this preflight refer to the
isolated deployment. Server trials use distinct output directories and fresh
checkpoints. A [CUDA spot check](a800-gpu-spotcheck.json) on the shared A800
was slower for the existing adaptive implementation. The new server trials
use the numerically verified CPU backend.
The [four-chain worker check](a800-parallel-probe.json) returned identical
likelihood values in serial and parallel on all sixteen tested points.
The P B-linear [migration check](a800-p-linear-migration.json) verified the
first 7,936 transitions in the server checkpoint field by field, then added
256 transitions with the same frozen target and proposal. The opt-in
cross-platform resume flag only permits rounding of regenerated initial
point metadata. It restores the actual state and random streams from the
checkpoint and retains the original run identity. The server continued
from step 8,192 and the duplicate local process was stopped.

The [P A-original server audit](P-A-original-linux/server-final-audit.json)
passed after the registered extension to 24,576 transitions per chain, with
maximum Rhat 1.00440, minimum bulk ESS 1,355.1 and minimum tail ESS 1,242.9.
The [full checkpoint](P-A-original-linux/formal/checkpoint.npz) was retrieved
in resumable blocks. Its SHA-256 matches the server audit. The ledger includes
the accepted fit and its first same-observation comparison with P A-matched.

Both Hybrid pilots completed exact restart replay and met the pilot thresholds.
The A800 G and P B-affine-VP first budgets completed without passing the formal
mixing gates. P B-linear completed its first budget with worst Rhat 1.010043,
minimum bulk ESS 678.1 and minimum tail ESS 274.1. It qualified for the
registered continuation. Its first-budget checkpoint was preserved before
extending the same chain and frozen proposal on the server.

The first same-observation contrast is P A-original versus P A-matched.
For this injection, A-matched reduced the absolute median errors of
`log_Omega_ast`, `alpha_ast` and `log_Omega_0` by 0.2983, 0.9992 and
1.0657, respectively, in code coordinates. The absolute median error of
`log_fp` increased by 0.3205. Both fits included the four injected values in
their 95% marginal intervals. This is one Gaussian-model contrast on one
registered observation.

## P6.6.5 acceptance

All ten first-pair targets have passed short-chain and interruption recovery
checks. The last outstanding target was [G B-linear](G-B-linear-r1-2220/restart/audit.json).
Its retained crossings at the lowest peak-frequency boundary were 6, 6, 6 and
6, with 57.62% local and 21.55% global acceptance. The resumed and uninterrupted
checkpoints agree field by field except for runtime. This pilot triggered a
fresh formal run with the same target and proposal.

Both revised B-affine-VP proposals passed fresh short-chain and restart
checks on the A800. The [evening server snapshot](a800-progress-20261207-evening.json)
records completed transitions, calls and checkpoint hashes as of the audit.
The G B-linear migration source on the server matched the local 512-transition
checkpoint byte for byte. The server was started with that checkpoint before
stopping the duplicate local process.

## G A-matched formal acceptance

The [conditional proposal check](conditional-proposal-check.json) compares the
conditional Hastings log ratio with the full Student-t mixture ratio on 192
draws. The weighted mixture used the saved exploratory nested draws to fit the
proposal. Each accepted transition still used the admitted G A-matched target.
The [weighted exploratory sample](G-A-matched-weighted-em-2345-conditional/exploratory-nested-weighted.npz)
and [base proposal](G-A-matched-ensemble-tail/proposal.json) reproduce the final
proposal JSON byte for byte with 14 components, seed 2606645 and the conditional
update in the archived fitting script.

The [first budget](G-A-matched-weighted-em-2345-conditional/formal-first-budget/audit.json)
qualified for extension with worst Rhat 1.010559, minimum bulk ESS 613.9 and
minimum tail ESS 186.5. The [continued formal chain](G-A-matched-weighted-em-2345-conditional/formal/audit.json)
passed at 24,576 steps per chain with worst Rhat 1.006408, minimum bulk ESS
1,040.2, minimum tail ESS 297.2 and at least 63 crossings per chain of the
lowest peak-frequency boundary. It recorded 98,308 full target calls and
73.12 seconds of cumulative sampler wall time on the local host.

Expansion to further injections and scientific handoff require accepted
first-pair fits. All fits use the registered numerical targets and statistical
thresholds.

## P6.6.6 first-pair formal audit

The six A800 runs reached their registered budgets. Their checksums and
independently recomputed convergence diagnostics are in the
[A800 formal audit summary](a800-formal-20261208.json). The first pair has ten
completed formal fits, five accepted under the frozen convergence gates.

| Simulation | Method | Steps per chain | Full calls | Wall hours | Max rank Rhat | Min bulk ESS | Min tail ESS | Accepted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| G | B-linear | 12,288 | 49,156 | 3.18 | 1.01843 | 195.4 | 32.5 | No |
| P | B-linear | 24,576 | 98,308 | 6.18 | 1.00552 | 1141.6 | 356.9 | Yes |
| G | B-affine-VP | 12,288 | 49,156 | 3.25 | 1.01877 | 278.6 | 96.8 | No |
| P | B-affine-VP | 12,288 | 49,156 | 3.25 | 1.11766 | 26.6 | 26.0 | No |
| G | Hybrid | 12,288 | 49,156 | 4.62 | 1.13557 | 22.8 | 8.4 | No |
| P | Hybrid | 12,288 | 49,156 | 4.99 | 1.23922 | 13.2 | 25.9 | No |

Each failed audit is below the registered gate for continuing the frozen run.
For G B-linear, the weakest coordinate is `log_A2` on all three parameter
diagnostics. Both B-affine-VP runs have at least one chain with zero crossings
at `log_fp = -2.5`.

## v1.7 calibration on the first pair

The [LC1 and LC4 audit](../p66-tdcii-lc1-lc4/README.md) tests production
likelihood precision on the registered G and P probe sets and compares the two
accepted P fits on the same observation. G B-linear failed-chain draws enter
only the numerical stress test.

## P6.6.7–P6.6.8 status

The accepted P B-linear chain creates a same-observation A-matched/B-linear
contrast on `000001`. The corresponding G contrast awaits a passing B-linear
chain, the fourth core first-pair fit. Independent observations `000002` and
`000003` have zero accepted fits. The
[paired report](paired-status.json) gives the current denominators. The
independent-injection comparison and formal handoff remain open.

## Replay

From the repository root, set the environment used for P6.5:

    export PYTHONPATH=src:runs/research/route-b/p6-tdcii/p6.5/diagnostics-site
    export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export MPLCONFIGDIR=/tmp/p66-mpl
    ev=results/research/route-b/p66-tdcii
    bash scripts/research/route-b/run-tdcii-p66-fit.sh "$ev" P-A-matched runs/p66-replay

The optional fourth positional argument is the archived target-specific
`proposal.json`. Use a fresh attempt directory.
