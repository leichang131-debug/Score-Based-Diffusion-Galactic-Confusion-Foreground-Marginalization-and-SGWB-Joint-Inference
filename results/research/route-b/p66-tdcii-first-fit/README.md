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

## Interim acceptance

The archived snapshot has zero passing formal slots, two failed slots and
38 pending slots. The G A-matched ensemble-tail attempt admitted its registered
continuation after 12,288 transitions per chain (worst Rhat 1.01477, minimum
bulk ESS 407.9, minimum tail ESS 140.7). The continued attempt reached 24,576
transitions per chain, with Rhat 1.01849, bulk ESS 387.6 and tail ESS 343.0. It
fails the Rhat and bulk gates. The first-budget report and checkpoint are
retained separately. The B-linear short-chain recovery jobs were active at
this snapshot. Expansion and scientific handoff require converged first-pair
fits.

## Replay

From the repository root, set the environment used for P6.5:

    export PYTHONPATH=src:runs/research/route-b/p6-tdcii/p6.5/diagnostics-site
    export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export MPLCONFIGDIR=/tmp/p66-mpl
    ev=results/research/route-b/p66-tdcii
    bash scripts/research/route-b/run-tdcii-p66-fit.sh "$ev" P-A-matched runs/p66-replay

The optional fourth positional argument is the archived target-specific
`proposal.json`. Use a fresh attempt directory.
