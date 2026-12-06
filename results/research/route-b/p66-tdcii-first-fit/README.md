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
38 pending slots. Three A-matched formal attempts reached 12,288 draws per
chain. The best worst-parameter Rhat among them was 1.2012, above 1.01.
None met the frozen near-pass extension gate. The B-linear short-chain trials
were still active when this snapshot was taken. Expansion and scientific
handoff require converged first-pair fits.

## Replay

From the repository root, set the environment used for P6.5:

    export PYTHONPATH=src:runs/research/route-b/p6-tdcii/p6.5/diagnostics-site
    export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export MPLCONFIGDIR=/tmp/p66-mpl
    ev=results/research/route-b/p66-tdcii
    bash scripts/research/route-b/run-tdcii-p66-fit.sh "$ev" P-A-matched runs/p66-replay

The optional fourth positional argument is the archived target-specific
`proposal.json`. Use a fresh attempt directory.
