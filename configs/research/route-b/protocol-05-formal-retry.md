# v1.9.1 Item 05 formal retry first budget

Use the previously qualified G/P proposal retry, the original fixed G/P
observations, two-day equal-arm XYZ2 60-real-dimensional projection, model
seed 2612692931, ten uniform parameter priors, and the original logit Jacobian.
The historical failed run supplies a comparison archive. The retry uses a
new production master and eight derived PCG64 streams, isolated from
original production, development, pilot, and reserved confirmation streams.

Each law runs four chains of 12,288 transitions and discards the first 256.
The original sampler saves a cumulative checkpoint every 1,536 transitions
with the current chain and RNG state, likelihood calls, and sampled wall time.
Use one numerical thread per law. Independently replay the recorded draws,
Hastings corrections, target sentinels, and every checkpoint boundary.

The original formal gates require every chain to cross each of -2.95, -2.8,
and -2.5 at least eight times. Require rank-normalized Rhat <= 1.01, bulk ESS
>= 400 and tail ESS >= 200 per physical parameter. At each peak-frequency
cut require indicator ESS >= 200 and MCSE <= 0.05. Report P ACC lower and
upper tails, chain 1 global acceptance and longest gap, and chain 4 alpha2
upper-tail transitions, longest dwell, and ESS separately. These supplement
the original gates.

This registration authorizes only the fresh first production budget.
Report original extension eligibility if it fails. Both laws must pass and
their independent receipts must be archived before the two confirmation
streams are eligible for a separate registration. LC5.9 formal sampling and
the original P6.6.6 long chains remain paused.
