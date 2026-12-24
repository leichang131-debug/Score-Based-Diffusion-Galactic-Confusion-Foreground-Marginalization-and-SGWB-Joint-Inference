# Item 05 · ACC-aware formal first budget

Run the two qualified ACC–AST proposals on the original fixed G/P
observations, 60-real-dimensional two-day equal-arm projection, original
ten-parameter prior and logit change of coordinates. Use the registered
production master and eight independent chain seeds. The historical
confirmation and previous production archives remain intact.

Run four chains per observation, 12,288 steps per chain, and discard the
first 256. Save exact cumulative checkpoints every 1,536 steps. The six
formal gates are identical to the original protocol. Report G's ACC 5%
and 95% ESS separately and P's ACC 2.5% quantile, quantile ESS and MCSE.
The P check uses the original 0.4 absolute precision cap when judging
readiness to register new confirmations. Record it separately from
the six original formal sampling gates.

Independent replay verifies proposals, acceptances, Hastings corrections,
target witnesses, the exact prefix and random states at every checkpoint,
and total likelihood calls. This registration ends at the first budget.
Report any extension eligibility under the original rules. Both original
formal passes and adequate P ACC quantile precision are required before
a fresh confirmation campaign can be registered. No confirmation seeds
are opened here. LC5.9 formal sampling and P6.6.6 long chains stay paused.
