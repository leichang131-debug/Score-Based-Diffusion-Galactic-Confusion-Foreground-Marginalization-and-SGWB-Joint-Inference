# Item 05 · low-ACC proposal redevelopment

The archived independent confirmations remain the official results of the
previous campaign. This protocol qualifies a change to the proposal on the
same frozen G/P observations, likelihood, original ten-parameter prior,
and prior-logit chart. It has no authority to open production or new
confirmation streams. LC5.9 and P6.6.6 remain paused.

Retain the 81 inherited components. Add 49 physical ACC profiles spanning
the lower face, several peak-frequency intervals, and slopes of the AST
spectrum. Give the normalized ACC–AST conditional block its own mixture
weights. Add a one-coordinate ACC move with a normalized piecewise uniform
proposal in physical ACC and the exact logit Jacobian in Hastings ratios.
At each observation the global proposal must assign at least 0.5% mass
to ACC < 0.03. Chain 1 starts below ACC 0.03 and at log_Omega_ast ≥ −11.5.
Other chains cover weak AST, the interior and the alpha2 upper tail.
The original two low and two high peak-frequency starts are retained.

Use separate fit seeds and two registered development replicates per
observation. Each replicate runs four chains at 4,096 steps and discards
128. Each must yield at least four accepted entries and exits, with two
chains visiting both sides, for ACC < 0.3 and ACC < 1.0. Across the two
replicates require at least four accepted transitions each way for both
ACC < 0.03 and joint ACC < 0.1 with log_Omega_ast ≥ −11.5, with no more
than 256 consecutive retained steps inside either region on any chain.
The new ACC–AST conditional block must contribute at least one accepted
crossing each way at the joint boundary. In each replicate require
ACC rank Rhat ≤ 1.02, the inherited weak-AST checks, and for G an ACC 5%
quantile ESS ≥ 250. P requires ACC 2.5% quantile ESS ≥ 250, positive MCSE
≤ 0.35, and the inherited P1 global gap and P4 alpha2 checks. Recompute
ESS and MCSE per replicate with ArviZ 0.21.0. Diagnostics include half-chain
precision, both directional counts by kernel and longest residence.

Independently replay all four development trajectories. Only if every
development criterion passes, use the new short seeds at the original
four chains by 1,024 steps per law, discard 128 and resume a separate
process from step 137. The original qualitative and quantitative short
gates are unchanged. Compare every stored field other than time, and
replay proposals, acceptance uniforms, Hastings ratios and target
sentinels. The resulting receipt can qualify a later fresh formal
registration. The original confirmation endpoints and thresholds are
retained for later use.
