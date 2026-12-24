# v1.9.1 Item 05 · G extension to 24,576 steps

Continue all four G chains from the independently verified step 12,288
checkpoint. Reuse its complete trajectory, chain states, PCG64 states,
cumulative likelihood calls and measured sampling time. The original
observations, normalized likelihood, prior-logit chart, and qualified
proposal define the same target and transitions. Save cumulative checkpoints
every 1,536 additional steps through 24,576. Keep the passing P first budget
as the paired result.

Apply the original acceptance criteria to the full retained trajectory,
discarding only the initial 256 steps. Verify the original prefix, all
checkpoint RNG states, Hastings ratios, target sentinels, and likelihood
call counts in independent replay. Report the G ACC lower and upper tail
ESS in addition to all original gates.

The two independent confirmation streams remain sealed. Record whether
both laws are eligible for separate confirmation registration. LC5.9
formal sampling and the original P6.6.6 long chains remain paused.
