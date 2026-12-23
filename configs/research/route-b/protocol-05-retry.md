# v1.9.1 Item 05 proposed transition retry

Freeze the original Item 05 G/P observations, normalized likelihood for model
seed 2612692931, ten physical coordinates and prior bounds, and prior-logit
Jacobian. The original short-chain, formal and extension gates are inherited.
The first formal budget is archived as failed and ineligible for extension.

Fit each proposal separately on the same fixed target. Cross AST amplitude
with sound-wave peak frequency in prior logits. Add profiles for the Galactic
alpha2 upper tail and keep a positive full-support Student-t component. The
conditional branches update ACC/AST, the two sound-wave parameters, and the
four Galactic parameters. The frequency-only and random-walk proposals keep
their original kernels. Fix each proposal and its hash before opening the
independent development trajectories. The two low-frequency and two
high-frequency starts include a weak AST first chain and an upper-alpha2
fourth chain.

The independent development screen uses 2,048 steps per chain and discards
128. Require at least four transitions each way and two chains visiting both
sides at each AST cut (-13.9 and -13.5), plus a global entry and exit at
-13.9. P chain 1 must have a global acceptance in each half and no gap over
256 retained steps. P chain 4 must enter and exit alpha2 >= -5.725 at least
four times each. Report the actual gap length, global and conditional crossing
counts, alpha2 dwell, and full and half-chain ESS. These are development
screening rules. Recompute the frozen original short gates separately.

Only after independent replay verifies both development screens, run the
original four-chain 1,024-step protocol with fresh seeds. Discard 128.
Restart each law from a step-137 prefix in a separate process and compare
every field except runtime. The verifier replays development and short
transitions and checks the frozen likelihood at sentinel states. The short
report decides eligibility to register a new formal run. There is no formal
or confirmation phase in this runner. Both reserved confirmation streams
and both legacy long-chain pauses remain in force.
