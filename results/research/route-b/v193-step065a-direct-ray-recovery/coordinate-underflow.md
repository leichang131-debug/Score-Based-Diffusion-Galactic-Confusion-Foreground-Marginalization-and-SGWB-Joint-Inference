# Binary64 underflow addendum for the frozen coordinate-ray path

The archived coordinate module, pinned as `b1251ec2`, uses a local
`64*TINY` guard around the final positive quartic. For completeness we
audit propagation of underflow in intermediate nonnegative products in
the same completed run. Neither captured coordinate receipts nor their
acceptance thresholds are edited.

A successful receipt requires all exported model endpoint bounds finite.
In the coordinate path each intermediate squared coordinate, weighted
squared coordinate, fourth-order gap, and positive reduction contributes
with a positive model coefficient. Each of the six physical models has
frozen masses greater than 0.001. The frozen axes have nonzero
coverage of all 4,740 coordinates, with nonzero magnitudes greater than
`1e-40`. Thus the positive coefficients used for those coverage checks
remain representable during the contraction. A positive overflow
propagates through these terms to a nonfinite endpoint.
Because the quartic expression explicitly evaluates
`4*p*p²` and `d*d²`, every successfully evaluated square-root amplitude
in that expression has `0 <= p,d < 10^104`. This scale check deliberately uses a wide bound.

For a scalar rounded-underflow error of at most `TINY = 2^-1074` in
the positive quartic expression, there are at most two later
multiplications by `p` or `d` after the subnormal product. Thus
`2^24*TINY*(10^104)^2` safely covers quartic-local errors, including
polynomial constants, additions, final division, and more than the
number of actual scalar rounded operations. Earlier coordinate powers
and weighted-coordinate sums have their own positive underflow
allowances in the frozen module. For the radius/normalization operations,
the relevant downstream factors are already enclosed by the radius.
The source norm uses `4*sqrt(n*TINY)` in addition to its ordinary
relative guard and the applied dot products use absolute underflow
padding. These ensure the addendum applies to the local quartic
intermediate underflow rather than altering the physical ray/radius
calculation.

With at most 218,547 sources, 4,740 coordinates per source, 256 model
axes, and the verified model mass sum < 32 and axis coordinate magnitude
< 2, each absolute underflow contribution to a model coordinate
contraction is bounded conservatively by
`2^24*TINY*(10^104)^2 * 218547 * 4740 * 256 * 32 * 16`.
The deliberately redundant coordinate and axis cardinalities cover both
diagonal and strict upper mixing projections and their reductions.
Multiplying by `2/min(q_lower)`, with the frozen positive lower
denominator, bounds any additional relative contribution. All original
coordinate outcomes stay on the same side of the acceptance budget when
this extra contribution is included. The certificate stores separately
the rounded-up bound `nextafter(U + guard, +inf)`. No conclusion relies
on comparing or mixing the scales of the coordinate bounds and the
historical weak-variance discrepancies.
