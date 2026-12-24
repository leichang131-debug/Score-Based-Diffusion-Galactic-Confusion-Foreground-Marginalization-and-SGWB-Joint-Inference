# Item 05 · two independent confirmation batches

Both production laws passed the original gates. Freeze their acceptance
receipts, observations, 60-dimensional projection, likelihood, uniform
ten-parameter priors, prior-logit chart, and qualified proposal and starts.
This experiment checks repeatability on each fixed observation. It enables
the two reserved roots in the machine-readable registry, with disjoint
derived PCG64 chain streams for each batch and law.

For each batch and law, run four fresh chains for 12,288 transitions, discard
the initial 256, and save every 1,536-step cumulative prefix. Apply the
original Rhat, bulk ESS, tail ESS, three peak-cut crossing and regional
ESS/MCSE criteria independently. The independent first-budget receipt must
meet the original extension rules before continuing a nonpassing quartet
to 24,576 steps. Reuse its exact endpoint and RNG state. Extend at most
once. Original gates apply to the full extended trajectory. Preserve all
results and report unresolved checks.

Compare the two batches within G and within P. Freeze 38 scalars per law
before sampling.

- The 2.5%, 50%, and 97.5% marginal quantiles of all ten parameters in their
  registered coordinates, using linear empirical quantiles and ArviZ
  quantile MCSE.
- The three probabilities of log_fp below −2.95, −2.8, and −2.5.
- The five joint probabilities defined in the JSON registry. They check low
  ACC with low peak frequency, low ACC with high AST amplitude, weak AST
  with low peak frequency, upper alpha2 with low peak frequency, and low
  AST slope with low peak frequency. These cuts were chosen using only
  the existing production archive and the prior protocol.

For indicator probabilities use the retained mean and its ArviZ mean MCSE.
Each absolute difference must be at most four times the quadrature sum of
the two independent MCSEs. Require an absolute difference no larger than
10% of the frozen prior width for a quantile and 0.05 for a probability.
Each batch MCSE must also stay at or below 2% of the prior width for a
quantile and 0.0125 for a probability. A constant indicator, zero or
undefined MCSE, or a failed gate leaves that statistic unresolved. Preserve
the registered comparison and full denominator in the final archive.

The explicit confirmation registration records opened roots. The legacy
checkpoint field `confirmation_streams_opened` remains false during each
execution and denotes that the sampler does not open any further streams.
The two original production archives, LC5.9 formal sampling, and the
original P6.6.6 long chains remain paused. Item 06 admission requires all
four final chain receipts and both sets of agreement checks to pass.
