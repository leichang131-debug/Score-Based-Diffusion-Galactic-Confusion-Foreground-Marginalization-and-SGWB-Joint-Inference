# Route B P4.3 — Residual score interface and divergence

P4.3 passed in CPU float64. The pinned P4.2 verifier repeated all 924 physical checks and reproduced its archived report byte for byte. The P4.3 controls use the P4.1 affine and Gaussian fixtures and the same VP time grid as P4.2.

[Configuration](../../../../configs/research/route-b/p4.3-residual-score.json) · [Verifier](../../../../scripts/research/route-b/verify-p4-3-residual-score.py) · [Numerical evidence](verification.json) · [P4.2 reference](../p4.2-vp-reference/README.md)

## Interface

[ScoreField](../../../../src/sgwb_diffusion/models/residual_score.py) is a prepared callable `field(x, time)` for a fixed candidate. Its output contains a state-shaped score and one scalar divergence summed over all state coordinates. Use the same model coordinates and VP time as the reference. The physical state order is `[day, frequency, 6]`. A model adapter must prepare its ten-parameter conditioning before it is evaluated. [CorrectedScore](../../../../src/sgwb_diffusion/likelihoods/residual_reference.py) adds the score and divergence to the Gaussian reference and checks shape and finiteness. The resulting score field feeds the probability-flow ODE in P4.4.

Use `zero_residual` for the exact null or `GaussianScoreDifference(reference, target)` for a known nonzero residual. The latter subtracts the two Gaussian scores and their divergences at the same time. The analytic cross-block control and null use separately prepared references.

The structured control represents a sparse local term and a compact global term. Each projection row v contributes `a * v * tanh(v @ x + b)`. Its contribution to the trace is `a * ||v||² * sech²(v @ x + b)`. The coefficients and projection rows are fixed with respect to x during evaluation. The local rows can connect different channels, adjacent bins or different days. The global rows span the full flattened state. The implementation stores a CSR matrix and a rank-by-dimension array. A future state-dependent coefficient would require additional derivative terms.

## Acceptance

| Control | Result |
| --- | --- |
| Exact Gaussian null and explicit zero residual | Both score and divergence pass exactly at two probes and seven VP times. |
| Cross-block Gaussian residual | Maximum absolute score error 8.66e−15 and divergence error 2.66e−15 against derivatives of the direct Gaussian log-density ratio. After addition to the reference, the composed field recovers the target. |
| Cross-block dependence | A selected cross-block score derivative agrees with a finite-difference and automatic-differentiation cross-check to 1.52e−13. |
| Sparse local plus global low-rank field | Three 24-dimensional probes agree with automatic differentiation of the scalar potential to 1.12e−16 for score and divergence. A selected across-day derivative agrees to 3.32e−12. |
| Four- and eight-day tensor shapes | Both 9,504 and 28,896 coordinates accept the structured field and recover the exact zero composition with an identity-block Gaussian. These checks validate shape and finite evaluation using the archived observation tensors. |
| Interface rejection | Score shape and nonscalar divergence return `invalid_residual`. Nonfinite score or divergence returns `numerical_failure`. |

The automatic-differentiation gate is 1e−11 and the finite-difference gate is 1e−8. Sparse and low-rank terms were tested with fixed coefficients. Learning the coefficients, estimating likelihood with the ODE and measuring solver performance are covered by later stages.

## Replay

Run from the repository root with the pinned CPU environment and a fresh output directory.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/verify-p4-3-residual-score.py \
  --output runs/route-b/p4.3-residual-score-replay
```
