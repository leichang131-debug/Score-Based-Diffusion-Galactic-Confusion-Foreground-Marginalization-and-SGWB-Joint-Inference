# P6.5 R2 joint proposal for the low-frequency P tail

R2 constructs a ten-dimensional independence proposal for the frozen two-day equal-arm P posterior. The [R1 target](../p6-tdcii-sampler-r1/README.md) and its screen retain their original fingerprints. The [R2 protocol](../../../../configs/research/route-b/tdcii-p6-tail-proposal.json) fixes the physical log-frequency slices and proposal-construction settings.

## Construction

At each of the eight code-coordinate values of `log_fp` (−2.995, −2.980, −2.950, −2.900, −2.800, −2.650, −2.500, −2.300), L-BFGS-B optimizes the other nine parameters in logit coordinates. Starts include the previous conditional mode, the source proposal center and the two historical P holds. The 24-step mesh serves the fit objective and finite-difference Hessian. Each conditional mode is then checked against the frozen full target. The maximum absolute component of the full-target gradient across all eight conditional centers was 0.018021, below the protocol gate of 0.02.

For slice j, let C_j be the regularized nine-dimensional inverse Hessian, b_j the estimated change in the conditional center per unit change in the tenth logit coordinate, and s_j the local slice width in that same coordinate. The ten-dimensional Student-t shape is blockdiag(C_j, 0) + s_j² (b_j, 1)(b_j, 1)ᵀ. The cross block follows the local slope of the joint mode. The eight tail components receive 30% weight, including 70% of that allocation on slices below −2.8. The eight original bulk components retain 66%, and the original broad defensive component retains 4%. All 17 shapes are positive definite and all weights are strictly positive and sum to one. The sampler evaluates the full mixture log density using log-sum-exp in logit coordinates.

## Acceptance

| Proposal draw cut | Original, out of 4,096 | R2, out of 4,096 |
| --- | ---: | ---: |
| log_fp < −2.95 | 313 | 768 |
| log_fp < −2.8 | 1,642 | 2,063 |
| log_fp < −2.5 | 3,515 | 3,501 |

Both historical P holds have higher proposal density. The log-density gains are 6.8051 and 3.6992 nat for the direct and delayed-acceptance holds, respectively. Both gains are positive and their mean exceeds 1 nat. The lowest frequency bin in the table exceeds the required count of 64. All sampled log proposal densities are finite. The sampler accepted the serialized proposal with the P target and rejected it with the G target. For each sampler, all checkpoint fields other than timing agreed exactly between a continuous 12-transition run and a split run resumed after transition 5, with four chains.

The [serialized proposal](proposal.json), [fit and coverage receipt](acceptance.json), and [sampler integration receipt](sampler-smoke.json) document the local CPU execution. The coverage counts describe draws from q. R3 qualifies q using independent draws, target-to-proposal ratios, importance ESS and exit probability at the holds. Multi-chain posterior convergence remains an R5 test.

## Reproduce

From the repository root, use the Full-Covariance Python environment with the frozen P3 fixture available.

```sh
export PYTHONPATH=src
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
artifact_dir="$(mktemp -d)"
python scripts/research/route-b/fit-tdcii-p6-tail-proposal.py --output "$artifact_dir"
python scripts/research/route-b/verify-tdcii-p6-tail-proposal.py --artifacts "$artifact_dir"
```
