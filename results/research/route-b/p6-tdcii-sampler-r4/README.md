# P6.5 R4 local and global sampling kernels

The [R3 screen](../p6-tdcii-sampler-r3/README.md) rejected the unchanged R2 independence proposal. R4 adds a local random walk to the same frozen P target. The [protocol](../../../../configs/research/route-b/tdcii-p6-local-global.json) fixes both branches, test seeds and gates before evaluation.

With probability 0.65, the sampler updates the sound-wave amplitude and peak-frequency logits together using a centered Gaussian increment. Its covariance is 0.85² times the mean of the corresponding two-dimensional shape blocks from the two central R2 slices. The other eight coordinates are held fixed. With probability 0.35, the sampler draws from the ten-dimensional independence mixture 0.70 q_original + 0.30 q_R2. This retains both broad and low-frequency components.

The branch is chosen with the same probability at every state. Each branch uses its own Hastings ratio. The symmetric block has a zero log proposal ratio. The independence branch uses the log ratio of the full global mixture. In delayed acceptance the first stage uses the coarse target and that branch's proposal ratio, and the second stage applies the full-to-coarse correction. Each branch satisfies detailed balance for the frozen full target, so their fixed-weight mixture does as well. The global Student-t mixture supplies full support in logit coordinates.

## Known-answer and restart checks

Four Beta or separated-mixture cases passed the analytic mean, region probability, rank Rhat, bulk ESS and tail ESS gates: **True**. The maximum mean discrepancy was 1.377 MCSE.
Both methods exactly replayed the archived state, actions, kernel choices and random state after the oracle split at step 4,133. The physical runner also reproduced all checkpoint fields except wall time from the step-32 restart. Accepted physical local updates preserved the other eight coordinates exactly.

## Physical screening

| Method | First exit steps at the two holds | Retained crossings per chain at −2.95 | Local acceptance | Global acceptance | Rank Rhat max | Bulk ESS min | Tail ESS min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| direct_mh | [19, 35] | [36, 32, 34, 34] | 62.01% | 37.94% | 1.0503 | 115.1 | 73.3 |
| delayed_acceptance_mh | [12, 13] | [24, 26, 32, 28] | 59.53% | 34.68% | 1.0348 | 163.2 | 96.2 |

The fixed pilot uses four chains of 1,024 transitions, with 128 discarded per chain. Two chains start at the historical low-frequency holds. The other two start above the previously registered peak boundary. Both methods resume after transition 137. The screening gates test exit by 128, at least two retained tail crossings per chain and 12 total, accepted updates from each branch above the registered floor, and no numerical failure.

**R4 admission: passed.**
The R4 gates qualify a sampler for the R5 convergence experiment. The table's short-chain diagnostics do not establish convergence of the physical posterior.

The [oracle receipt](oracle/oracle.json) and [physical receipt](physical/physical.json) record point estimates, the archive fingerprints and the exact gate decisions. The archived [proposal](physical/proposal.json) binds the kernel to the R1 P target. The local CPU run used float64. The R2 compatibility test reproduced its archived smoke receipt byte for byte.

## Reproduce

Use the Full-Covariance Python environment with the frozen engineering fixture and sampler diagnostics dependencies available.

```sh
export PYTHONPATH=src
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root="$(mktemp -d)"
python scripts/research/route-b/run-tdcii-p6-local-global.py oracle --output "$root/oracle"
python scripts/research/route-b/run-tdcii-p6-local-global.py physical --output "$root/physical"
python scripts/research/route-b/verify-tdcii-p6-local-global.py --artifacts "$root"
```
