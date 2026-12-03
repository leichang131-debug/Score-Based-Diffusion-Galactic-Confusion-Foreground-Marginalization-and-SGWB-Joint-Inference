# Conditional residual architecture review

**Scope.** This evidence accompanies the [v1.3 implementation plan](../../../../docs/research-plan/route-ab/README.md) and audits the architecture at commit d3b9c49. The current B-small network has 1,076 trainable parameters at its default width and rank. Its residual is bounded at fixed conditioning, its local couplings share one coefficient per axis, and its global branch uses eight fixed cosine directions. The 60-coordinate analytic control uses the same coordinate map for its matched and correlated covariances.

| Source | What it verifies |
| --- | --- |
| [ConditionalResidual](../../../../src/sgwb_diffusion/models/conditional_residual.py) | B-small conditioning, local and global terms, and analytic state divergence. |
| [P3-TDCII.8 handoff](../p3-tdcii-handoff/README.md) | Frozen two-day normalized A-matched Gaussian reference and adapter. |
| [P4-TDCII.3](../p4-tdcii-residual-score/README.md) and [P4-TDCII.7](../p4-tdcii-b2-handoff/README.md) | Analytic score and divergence controls, normalized density and B2. Trained residual recovery is a P5 gate. |
| [Probe result](basis-probe.json) | One distinct matched/correlated covariance pair under four labels. Optimal ranks 4, 8 and 16 capture 19.3%, 36.8% and 68.9% of the squared precision-difference norm. The first eight fixed cosines with diagonal weights capture 15.2%. |

The probe uses the full precision difference at clean time, before fitting or subtracting local structure. The ranking is descriptive for this one probe. P5 will compare B-small, symmetric affine correction, position conditioning, rank and nonlinear ablations under held-out likelihood and cost criteria. Training, learned likelihood and A800 measurements remain pending.

## Replay

From the repository root, run with the existing time-domain environment.

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python scripts/research/route-b/audit-residual-basis.py
```
