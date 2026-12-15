# LC5.8 · Formal LC2 known-answer confirmation

**Formal LC2 passed. The four accepted G probes and the registered independent mixture both passed the v1.8 checks for the two frozen seeds. LC3 is eligible and has not started.** The likelihood uses the frozen normalized shrinkage at `lambda = 0.50`. The physical use case is the same two-day equal-arm TDC II projection of five frequency bins and 60 real coordinates tested at LC1. The original P6.6.6 chains remain paused.

[LC1 handoff](../p66-tdcii-lc58-lc1/README.md) · [Frozen plan](../p66-tdcii-lc58-prep/confirmation-plan.json) · [v1.8](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.tex)

## Known-answer results

| Frozen EMA seed | Physical G pair RMSE (nat) | Same-moment mixture pair RMSE (nat) |
| --- | ---: | ---: |
| 261267571 | 0.0131544 | 0.0375268 |
| 261267572 | 0.0223260 | 0.0380732 |
| Frozen gate on these data | 0.0835875 | 0.0394362 |
| Reference error E0 | 0.1671749 | 0.0563374 |

The analytic zero-correction density and the Cholesky Gaussian agree with the independent dense Gaussian to a maximum error of 9.095e−13 nat, below 1e−7 nat. The analytic null-score RMSE was 0 at t = 0.01. This is the registered exact-null test. The earlier trained zero-residual controls are recorded separately in the [legacy LC2 verification](../p66-tdcii-lc2/verification.json).

The physical G test uses one unchanged G observation at each of the four registered centers. The 13 parameter nodes per observation include the center and the three registered directions at offsets ±0.01 and ±0.20. The 312 unordered contrasts reuse those four observations. The exact finite-window Gaussian supplies the reference density and A-matched supplies E0. The bound is min(0.5 nat, 0.5 E0). Seed 261267572 passed by 0.0612615 nat. Its highest descriptive center-wise RMSE was 0.03504 nat at the ACC–AST interior center. The earlier [development result](../p66-tdcii-lc58-executor/lc2/receipt.json) for this seed was 0.07401 nat against a 0.05781 nat bound. Both records are retained.

The synthetic controls use the dedicated mixture EMA weights for the same two seed IDs. Namespace 261268583 produced 704 independent mixture draws at 32 broad and 12 stress conditions, with 16 draws per condition and 12 parameter contrasts per draw. The analytic same-moment mixture provides the reference, and the zero-correction Gaussian has zero pair differences in these coordinates. The bound is min(0.1 nat, 0.7 E0). Seed 261267572 passed by 0.0013630 nat. The broad and stress RMSEs are descriptive breakdowns of the registered pooled test. The post-run audit found zero condition and observation fingerprint overlaps with the earlier executor development mixture.

The execution took 1.65 s and reached 344,506,368 bytes peak RSS on the same local CPU likelihood environment as [LC1](../p66-tdcii-lc58-lc1/environments.json).

## Evidence and LC3 handoff

- [Formal LC2 receipt](lc2/receipt.json), [receipt marker](stage-committed/lc2/receipt.json) and [raw known-answer arrays](lc2/lc2-values.npz). The receipt binds the accepted LC1 stage and all existing probe receipts. The canonical local run still holds the exact physical probe bytes.
- [Independent acceptance replay](acceptance.json) recalculates both seed gates, reproduces the analytic mixture differences and checks the physical Gaussian likelihood against an eigendecomposition on the live probes. [Verifier](verify-lc2.py) replays the archived arrays and receipts from the repository root. Use `--live` with the canonical run to also check the local observation bytes and LC3 entry.

The read-only LC3 entry check accepted LC1 and LC2. LC3 will use the registered 19,200-observation design, 40 chunks and 48 directional tests with the frozen v1.8 criteria. This run generated the LC2 mixture only. It left the remaining physical confirmation draws, LC3, LC4 and the original P6.6.6 sampling untouched.
