# LC5.8 · Formal LC1 numerical acceptance

**LC1 passed for both frozen EMA weights at `lambda = 0.50`. LC2 is eligible and has not started.** The run opened only the eight registered formal probe observations. Each of the four centers contributes one G and one P observation at replicate 0. The probes use the two-day equal-arm TDC II projection with five retained bins and 60 real coordinates. The old P6.6.6 chains remain paused.

[Formal plan](../p66-tdcii-lc58-prep/confirmation-plan.json) · [Probe registration](../p66-tdcii-lc58-prep/confirmation-probes.json) · [v1.8 technical plan](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.8.tex)

## Formal numerical result

Each weight was evaluated at 542 combinations of fixed observation and registered parameter node, for 1,084 evaluations across the two weights. The nodes cover the registered anchors, boundaries, tails, joint corners, component-degeneracy directions and peak-frequency transition. All 16 seed/observation groups passed. There were zero numerical failures.

| Frozen EMA seed | Max likelihood-difference error (nat) | Max ODE tolerance sensitivity (nat) | Max terminal sensitivity (nat) |
| --- | ---: | ---: | ---: |
| 261267571 | 4.5502e−9 | 3.9554e−9 | 4.2057e−8 |
| 261267572 | 2.8549e−9 | 2.4938e−9 | 5.0620e−8 |
| v1.8 gate | ≤ 0.1 | < 0.01 | < 0.01 |

The first metric is the maximum within-observation range of the analytic minus strict probability-flow log-density error. The second is the maximum absolute strict versus tighter PF log-density difference. The third is the maximum absolute difference between the analytic and standard-normal terminal log densities evaluated at the same tighter PF terminal state. DOP853 used relative and absolute tolerances of 1e−9 and 1e−10 for strict, and 1e−11 and 1e−12 for tighter. Both paths used the same whitening, raw-coordinate Jacobian, VP schedule and exact analytic terminal density.

The largest likelihood-difference errors across the endpoints of the three registered directions were 2.515e−10 nat for Galactic, 1.910e−10 nat for ACC–AST and 3.229e−11 nat for sound wave. Strict and tighter PF used 172,856 and 288,680 vector-field evaluations, respectively. Probe generation took 81.53 s and the LC1 evaluation took 19.08 s on the local CPU. The LC1 evaluation process peaked at 312,033,280 bytes RSS. [Environment](environments.json)

## Evidence and handoff

- [Formal run manifest](run.json) and [probe receipts](probes) bind the run, namespaces, replica indices and observation payload SHA-256. The canonical local run retains the exact eight `data.npz` files for LC2 and LC4. The GitHub archive carries receipts and markers for those observations.
- [LC1 stage receipt](lc1/receipt.json), [stage marker](stage-committed/lc1/receipt.json) and [raw likelihood and NFE arrays](lc1/lc1-values.npz).
- [Independent acceptance and handoff](acceptance.json) rechecks the local probe payloads and recomputes the thresholds from raw terms. [Verifier](verify-lc1.py) can recompute the acceptance from the published archive by using `--receipt-only`.

LC2 may proceed with the four already committed G probes and its registered same-moment mixture stream. It must satisfy its own scientific gates for both frozen weights. The second seed's failed physical-G result from the [development rehearsal](../p66-tdcii-lc58-executor/lc2/receipt.json) remains recorded separately. The LC2 mixture, the LC3 confirmation cohort beyond the registered probe rows, and the historical sealed stream were left unopened. No LC2, LC3 or LC4 evaluation ran in this stage.
