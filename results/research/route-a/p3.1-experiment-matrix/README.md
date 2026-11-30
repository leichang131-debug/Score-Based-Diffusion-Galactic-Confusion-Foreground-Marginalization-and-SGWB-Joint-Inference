# Route A P3.1 — Frozen engineering experiment matrix

**P3.1 passed. E1 and E2 have verified inputs for the P3.2 short sampling and restart checks.** This matrix applies to the four-day equal-arm time-domain `fit_081` pilot with 384 population sources and 396 retained frequencies (1.001164–5.599534 mHz).

[Matrix configuration](../../../../configs/research/route-a/p3.1-experiment-matrix.json) · [Verification](verification.json) · [Frozen observation archive](../p2.7-p3-handoff/README.md)

| ID | Observation ID | Likelihood | Readiness |
| --- | --- | --- | --- |
| E1 | `fit081-p25-gaussian` (G) | A-original | Ready for P3.2 |
| E2 | `fit081-p25-population` (P) | A-original | Ready for P3.2 |
| E3 | `fit081-p33-matched-gaussian` | A-original | Requires P3.3 |
| E4 | `fit081-p33-matched-gaussian` | A-matched | Requires P3.3 and P3.4 |
| E5 | `fit081-p25-population` (P) | A-matched | Requires P3.4 |

All entries use the same frequency and day selection, XYZ convention and original ten-parameter order, independent uniform priors in code coordinates, and injection. The verifier checks 11 input hashes, the guard mask and the exact G/P CSDs reconstructed from the archived complex XYZ coefficients. The report records the order, numerical prior bounds and injection, FFT likelihood factor, and separate CSD, frequency, mask and shared-coefficient fingerprints.

Compare E1/E2 to study the full foreground substitution. In the archived pair, the population foreground has 2.49% of the realized isotropic foreground auto power in the selected band. E3/E4 and E2/E5 hold the observation fixed to study the covariance-model change. E4/E5 are diagnostic runs on a single pair of observations. Attribution to higher-order statistics requires independent observation pairs and a control for cross-block dependence and complex pseudo-covariance.

For P3.3, use PCG64 seed `260083` to draw a `(384, 2)` array of independent normal coefficients with standard deviation `1/sqrt(2)`, in ascending catalogue-row order and cosine/sine order. Reuse each pair across time segments, frequency and XYZ, and sum the resulting foreground with the exact archived shared complex coefficients before computing CSDs. P3.4 will supply the parameter-dependent, per-day/per-frequency covariance implementation and record its version. The existing Gaussian implementation and its upstream reference are pinned now.

Diagnostic sampler seeds are registered. Sampler budgets and stopping settings follow the P3.2 timing and restart checks. The original paper settings remain in the configuration as a reference. This acceptance covers the input contract and experimental design for the engineering pilot.

From the repository root:

```sh
environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-a/verify-p3-1-matrix.py
```
