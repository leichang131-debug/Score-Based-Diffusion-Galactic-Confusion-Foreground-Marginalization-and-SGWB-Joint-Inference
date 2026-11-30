# Route B P4.7 — B2 and P4 acceptance

P4 passes the analytic-density and CPU engineering gates for the equal-arm `fit_081` configuration. The acceptance uses low-dimensional exact controls, four days with 396 retained frequency bins, and eight days with 602 retained bins. It freezes the score and likelihood interface for P5 development.

[Vector B2](B2_probability_flow_validation.pdf) · [B2 PNG](B2_probability_flow_validation.png) · [Plotted values](B2_source_data.json) · [Verification and hashes](verification.json) · [P5 interface and run sequence](P5-interface.md)

## Acceptance evidence

| Stage | Verified result |
| --- | --- |
| [P4.1](../p4.1-analytic-controls/README.md) | Replayed the P3.8 handoff. Registered 33 in-prior candidates, an out-of-prior probe, exact block Gaussian controls, known cross-block corrections and a nonzero affine center. |
| [P4.2](../p4.2-vp-reference/README.md) | Passed 924 observation–candidate–time checks for the analytic Gaussian VP reference. |
| [P4.3](../p4.3-residual-score/README.md) | All 14 exact zero controls passed. Max residual divergence error against automatic differentiation was 2.66e−15. The structured trace differed by at most 1.12e−16. |
| [P4.4](../p4.4-probability-flow/README.md) | All 16 exact-terminal checks passed. The worst Gaussian log-ratio error was 1.22e−11. The total variation against the analytic 99-point posterior grid was 8.40e−13. |
| [P4.5](../p4.5-error-budget/README.md) and [stress follow-up](../p4.5-stress-audit/README.md) | Completed 198 strict reference cases and 66 original stress cases. Both formerly failing cases passed the original 1e−3 gate against a decimal reference. The four-day case remains near the gate at 8.74e−4. The widest pairwise error of the selected solver is 0.05811 against the 0.1 gate. The coarse setting failed. |
| [P4.6](../p4.6-pilot-timing/README.md) | All 310 timed CPU calls reproduced the accepted likelihood values. Fast ODE steady medians across null/stress were 37.75/91.54 ms for four days and 102.01/250.69 ms for eight days. |

## Figure description

**A** compares the direct and probability-flow log density ratios for the exact null and cross-block Gaussian fixtures. Both registered probes, coordinate systems and exact terminal times contribute. Points overlap at the plotted precision. **B** compares Gaussian residual divergence with the automatic Hessian trace of the direct log ratio, and shows the largest structured trace error. **C** replaces only the terminal density by the standard Gaussian. **D** compares putting the observed state directly at a positive time with supplying the transported state and early Jacobian. **E** compares maximum within-group pairwise likelihood-difference errors with median ODE right-hand-side calls, pooling the full P4.5 matrix and original stress extension. **F** reports CPU steady medians and the P10–P90 intervals. The figure uses natural log units.

The accepted P4 solver candidate starts at zero and ends at T = 1 with a standard Gaussian terminal. Its DOP853 relative tolerance is 1e−6, and its state and accumulator absolute tolerances are 1e−8. Learned-score endpoint validity, synchronized A800 performance, formal ten-parameter chains and publication-scale injection calibration require their own evidence.

## Replay

Run from the repository root with the pinned CPU environment and a fresh output directory.

```sh
MPLCONFIGDIR="$PWD/runs/.matplotlib-p4.7" \
  environments/taiji-sgwb-time-domain/.venv/bin/python \
  scripts/research/route-b/build-p4-7-b2-handoff.py \
  --output runs/route-b/p4.7-b2-handoff-replay
```

The builder verifies seven stage reports and the handoff configuration, checks the source artifacts and writes the figure, plotted values, machine-readable interface and verification report. It reuses the archived wall timings.
