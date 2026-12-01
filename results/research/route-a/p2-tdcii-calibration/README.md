# P2-TDCII.4 — two-day controlled Galactic amplitude calibration

The controlled path uses a fixed population from the **official TDC II full catalogue**, selected using a two-day, equal-arm A/E screening statistic. The [earlier release-mask audit](../p2-tdcii-pilot/calibration.json) continues to describe the one-year bright-list exclusion. That exclusion leaves no carriers at 4–5.6 mHz. The official list was obtained using a one-year iterative subtraction workflow. The new selection is part of the controlled injection model and makes no claim about source membership in the released equal-arm foreground. [Official TDC II foreground workflow](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8/Foreground.ipynb)

## Calibration and selection

1. Divide 0.4–13 mHz into the [registered source-frame calibration bands](../../../../configs/research/route-a/tdcii-p2-controlled-calibration.json). Use original catalogue rows and the P1 reference epoch. The 13 mHz upper edge permits a guard-band experiment for a future 12 mHz analysis. P2.5 determines which guards and source counts are sufficient.
2. At the frozen two-day window and Figure 8 ACC/OMS amplitudes, screen all carriers using the Triangle fractional-frequency finite-arm TDI response in A/E. Use the positive-frequency heterodyned template norm and instrument PSD at the carrier. The statistic assumes isolated templates and a locally flat PSD over each template's bandwidth. The report compares representative retained and rejected sources with both a refined heterodyned calculation and a direct 5 s time-domain reference.
3. Fix a local box in the original four Galactic coordinates. Since all calibrated frequencies are below the reference frequency of 16 mHz, one box corner maximizes the target spectrum pointwise, hence also the target band integrals. At that corner, iteratively remove sources whose weighted screening SNR would reach `7 / 1.05` and recompute the band normalization on the reduced pool. The same final source membership is used throughout the local box. The 5% allowance is a margin for the screening approximation. The statistic is specific to the chosen geometry, window, noise reference and two-channel model.
4. For every requested point in the box, integrate the one-sided mean-polarization source power from the paper's spectral template. Multiply each source amplitude by the square root of the target-to-catalogue band power ratio. Sum the powers of the actual scaled amplitudes and compare with independent quadrature. Independently verify that the same amplitudes produce the expected short-window XYZ Fourier coefficients and complex cross spectra using phase quadratures of a retained probe subset.

The configured parameter box covers the paper injection and a separate perturbation of each of its four Galactic coordinates. The evidence also evaluates the box midpoint and upper-envelope corner. The reusable weight entry point rejects parameters outside this box. A fixed pool across this box preserves the relation between Galactic parameters and injected power without fitting the amplitude to a particular random phase realization.

## Measured acceptance

| Check | Result |
| --- | --- |
| Fixed source pool | 1,569,591 retained rows. The minimum count per calibration band is 120 and the minimum power-effective count is 38.24. |
| Formerly empty 4–5.6 mHz band | 5,193 retained carriers, with power-effective count 199.36. |
| Overlap with the published bright list | 18,416 retained rows. Keep the separately registered official product and release mask for the release comparison. |
| Recomputed power from weighted source amplitudes | Seven parameter points pass across all 12 bands. The largest relative discrepancy with independent quadrature is 1.14e-13 after rounding upward. |
| Post-weight A/E screening | Maximum 6.581 at the upper-envelope point, below the configured cut of 6.667. Across 32 source probes, the maximum relative discrepancies are 0.078% against the denser heterodyned calculation and 0.099% against the time-domain reference after rounding upward. |
| Weighted response | For 24 retained probes at three parameter points and two phase realizations each, the maximum relative error in FFT coefficients is 2.30e-13 and in complex cross spectra is 1.78e-13 after rounding upward. This is a template-weighting check. |

## Artifacts for P2.5

The [verification report](controlled.json) records band support, effective source count, maximum single-source power fraction, amplitude weights, post-weight screening SNR and error checks. The pool archive in the ignored run directory carries original row IDs, band indices, bin edges, base band powers and unweighted screening SNR. The report records the pool archive SHA-256 and the ordered row-payload SHA-256. The [independent replay](replay.json) reproduced the row membership, band indices, base powers and weights exactly. Screening SNR differed by at most 1.43e-14 in absolute units, which changes the full archive hash.

For source-count or frequency-halo convergence, register the candidate subset and recompute the band base powers for that subset. Reapply the effective-count and post-weight SNR gates before using new weights. The [two-day P2.5 convergence report](../p2-tdcii-convergence/README.md) records the joint guarded population and normalization for the first paired-observation test. This two-day controlled calibration does not certify a 90-day or unequal-arm foreground, the full original prior, the official released foreground identity, or multi-realization G/P covariance matching.

## Replay

From the repository root, use the P1 bright map to audit the official-list overlap.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
environments/tdc/.venv/bin/python scripts/research/route-a/calibrate-tdcii-p2-controlled.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --pool runs/route-a/tdcii-p2-calibration/controlled-pool.npz \
  --output results/research/route-a/p2-tdcii-calibration/controlled.json
```
