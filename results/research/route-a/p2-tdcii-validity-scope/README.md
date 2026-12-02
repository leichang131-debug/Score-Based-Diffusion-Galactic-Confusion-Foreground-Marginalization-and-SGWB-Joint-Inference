# TDC II physical scope audit after the P2.6 normalization correction

This audit reads the corrected P2.6 pair and verifies the fingerprints of the P2.4 pool, P2.5 convergence archive, Triangle source and orbit. It retains the two-day equal-arm pilot for P2.7 at the Figure 8 reference instrument amplitudes. [Numerical evidence](verification.json) · [Audit configuration](../../../../configs/research/route-a/tdcii-p2-validity-scope.json)

| Review item | Measured result | Scope decision |
| --- | --- | --- |
| Static midpoint for shared ACC, OMS, AST and SW | Across all 395 retained bins and nine orbital snapshots, maximum relative per-bin XYZ covariance difference is 4.93e-7. The largest A/E/T auto-PSD change is 1.71e-5. An independent denser sky quadrature at the midpoint also passes the registered 1% budget. | Retain the midpoint model for the two-day engineering pair. Longer or unequal-arm runs require an independent moving-response validation. This snapshot test checks instantaneous covariance and leaves the exact moving-link time-series law unverified. |
| Source detectability and changing noise | All 218,547 guarded sources pass the margin-adjusted cut at the reference noise and maximum Galactic-power corner. Maximum screening SNR is 6.5974. With ACC alone reduced by 10%, seven sources reach SNR 7. With both amplitudes reduced by 10%, ten sources reach SNR 7. | Freeze the physical source definition to the reference noise for this pilot. Campaigns claiming the sources stay unresolved as the injected instrument amplitudes vary need to repeat the carrier screening over that domain. |
| Four Galactic parameters | The calibrated box covers 1.85e-5 of the paper's four-dimensional uniform Galactic prior volume. The Figure 8 injection sits on a boundary in every Galactic coordinate. The already calibrated box midpoint is strictly interior. | Keep the original injection for replication. For in-domain parameter-recovery diagnostics, include an interior point. Production training and inference require a consistent physically covered parameter domain. |
| Sound-wave peak | The injection peak is 5.6234 mHz. The two-day highest bin is 5.5885 mHz. The registered eight-day grid reaches 11.9902 mHz and contains 548 bins above the peak per day. | Keep the two-day grid for the G/P ensemble. Validate the eight-day source pool, response and convergence before using that window for peak-recovery inference. Frequency coverage alone establishes neither detectability nor posterior precision. |

The source stress test recomputes the carrier-frequency A/E instrumental PSD for the same source catalogue, response and Galactic weights. It rescales each source SNR by the square root of the ratio of reference to candidate noise PSD. The result uses the P2.4 screening statistic and its nominal noise model.

## Replay

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLCONFIGDIR=/tmp/tdcii-p2-mpl
environments/tdc/.venv/bin/python scripts/research/route-a/audit-tdcii-p2-validity-scope.py \
  --bright-map runs/route-a/tdcii-p2-handoff/bright-full-rows.npy \
  --pool runs/route-a/tdcii-p2-calibration/controlled-pool.npz \
  --convergence runs/route-a/tdcii-p2-convergence/spectral-levels.npz \
  --pair runs/route-a/tdcii-p2-paired/first-pair-sgwb-v2.h5 \
  --output results/research/route-a/p2-tdcii-validity-scope/verification.json
```
