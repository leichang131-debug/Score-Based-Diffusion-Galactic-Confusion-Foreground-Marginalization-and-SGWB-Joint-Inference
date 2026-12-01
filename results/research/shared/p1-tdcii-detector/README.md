# P1-TDCII.4 — orbit, detector response and TDI

**Pass for the guarded short and 90-day candidate windows.** The [detector contract](../../../../configs/research/shared/tdcii-detector-contract.json), [implementation](../../../../src/sgwb_diffusion/physics/tdcii_detector.py), and [verification report](verification.json) fix the three-configuration response interfaces.

## Static equal-arm frequency domain

A static equilateral triangle with a nominal arm of 3,000,000,000 m has second-generation Michelson nulls at integer multiples of `c/(4L)`. The first three nulls are 24.982705, 49.965410 and 74.948115 mHz. The GW response and both unit-amplitude noise transfers at these probes are less than `1e-28` of their respective peaks 1 mHz above the nulls. The archived `fit_079` response, ACC and OMS matrices pass the finite, Hermitian and positive-semidefinite tests. All 3,419 archived frequencies respect that archive's 10 mHz half-width mask.

[Full-Covariance detector comparison and nulls](https://arxiv.org/html/2608.11276v2)

## Time-domain orbit and TDI

The official noise-generation geometry uses `TaijiEqualArmOrbit` with PN order 0 and `MicroSateOrbitEclipticTCB` with PN order 2 for unequal arms. The six directed links use receiver–sender order. The registered channel array is `(X2,Y2,Z2)` and the observable is fractional frequency `delta_nu / nu0`. A path that starts in Hz applies the carrier-frequency conversion once.

The verifier uses independently indexed, integer-delayed impulses in all six links. The P-string reconstruction and `FastMichelson` agree exactly, with the same sign and order for the three channels in this frozen-delay test. The direct Triangle X2 path also agrees. The source comment about a global sign flip conflicts with this measured result for the pinned version and test. A second test uses nested, time-dependent affine delays and recovers the analytic retarded times to within `1.60e-12 s` in the tested interior.

| Orbit text input | Interpolated one-way light time | Guarded input samples, TCB s |
| --- | --- | --- |
| Equal arm | 10.006923 s | [180, 189302230] |
| Unequal arm | 9.889226–10.040125 s | [180, 31449430] |

For each orbit, the interpolator was checked at its nodes and probed on an hourly grid. The engineering guard uses seven TDI operators, one additional emission delay, a 1% light-time margin and a 16-sample interpolation half-stencil at 5 s cadence. This gives 33 guard samples at each side, with the safe sample range also accounting for the first reception-time knot and the inclusive TDIFly sparse endpoint. This is a guard for the registered interface and probes, derived from a numerical light-time scan. The production transform window and end-to-end crop belong to P1-TDCII.5–.6.

Both ranges cover the midnight smoke window and the 90-day candidate beginning at TCB 180 s. The published XYZ products start at 0 s. The unequal-arm publication ends at TCB 31,558,140 s, which is 108,710 s beyond the guarded text-orbit endpoint. The separate, hash-checked orbit HDF5 has time nodes through TCB 32,227,200 s. The [HDF5 follow-up](../p1-tdcii-hdf5-orbit/README.md) validates a separate bounded adapter through the final released sample.

[Official equal-arm noise/TDI workflow](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8_EQ/Noise.ipynb) · [Official unequal-arm workflow](https://github.com/TriangleDataCenter/TDCII_Training_Sets/blob/main/Scripts/TDCII2.8/Noise.ipynb)

## Segment response interface

Segment indices are zero-based and select a TCB midpoint of the supplied window. Each snapshot generates separate `response`, `acc_transfer`, and `oms_transfer` arrays with shape `(frequency, 3, 3)` and left-conjugated XYZ entries. The controlled test uses five frequencies and the same 128 deterministic sky directions at segments 0, 1 and 89. Every block passes finite, Hermitian and positive-semidefinite checks. From segment 0 to 89, the unequal-arm tables change by approximately 1.38%, 1.04% and 0.93% in relative matrix norm, respectively. The resulting tables are response and transfer probes in the fractional-frequency convention. P3 will construct the full per-segment covariance used in inference. Keep the published annual average tables for release comparisons.

## Replay

From the repository root, use the existing Triangle-Simulator environment.

```sh
MPLCONFIGDIR=/tmp/tdcii-p14-mpl \
  environments/tdc/.venv/bin/python scripts/research/shared/verify-tdcii-detector.py
```
