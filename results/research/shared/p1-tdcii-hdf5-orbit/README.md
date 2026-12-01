# P1-TDCII.4 follow-up — unequal-arm release endpoint

The v1.2 short and 90-day windows fit within the original text ephemeris. An analysis extending to the end of the published unequal-arm 2.8 record requires wider coverage. The [HDF5 reception-time orbit adapter](../../../../src/sgwb_diffusion/physics/tdcii_hdf5_orbit.py) and [verification report](verification.json) qualify this option for Triangle TDIFlyGB and the midpoint XYZ spectral-response interface.

| Coverage | TCB seconds |
| --- | --- |
| Released 2.8 samples | [0, 31558140] |
| Guarded text-orbit input | [180, 31449430] |
| Guarded HDF5-orbit input | [180, 32227030] |
| Eligible released samples on the HDF5 orbit | [180, 31558140] |

The HDF5 interface covers all 108,710 s previously missing at the end. The first 36 samples of the release still precede the conservative guard. A long inference run should use a single verified orbit backend over its whole analysis window and register the chosen start, end, crop and complete segments. The existing text orbit remains suitable for the previously approved windows.

## Geometry and response validation

The official HDF5 supplies spacecraft positions in metres and receiver–sender light times on the reception TCB grid. The adapter uses bounded cubic interpolation. It obtains a first-order arm vector at the emission epoch using the position-spline derivative for the receiver velocity. The original text orbit supplies its own velocity samples, which differ from that derivative. This distinction changes the computed arm vectors slightly.

In the guarded overlap, hourly probes and endpoints agree with the text interface to within 0.000092 m in position and 4.55 ns in light time. The largest arm-vector difference is 4.43e-5 in Euclidean norm. The largest relative L2 difference was 1.85e-4 across the registered waveform channels and sources, and 4.34e-5 across spectral probes. The waveform comparison uses four catalogue rows and windows at the first midnight, day 89 and near the end of the text orbit. The five spectral frequencies come from the P1-TDCII.4 response probe. These comparisons validate the registered interface settings away from exact nulls.

Using the HDF5 adapter, Triangle generated finite, nonzero XYZ waveforms both across the text-orbit endpoint and in a window ending at the final released sample. The last-day response, ACC and OMS matrices passed the finite, Hermitian and positive-semidefinite checks. Out-of-grid position and light-time evaluations raise an error.

Qualification covers TDIFlyGB and fractional-frequency midpoint response. The separate interferometer path that requires TPS–TCB conversion and pseudo-ranges would need its own validation before using this adapter.

## Replay

Two independent runs passed the same checks. Numeric report entries agree at relative tolerance 1e-12.

```sh
MPLCONFIGDIR=/tmp/tdcii-orbit-probe \
  environments/tdc/.venv/bin/python scripts/research/shared/verify-tdcii-hdf5-orbit.py
```
