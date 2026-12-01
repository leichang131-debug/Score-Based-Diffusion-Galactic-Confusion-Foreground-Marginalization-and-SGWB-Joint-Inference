# Shared simulation and data

[preprocessing.py](preprocessing.py) reconstructs the Figure 8 frequency grid and mask and converts a daily stack of `X2, Y2, Z2` into retained complex XYZ coefficients and likelihood-scaled cross-spectral matrices. It uses the [shared observation configuration](../../../configs/research/shared/observation.json). [P1.3 verification](../../../results/research/shared/p1.3-observation-contract/README.md)

DWD source weights, coherent source sums, signal and noise combination, and physical-realization splits will use the same observation contract.

[route_b_features.py](route_b_features.py) defines the shared complex-to-real XYZ coordinate convention and lifts the proper-complex reference covariance to the six stored FFT coordinates. [P3.8 handoff](../../../results/research/route-b/p3.8-handoff/README.md)

- [tdcii_preprocessing.py](tdcii_preprocessing.py) transforms [frozen TDC II windows](tdcii_windows.py) to raw FFT, left-conjugated outer products and Route B coordinates. [P1-TDCII.6 validation](../../../results/research/shared/p1-tdcii-preprocessing/README.md).
