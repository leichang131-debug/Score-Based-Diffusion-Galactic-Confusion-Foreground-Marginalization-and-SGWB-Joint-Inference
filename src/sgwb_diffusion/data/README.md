# Shared simulation and data

[preprocessing.py](preprocessing.py) reconstructs the Figure 8 frequency grid and mask and converts a daily stack of `X2, Y2, Z2` into retained complex XYZ coefficients and likelihood-scaled cross-spectral matrices. It uses the [shared observation configuration](../../../configs/research/shared/observation.json). [P1.3 verification](../../../results/research/shared/p1.3-observation-contract/README.md)

DWD source weights, coherent source sums, signal and noise combination, and physical-realization splits will use the same observation contract.
