# Shared execution

This directory holds shared research entry points. Observation simulation, complex XYZ Fourier preprocessing, locked test-set preparation and paired calibration are planned. Scientific implementations belong in the source package.

- `audit-figure-8-provenance.py` checks the [three Figure 8 reference cases](../../../results/research/shared/p1.1-figure-8-provenance/README.md).

- `verify-parameter-contract.py` verifies the [P1.2 ten-parameter contract](../../../results/research/shared/p1.2-ten-parameter-contract/README.md).
- `verify-observation-contract.py` verifies the [P1.3 observation and preprocessing contract](../../../results/research/shared/p1.3-observation-contract/README.md).
- `verify-dwd-catalogue.py` verifies the [P1.4 DWD catalogue and Taiji response interface](../../../results/research/shared/p1.4-dwd-catalogue/README.md).
- `verify-foreground-reweighting.py` verifies the [P1.5 Galactic foreground amplitude calibration](../../../results/research/shared/p1.5-foreground-reweighting/README.md).
- `verify-gaussian-baseline.py` runs the [P1.6 original Gaussian comparison](../../../results/research/shared/p1.6-gaussian-baseline/README.md).
- `benchmark-server-p17.py` runs the [P1.7 bounded A800 server benchmark](../../../results/research/shared/p1.7-server-benchmark/README.md).

- `verify-tdcii-p1-inputs.py` checks the [TDC II configuration contract and runtime inputs](../../../results/research/shared/p1-tdcii-input-contract/README.md).

- `verify-tdcii-gb-catalogue.py` replays the [TDC II catalogue mapping and Triangle phase probe](../../../results/research/shared/p1-tdcii-catalogue/README.md).

- `verify-tdcii-detector.py` replays the [TDC II detector and TDI checks](../../../results/research/shared/p1-tdcii-detector/README.md).

- `verify-tdcii-hdf5-orbit.py` checks the [unequal-arm HDF5 orbit endpoint and overlap](../../../results/research/shared/p1-tdcii-hdf5-orbit/README.md).

- `verify-tdcii-windows.py` replays the [frozen TDC II time windows and frequency masks](../../../results/research/shared/p1-tdcii-observation-windows/README.md).

- `verify-tdcii-preprocessing.py` runs the [TDC II FFT normalization and data checks](../../../results/research/shared/p1-tdcii-preprocessing/README.md).

- `verify-tdcii-likelihood-smoke.py` replays the [three-configuration likelihood and coloured Gaussian tests](../../../results/research/shared/p1-tdcii-likelihood-smoke/README.md).

- `verify-tdcii-p1-handoff.py` checks the [P1-TDCII.8 handoff and bright-source exclusion map](../../../results/research/shared/p1-tdcii-acceptance/README.md).
