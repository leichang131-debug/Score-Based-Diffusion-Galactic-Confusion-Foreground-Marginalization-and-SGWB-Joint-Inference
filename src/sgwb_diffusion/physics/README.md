# Physical models

[parameters.py](parameters.py) loads the [shared ten-parameter configuration](../../../configs/research/shared/parameters.json) and converts vectors between paper, upstream code and network coordinates. It supports a final axis of ten parameters with optional leading batch axes. Use code coordinates when calling the upstream likelihood. Network conversion is affine and preserves values outside the prior box for the caller to handle.

[dwd.py](dwd.py) maps a Sangria detached-binary record to source-frame polarizations at retarded SSB times. [P1.4 verification](../../../results/research/shared/p1.4-dwd-catalogue/README.md)

[foreground.py](foreground.py) integrates target Galactic band power and maps it to source amplitudes on the [P1.5 pilot support](../../../results/research/shared/p1.5-foreground-reweighting/README.md).

Astrophysical SGWB, sound-wave spectra and additional shared physical interfaces belong here as they are implemented.

- [tdcii_gb.py](tdcii_gb.py) maps the official TDC II 1.1 source rows to the pinned Triangle TDIFlyGB parameters. [P1-TDCII.3 field and epoch evidence](../../../results/research/shared/p1-tdcii-catalogue/README.md).

- [tdcii_detector.py](tdcii_detector.py) provides the TDC II XYZ order and segment-midpoint spectral response. [P1-TDCII.4 validation](../../../results/research/shared/p1-tdcii-detector/README.md).

- [tdcii_hdf5_orbit.py](tdcii_hdf5_orbit.py) adds the [verified unequal-arm reception-time HDF5 orbit](../../../results/research/shared/p1-tdcii-hdf5-orbit/README.md) for TDIFlyGB and spectral snapshots.
