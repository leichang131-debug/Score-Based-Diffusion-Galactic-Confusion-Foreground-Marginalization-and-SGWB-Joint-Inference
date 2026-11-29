# Physical models

[parameters.py](parameters.py) loads the [shared ten-parameter configuration](../../../configs/research/shared/parameters.json) and converts vectors between paper, upstream code and network coordinates. It supports a final axis of ten parameters with optional leading batch axes. Use code coordinates when calling the upstream likelihood. Network conversion is affine and preserves values outside the prior box for the caller to handle.

Galactic DWD, astrophysical SGWB, sound-wave spectra and additional shared physical interfaces belong here as they are implemented.
