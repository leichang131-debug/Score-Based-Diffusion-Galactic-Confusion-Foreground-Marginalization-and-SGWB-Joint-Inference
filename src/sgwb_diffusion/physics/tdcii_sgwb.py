"""TDC II one-sided, per-polarization strain and polarization-summed response."""

import numpy as np


POLARIZATION_AVERAGE_TO_SUM = 2


def sgwb_xyz_psd(frequency, omega, polarization_averaged_response, hubble):
    """Return left-conjugated XYZ PSD for two independent equal-power polarizations."""
    omega_to_strain = 3 * hubble**2 / (4 * np.pi**2 * frequency**3)
    strain_per_polarization = omega_to_strain * omega
    averaged_psd = polarization_averaged_response * strain_per_polarization[..., None, None]
    return POLARIZATION_AVERAGE_TO_SUM * averaged_psd
