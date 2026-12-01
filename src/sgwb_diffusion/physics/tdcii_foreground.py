"""Source-pool screening and bounded spectral weights for the TDC II pilot."""

import numpy as np

from .foreground import band_amplitude_weights, target_band_power


def controlled_band_weights(theta, edges, base_power, parameter_box, hubble, f0):
    """Return amplitude weights inside the domain used to freeze source membership."""
    theta = np.asarray(theta, dtype=float)
    box = np.asarray(parameter_box, dtype=float)
    if (theta.shape != (4,) or box.shape != (4, 2) or not np.isfinite(theta).all()
            or np.any(theta < box[:, 0]) or np.any(theta > box[:, 1])):
        raise ValueError("Galactic parameters fall outside the frozen TDC II calibration box")
    return band_amplitude_weights(target_band_power(edges, theta, hubble, f0), base_power)


def screen_source_pool(band_indices, base_power, base_snr, max_target_power, snr_limit, max_rounds):
    """Freeze membership at a common upper envelope of target band powers."""
    keep = np.ones(len(band_indices), dtype=bool)
    history = []
    for _ in range(max_rounds):
        power = np.bincount(band_indices[keep], weights=base_power[keep],
                            minlength=len(max_target_power))
        if np.any(power <= 0):
            raise ValueError("No sources remain in a target calibration band")
        weights = np.sqrt(max_target_power / power)
        rejected = keep & (base_snr * weights[band_indices] >= snr_limit)
        history.append(np.bincount(band_indices[rejected], minlength=len(power)).tolist())
        if not np.any(rejected):
            return keep, power, history
        keep[rejected] = False
    raise ValueError("Source-pool screening did not reach a stable selection")
