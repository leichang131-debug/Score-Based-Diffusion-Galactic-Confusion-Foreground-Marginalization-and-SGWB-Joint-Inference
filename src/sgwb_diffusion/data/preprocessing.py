"""XYZ spectral representation used by the Figure 8 time-domain campaign."""

import numpy as np


def frequency_grid_and_mask(config):
    """Return positive frequencies (including Nyquist), PE mask and notch centres."""
    frequency = np.fft.rfftfreq(config["fft_samples"], 1 / config["sample_rate_hz"])[1:]
    options = config["frequency_mask"]
    low, high = options["minimum_hz_inclusive"], options["maximum_hz_inclusive"]
    half_width = options["notch_half_width_hz_inclusive"]
    c, arm = config["speed_of_light_m_per_s"], config["nominal_arm_length_m"]
    n_max = int(np.ceil((high + half_width) * 4 * arm / c)) + 1
    centers = np.arange(1, n_max + 1) * c / (4 * arm)
    centers = centers[centers <= high + half_width]
    mask = (frequency >= low) & (frequency <= high)
    for center in centers:
        mask &= ~((frequency >= center - half_width) & (frequency <= center + half_width))
    return frequency, mask, centers


def td_segment_spectra(xyz_hz, config):
    """Return retained frequencies, complex XYZ coefficients d and d* d.

    The inputs are one daily stack of X2, Y2, Z2 in Hz. The coefficients
    are normalized so their left-conjugated product is in PE bundle units.
    """
    xyz = np.asarray(xyz_hz, dtype=np.float64)
    if xyz.shape != (config["raw_samples_per_segment"], 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected one finite daily XYZ segment in Hz")
    nfft, crop = config["fft_samples"], config["crop_samples_each_end"]
    fs = config["sample_rate_hz"]
    fractional = xyz[crop:crop + nfft] / config["laser_frequency_hz"]
    if len(fractional) != nfft or len(xyz) != nfft + 2 * crop:
        raise ValueError("Raw sample count does not match FFT length and crop")
    window = np.hanning(nfft)
    tapered = (fractional - fractional.mean(axis=0)) * window[:, None]
    fft = np.fft.rfft(tapered, axis=0)[1:]
    weights = np.full(len(fft), 2.0)
    if nfft % 2 == 0:
        weights[-1] = 1.0
    frequency, mask, _ = frequency_grid_and_mask(config)
    unit = (2 * np.pi * frequency * config["nominal_arm_length_m"]
            / config["speed_of_light_m_per_s"]) ** 2
    factor = config["likelihood_factor"]
    scale = np.sqrt(factor * weights / (fs * np.dot(window, window) * unit))
    coefficients = fft[mask] * scale[mask, None]
    observed_csd = coefficients.conj()[..., :, None] * coefficients[..., None, :]
    return frequency[mask], coefficients, observed_csd
