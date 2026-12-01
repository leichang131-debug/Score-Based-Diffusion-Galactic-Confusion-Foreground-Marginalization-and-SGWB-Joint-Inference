"""TDC II fractional-frequency XYZ preprocessing for Routes A and B."""

from dataclasses import dataclass

import numpy as np

from .route_b_features import pack_xyz


@dataclass(frozen=True)
class TDCIISpectra:
    frequency: np.ndarray
    fft_xyz: np.ndarray
    obs_csd_star: np.ndarray
    packed_xyz: np.ndarray
    fft_psd_factor: float


def tdcii_spectra(xyz_fractional, layout):
    """Transform [segment, raw sample, XYZ] to the frozen interior rFFT bins.

    Coefficients are unscaled. A one-sided fractional-frequency PSD matrix
    corresponds to raw FFT covariance after multiplication by fft_psd_factor
    in the locally flat spectrum approximation.
    """
    xyz = np.asarray(xyz_fractional)
    count = layout["raw_samples_per_segment"]
    nfft = layout["fft_samples"]
    grid = layout["frequency_grid_hz"]
    bins = layout["rfft_bin_indices"]
    step = layout["cadence_s"]
    expected = (len(layout["raw_start_indices"]), count, 3)
    if xyz.shape != expected or xyz.dtype.kind not in "fiu" or not np.isfinite(xyz).all():
        raise ValueError(f"Expected finite real fractional-frequency XYZ with shape {expected}")
    if (nfft < 4 or nfft > count or (count - nfft) % 2 or not np.isfinite(step) or step <= 0
            or np.ndim(bins) != 1 or bins.dtype.kind not in "iu" or not len(bins)
            or bins[0] < 1 or bins[-1] > (nfft - 1) // 2 or np.any(np.diff(bins) <= 0)):
        raise ValueError("Expected a symmetric crop and strictly increasing interior rFFT bins")

    crop = (count - nfft) // 2
    samples = xyz[:, crop:crop + nfft, :].astype(np.float64, copy=False)
    window = np.hanning(nfft)
    tapered = (samples - samples.mean(axis=1, keepdims=True)) * window[None, :, None]
    coefficients = np.fft.rfft(tapered, axis=1)[:, bins, :]
    cross = coefficients.conj()[..., :, None] * coefficients[..., None, :]
    if not np.isfinite(cross).all():
        raise ValueError("TDC II cross spectrum exceeds float64 range")
    factor = float(np.dot(window, window) / (2 * step))
    return TDCIISpectra(grid[bins], coefficients, cross, pack_xyz(coefficients), factor)
