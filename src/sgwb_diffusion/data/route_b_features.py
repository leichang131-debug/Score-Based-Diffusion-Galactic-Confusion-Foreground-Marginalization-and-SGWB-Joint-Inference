"""XYZ data coordinates used by the Route B Gaussian reference."""

import numpy as np


def pack_xyz(coefficients):
    """Pack conjugated XYZ coefficients to [Re X,Y,Z, Im X,Y,Z] × day × bin."""
    d = np.asarray(coefficients, dtype=np.complex128)
    if d.ndim != 3 or d.shape[-1] != 3 or not d.size or not np.isfinite(d).all():
        raise ValueError("Expected finite complex coefficients with shape [day, bin, 3]")
    return np.moveaxis(np.concatenate((d.real, -d.imag), axis=-1), -1, 0)


def unpack_xyz(packed):
    """Recover the stored, unconjugated XYZ coefficient array."""
    y = np.asarray(packed, dtype=np.float64)
    if y.ndim != 3 or y.shape[0] != 6 or not y.size or not np.isfinite(y).all():
        raise ValueError("Expected finite real coefficients with shape [6, day, bin]")
    return np.moveaxis(y[:3] - 1j * y[3:], 0, -1)


def fft_real_covariance(model_covariance, likelihood_factor):
    """Lift each left-conjugated model block to the six stored FFT coordinates."""
    c = np.asarray(model_covariance, dtype=np.complex128)
    if (c.ndim != 4 or c.shape[-2:] != (3, 3) or not c.size or not np.isfinite(c).all()
            or not np.isfinite(likelihood_factor) or likelihood_factor <= 0):
        raise ValueError("Expected finite model covariance [day, bin, 3, 3] and positive FFT normalization")
    scale = np.max(np.abs(c), axis=(-1, -2), keepdims=True)
    if np.any(np.abs(c - c.conj().swapaxes(-1, -2)) > 1e-12 * scale):
        raise ValueError("Expected Hermitian complex covariance blocks")
    top = np.concatenate((c.real, -c.imag), axis=-1)
    bottom = np.concatenate((c.imag, c.real), axis=-1)
    return (likelihood_factor / 2) * np.concatenate((top, bottom), axis=-2)
