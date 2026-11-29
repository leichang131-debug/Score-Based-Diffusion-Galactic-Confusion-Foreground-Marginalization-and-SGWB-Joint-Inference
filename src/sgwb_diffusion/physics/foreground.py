"""Source-frame band power calibration for a detached DWD population."""

import numpy as np


def source_power(amplitude, inclination):
    """Phase-averaged power of one source, averaged over the two polarizations."""
    cos_i = np.cos(inclination)
    return np.asarray(amplitude)**2 * ((1 + cos_i**2)**2 + 4 * cos_i**2) / 4


def frequency_band_indices(frequencies, edges):
    """Assign carriers to lower-inclusive, upper-exclusive bands."""
    return np.searchsorted(edges, frequencies, side="right") - 1


def target_band_power(edges, theta_gb, hubble, reference_frequency, order=64):
    """Integrate the paper's one-sided interpretation of K(f) Omega_GB(f)."""
    edges = np.asarray(edges, dtype=float)
    theta = np.asarray(theta_gb, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or edges[0] <= 0 or not np.all(np.diff(edges) > 0)):
        raise ValueError("Expected finite, positive and increasing band edges")
    if theta.shape[-1:] != (4,) or not np.isfinite(theta).all():
        raise ValueError("Expected finite [log_A1, alpha1, log_A2, alpha2] coordinates")
    log_edges = np.log(edges)
    half_width = np.diff(log_edges) / 2
    nodes, weights = np.polynomial.legendre.leggauss(order)
    log_f = log_edges[:-1, None] + half_width[:, None] * (1 + nodes)
    log_x = log_f - np.log(reference_frequency)
    a1, alpha1, a2, alpha2 = np.moveaxis(theta, -1, 0)[..., None, None]
    log_omega = (np.log(10) * a1 + alpha1 * log_x
                 - np.logaddexp(0, np.log(10) * a2 + alpha2 * log_x))
    # Integrate in log(f), including df = f dlog(f).
    integrand = np.exp(log_omega - 2 * log_f) * (3 * hubble**2 / (4 * np.pi**2))
    power = (integrand * weights).sum(axis=-1) * half_width
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError("Target band powers must be finite and positive")
    return power


def band_amplitude_weights(target_power, catalogue_power):
    target, catalogue = np.asarray(target_power), np.asarray(catalogue_power)
    if (catalogue.ndim != 1 or target.shape[-1:] != catalogue.shape
            or not np.isfinite(catalogue).all() or np.any(catalogue <= 0)
            or not np.isfinite(target).all() or np.any(target <= 0)):
        raise ValueError("Every requested band needs finite positive target and catalogue power")
    weights = np.sqrt(target / catalogue)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Amplitude weights must be finite and positive")
    return weights


def source_amplitude_weights(frequencies, edges, weights):
    """Lookup weights on calibrated support. Reject guard and empty bands."""
    frequencies = np.asarray(frequencies)
    weights = np.asarray(weights)
    bands = frequency_band_indices(frequencies, edges)
    if (not np.isfinite(frequencies).all() or np.any(bands < 0)
            or np.any(bands >= len(edges) - 1)):
        raise ValueError("Source frequency outside calibrated support")
    if (weights.shape[-1:] != (len(edges) - 1,)
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Expected one finite positive amplitude weight per band")
    return weights[..., bands]
