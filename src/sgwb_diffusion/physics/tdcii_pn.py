"""Stationary log-Gaussian OMS modulation and finite-grid reference moments."""

import numpy as np
from scipy.fft import next_fast_len, rfft, irfft
from scipy.signal import lfilter

from .tdcii_oms import LINKS


def random_oms_envelopes(size, cadence_s, scenario, stream_keys):
    """Use the exact stationary sampled OU law, initialized independently per link."""
    sigma = scenario["sigma"]
    tau = scenario["correlation_s"]
    if (size < 2 or not np.isfinite([sigma, tau, cadence_s]).all()
            or sigma < 0 or tau <= 0 or cadence_s <= 0
            or set(stream_keys) != set(LINKS)
            or len({tuple(key) for key in stream_keys.values()}) != len(LINKS)
            or scenario["link_correlation"] != "independent"):
        raise ValueError("Invalid independent stationary OMS modulation contract")
    rho = np.exp(-cadence_s / tau)
    innovation = np.sqrt(-np.expm1(-2 * cadence_s / tau))
    amplitude = {}
    for link in LINKS:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(stream_keys[link])))
        z = rng.standard_normal(size)
        u = np.empty(size)
        u[0] = z[0]
        u[1:] = lfilter([innovation], [1., -rho], z[1:], zi=[rho * z[0]])[0]
        amplitude[link] = np.exp(sigma * u - sigma**2)
    return amplitude


def oms_lag_covariance(psd, size, cadence_s, scenario=None):
    """Return actual finite-grid base covariance times the nonperiodic OU moment.

    A positive lag near the end of the grid uses the true time separation for
    the modulator. The circular base covariance follows the FFT noise generator.
    """
    arr = np.asarray(psd, dtype=float)
    if (size < 2 or cadence_s <= 0 or arr.shape != (size // 2 + 1,)
            or not np.isfinite(arr).all() or np.any(arr < 0)):
        raise ValueError("Invalid single-sided PSD on the registered sample grid")
    cov = np.fft.irfft(arr, n=size) / (2 * cadence_s)
    if scenario is not None:
        if scenario["link_correlation"] != "independent":
            raise ValueError("The diagonal link reference requires independent modulators")
        lag = np.arange(size) * cadence_s
        cov *= np.exp(scenario["sigma"]**2 * np.expm1(-lag / scenario["correlation_s"]))
    return cov


def toeplitz_spectrum(lags):
    """Embed the finite symmetric Toeplitz covariance without periodic wrap."""
    lags = np.asarray(lags)
    n = len(lags)
    size = next_fast_len(2 * n - 1, real=True)
    embedding = np.zeros(size)
    embedding[:n] = lags
    embedding[-(n-1):] = lags[:0:-1]
    return rfft(embedding).real, size


def projected_real_covariance(weights, embedded):
    """Propagate independent link covariances through real projection rows."""
    spectrum, size = embedded
    n = weights.shape[-1]
    transformed = irfft(rfft(weights, n=size, axis=-1) * spectrum, n=size, axis=-1)[..., :n]
    return np.einsum("iln,jln->ij", weights, transformed, optimize=True)


def gaussian_fft_blocks(blocks, oms_unit_blocks, amplitude_m):
    """Assemble real per-bin covariance from non-OMS and unit OMS FFT blocks."""
    total = blocks + amplitude_m**2 * oms_unit_blocks
    return (total + total.swapaxes(-1, -2)) / 2


def gaussian_logpdf_blocks(packed, covariance):
    """Normalized block Gaussian in [Re XYZ, -Im XYZ] FFT coordinates."""
    chol = np.linalg.cholesky(covariance)
    residual = np.linalg.solve(chol, packed[..., None])[..., 0]
    return float(-0.5 * (np.sum(residual**2) + packed.size * np.log(2 * np.pi))
                 - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum())
