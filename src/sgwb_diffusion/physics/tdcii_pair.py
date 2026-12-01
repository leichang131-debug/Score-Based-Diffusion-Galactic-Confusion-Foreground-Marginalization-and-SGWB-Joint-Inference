"""Two-day paired foreground realizations with common finite-window response."""

import numpy as np

from .tdcii_convergence import complex_envelope, windowed_branches
from .tdcii_gb import tdifly_parameters


def complex_unit_draws(rng, shape):
    """Zero-mean proper complex Gaussian with unit mean squared modulus."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def draw_stationary_xyz(rng, left_csd, length, cadence):
    """Draw one real XYZ time series from one-sided fractional-frequency PSD."""
    scale = np.max(np.abs(left_csd), axis=(-2, -1))
    if np.any(scale <= 0) or not np.isfinite(left_csd).all():
        raise ValueError("Expected positive-scale finite PSD at interior frequencies")
    normalized = left_csd / scale[:, None, None]
    adjoint = normalized.swapaxes(-1, -2).conj()
    if np.max(np.abs(normalized - adjoint)) > 1e-12:
        raise ValueError("PSD must be Hermitian")
    values, vectors = np.linalg.eigh((normalized + adjoint) / 2)
    if values.min() < -1e-12:
        raise ValueError("PSD must be positive semidefinite")
    # E[conj(D_i) D_j] uses the opposite convention from column covariance.
    white = complex_unit_draws(rng, (len(left_csd), 3))
    factor = np.sqrt(np.maximum(values, 0) * scale[:, None] * length / (2 * cadence))
    positive = np.einsum("fij,fj->fi", vectors, factor * white).conj()
    coefficients = np.zeros((length // 2 + 1, 3), dtype=np.complex128)
    coefficients[1:(length + 1) // 2] = positive
    return np.fft.irfft(coefficients, n=length, axis=0)


def sample_foreground_pair(make_response, layout, times, rows, phase_p, amplitude_g, engine, probes):
    """Use identical source quadratures for unit phases and Gaussian amplitudes."""
    bins = layout["rfft_bin_indices"]
    nfft = layout["fft_samples"]
    count = layout["raw_samples_per_segment"]
    dt = layout["cadence_s"]
    crop = (count - nfft) // 2
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    radius = engine["radius_bins"]
    block = engine["batch_size"]
    days = len(layout["raw_start_indices"])
    p = np.zeros((days, len(bins), 3), dtype=np.complex128)
    g = np.zeros_like(p)
    diagonal_csd = np.zeros((*p.shape, 3), dtype=np.complex128)
    # Explicitly verify correlations and pseudo-covariances on a small set
    # spanning adjacent frequencies and both days, including all channels.
    probe_a = np.zeros((len(rows), days, len(probes), 3), dtype=np.complex128)
    probe_b = np.zeros_like(probe_a)
    for day in range(days):
        offset = day * count + crop
        generator = make_response(times[offset:offset + nfft], engine["envelope_samples"])
        for first in range(0, len(rows), block):
            take = slice(first, first + block)
            f = rows[take, 1]
            local_bins = np.rint(f * nfft * dt).astype(int)[:, None] + np.arange(-radius, radius + 1)
            valid = (local_bins >= bins[0]) & (local_bins <= bins[-1])
            active = valid.any(axis=-1)
            if not np.any(active):
                continue
            batch = rows[take][active]
            analytic = generator(tdifly_parameters(batch), domain="frequency")
            envelope = complex_envelope(analytic, generator, batch[:, 1], harmonics)
            a, b = windowed_branches(envelope, batch[:, 1], local_bins[active], harmonics, nfft, dt)
            included = valid[active]
            local_source, _ = np.nonzero(included)
            source = first + np.flatnonzero(active)[local_source]
            index = local_bins[active][included] - bins[0]
            a, b = a[included], b[included]
            p_weight = phase_p[source, None]
            g_weight = amplitude_g[source, None]
            np.add.at(p[day], index, a * p_weight + b * p_weight.conj())
            np.add.at(g[day], index, a * g_weight + b * g_weight.conj())
            np.add.at(diagonal_csd[day], index, a.conj()[..., :, None] * a[..., None, :]
                      + b.conj()[..., :, None] * b[..., None, :])
            probe_id = np.searchsorted(probes, index)
            in_probe = (probe_id < len(probes)) & (probes[np.minimum(probe_id, len(probes)-1)] == index)
            probe_a[source[in_probe], day, probe_id[in_probe]] = a[in_probe]
            probe_b[source[in_probe], day, probe_id[in_probe]] = b[in_probe]
    a = probe_a.reshape(len(rows), -1)
    b = probe_b.reshape(len(rows), -1)
    # Both draws have E[z]=E[z^2]=0 and E[|z|^2]=1. Compare
    # branch algebra to the real-quadrature Gaussian covariance calculation.
    phase_cov = a.conj().T @ a + b.conj().T @ b
    phase_pseudo = a.T @ b + b.T @ a
    cosine, sine = a + b, 1j * (a - b)
    gauss_cov = (cosine.conj().T @ cosine + sine.conj().T @ sine) / 2
    gauss_pseudo = (cosine.T @ cosine + sine.T @ sine) / 2
    return g, p, diagonal_csd, phase_cov, phase_pseudo, gauss_cov, gauss_pseudo
