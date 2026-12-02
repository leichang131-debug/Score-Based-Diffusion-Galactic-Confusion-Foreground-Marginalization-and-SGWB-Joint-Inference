"""Grouped Galactic cross-day, cross-bin and pseudo-covariances on probes."""

import numpy as np

from .tdcii_convergence import complex_envelope, windowed_branches
from .tdcii_gb import tdifly_parameters


def probe_band_moments(make, rows, labels, bands, layout, times, engine, probes):
    """Accumulate unweighted complex moments using the same source across days."""
    nfft, dt = layout["fft_samples"], layout["cadence_s"]
    count = layout["raw_samples_per_segment"]
    crop = (count - nfft) // 2
    bins = layout["rfft_bin_indices"][probes]
    size = len(bins) * len(times) * 3
    generators = [make(day[crop:crop+nfft], engine["envelope_samples"]) for day in times]
    harmonic = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    nearest = np.rint(rows[:, 1] * nfft * dt).astype(int)
    radius = engine["radius_bins"]
    hits = np.abs(nearest[:, None] - bins[None, :]) <= radius
    left = np.zeros((len(bands), size, size), dtype=np.complex128)
    pseudo = np.zeros_like(left)
    for i, band in enumerate(bands):
        selected = np.flatnonzero((labels == band) & hits.any(axis=1))
        for idx in np.array_split(selected, 1 + max(0, len(selected)-1)//engine["batch_size"]):
            if not len(idx):
                continue
            carriers = rows[idx, 1]
            params = tdifly_parameters(rows[idx])
            phases_plus, phases_minus = [], []
            for generator in generators:
                model = complex_envelope(generator(params, domain="frequency"), generator, carriers, harmonic)
                a, b = windowed_branches(model, carriers, bins[None], harmonic, nfft, dt)
                mask = hits[idx, :, None]
                phases_plus.append(np.where(mask, a, 0))
                phases_minus.append(np.where(mask, b, 0))
            a = np.stack(phases_plus, axis=1).reshape(len(idx), size)
            b = np.stack(phases_minus, axis=1).reshape(len(idx), size)
            left[i] += a.conj().T @ a + b.conj().T @ b
            cross = a.T @ b
            pseudo[i] += cross + cross.T
    return left, pseudo
