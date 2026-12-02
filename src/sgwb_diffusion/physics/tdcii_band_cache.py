"""Unweighted finite-window Galactic XYZ blocks for the TDC II pilot."""

import numpy as np

from .tdcii_convergence import complex_envelope, windowed_branches
from .tdcii_gb import tdifly_parameters


def build_band_csd(make, rows, band, band_count, layout, times, engine):
    """Sum independent-phase source moments by carrier band, day and FFT bin."""
    bins = layout["rfft_bin_indices"]
    nfft = layout["fft_samples"]
    dt = layout["cadence_s"]
    count = layout["raw_samples_per_segment"]
    crop = (count - nfft) // 2
    if (times.ndim != 2 or times.shape[1] != count or not np.all(np.diff(bins) == 1)
            or len(rows) != len(band) or not np.all((0 <= band) & (band < band_count))):
        raise ValueError("Invalid source labels, observation times or FFT mask")
    harmonic = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    centers = np.rint(rows[:, 1] * nfft * dt).astype(int)
    ordered = np.argsort(centers, kind="stable")
    groups = np.split(ordered, np.flatnonzero(np.diff(centers[ordered])) + 1)
    cache = np.zeros((band_count, len(times), len(bins), 3, 3), dtype=np.complex128)
    covered = np.zeros(len(rows), dtype=bool)
    for day, day_times in enumerate(times):
        generator = make(day_times[crop:crop + nfft], engine["envelope_samples"])
        for group in groups:
            nearby = bins[np.abs(bins - centers[group[0]]) <= engine["radius_bins"]]
            if not len(nearby):
                continue
            covered[group] = True
            positions = nearby - bins[0]
            for indices in np.array_split(group, 1 + (len(group) - 1) // engine["batch_size"]):
                subset = rows[indices]
                analytic = generator(tdifly_parameters(subset), domain="frequency")
                carriers = subset[:, 1]
                model = complex_envelope(analytic, generator, carriers, harmonic)
                positive, negative = windowed_branches(model, carriers, nearby[None], harmonic, nfft, dt)
                labels = band[indices]
                for label in np.unique(labels):
                    a, b = positive[labels == label], negative[labels == label]
                    # At a uniform phase, the two complex branches add in the second moment.
                    cache[label, day, positions] += (
                        np.einsum("ski,skj->kij", a.conj(), a)
                        + np.einsum("ski,skj->kij", b.conj(), b)
                    )
    return cache, covered
