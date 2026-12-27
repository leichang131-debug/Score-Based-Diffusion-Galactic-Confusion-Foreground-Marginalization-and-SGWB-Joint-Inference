"""Independent finite-window projections of the frozen stationary law."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_stationary_operator import (
    ObservationOperator,
    PeriodicStationaryCovariance,
    one_sided_multiplier,
)
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import (
    COMPONENTS,
    stationary_component_psds,
)
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz


def geometry(layout):
    days = layout["days"]
    samples = layout["raw_samples_per_day"]
    fft_samples = layout["fft_samples"]
    starts = np.arange(days) * samples + layout["crop_each_side"]
    basis = np.asarray(layout["basis"], dtype=np.float64)
    return days * samples, fft_samples, starts, basis


def stationary_realization(layout, spec, injection_theta, keys):
    count, _, _, _ = geometry(layout)
    dt = layout["cadence_s"]
    psds = stationary_component_psds(spec, injection_theta, spec["hubble_si"].item())
    draws = [
        draw_stationary_xyz(np.random.Generator(np.random.PCG64(np.random.SeedSequence(key))),
                            psds[name][1:-1], count, dt)
        for name, key in zip(COMPONENTS, keys, strict=True)
    ]
    return np.sum(draws, axis=0)


def direct_observation(samples, bins, layout, *, window=None):
    """Evaluate only the specified Fourier rows by explicit cosine/sine sums."""
    count, length, starts, basis = geometry(layout)
    if samples.shape != (count, 3):
        raise ValueError("Shared raw XYZ realization changed shape")
    taper = np.hanning(length) if window is None else window
    n = np.arange(length, dtype=np.float64)
    by_day = np.empty((len(starts), len(bins), 2, 3), dtype=np.float64)
    for day, start in enumerate(starts):
        raw = samples[start:start + length]
        centered_xyz = (raw - raw.mean(axis=0)) @ basis.T
        tapered_xyz = centered_xyz * taper[:, None]
        for first in range(0, len(bins), 32):
            stop = first + 32
            phase = (2 * np.pi / length) * bins[first:stop, None] * n
            by_day[day, first:stop, 0] = np.cos(phase) @ tapered_xyz
            by_day[day, first:stop, 1] = np.sin(phase) @ tapered_xyz
    return by_day.ravel()


def direct_stationary_covariance(bins, layout, multiplier, tile=16):
    """Assemble the selected covariance from FFT operator actions on unit rows."""
    count, length, starts, basis = geometry(layout)
    observation = ObservationOperator(count, length, starts, bins, basis=basis)
    operator = PeriodicStationaryCovariance(observation, multiplier)
    dimension = observation.dimension
    covariance = np.empty((dimension, dimension), dtype=np.float64)
    for first in range(0, dimension, tile):
        width = min(tile, dimension - first)
        unit = np.zeros((width, dimension), dtype=np.float64)
        index = np.arange(width)
        unit[index, first + index] = 1.0
        covariance[first:first + width] = operator.matvec(unit)
    return covariance


def stationary_multiplier(layout, spec, theta):
    psds = stationary_component_psds(spec, theta, spec["hubble_si"].item())
    count, _, _, _ = geometry(layout)
    return one_sided_multiplier(sum(psds.values()), layout["cadence_s"], count)


def natural_log_density(covariance, observations):
    """Exact Gaussian density in packed stable XYZ coordinates."""
    scale = np.sqrt(np.diag(covariance))
    normalized = covariance / scale[:, None] / scale[None, :]
    root = cholesky((normalized + normalized.T) / 2., lower=True, check_finite=True)
    white = solve_triangular(root, observations.T / scale[:, None], lower=True, check_finite=True)
    logdet = 2 * (np.log(scale).sum() + np.log(root.diagonal()).sum())
    return -.5 * (len(scale) * np.log(2 * np.pi) + logdet + np.square(white).sum(axis=0))
