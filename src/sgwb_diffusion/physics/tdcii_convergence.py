"""Fast phase-averaged spectra of isolated TDC II sources on the shared FFT grid."""

import numpy as np


def dirichlet(x, count):
    """Finite sum of exp(2 pi i x n) over n starting at zero."""
    return count * np.sinc(count * x) / np.sinc(x) * np.exp(1j * np.pi * (count - 1) * x)


def hann_sum(x, count):
    spacing = 1 / (count - 1)
    return (0.5 * dirichlet(x, count)
            - 0.25 * (dirichlet(x - spacing, count) + dirichlet(x + spacing, count)))


def complex_envelope(waveform, generator, carriers, harmonics):
    """Fit slow finite-arm amplitudes in a half-period Fourier basis."""
    k = generator.Nsparse
    phase_time = np.arange(k) / k
    carrier_bin = generator.start_idx + k // 2
    phase = (carrier_bin[:, None] * generator.tcb_times[0] / generator.Tobs
             + (carrier_bin - carriers * generator.Tobs)[:, None] * phase_time)
    heterodyne = np.fft.ifft(np.fft.ifftshift(waveform, axes=-1), axis=-1) / generator.sparse_dt
    analytic_envelope = heterodyne * np.exp(2j * np.pi * phase)
    design = np.exp(1j * np.pi * phase_time[:, None] * harmonics)
    return analytic_envelope @ np.linalg.pinv(design).T


def grid_hann_sum(carrier, bins, count, bin_phase):
    """Evaluate the same discrete Hann kernel with shared Fourier factors."""
    spacing = 1 / (count - 1)
    result = np.zeros(np.broadcast_shapes(carrier[:, None].shape, bins.shape), dtype=np.complex128)
    for offset, weight in ((0, 0.5), (-spacing, -0.25), (spacing, -0.25)):
        shifted = carrier + offset
        cycles = count * shifted
        numerator = -np.expm1(2j * np.pi * (cycles - np.rint(cycles)))
        denominator = 1 - np.exp(2j * np.pi * shifted[:, None]) * bin_phase
        elapsed_cycles = shifted[:, None] - bins / count
        near = np.abs(elapsed_cycles) < 1e-6
        ratio = numerator[:, None] / np.where(near, 1, denominator)
        ratio[near] = dirichlet(elapsed_cycles[near], count)
        result += weight * ratio
    return result


def windowed_branches(envelope, carriers, bins, harmonics, nfft, dt):
    """DFT of the positive and negative branches, including mean removal."""
    target = bins / nfft
    window_on_grid = hann_sum(-target, nfft)
    bin_phase = np.exp(-2j * np.pi * target)
    responses = []
    for sign, amplitudes in ((1, envelope), (-1, envelope.conj())):
        result = np.zeros((len(carriers), bins.shape[1], 3), dtype=np.complex128)
        for column, harmonic in enumerate(harmonics):
            nu = sign * (dt * carriers + harmonic / (2 * nfft))
            kernel = grid_hann_sum(nu, bins, nfft, bin_phase)
            kernel -= dirichlet(nu[:, None], nfft) * window_on_grid / nfft
            result += kernel[..., None] * amplitudes[:, :, column].T[:, None, :]
        responses.append(result)
    return responses


def tail_energy_bound(envelope, carriers, distance_bins, harmonics, nfft, dt, frequency_bins):
    """Bound omitted phase-averaged covariance using third differences of Hann."""
    window = np.hanning(nfft)
    variation = np.abs(np.diff(np.pad(window, 3), n=3)).sum()
    shift = np.max(np.abs(harmonics)) / 2
    positive = (distance_bins - shift) / nfft
    negative = (dt * carriers + frequency_bins[0] / nfft - shift / nfft)
    # The mean-removal term has a source mean of modulus <= 1.
    mean_bound = np.max(np.abs(hann_sum(-frequency_bins / nfft, nfft)))
    # Use the distance to the DC carrier to bound the normalized Dirichlet
    # mean as well. This matters for the very weak distant-tail allowance.
    base = dt * carriers - shift / nfft
    mean_bound = mean_bound * np.minimum(1, 1 / (nfft * np.sin(np.pi * base)))
    e = np.sum(np.sum(np.abs(envelope), axis=-1)**2, axis=0)
    wplus = variation / (2 * np.sin(np.pi * positive))**3 + mean_bound
    wminus = variation / (2 * np.sin(np.pi * negative))**3 + mean_bound
    return e * (wplus**2 + wminus**2)
