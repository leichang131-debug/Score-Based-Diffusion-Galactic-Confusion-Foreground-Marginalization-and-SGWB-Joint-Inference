"""Exact finite-window projection for the registered stationary XYZ generator."""

import numpy as np


def real_fft_projection(layout, positions):
    """Rows map each real XYZ stream to Re then Im of selected raw FFTs."""
    n = layout["fft_samples"]
    count = layout["raw_samples_per_segment"]
    starts = layout["raw_start_indices"]
    length = count * len(starts)
    if np.any(np.diff(starts) != count):
        raise ValueError("Stationary draw requires contiguous raw segments")
    bins = layout["rfft_bin_indices"][positions]
    t = np.arange(n)
    taper = np.hanning(n)
    phase = np.exp(-2j * np.pi * bins[:, None] * t / n) * taper
    phase -= phase.mean(axis=1, keepdims=True)
    weights = np.zeros((len(starts), len(bins), length), dtype=np.complex128)
    crop = (count - n) // 2
    for day in range(len(starts)):
        begin = day * count + crop
        weights[day, :, begin:begin+n] = phase
    rows = weights.reshape(-1, length)
    return np.concatenate((rows.real, rows.imag), axis=0)


def stationary_real_covariance(transfer, left_psd, length, cadence, xp=np):
    """Project real irFFT draws, with DC and Nyquist zero as in P2."""
    # For PSD E[conj(Z_i) Z_j] in P2, the column covariance is its conjugate.
    # Interior DFT variances are length/(2*cadence) times the one-sided PSD.
    return xp.einsum("af,fij,bf->aibj", transfer.conj(), left_psd.conj(), transfer,
                     optimize=True).real.reshape(transfer.shape[0]*3, -1) / (length * cadence)


def complex_to_real(left_cov, pseudo_cov):
    """Convert E[D* D^T] and E[D D^T] to covariance of stacked Re and Im."""
    column_cov = left_cov.conj()
    cross = (pseudo_cov - column_cov).imag
    return np.concatenate((
        np.concatenate(((column_cov + pseudo_cov).real, cross), axis=-1),
        np.concatenate((cross.swapaxes(-1, -2), (column_cov - pseudo_cov).real), axis=-1),
    ), axis=-2) / 2
