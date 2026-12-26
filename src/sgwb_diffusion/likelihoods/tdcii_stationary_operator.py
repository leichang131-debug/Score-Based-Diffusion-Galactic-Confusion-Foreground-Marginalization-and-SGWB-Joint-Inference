"""Finite-window XYZ observation and matrix-free stationary covariances."""

import operator

import numpy as np
from scipy.fft import next_fast_len

from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS


def _real(values, trailing_shape, name):
    array = np.asarray(values)
    if (array.shape[-len(trailing_shape):] != trailing_shape
            or array.dtype.kind not in "fiu" or not np.isfinite(array).all()):
        raise ValueError(f"{name} must be finite and real with final shape {trailing_shape}")
    return array.astype(np.float64, copy=False)


def _integer_vector(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty integer vector")
    return array.astype(np.int64, copy=True)


def _readonly(array):
    array.setflags(write=False)
    return array


class ObservationOperator:
    """Map contiguous XYZ samples to daily cropped, demeaned and Hann-windowed FFTs.

    Each retained bin packs the three real components then the three negative
    imaginary components after the XYZ basis change. Real-only DC and Nyquist
    bins omit their three identically zero imaginary coordinates.
    """

    def __init__(self, sample_count, fft_samples, starts, bins, basis=XYZ_BASIS):
        self.sample_count = operator.index(sample_count)
        self.fft_samples = operator.index(fft_samples)
        if self.fft_samples < 3 or self.sample_count < self.fft_samples:
            raise ValueError("The sample grid must contain a Hann window of at least three samples")
        self.starts = _readonly(_integer_vector(starts, "Cropped window starts"))
        self.bins = _readonly(_integer_vector(bins, "Retained FFT bins"))
        if (np.any(self.starts < 0)
                or np.any(self.starts > self.sample_count - self.fft_samples)
                or np.any(np.diff(self.starts) <= 0)):
            raise ValueError("Cropped windows must lie inside the grid with distinct ordered starts")
        if (self.bins[0] < 0 or self.bins[-1] > self.fft_samples // 2
                or np.any(np.diff(self.bins) <= 0)):
            raise ValueError("Retained FFT bins must be ordered and distinct")
        self.basis = _readonly(_real(basis, (3, 3), "XYZ basis").copy())
        if self.basis.ndim != 2 or np.linalg.matrix_rank(self.basis) != 3:
            raise ValueError("The XYZ basis must be a nonsingular three-channel map")
        self.window = _readonly(np.hanning(self.fft_samples))
        endpoint = (self.bins == 0)
        if self.fft_samples % 2 == 0:
            endpoint |= (self.bins == self.fft_samples // 2)
        self.endpoint = _readonly(endpoint)
        widths = np.where(endpoint, 3, 6)
        offsets = np.r_[0, np.cumsum(widths)]
        self.day_size = int(offsets[-1])
        self.dimension = self.day_size * len(self.starts)
        coords = offsets[:-1, None] + np.arange(3)
        self._real_coords = _readonly(coords)
        self._imag_coords = _readonly(coords[~endpoint] + 3)
        self._samples = _readonly(self.starts[:, None] + np.arange(self.fft_samples))

    def forward(self, time_series):
        """Apply the unscaled daily rFFT to real (..., sample_count, 3) input."""
        x = _real(time_series, (self.sample_count, 3), "Contiguous time series")
        cropped = x[..., self._samples, :]
        centered = cropped - cropped.mean(axis=-2, keepdims=True)
        fft = np.fft.rfft(centered * self.window[:, None], axis=-2)
        retained = fft[..., self.bins, :] @ self.basis.T
        packed = np.empty((*x.shape[:-2], len(self.starts), self.day_size))
        packed[..., self._real_coords] = retained.real
        packed[..., self._imag_coords] = -retained[..., ~self.endpoint, :].imag
        return packed.reshape(*x.shape[:-2], self.dimension)

    def adjoint(self, observed):
        """Apply the real Euclidean transpose of forward, including crop-add."""
        y = _real(observed, (self.dimension,), "Packed observation")
        days = y.reshape(*y.shape[:-1], len(self.starts), self.day_size)
        retained = days[..., self._real_coords].astype(np.complex128)
        retained[..., ~self.endpoint, :] -= 1j * days[..., self._imag_coords]
        retained[..., self.endpoint, :] *= 2
        fft = np.zeros((*days.shape[:-1], self.fft_samples // 2 + 1, 3), dtype=np.complex128)
        fft[..., self.bins, :] = retained @ self.basis
        cropped = np.fft.irfft(fft, n=self.fft_samples, axis=-2)
        tapered = cropped * (self.fft_samples / 2 * self.window[:, None])
        centered = tapered - tapered.mean(axis=-2, keepdims=True)
        time_series = np.zeros((*y.shape[:-1], self.sample_count, 3))
        for day, first in enumerate(self.starts):
            # Sum contributions when observation windows overlap.
            time_series[..., first:first + self.fft_samples, :] += centered[..., day, :, :]
        return time_series


def _validate_multiplier(multiplier, sample_count):
    matrix = np.array(multiplier, dtype=np.complex128, copy=True)
    if (matrix.ndim != 3 or matrix.shape[0] != sample_count // 2 + 1
            or not matrix.shape[1] or matrix.shape[1] != matrix.shape[2]
            or not np.isfinite(matrix).all()):
        raise ValueError("Fourier multiplier must contain square finite blocks on the global rFFT grid")
    endpoints = (0, -1) if sample_count % 2 == 0 else (0,)
    if np.any(matrix[list(endpoints)].imag):
        raise ValueError("DC and Nyquist multipliers of a real process must be real")
    scale = np.abs(matrix).max(axis=(1, 2))
    eps = 64 * np.finfo(np.float64).eps
    if np.any(np.abs(matrix - matrix.conj().swapaxes(-1, -2)).max(axis=(1, 2)) > eps * scale):
        raise ValueError("Fourier multiplier has non-Hermitian blocks")
    if np.any(np.linalg.eigvalsh(matrix)[:, 0] < -eps * matrix.shape[-1] * scale):
        raise ValueError("Fourier multiplier has a negative spectral eigenvalue")
    return _readonly(matrix)


def one_sided_multiplier(table, cadence_s, sample_count, *, endpoint_convention="periodogram"):
    """Convert repo one-sided E[Zi* Zj] CSD per Hz to an orthonormal FFT multiplier.

    Default endpoint values use the real periodogram convention so only
    interior values contain the factor of two. Under interior_continuation,
    endpoints instead share the same normalization as neighboring interior
    bins. Physical XYZ2 tables typically assign exact zeros at the endpoints.
    """
    sample_count = operator.index(sample_count)
    if sample_count < 1 or not np.isfinite(cadence_s) or cadence_s <= 0:
        raise ValueError("Use a nonempty grid and positive finite cadence")
    multiplier = _validate_multiplier(table, sample_count).conj() / (2 * cadence_s)
    if endpoint_convention == "periodogram":
        multiplier[0] *= 2
        if sample_count % 2 == 0:
            multiplier[-1] *= 2
    elif endpoint_convention != "interior_continuation":
        raise ValueError("Unknown one-sided endpoint convention")
    if not np.isfinite(multiplier).all():
        raise ValueError("Spectrum conversion produced a nonfinite multiplier")
    return multiplier


class PeriodicTimeCovariance:
    """Stationary covariance on a periodic real sample grid."""

    def __init__(self, sample_count, multiplier):
        self.sample_count = operator.index(sample_count)
        if self.sample_count < 1:
            raise ValueError("The periodic grid must have at least one sample")
        self.multiplier = _validate_multiplier(multiplier, self.sample_count)
        self.channels = self.multiplier.shape[-1]

    def matvec(self, time_series):
        x = _real(time_series, (self.sample_count, self.channels), "Periodic time series")
        fft = np.fft.rfft(x, axis=-2, norm="ortho")
        product = np.einsum("fij,...fj->...fi", self.multiplier, fft)
        result = np.fft.irfft(product, n=self.sample_count, axis=-2, norm="ortho")
        if not np.isfinite(result).all():
            raise FloatingPointError("Periodic covariance produced a nonfinite output")
        return result


class EmbeddedTimeCovariance:
    """Finite nonperiodic block Toeplitz covariance from an explicit lag kernel.

    positive_lags[k, i, j] is Cov[x_i(t+k), x_j(t)]. Embed signed lags in a
    larger circulant, zero-pad the vector and cut off the extra samples again.
    A computational circulant embedding can have negative eigenvalues even
    for a positive finite Toeplitz covariance. Certify the supplied lag law
    separately if it will define a probability density.
    """

    def __init__(self, positive_lags):
        shape = np.shape(positive_lags)
        if len(shape) != 3 or not shape[0] or not shape[1] or shape[1] != shape[2]:
            raise ValueError("Supply square lag blocks from lag zero to the maximum positive lag")
        lags = _real(positive_lags, shape, "Lag covariance")
        zero = lags[0]
        if np.max(np.abs(zero - zero.T)) > 64 * np.finfo(float).eps * np.abs(zero).max():
            raise ValueError("Zero-lag covariance must be symmetric")
        self.sample_count, self.channels, _ = shape
        self.padding_length = next_fast_len(2 * self.sample_count - 1, real=True)
        embedded = np.zeros((self.padding_length, self.channels, self.channels))
        embedded[:self.sample_count] = lags
        if self.sample_count > 1:
            embedded[-self.sample_count + 1:] = lags[:0:-1].swapaxes(-1, -2)
        self.multiplier = _readonly(np.fft.rfft(embedded, axis=0))

    def matvec(self, time_series):
        x = _real(time_series, (self.sample_count, self.channels), "Finite time series")
        fft = np.fft.rfft(x, n=self.padding_length, axis=-2)
        product = np.einsum("fij,...fj->...fi", self.multiplier, fft)
        result = np.fft.irfft(product, n=self.padding_length, axis=-2)[..., :self.sample_count, :]
        if not np.isfinite(result).all():
            raise FloatingPointError("Embedded covariance produced a nonfinite output")
        return result


class _ProjectedCovariance:
    def __init__(self, observation, time_covariance):
        if time_covariance.sample_count != observation.sample_count or time_covariance.channels != 3:
            raise ValueError("The observation and covariance require the same time and XYZ axes")
        self.observation = observation
        self.time_covariance = time_covariance
        self.shape = (observation.dimension, observation.dimension)

    def matvec(self, observations):
        time_series = self.observation.adjoint(observations)
        return self.observation.forward(self.time_covariance.matvec(time_series))


class PeriodicStationaryCovariance(_ProjectedCovariance):
    """A F* S F A^T for a periodic stationary Gaussian component."""

    def __init__(self, observation, multiplier):
        super().__init__(observation, PeriodicTimeCovariance(observation.sample_count, multiplier))


class EmbeddedStationaryCovariance(_ProjectedCovariance):
    """A T A^T with zero-pad/cut for a nonperiodic Toeplitz covariance T."""

    def __init__(self, observation, positive_lags):
        super().__init__(observation, EmbeddedTimeCovariance(positive_lags))
