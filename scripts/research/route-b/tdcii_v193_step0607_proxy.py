"""Deterministic five-bin Gaussian screening density for 06.0.7."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from tdcii_item05_target import Target


def interpolate(nodes, values, coordinates):
    left = np.clip(np.searchsorted(nodes, coordinates, side="right") - 1, 0, len(nodes) - 2)
    weight = (coordinates - nodes[left]) / (nodes[left + 1] - nodes[left])
    return ((1 - weight[:, None, None]) * values[left]
            + weight[:, None, None] * values[left + 1])


def amplitude_power(theta, kernel):
    # Same fixed quadrature and bands as the complete finite-window model.
    index = (slice(None), None, None)
    slope = theta[index + (3,)]
    knee = theta[index + (4,)]
    final_slope = theta[index + (5,)]
    log_amp = theta[index + (2,)]
    log_knee = np.log(10.) * knee + final_slope * kernel._log_gb_x
    exponent = (np.log(10.) * log_amp + slope * kernel._log_gb_x
                + kernel._base_log_gb_power - np.logaddexp(0., log_knee))
    integral = (kernel._quadrature_weights * np.exp(exponent)).sum(axis=-1)
    return integral / kernel._catalogue_power


def tables(kernel, bounds, order, log_amplitude):
    anchor = 10.**log_amplitude
    slope_nodes = np.linspace(*bounds[7], order)
    peak_nodes = np.linspace(*bounds[9], order)
    slopes, peaks = [], []
    for slope in slope_nodes:
        ast = anchor * np.exp(slope * kernel._log_ast_x)
        slopes.append(kernel._project_spectrum(ast))
    for peak in peak_nodes:
        x = kernel._frequency / 10.**peak
        sound = anchor * x**3 * (7. / (4. + 3. * x**2))**3.5
        peaks.append(kernel._project_spectrum(sound))
    return slope_nodes, peak_nodes, np.asarray(slopes), np.asarray(peaks)


class CovarianceProxy:
    """Reuse linear interpolants to the exact scaled covariance components.

    The screening support is exactly the existing target prior chart.
    Within support a failure of the approximation uses the registered finite
    guard on posterior log density. The full density is always evaluated by
    the second stage for a proposal that passes screening.
    """

    def __init__(self, target, spec):
        start = perf_counter()
        self.target = target
        self.observation = target.y[0]
        self.kernel = target.model.kernel
        self.reference = float(spec["component_log10_amplitude"])
        self.guard = float(spec["fallback_log_likelihood"])
        self.fallback_calls = 0
        self.valid_calls = 0
        if not np.isfinite(self.guard) or not np.isfinite(self.reference):
            raise ValueError("Screening constants must be finite")
        n = spec["ast_slope_and_log_peak_nodes"]
        self.slope, self.peak, self.ast, self.sw = tables(self.kernel, target.bounds, n, self.reference)
        if not all(np.isfinite(v).all() for v in (self.ast, self.sw)):
            raise ValueError("Non-finite screening table")
        checksum = sha256()
        for v in (self.slope, self.peak, self.ast, self.sw, self.observation):
            checksum.update(np.ascontiguousarray(v, dtype="<f8").tobytes())
        self.metadata = {"table_and_observation_sha256": checksum.hexdigest(), **spec}
        self.build_seconds = perf_counter() - start

    def _matrices(self, t):
        ast = interpolate(self.slope, self.ast, t[:, 7])
        sw = interpolate(self.peak, self.sw, t[:, 9])
        galactic = np.einsum("ib,bxy->ixy", amplitude_power(t, self.kernel), self.kernel._band_covariance)
        covariance = (t[:, 0, None, None]**2 * self.kernel._acc
                      + t[:, 1, None, None]**2 * self.kernel._oms + galactic
                      + 10.**(t[:, 6, None, None] - self.reference) * ast
                      + 10.**(t[:, 8, None, None] - self.reference) * sw)
        return .5 * (covariance + covariance.swapaxes(-1, -2))

    def _shortcut(self, theta):
        covariance = self._matrices(theta)
        lower = np.linalg.cholesky(covariance)
        rows = np.broadcast_to(self.observation[None, :, None], (len(theta), len(self.observation), 1))
        white = np.linalg.solve(lower, rows)[..., 0]
        normalizer = np.log(lower.diagonal(axis1=-2, axis2=-1)).sum(axis=-1)
        return (-.5 * np.sum(white**2, axis=-1) - normalizer
                - .5 * len(self.observation) * np.log(2. * np.pi) - self.target.model.log_scale)

    def values(self, logits):
        logits = np.atleast_2d(logits)
        valid = self.target.valid(logits)
        result = np.full(len(logits), -np.inf)
        if not np.any(valid):
            return result
        theta = self.target.theta(logits[valid])
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                log_likelihood = self._shortcut(theta)
        except (np.linalg.LinAlgError, FloatingPointError):
            # Isolate the failed input. Batch shape and previous cache use
            # must not alter the surrogate assigned to an otherwise good row.
            log_likelihood = np.full(len(theta), np.nan)
            for i, point in enumerate(theta):
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        log_likelihood[i] = self._shortcut(point[None])[0]
                except (np.linalg.LinAlgError, FloatingPointError):
                    continue
        success = np.isfinite(log_likelihood)
        self.valid_calls += len(theta)
        self.fallback_calls += int(np.sum(~success))
        result[valid] = np.where(success, log_likelihood, self.guard) + Target.log_prior_eta(logits[valid])
        return result
