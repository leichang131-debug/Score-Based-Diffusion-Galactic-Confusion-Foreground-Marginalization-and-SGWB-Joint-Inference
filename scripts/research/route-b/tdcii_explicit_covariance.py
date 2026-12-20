"""Analytic covariance and source-amplitude tangents for the frozen TDC II projection."""

import numpy as np


_LOG10 = np.log(10.0)
_AST_REFERENCE_HZ = 0.001


class CovarianceKernel:
    """Evaluate the finite-window kernel in fixed, diagonally scaled real coordinates.

    The calling likelihood divides each raw observation and source response by
    the same *fixed* scale. The covariance is scaled by congruence. Galactic
    response amplitudes are dimensionless band weights and need no extra scale.
    """

    def __init__(self, kernel, project, scale):
        self.scale = np.asarray(scale, dtype=float).copy()
        if self.scale.ndim != 1 or not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError("The coordinate scale must be a positive finite vector")
        dimension = len(self.scale)
        if np.shape(kernel["acc"]) != (dimension, dimension):
            raise ValueError("Coordinate scale does not match the covariance kernel")
        self._project = project
        self._n = np.asarray(kernel["n"]).item()
        self._dt = np.asarray(kernel["dt"]).item()
        self._transfer = np.asarray(kernel["transfer"])
        self._gw = np.asarray(kernel["gw"])
        self._frequency = np.asarray(kernel["freq"])
        self._log_ast_x = np.log(self._frequency / _AST_REFERENCE_HZ)
        self._acc = self._scaled(kernel["acc"])
        self._oms = self._scaled(kernel["oms"])
        self._band_covariance = self._scaled(kernel["band_covariance"])
        self._bands = np.asarray(kernel["populated_band_indices"], dtype=int)
        self._catalogue_power = np.asarray(kernel["uncut_catalogue_power"])

        # Match target_band_power: Gauss-Legendre nodes in log-frequency
        # include the df = f dlog(f) factor in exp(-2 log(f)).
        log_edges = np.log(kernel["band_edges_hz"])
        half = np.diff(log_edges) / 2
        nodes, weights = np.polynomial.legendre.leggauss(int(kernel["quadrature_order"]))
        log_f = log_edges[:-1, None] + half[:, None] * (1 + nodes)
        self._log_gb_x = log_f[self._bands] - np.log(kernel["reference_frequency_hz"])
        self._base_log_gb_power = (
            np.log(3 * kernel["hubble_si"]**2 / (4 * np.pi**2))
            - 2 * log_f[self._bands]
        )
        self._quadrature_weights = half[self._bands, None] * weights

    def _scaled(self, matrix):
        return np.asarray(matrix) / self.scale[:, None] / self.scale

    def _project_spectrum(self, spectrum):
        matrix = self._project(
            self._transfer, spectrum[:, None, None] * self._gw, self._n, self._dt
        )
        return self._scaled(matrix)

    def evaluate(self, theta, directions=None):
        """Return (scaled covariance, band amplitudes, directional dC, dlog amplitudes).

        Each row of *directions* is one tangent in the ten P6 code coordinates.
        The outputs with tangents have shapes (k, d, d) and (k, bands).
        Omitting directions returns None for both derivative outputs.
        """
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (10,) or not np.isfinite(theta).all():
            raise ValueError("Expected a finite ten-parameter vector")

        low, high1, knee, high2 = theta[2:6]
        log_knee = _LOG10 * knee + high2 * self._log_gb_x
        log_denom = np.logaddexp(0.0, log_knee)
        quadrature = self._quadrature_weights * np.exp(
            _LOG10 * low + high1 * self._log_gb_x + self._base_log_gb_power - log_denom
        )
        powers = quadrature.sum(axis=1)
        power_ratio = powers / self._catalogue_power
        amplitude = np.sqrt(power_ratio)
        galactic = np.einsum("b,bij->ij", power_ratio, self._band_covariance)

        ast = np.exp(_LOG10 * theta[6] + theta[7] * self._log_ast_x)
        x_sw = self._frequency / (10.0**theta[9])
        sound = 10.0**theta[8] * x_sw**3 * (7 / (4 + 3 * x_sw**2))**3.5
        covariance = (
            theta[0]**2 * self._acc
            + theta[1]**2 * self._oms
            + galactic
            + self._project_spectrum(ast + sound)
        )
        covariance = (covariance + covariance.T) * 0.5
        if not np.all(np.isfinite(amplitude) & (amplitude > 0)) or not np.isfinite(covariance).all():
            raise ValueError("Nonfinite covariance or invalid band amplitudes")
        if directions is None:
            return covariance, amplitude, None, None

        tangents = np.asarray(directions, dtype=float)
        if tangents.ndim != 2 or tangents.shape[1] != 10 or not np.isfinite(tangents).all():
            raise ValueError("Expected finite directions of shape (k, 10)")

        # The denominator derivative contributes only in the two knee coordinates.
        weighted_knee = quadrature * np.exp(log_knee - log_denom)
        power_gradient = np.stack((
            _LOG10 * powers,
            (quadrature * self._log_gb_x).sum(axis=1),
            -_LOG10 * weighted_knee.sum(axis=1),
            -(weighted_knee * self._log_gb_x).sum(axis=1),
        ))
        power_dot = tangents[:, 2:6] @ power_gradient
        log_amplitude_dot = power_dot / (2 * powers)
        covariance_dot = (
            (2 * theta[0] * tangents[:, 0, None, None]) * self._acc
            + (2 * theta[1] * tangents[:, 1, None, None]) * self._oms
            + np.einsum("kb,bij->kij", power_dot / self._catalogue_power, self._band_covariance)
        )
        spectral_gradient = np.stack((
            _LOG10 * ast,
            ast * self._log_ast_x,
            _LOG10 * sound,
            _LOG10 * sound * (21 * x_sw**2 / (4 + 3 * x_sw**2) - 3),
        ))
        spectral_tangents = tangents[:, 6:]
        used = np.flatnonzero(np.any(spectral_tangents != 0, axis=0))
        if len(used):
            active = np.flatnonzero(np.any(spectral_tangents != 0, axis=1))
            if len(used) < len(active):
                components = np.stack([self._project_spectrum(spectral_gradient[j]) for j in used])
                covariance_dot += np.einsum("km,mij->kij", spectral_tangents[:, used], components)
            else:
                for i in active:
                    covariance_dot[i] += self._project_spectrum(spectral_tangents[i] @ spectral_gradient)
        covariance_dot = (covariance_dot + covariance_dot.swapaxes(-1, -2)) * 0.5
        if not np.isfinite(covariance_dot).all() or not np.isfinite(log_amplitude_dot).all():
            raise ValueError("Nonfinite covariance or source-amplitude tangents")
        return covariance, amplitude, covariance_dot, log_amplitude_dot
