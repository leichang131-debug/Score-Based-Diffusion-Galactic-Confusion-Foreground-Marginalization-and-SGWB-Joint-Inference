"""Batch Gaussian and normalized signed-mixture evaluation on frozen five-bin inputs."""

import numpy as np
from scipy.special import logsumexp

from tdcii_dictionary_fit import _numpy_parameters
from tdcii_item04_grid import independent_density


class ComparisonDensity:
    """Apply the finite-window projection to batches with unchanged spectral laws."""

    def __init__(self):
        self.oracle = independent_density()
        kernel = self.oracle.kernel
        self.dim = len(kernel.scale)
        self.row, self.column = np.tril_indices(self.dim)
        self.projector = self._projector(kernel)
        self.options = dict(lambda_value=self.oracle.mass, delta_cap=self.oracle.options["cap"],
                            residual_logit_limit=self.oracle.options["residual_logit_limit"])

    def _projector(self, kernel):
        # For x=(frequency row a, channel i) and y=(row b, channel j),
        # the real projection coefficient is Re(T*[a,f] W[f,i,j] T[f,b]).
        coefficients = np.empty((len(kernel.frequency), len(self.row)))
        for start in range(0, len(self.row), 32):
            section = slice(start, start + 32)
            a, i = divmod(self.row[section], kernel.cw.shape[1])
            b, j = divmod(self.column[section], kernel.cw.shape[1])
            product = kernel.transfer_h[a].T * kernel.cw[:, i, j] * kernel.transfer_t[:, b]
            coefficients[:, section] = product.real * kernel.prefactor
        return coefficients

    def _covariance(self, parameters):
        kernel = self.oracle.kernel
        k = kernel.k
        knee = np.log(10.) * parameters[:, 4, None, None] + parameters[:, 5, None, None] * kernel.logx
        log_base = np.log(10.) * parameters[:, 2, None, None] + parameters[:, 3, None, None] * kernel.logx
        power = (kernel.integration * np.exp(log_base - np.logaddexp(0., knee))).sum(axis=-1)
        power_ratio = power / k["uncut_catalogue_power"]
        acc, oms = (k[key][self.row, self.column] for key in ("acc", "oms"))
        galactic = power_ratio @ k["band_covariance"][:, self.row, self.column]
        ast = 10.**parameters[:, 6, None] * np.exp(parameters[:, 7, None] * kernel.log_f_over_pivot)
        f = kernel.frequency / 10.**parameters[:, 9, None]
        sound = 10.**parameters[:, 8, None] * f**3 * (7 / (4 + 3*f*f))**3.5
        raw = parameters[:, :1]**2 * acc + parameters[:, 1:2]**2 * oms + galactic + (ast+sound) @ self.projector
        entries = raw / kernel.divisor[self.row, self.column]
        cov = np.empty((len(parameters), self.dim, self.dim), dtype=float)
        cov[:, self.row, self.column] = cov[:, self.column, self.row] = entries
        return cov

    def at(self, parameters, obs):
        """Return D, B1, B2 in the same raw-coordinate measure on fixed obs."""
        chol = np.linalg.cholesky(self._covariance(parameters))
        rhs = np.column_stack((obs, self.oracle.raw.T))
        whitened = np.linalg.solve(chol, np.broadcast_to(rhs, (len(parameters), *rhs.shape)))
        gaussian = -.5 * (whitened[:, :, 0]**2).sum(axis=1) - self.oracle.constant
        gaussian -= np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)

        reduced = whitened.transpose(0, 2, 1) @ self.oracle.basis
        directions = reduced[:, 1:]
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        projection = np.einsum("bd,bkd->bk", reduced[:, 0], directions)
        features = self.oracle.features(parameters)
        model_values = [gaussian]
        for state in self.oracle.states:
            displacement, log_weight, *_ = _numpy_parameters(features, state, self.oracle.anchor, self.options)
            displacement = displacement[:, None]
            variance = 1 - displacement**2
            weights = np.log(self.oracle.mass / 2) + log_weight - .5*np.log(variance)
            half_square = .5 * projection**2
            positive = weights + half_square - .5 * (projection - displacement)**2 / variance
            negative = weights + half_square - .5 * (projection + displacement)**2 / variance
            fallback = np.full(len(parameters), np.log1p(-self.oracle.mass))
            correction = logsumexp(np.column_stack((fallback, positive, negative)), axis=1)
            model_values.append(gaussian + correction)
        return np.column_stack(model_values)
