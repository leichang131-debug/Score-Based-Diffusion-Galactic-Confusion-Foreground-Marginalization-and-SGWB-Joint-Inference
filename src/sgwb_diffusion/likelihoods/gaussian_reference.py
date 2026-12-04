"""Analytic VP scores for Gaussian blocks in fixed Route B coordinates."""

from dataclasses import dataclass

import numpy as np

from ..data.route_b_features import fft_real_covariance
from ..models.vp import VPSchedule


class ReferenceError(ValueError):
    """A candidate-level failure with a status distinct from its likelihood."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class GaussianEvaluation:
    score: np.ndarray
    divergence: float
    logpdf: float


class GaussianVPReference:
    """Prepare a fixed candidate's SPD blocks once and reuse their eigensystems.

    Arrays use [..., coordinates], with one covariance matrix per leading
    block. Divergence and log density are sums over the independent blocks.
    """

    def __init__(self, mean, covariance, schedule: VPSchedule):
        cov = np.asarray(covariance, dtype=np.float64)
        if (cov.ndim < 2 or cov.shape[-2] != cov.shape[-1] or not cov.size
                or not np.isfinite(cov).all()):
            raise ReferenceError("invalid_covariance", "Expected finite, square covariance blocks")
        scale = np.max(np.abs(cov), axis=(-2, -1))
        if np.any(scale == 0):
            raise ReferenceError("invalid_covariance", "Zero covariance block")
        scaled = cov / scale[..., None, None]
        transpose = scaled.swapaxes(-1, -2)
        if np.any(np.abs(scaled - transpose) > 1e-12):
            raise ReferenceError("invalid_covariance", "Covariance blocks must be symmetric")
        try:
            chol = np.linalg.cholesky(0.5 * (scaled + transpose))
        except np.linalg.LinAlgError as error:
            raise ReferenceError("invalid_covariance", "Covariance blocks must be positive definite") from error
        try:
            # Singular values of the square root preserve relative resolution
            # of small modes better than diagonalizing the covariance directly.
            self._vectors, roots, _ = np.linalg.svd(chol, full_matrices=False)
        except np.linalg.LinAlgError as error:
            raise ReferenceError("numerical_failure", "Covariance square-root SVD failed") from error
        values = roots**2
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            self._variances = values * scale[..., None]
            self.max_block_condition = float(np.max(values[..., 0] / values[..., -1]))
        if (not np.isfinite(self._variances).all() or np.any(self._variances <= 0)
                or not np.isfinite(self.max_block_condition)):
            raise ReferenceError("numerical_failure", "Covariance eigensystem exceeds float64 range")
        self._mean = np.broadcast_to(np.asarray(mean, dtype=np.float64), cov.shape[:-1]).copy()
        if not np.isfinite(self._mean).all():
            raise ValueError("Reference mean must be finite")
        self._schedule = schedule

    @classmethod
    def from_square_root(cls, mean, root, schedule):
        """Build directly from a covariance factor without squaring its conditioning."""
        root = np.asarray(root, dtype=np.float64)
        if root.ndim < 2 or root.shape[-1] != root.shape[-2] or not np.isfinite(root).all():
            raise ReferenceError("invalid_covariance", "Expected a finite block factor")
        self = cls.__new__(cls)
        self._vectors, singular, _ = np.linalg.svd(root, full_matrices=False)
        self._variances = singular**2
        if not np.isfinite(self._variances).all() or np.any(self._variances <= 0):
            raise ReferenceError("invalid_covariance", "Covariance factor has zero or invalid modes")
        self.max_block_condition = float(np.max((singular[..., 0]/singular[..., -1])**2))
        self._mean = np.broadcast_to(np.asarray(mean, dtype=np.float64), root.shape[:-1]).copy()
        if not np.isfinite(self._mean).all() or not np.isfinite(self.max_block_condition):
            raise ReferenceError("invalid_covariance", "Invalid factor conditioning or mean")
        self._schedule = schedule
        return self

    def _marginal(self, time):
        coefficients = self._schedule.coefficients(time)
        variances = coefficients.signal_variance * self._variances + coefficients.noise_variance
        return coefficients.alpha * self._mean, variances

    def condition_number(self, time: float) -> float:
        """Largest per-block spectral condition number at the specified time."""
        _, variances = self._marginal(time)
        return float(np.max(variances[..., 0] / variances[..., -1]))

    def moments(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and covariance of the noised Gaussian blocks."""
        mean, variances = self._marginal(time)
        covariance = (self._vectors * variances[..., None, :]) @ self._vectors.swapaxes(-1, -2)
        return mean, covariance

    def eigen_coordinates(self, time: float):
        """Mean and diagonal covariance in the fixed orthonormal eigenbasis."""
        c = self._schedule.coefficients(time)
        delta = c.signal_variance * (self._variances - 1.0)
        mean = np.einsum("...ji,...j->...i", self._vectors, c.alpha * self._mean)
        variance = c.signal_variance * self._variances + c.noise_variance
        return self._vectors, mean, variance, delta

    def evaluate(self, observation, time: float) -> GaussianEvaluation:
        """Evaluate data score, divergence and normalized density in model coordinates."""
        x = np.asarray(observation, dtype=np.float64)
        if x.shape != self._mean.shape:
            raise ValueError("Observation shape must match the Gaussian block coordinates")
        if not np.isfinite(x).all():
            raise ReferenceError("numerical_failure", "Nonfinite observation in reference evaluation")
        mean, variances = self._marginal(time)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            projected = np.einsum("...ji,...j->...i", self._vectors, x - mean)
            precision_times_delta = projected / variances
            score = -np.einsum("...ij,...j->...i", self._vectors, precision_times_delta)
            divergence = -float(np.sum(np.reciprocal(variances)))
            logpdf = -0.5 * float(
                x.size * np.log(2 * np.pi)
                + np.sum(np.log(variances))
                + np.sum(projected * precision_times_delta)
            )
        if not np.isfinite(score).all() or not np.isfinite([divergence, logpdf]).all():
            raise ReferenceError("numerical_failure", "Nonfinite Gaussian score, divergence or density")
        return GaussianEvaluation(score=score, divergence=divergence, logpdf=logpdf)


@dataclass(frozen=True)
class MatchedVPReference:
    gaussian: GaussianVPReference
    transform: np.ndarray
    center: np.ndarray
    log_abs_det: float

    def transform_observation(self, packed) -> np.ndarray:
        """Map packed [6, day, frequency] FFT data to [day, frequency, 6]."""
        y = np.asarray(packed, dtype=np.float64)
        if y.ndim != 3 or y.shape[0] != 6 or not y.size:
            raise ValueError("Expected packed [6, day, frequency] observation")
        return (np.moveaxis(y, 0, -1) - self.center) @ self.transform.T


def prepare_matched_reference(covariance_at, theta, prior_bounds, likelihood_factor,
                              schedule: VPSchedule, *, transform=None, center=None) -> MatchedVPReference:
    """Lift A-matched blocks and prepare a fixed, candidate-independent affine map."""
    bounds = np.asarray(prior_bounds, dtype=np.float64)
    if bounds.shape != (10, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Expected ten finite ordered prior bounds")
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (10,) or not np.isfinite(theta).all():
        raise ReferenceError("invalid_parameter", "Expected one finite ten-parameter candidate")
    if np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
        raise ReferenceError("outside_prior", "Candidate outside ten-parameter prior")
    W = np.eye(6) if transform is None else np.array(transform, dtype=np.float64, copy=True)
    center = np.zeros(6) if center is None else np.array(center, dtype=np.float64, copy=True)
    if W.shape != (6, 6) or center.shape != (6,) or not np.isfinite(W).all() or not np.isfinite(center).all():
        raise ValueError("Expected a finite 6-by-6 transform and six-vector center")
    sign, log_abs_det = np.linalg.slogdet(W)
    if sign == 0 or not np.isfinite(log_abs_det):
        raise ValueError("Fixed data transform must be invertible")
    try:
        cov_y = fft_real_covariance(covariance_at(theta), likelihood_factor)
    except ValueError as error:
        raise ReferenceError("invalid_covariance", "A-matched covariance lift failed") from error
    if not np.isfinite(cov_y).all():
        raise ReferenceError("numerical_failure", "Lifted covariance exceeds float64 range")
    with np.errstate(over="ignore", invalid="ignore"):
        cov_x = W @ cov_y @ W.T
        mean = -W @ center
    if not np.isfinite(cov_x).all() or not np.isfinite(mean).all():
        raise ReferenceError("numerical_failure", "Fixed data transform exceeds float64 range")
    gaussian = GaussianVPReference(mean, cov_x, schedule)
    W.flags.writeable = center.flags.writeable = False
    return MatchedVPReference(gaussian, W, center, float(np.prod(cov_y.shape[:2]) * log_abs_det))
