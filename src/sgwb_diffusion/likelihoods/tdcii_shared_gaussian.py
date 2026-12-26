"""Exact shared Gaussian actions for TDC II template corrections."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def _columns(array, dimension, label):
    values = np.asarray(array)
    if (values.ndim != 2 or values.shape[0] != dimension or values.shape[1] == 0
            or values.dtype.kind not in "fiu" or not np.isfinite(values).all()):
        raise ValueError(f"Expected real finite ({dimension}, n) {label} columns")
    return values.astype(float, copy=False)


class DegenerateTemplateGram(ValueError):
    """The frozen template set cannot be whitened at the declared threshold."""


@dataclass(frozen=True)
class JointProjection:
    """Projection of a frozen ordered set, with positive Cholesky diagonal."""

    scores: np.ndarray
    lower: np.ndarray
    reciprocal_condition: float


@dataclass(frozen=True)
class SharedGaussian:
    """The same Gaussian action applied to observations and physical templates."""

    templates: np.ndarray
    observation_solution: np.ndarray
    template_solution: np.ndarray
    observation_white: np.ndarray
    template_white: np.ndarray
    gaussian_logpdf: np.ndarray

    def corrected_logpdf(self, log_ratio):
        """Add one positive density ratio in log coordinates.

        The caller supplies a normalized ratio under the represented Gaussian.
        Its conditional density must use the same observation and parameter point.
        """
        ratio = np.asarray(log_ratio)
        if (ratio.shape not in ((), self.gaussian_logpdf.shape) or ratio.dtype.kind not in "fiu"
                or not np.isfinite(ratio).all()):
            raise ValueError("Expected finite log ratios matching the observations")
        return self.gaussian_logpdf + ratio

    def scalar_projections(self):
        """Standardize each template independently, without assuming independence."""
        diagonal = np.sum(self.templates*self.template_solution, axis=0)
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            raise DegenerateTemplateGram("Nonpositive scalar template variance")
        return (self.templates.T @ self.observation_solution) / np.sqrt(diagonal[:, None])

    def joint_projection(self, columns=None, *, min_rcond=1e-10):
        """Jointly whiten an ordered group, rejecting its full basis if singular."""
        if not np.isfinite(min_rcond) or not 0 < min_rcond <= 1:
            raise ValueError("Reciprocal condition threshold must be in (0, 1]")
        if columns is None:
            selected = np.arange(self.templates.shape[1])
        else:
            selected = np.asarray(columns)
            if (selected.ndim != 1 or selected.dtype.kind not in "iu"
                    or not len(selected) or np.any(selected < 0)
                    or np.any(selected >= self.templates.shape[1])
                    or len(np.unique(selected)) != len(selected)):
                raise ValueError("Expected distinct ordered template column indices")
        templates = self.templates[:, selected]
        gram = templates.T @ self.template_solution[:, selected]
        diagonal = np.diag(gram)
        if not np.isfinite(gram).all() or np.any(diagonal <= 0):
            raise DegenerateTemplateGram("Nonpositive joint template variance")
        scales = np.sqrt(diagonal)
        balanced = gram / scales[:, None] / scales[None, :]
        if np.max(np.abs(balanced-balanced.T)) > 1e-10:
            raise ValueError("Shared Gaussian solve produced an asymmetric template Gram")
        balanced = (balanced+balanced.T)/2
        spectrum = np.linalg.eigvalsh(balanced)
        rcond = float(spectrum[0] / spectrum[-1])
        if not rcond >= min_rcond:
            raise DegenerateTemplateGram(f"Template Gram reciprocal condition {rcond:.8g} < {min_rcond:.8g}")
        lower = scales[:, None] * cholesky(balanced, lower=True, check_finite=False)
        scores = solve_triangular(lower, templates.T @ self.observation_solution, lower=True, check_finite=False)
        return JointProjection(scores, lower, rcond)


def solve_shared(factor, observations, templates, *, raw_xyz_measure=False):
    """Share one forward whitening and one adjoint across all right-hand sides.

    Supply observations and ordered templates in the factor's stable XYZ chart.
    With raw_xyz_measure=True, report the normalized likelihood in raw XYZ
    measure while retaining the same coordinate representation for the actions.
    """
    if factor.tree.relative_covariance_error_bound != 0 or any(
        node["kind"] == "coupling" and (node["rho_max"] is None
                                       or node["retained_rank"] != node["available_rank"])
        for node in factor.tree.nodes
    ):
        raise ValueError("Shared Gaussian correction requires the frozen native full-rank factor")
    dimension = factor.tree.dimension
    observed = _columns(observations, dimension, "observation")
    columns = _columns(templates, dimension, "template")
    split = observed.shape[1]
    white = factor.whiten(np.concatenate((observed, columns), axis=1))
    precision = factor.whiten_adjoint(white)
    return SharedGaussian(
        templates=columns.copy(),
        observation_solution=precision[:, :split],
        template_solution=precision[:, split:],
        observation_white=white[:, :split],
        template_white=white[:, split:],
        gaussian_logpdf=factor.logpdf_from_whitened(white[:, :split], raw_xyz_measure=raw_xyz_measure),
    )
