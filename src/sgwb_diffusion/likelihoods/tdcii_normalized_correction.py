"""Positive likelihood ratios against the same full Gaussian reference."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp


def _log_weights(weights, expected_count):
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (expected_count,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or abs(weights.sum() - 1) > 1e-14
    ):
        raise ValueError("Expected nonnegative mixture weights summing to one")
    logs = np.full(weights.shape, -np.inf)
    np.log(weights, out=logs, where=weights > 0)
    return logs


def moment_matched_gaussian_mixture_log_ratio(projected, weights, means, covariance):
    """Evaluate a shared-covariance mixture with zero mean and identity covariance.

    The caller supplies jointly whitened coordinates as columns. A full
    within-block covariance permits higher-order dependence between coordinates.
    """
    projected = np.asarray(projected, dtype=float)
    weights = np.asarray(weights, dtype=float)
    means = np.asarray(means, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if projected.ndim != 2 or means.ndim != 2 or not projected.shape[0]:
        raise ValueError("Expected projection columns and component means as rows")
    dimension = projected.shape[0]
    log_weights = _log_weights(weights, len(means))
    if (
        means.shape[1] != dimension
        or covariance.shape != (dimension, dimension)
        or not np.isfinite(projected).all()
        or not np.isfinite(means).all()
        or not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-14)
    ):
        raise ValueError("Invalid projected coordinates, means or covariance")
    weighted_means = means * weights[:, None]
    if (
        np.max(np.abs(weighted_means.sum(axis=0))) > 1e-12
        or np.max(np.abs(covariance + means.T @ weighted_means - np.eye(dimension))) > 1e-12
    ):
        raise ValueError("Projected density must preserve zero mean and identity covariance")
    lower = np.linalg.cholesky(covariance)
    log_normalizer = np.log(np.diag(lower)).sum()
    baseline = 0.5 * np.sum(projected**2, axis=0)
    terms = []
    for offset, weight in zip(means, log_weights):
        white = solve_triangular(lower, projected - offset[:, None], lower=True)
        terms.append(weight - log_normalizer - 0.5 * np.sum(white**2, axis=0) + baseline)
    return logsumexp(terms, axis=0)


def mix_gaussian_log_ratios(group_log_ratios, weights, strength):
    """Mix normalized group ratios and the original Gaussian in log space."""
    ratios = np.asarray(group_log_ratios, dtype=float)
    if ratios.ndim < 1 or not np.isfinite(ratios).all():
        raise ValueError("Expected finite log likelihood ratios by group")
    log_weights = _log_weights(weights, len(ratios))
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Correction strength must lie between zero and one")
    if strength == 0:
        return np.zeros(ratios.shape[1:])
    weights_view = (len(ratios),) + (1,) * (ratios.ndim - 1)
    log_alternative = logsumexp(ratios + log_weights.reshape(weights_view), axis=0)
    if strength == 1:
        return log_alternative
    return np.logaddexp(np.log1p(-strength), np.log(strength) + log_alternative)


@dataclass(frozen=True)
class PhaseIntegration:
    log_ratio: np.ndarray
    log_absolute_integral_error_bound: np.ndarray
    log_density_error_bound: np.ndarray
    nodes_per_source: int


def unit_phase_grid(source_count, nodes_per_source):
    """Pack each source phase as cosine followed by sine, on a tensor grid."""
    if source_count not in (1, 2) or not isinstance(nodes_per_source, (int, np.integer)):
        raise ValueError("Explicit phase quadrature supports one or two sources")
    if nodes_per_source < 3:
        raise ValueError("At least three nodes are needed for exact phase moments")
    phase = 2 * np.pi * np.arange(nodes_per_source) / nodes_per_source
    pairs = np.column_stack((np.cos(phase), np.sin(phase)))
    return np.asarray(list(product(pairs, repeat=source_count))).reshape(-1, 2 * source_count)


def integrate_random_phase_log_ratio(projections, gram, *, nodes_per_source=64, strip=0.5):
    """Integrate independent uniform phases using their full precision Gram.

    Both the exact and discrete positive integrals are at least exp(-tr(G)/4).
    On the complex strip of width a, the analytic integrand is bounded by
    exp(||m|| sqrt(r cosh(2a)) + ||G|| r cosh(2a)/2), for r sources.
    Fourier aliasing gives the periodic trapezoid bound 2 M / (exp(a N) - 1)
    per axis. Telescoping the real-axis averages gives r times that bound.
    The reported analytic bounds exclude floating-point error.
    """
    projections = np.asarray(projections, dtype=float)
    gram = np.asarray(gram, dtype=float)
    if (
        projections.ndim != 2
        or projections.shape[0] not in (2, 4)
        or gram.shape != (projections.shape[0], projections.shape[0])
        or not np.isfinite(projections).all()
        or not np.isfinite(gram).all()
        or not np.allclose(gram, gram.T, rtol=0, atol=1e-12)
        or np.linalg.eigvalsh(gram)[0] < -1e-12
    ):
        raise ValueError("Expected phase projections and the joint positive-semidefinite Gram")
    if not np.isfinite(strip) or strip <= 0:
        raise ValueError("Expected a finite positive strip width")
    source_count = len(gram) // 2
    phase = unit_phase_grid(source_count, nodes_per_source)
    exponent = phase @ projections - 0.5 * np.sum((phase @ gram) * phase, axis=1)[:, None]
    log_ratio = logsumexp(exponent, axis=0) - np.log(len(phase))
    norm_square = source_count * np.cosh(2 * strip)
    log_supremum = np.linalg.norm(projections, axis=0) * np.sqrt(norm_square)
    log_supremum += 0.5 * np.linalg.norm(gram, ord=2) * norm_square
    alias_rate = strip * nodes_per_source
    log_denom = alias_rate + np.log(-np.expm1(-alias_rate))
    log_absolute_bound = np.log(2 * source_count) + log_supremum - log_denom
    log_density_bound = np.exp(log_absolute_bound + np.trace(gram) / 4)
    return PhaseIntegration(log_ratio, log_absolute_bound, log_density_bound, nodes_per_source)
