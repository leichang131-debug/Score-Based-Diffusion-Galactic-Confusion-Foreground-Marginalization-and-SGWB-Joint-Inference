"""One-dimensional TDC II projected tails for independent binary phases.

A projection is the sum of independent A_s*cos(phi_s) terms and a zero-mean
Gaussian remainder. The Gaussian part is strictly positive and the total
variance is one. Evaluate the CDF using its characteristic function, with
a bound on frequency truncation and on the log-J0 expansion.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import exp1, j0, roots_legendre


N_LOG_TERMS = 16
SMALL_ARGUMENT = 0.5
# The first positive zero is about 2.4048. A lower bound suffices here.
FIRST_ZERO_LOWER_BOUND = 2.4


def _log_j0_coefficients():
    """Return coefficients of log J0(x) in y=x**2 using f'=(log f)' f."""
    series = np.empty(N_LOG_TERMS + 1)
    log_series = np.zeros_like(series)
    series[0] = 1
    for k in range(1, len(series)):
        series[k] = -series[k - 1] / (4*k*k)
        previous = np.arange(1, k)
        log_series[k] = series[k] - np.dot(
            previous * log_series[1:k], series[k-1:0:-1]
        ) / k
    return log_series[1:]


@lru_cache(maxsize=2)
def _nodes(order):
    return roots_legendre(order)


def _log_small(t, t_max, small):
    """Log product for factors positive on the entire quadrature interval."""
    if not len(small):
        return np.zeros_like(t), 0.
    squared = (small * t_max)**2
    coeff = _log_j0_coefficients()
    if np.any(coeff >= 0):
        raise ValueError("Unexpected sign of the log-J0 series")
    moments = np.empty_like(coeff)
    power = squared.copy()
    for k in range(len(moments)):
        moments[k] = power.sum()
        power *= squared
    normalized_t = (t/t_max)**2
    log_value = normalized_t * np.polynomial.polynomial.polyval(normalized_t, coeff*moments)
    # The real-zero product gives -log J0(x)=sum_j sum_{k>=1}
    # (x/j_{0,j})**(2*k)/k. Its k=1 coefficient equals x**2/4.
    # Bound the tail after N terms geometrically by j_{0,1}>2.4.
    ratio = (SMALL_ARGUMENT/FIRST_ZERO_LOWER_BOUND)**2
    remainder_at_cutoff = moments[0] * ratio**N_LOG_TERMS / (
        4 * (N_LOG_TERMS + 1) * (1-ratio)
    )
    # Integrating the error over dt/t, and using |sin(tx)|<=1, introduces
    # a factor 1/(2*(N+1)). The first omitted term scales as t**(2*(N+1)).
    cdf_bound = remainder_at_cutoff / (np.pi * (N_LOG_TERMS + 1))
    return log_value, float(cdf_bound)


def _physical_axis(amplitude, variance, order, exponent):
    cutoff = np.sqrt(2 * exponent / variance)
    nodes, weights = _nodes(order)
    t = (nodes + 1) * (cutoff / 2)
    small = amplitude * cutoff <= SMALL_ARGUMENT
    log_small, series_bound = _log_small(t, cutoff, amplitude[small])
    direct = amplitude[~small]
    product = np.exp(log_small - variance * t*t / 2)
    # Batches bound the memory for many above-threshold amplitudes. J0 can
    # become negative, so multiply its signed values directly.
    for start in range(0, len(direct), 4096):
        factor = j0(direct[start:start+4096, None] * t[None, :])
        product *= np.prod(factor, axis=0)
    integral_weights = (cutoff / np.pi) * weights * product / t

    def absolute_cdf(x):
        return float(np.dot(integral_weights, np.sin(t*x)))

    tails = np.array([
        brentq(lambda x: absolute_cdf(x)-prob, 0., 12., xtol=1e-12)
        for prob in (0.95, 0.99)
    ] + [1 - absolute_cdf(3.)])
    if not 0 < tails[0] < tails[1] or not 0 < tails[2] < 1:
        raise ValueError("Malformed projected tails")
    truncation_bound = float(exp1(exponent) / np.pi)
    return tails, int(np.count_nonzero(~small)), truncation_bound, series_bound


def physical_tails(amplitudes):
    """Return folded q95/q99 and P(|X|>3) and an independent grid refinement.

    Parameters
    ----------
    amplitudes : (sources, directions) array
        Nonnegative projected phase amplitudes sqrt(a_s**2+b_s**2), in
        common white coordinates. The total variance along each axis is 1.
        1 - sum_s amplitudes**2/2 must be strictly positive.

    Returns
    -------
    dict
        'values' and 'coarse' have shape (directions, 3), and the same applies
        to their absolute difference 'refinement_abs'. Integration uses 192
        and 96 Gauss-Legendre nodes, with Gaussian cutoff exponents of 44 and
        32, respectively. 'direct_sources', 'gaussian_variance',
        'truncation_bound' and 'taylor_cdf_bound' have shape (directions,).
        The last two bounds are for fine integration and apply to absolute
        CDF error before root finding. The corresponding coarse bounds are
        'coarse_truncation_bound' and 'coarse_taylor_cdf_bound'. Neither bound
        includes Gauss-Legendre discretization. Use the distinct grids for
        a separate numerical refinement check.
    """
    a = np.asarray(amplitudes, dtype=float)
    if a.ndim != 2 or not a.shape[1] or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected finite nonnegative projected amplitudes")
    variance = 1 - np.einsum("sd,sd->d", a, a) / 2
    if not np.all(variance > 0):
        raise ValueError("Projected Gaussian residual variance must be positive")
    coarse, fine = [], []
    for column, var in zip(a.T, variance, strict=True):
        coarse.append(_physical_axis(column, var, 96, 32.))
        fine.append(_physical_axis(column, var, 192, 44.))
    values0, direct0, trunc0, exp0 = zip(*coarse, strict=True)
    values, direct, trunc, exp = zip(*fine, strict=True)
    return dict(
        values=np.stack(values), coarse=np.stack(values0),
        refinement_abs=np.abs(np.stack(values) - np.stack(values0)),
        direct_sources=np.array(direct), gaussian_variance=variance,
        truncation_bound=np.array(trunc), taylor_cdf_bound=np.array(exp),
        coarse_direct_sources=np.array(direct0),
        coarse_truncation_bound=np.array(trunc0), coarse_taylor_cdf_bound=np.array(exp0),
    )
