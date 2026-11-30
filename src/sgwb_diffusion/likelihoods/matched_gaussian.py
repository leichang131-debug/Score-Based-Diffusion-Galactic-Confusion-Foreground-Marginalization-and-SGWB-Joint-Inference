"""Day-by-frequency proper-complex XYZ likelihood for a matched DWD cohort."""

from typing import Callable, NamedTuple

import numpy as np

from .gaussian import spectrum_components


class MatchedGaussian(NamedTuple):
    loglike: Callable
    covariance: Callable


def make_matched_gaussian(arrays, likelihood_factor, h0, *, band_csd_fft,
                          band_intervals_hz, catalogue_power, reference_frequency,
                          quadrature_order=64):
    """Build the ten-parameter likelihood and its covariance evaluator.

    Observations and unweighted band CSDs both use the left-conjugated FFT
    convention. The latter are divided by the FFT factor once to give model
    covariance units. Catalogue powers are the P1.5 full-band calibration
    denominators, in the same order as the populated cache bands.
    """
    import jax
    import jax.numpy as jnp
    from jax.lax.linalg import triangular_solve

    jax.config.update("jax_enable_x64", True)
    f = np.asarray(arrays["frequency"], dtype=np.float64)
    obs = np.asarray(arrays["data/obs_csd_star"], dtype=np.complex128)
    tables = tuple(np.asarray(arrays[f"tables/{name}"], dtype=np.complex128)
                   for name in ("response", "acc_transfer", "oms_transfer"))
    q = np.asarray(band_csd_fft, dtype=np.complex128)
    intervals = np.asarray(band_intervals_hz, dtype=np.float64)
    power = np.asarray(catalogue_power, dtype=np.float64)

    if (f.ndim != 1 or not len(f) or np.any(f <= 0) or np.any(np.diff(f) <= 0)
            or obs.ndim != 4 or obs.shape[1:] != (len(f), 3, 3) or not len(obs)
            or any(table.shape != obs.shape[1:] for table in tables)
            or q.ndim != 5 or q.shape[1:] != obs.shape or not len(q)):
        raise ValueError("Expected ordered frequency grid and matched XYZ block shapes")
    if (intervals.shape != (len(q), 2) or power.shape != (len(q),)
            or np.any(intervals <= 0) or np.any(intervals[:, 1] <= intervals[:, 0])
            or np.any(intervals[1:, 0] < intervals[:-1, 1]) or np.any(power <= 0)):
        raise ValueError("Invalid populated source bands or catalogue powers")
    if (not all(np.isfinite(x).all() for x in (f, obs, *tables, q, intervals, power))
            or not all(np.isfinite(x) and x > 0 for x in (likelihood_factor, h0, reference_frequency))
            or not isinstance(quadrature_order, int) or quadrature_order < 1):
        raise ValueError("Expected finite inputs and positive normalization constants")
    for matrix in (obs, *tables, q):
        scale = np.max(np.abs(matrix), axis=(-1, -2), keepdims=True)
        if np.any(np.abs(matrix - matrix.conj().swapaxes(-1, -2)) > 1e-12 * scale):
            raise ValueError("Expected Hermitian left-conjugated XYZ matrices")

    # Same log-frequency Gauss-Legendre rule as physics.foreground.target_band_power.
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    edges = np.log(intervals)
    half_width = (edges[:, 1] - edges[:, 0]) / 2
    log_f = edges[:, :1] + half_width[:, None] * (1 + nodes)
    log_x = jnp.asarray(log_f - np.log(reference_frequency))
    band_kernel = jnp.asarray(
        (3 * h0**2 / (4 * np.pi**2)) * np.exp(-2 * log_f) * weights * (half_width / power)[:, None]
    )
    model_q = jnp.asarray(q / likelihood_factor)
    f = jnp.asarray(f)
    observations = jnp.asarray(obs / likelihood_factor)
    response, acc, oms = map(jnp.asarray, tables)
    conversion = 3 * h0**2 / (4 * np.pi**2 * f**3)
    constant = 3 * np.log(np.pi * likelihood_factor)

    @jax.jit
    def covariance(theta):
        a1, alpha1, a2, alpha2 = theta[2:6]
        log_omega = (np.log(10) * a1 + alpha1 * log_x
                     - jnp.logaddexp(0, np.log(10) * a2 + alpha2 * log_x))
        power_ratio = jnp.sum(jnp.exp(log_omega) * band_kernel, axis=-1)
        galactic = jnp.einsum("b,bdfij->dfij", power_ratio, model_q)
        astro_sw = spectrum_components(f, theta, jnp)[1:].sum(axis=0)
        shared = ((conversion * astro_sw)[..., None, None] * response
                  + (theta[0] * 1e-15)**2 * acc + (theta[1] * 1e-12)**2 * oms)
        cov = galactic + shared
        return (cov + cov.conj().swapaxes(-1, -2)) / 2

    @jax.jit
    def evaluate(theta):
        cov = covariance(theta)
        scale = jnp.max(jnp.abs(cov), axis=(-1, -2))
        scaled = scale[..., None, None]
        chol = jnp.linalg.cholesky(cov / scaled)
        diag = jnp.real(jnp.diagonal(chol, axis1=-2, axis2=-1))
        logdet = 3 * jnp.log(scale) + 2 * jnp.log(diag).sum(axis=-1)
        whitened = triangular_solve(chol, observations / scaled, left_side=True, lower=True)
        whitened = triangular_solve(chol, whitened, left_side=False, lower=True,
                                    transpose_a=True, conjugate_a=True)
        quadratic = jnp.real(jnp.trace(whitened, axis1=-2, axis2=-1))
        value = -(constant + logdet + quadratic).sum()
        valid = jnp.all(diag > 0) & jnp.isfinite(value)
        return jnp.where(valid, value, -jnp.inf)

    def loglike(theta):
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (10,):
            raise ValueError("Expected one vector of ten upstream parameters")
        if not np.isfinite(theta).all() or np.any(theta[:2] < 0):
            return -np.inf
        return evaluate(theta)

    return MatchedGaussian(loglike=loglike, covariance=covariance)
