"""Original full-XYZ Gaussian likelihood with shared response tables."""

import numpy as np


def spectrum_components(frequency, theta, xp=np):
    """DWD, astrophysical and sound-wave energy densities in upstream order."""
    _, _, a1, alpha1, a2, alpha2, ast, epsilon, omega0, log_fp = theta
    x_gb = frequency / 0.016
    x_sw = frequency / (10.0**log_fp)
    return xp.stack((
        10.0**a1 * x_gb**alpha1 / (1 + 10.0**a2 * x_gb**alpha2),
        10.0**ast * (frequency / 0.001)**epsilon,
        10.0**omega0 * x_sw**3 * (7 / (4 + 3 * x_sw**2))**3.5,
    ))


def covariance_xyz(frequency, theta, response, acc, oms, h0, xp=np):
    omega = spectrum_components(frequency, theta, xp).sum(axis=0)
    strain = 3 * h0**2 * omega / (4 * np.pi**2 * frequency**3)
    cov = (strain[..., None, None] * response
           + (theta[0] * 1e-15)**2 * acc + (theta[1] * 1e-12)**2 * oms)
    return (cov + cov.conj().swapaxes(-1, -2)) / 2


def make_gaussian_loglike(arrays, likelihood_factor, h0):
    """Build the ten-parameter likelihood for segment-independent XYZ tables.

    Observations are the left-conjugated, likelihood-scaled matrices produced
    by the shared preprocessing. Parameters use upstream code coordinates.
    """
    import jax
    import jax.numpy as jnp
    from jax.lax.linalg import triangular_solve

    jax.config.update("jax_enable_x64", True)
    f = np.asarray(arrays["frequency"], dtype=np.float64)
    obs = np.asarray(arrays["data/obs_csd_star"], dtype=np.complex128)
    matrix_shape = (len(f), 3, 3)
    tables = tuple(np.asarray(arrays[f"tables/{key}"], dtype=np.complex128)
                   for key in ("response", "acc_transfer", "oms_transfer"))
    if (f.ndim != 1 or not len(f) or not np.isfinite(f).all() or np.any(f <= 0)
            or obs.ndim != 4 or obs.shape[1:] != matrix_shape or not len(obs)
            or not np.isfinite(obs).all()
            or any(table.shape != matrix_shape or not np.isfinite(table).all() for table in tables)):
        raise ValueError("Expected full-XYZ observations and shared 3×3 response tables")
    if not np.isfinite(likelihood_factor) or likelihood_factor <= 0:
        raise ValueError("The likelihood factor must be finite and positive")
    if not np.isfinite(h0) or h0 <= 0:
        raise ValueError("Hubble constant must be finite and positive")

    f, observations = jnp.asarray(f), jnp.asarray(obs)
    response, acc, oms = map(jnp.asarray, tables)
    summed_obs = observations.sum(axis=0)
    constant = 3 * np.log(np.pi * likelihood_factor)
    n_segments = len(obs)

    @jax.jit
    def evaluate(theta):
        cov = covariance_xyz(f, theta, response, acc, oms, h0, jnp)
        scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
        factor = jnp.linalg.cholesky(cov / scale[:, None, None])
        diagonal = jnp.real(jnp.diagonal(factor, axis1=-2, axis2=-1))
        logdet = 3 * jnp.log(scale) + 2 * jnp.log(diagonal).sum(axis=-1)
        # tr(C^-1 O) = tr(L^-1 O L^-H) / scale.
        whitened = triangular_solve(factor, summed_obs / scale[:, None, None],
                                    left_side=True, lower=True)
        whitened = triangular_solve(factor, whitened, left_side=False, lower=True,
                                    transpose_a=True, conjugate_a=True)
        quadratic = jnp.real(jnp.trace(whitened, axis1=-2, axis2=-1)).sum()
        value = -n_segments * (constant + logdet).sum() - quadratic / likelihood_factor
        return jnp.where(jnp.isfinite(value), value, -jnp.inf)

    def checked(theta):
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (10,):
            raise ValueError("Expected one vector of ten upstream parameters")
        if not np.isfinite(theta).all() or np.any(theta[:2] < 0):
            return -np.inf
        return evaluate(theta)

    return checked
