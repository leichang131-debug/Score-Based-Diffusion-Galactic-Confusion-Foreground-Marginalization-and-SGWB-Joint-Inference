"""Normalized finite-window real Gaussian likelihoods on registered TDC II probes."""

from hashlib import file_digest

import numpy as np

from ..data.tdcii_p3_matrix import load_experiment, log_uniform_prior
from ..physics.tdcii_finite_window import complex_to_real, stationary_real_covariance
from .gaussian import spectrum_components
from .matched_gaussian import MatchedGaussian


MODES = ("local_psd_diagonal", "finite_window_diagonal_blocks", "finite_window_correlated")


def packed_probes(fft, positions):
    flat = fft[:, positions, :].reshape(-1)
    return np.concatenate((flat.real, flat.imag))


def load_tdcii_correlated(matrix, fixture, cache, experiment_id, selection="primary_interior_pair"):
    """Return registered inputs and same-coordinate evaluators in raw FFT units."""
    import jax
    import jax.numpy as jnp

    registered = load_experiment(matrix, fixture, experiment_id, selection)
    if registered["experiment"]["likelihood"] != "A-correlated":
        raise ValueError("Expected E5 or E6")
    case, bounds = registered["case"], registered["prior_bounds_code"]
    with open(fixture, "rb") as handle:
        fixture_hash = file_digest(handle, "sha256").hexdigest()
    with np.load(cache, allow_pickle=False) as data:
        saved = dict(data)
    positions = saved["probe_positions"]
    with np.load(fixture, allow_pickle=False) as data:
        if (saved["fixture_sha256"].item() != fixture_hash
                or not np.array_equal(positions, data["probe_bin_positions"])
                or not np.array_equal(saved["day_start_tcb_s"], case["time_tcb_s"][:, 0])
                or not np.array_equal(saved["frequency_hz"], case["frequency"][positions])
                or saved["hubble_si"].item() != data["hubble_si"].item()):
            raise ValueError("Cache does not match the registered probe coordinates")
    y = packed_probes(case["data/fft_xyz"], positions)
    size = len(y)
    f = saved["stationary_frequency_hz"]
    transfer = saved["transfer"]
    n, dt = saved["length"].item(), saved["cadence_s"].item()
    if (len(f) != n//2-1 or transfer.shape != (size//3, len(f))
            or saved["summed_response"].shape != (len(f), 3, 3)
            or any(saved[key].shape != (size, size) for key in ("acc_real_for_code_unit", "oms_real_for_code_unit"))
            or not all(np.isfinite(v).all() for v in saved.values() if v.dtype.kind in "fciu")):
        raise ValueError("Invalid finite-window cache")
    band_index = saved["populated_band_indices"]
    gal = complex_to_real(saved["galactic_left"], saved["galactic_pseudo"])
    if gal.shape != (len(band_index), size, size):
        raise ValueError("Invalid Galactic moment cache shape")
    edges = np.log(saved["band_edges_hz"])
    nodes, weights = np.polynomial.legendre.leggauss(saved["quadrature_order"].item())
    lo, hi = edges[band_index], edges[band_index + 1]
    half = (hi-lo)/2
    logf = lo[:, None] + half[:, None] * (1 + nodes)
    logx = logf - np.log(saved["reference_frequency_hz"].item())
    h0 = saved["hubble_si"].item()
    constant = 3*h0**2/(4*np.pi**2)
    kernel = constant * np.exp(-2*logf) * weights * (half/saved["uncut_catalogue_power"])[:, None]

    jax.config.update("jax_enable_x64", True)
    gal, f, transfer, y = map(jnp.asarray, (gal, f, transfer, y))
    acc = jnp.asarray(saved["acc_real_for_code_unit"])
    oms = jnp.asarray(saved["oms_real_for_code_unit"])
    response = jnp.asarray(saved["summed_response"] * (constant / saved["stationary_frequency_hz"]**3)[:, None, None])
    local_f = case["frequency"][positions]
    local_tables = [case[f"tables/{key}"][positions] for key in ("response", "acc_transfer", "oms_transfer")]
    local_signal = jnp.asarray(local_tables[0] * (constant / local_f**3)[:, None, None])
    local_acc, local_oms = jnp.asarray(local_tables[1]*1e-30), jnp.asarray(local_tables[2]*1e-24)
    local_f = jnp.asarray(local_f)
    q = case["fft_psd_factor"]
    nb, days = len(positions), len(case["time_tcb_s"])
    group = np.tile(np.repeat(np.arange(nb*days), 3), 2)
    block_mask = jnp.asarray(group[:, None] == group)
    local_complex_mask = jnp.asarray(group[:size//2, None] == group[None, :size//2])
    local_matrix_index = (jnp.asarray(group[:size//2] % nb), jnp.asarray(np.arange(size//2) % 3))

    def galaxy(theta):
        a1, alpha1, a2, alpha2 = theta[2:6]
        logomega = np.log(10)*a1 + alpha1*logx - jnp.logaddexp(0, np.log(10)*a2 + alpha2*logx)
        ratios = jnp.sum(jnp.exp(logomega)*kernel, axis=1)
        return jnp.einsum("b,bij->ij", ratios, gal)

    def common_local(theta):
        omega = spectrum_components(local_f, theta, jnp)[1:].sum(axis=0)
        block = q * (local_signal * omega[:, None, None] + theta[0]**2*local_acc + theta[1]**2*local_oms)
        idx, chan = local_matrix_index
        col = jnp.where(local_complex_mask, block[idx[:, None], chan[:, None], chan[None, :]].conj(), 0)
        return jnp.block([[col.real, -col.imag], [col.imag, col.real]]) / 2

    def common_finite(theta):
        omega = spectrum_components(f, theta, jnp)[1:].sum(axis=0)
        gw = stationary_real_covariance(transfer, response*omega[:, None, None], n, dt, jnp)
        return gw + theta[0]**2*acc + theta[1]**2*oms

    def evaluator(mode):
        @jax.jit
        def covariance(theta):
            if mode == MODES[0]:
                result = common_local(theta) + jnp.where(block_mask, galaxy(theta), 0)
            else:
                result = common_finite(theta) + galaxy(theta)
                if mode == MODES[1]:
                    result = jnp.where(block_mask, result, 0)
            return (result + result.T)/2

        @jax.jit
        def evaluate(theta):
            cov = covariance(theta)
            scale = jnp.sqrt(jnp.diag(cov))
            chol = jnp.linalg.cholesky(cov / (scale[:, None]*scale))
            diagonal = jnp.diag(chol)
            solved = jax.scipy.linalg.solve_triangular(chol, y / scale, lower=True)
            loglike = -0.5*(size*np.log(2*np.pi) + 2*jnp.sum(jnp.log(diagonal) + jnp.log(scale))
                            + jnp.sum(solved**2))
            return jnp.where(jnp.isfinite(loglike), loglike, -jnp.inf)

        def loglike(theta):
            if not np.isfinite(log_uniform_prior(theta, bounds)):
                return -np.inf
            return evaluate(np.asarray(theta, dtype=float))

        def checked_covariance(theta):
            if not np.isfinite(log_uniform_prior(theta, bounds)):
                raise ValueError("Covariance evaluation outside the frozen TDC II parameter domain")
            return covariance(np.asarray(theta, dtype=float))

        return MatchedGaussian(loglike, checked_covariance)

    return registered, {mode: evaluator(mode) for mode in MODES}
