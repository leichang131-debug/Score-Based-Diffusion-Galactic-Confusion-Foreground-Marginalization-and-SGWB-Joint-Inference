"""Normalized finite-window real Gaussian likelihoods on registered TDC II probes."""

from hashlib import file_digest
from typing import Callable, NamedTuple

import numpy as np

from ..data.tdcii_p3_matrix import load_experiment, log_uniform_prior
from ..physics.tdcii_finite_window import complex_to_real, stationary_real_covariance
from .gaussian import spectrum_components
from .matched_gaussian import MatchedGaussian
from .tdcii_null_basis import (XYZ_BASIS, XYZ_BASIS_DETERMINANT, channel_congruence,
                             real_probe_congruence)


MODES = ("local_psd_diagonal", "finite_window_diagonal_blocks", "finite_window_correlated")


class CorrelatedGaussian(NamedTuple):
    loglike: Callable
    covariance: Callable
    conditioned_covariance: Callable


def packed_probes(fft, positions):
    flat = fft[:, positions, :].reshape(-1)
    return np.concatenate((flat.real, flat.imag))


def load_tdcii_correlated(matrix, fixture, cache, experiment_id, selection="primary_interior_pair",
                          *, expected_cache_sha256=None, include_conditioned=False, observation=None):
    """Return registered inputs and same-coordinate evaluators in raw FFT units."""
    import jax
    import jax.numpy as jnp

    registered = load_experiment(matrix, fixture, experiment_id, selection)
    if registered["experiment"]["likelihood"] != "A-correlated":
        raise ValueError("Expected E5 or E6")
    case, bounds = registered["case"], registered["prior_bounds_code"]
    with open(fixture, "rb") as handle:
        fixture_hash = file_digest(handle, "sha256").hexdigest()
    if expected_cache_sha256 is not None:
        with open(cache, "rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected_cache_sha256:
                raise ValueError("Finite-window cache SHA-256 mismatch")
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
    fft = case["data/fft_xyz"] if observation is None else np.asarray(observation)
    if fft.shape != case["data/fft_xyz"].shape or fft.dtype != np.complex128 or not np.isfinite(fft).all():
        raise ValueError("Observation does not match the finite-window FFT grid")
    y = packed_probes(fft, positions)
    size = len(y)
    f = saved["stationary_frequency_hz"]
    transfer = saved["transfer"]
    n, dt = saved["length"].item(), saved["cadence_s"].item()
    if (n != case["time_tcb_s"].size or dt != np.diff(case["time_tcb_s"][0, :2]).item()
            or not np.array_equal(f, np.fft.rfftfreq(n, dt)[1:-1]) or transfer.shape != (size//3, len(f))
            or saved["summed_response"].shape != (len(f), 3, 3)
            or any(saved[key].shape != (size, size) for key in ("acc_real_for_code_unit", "oms_real_for_code_unit"))
            or not all(np.isfinite(v).all() for v in saved.values() if v.dtype.kind in "fciu")):
        raise ValueError("Invalid finite-window cache")
    band_index = saved["populated_band_indices"]
    gal = complex_to_real(saved["galactic_left"], saved["galactic_pseudo"])
    if gal.shape != (len(band_index), size, size):
        raise ValueError("Invalid Galactic moment cache shape")
    edges_hz = saved["band_edges_hz"]
    power = saved["uncut_catalogue_power"]
    if (band_index.ndim != 1 or band_index.dtype.kind not in "iu" or not len(band_index)
            or edges_hz.ndim != 1 or np.any(edges_hz <= 0) or np.any(np.diff(edges_hz) <= 0)
            or np.any((band_index < 0) | (band_index >= len(edges_hz)-1))
            or np.any(np.diff(band_index) <= 0) or power.shape != band_index.shape or np.any(power <= 0)):
        raise ValueError("Invalid finite-window carrier calibration")
    edges = np.log(edges_hz)
    nodes, weights = np.polynomial.legendre.leggauss(saved["quadrature_order"].item())
    lo, hi = edges[band_index], edges[band_index + 1]
    half = (hi-lo)/2
    logf = lo[:, None] + half[:, None] * (1 + nodes)
    logx = logf - np.log(saved["reference_frequency_hz"].item())
    h0 = saved["hubble_si"].item()
    constant = 3*h0**2/(4*np.pi**2)
    kernel = constant * np.exp(-2*logf) * weights * (half/saved["uncut_catalogue_power"])[:, None]

    jax.config.update("jax_enable_x64", True)
    y_solve = jnp.asarray((y.reshape(-1, 3) @ XYZ_BASIS.T).ravel())
    log_jacobian = (size//3)*np.log(XYZ_BASIS_DETERMINANT)
    local_f = case["frequency"][positions]
    local_tables = [case[f"tables/{key}"][positions] for key in ("response", "acc_transfer", "oms_transfer")]
    full_signal = saved["summed_response"]
    full_scale = (constant / f**3)[:, None, None]
    local_scale = (constant / local_f**3)[:, None, None]

    def prepare_basis(conditioned):
        # Transform before any parameter-dependent weighted sums. The XYZ
        # common channel is almost null for low instrumental amplitudes.
        if conditioned:
            components = (complex_to_real(real_probe_congruence(saved["galactic_left"]),
                                          real_probe_congruence(saved["galactic_pseudo"])),
                          real_probe_congruence(saved["acc_real_for_code_unit"]),
                          real_probe_congruence(saved["oms_real_for_code_unit"]),
                          channel_congruence(full_signal)*full_scale,
                          *(channel_congruence(table)*scale for table, scale in
                            zip(local_tables, (local_scale, 1e-30, 1e-24))))
        else:
            components = (gal, saved["acc_real_for_code_unit"], saved["oms_real_for_code_unit"],
                          full_signal*full_scale, local_tables[0]*local_scale,
                          local_tables[1]*1e-30, local_tables[2]*1e-24)
        return tuple(map(jnp.asarray, components))

    xyz_basis, solve_basis = prepare_basis(False), prepare_basis(True)
    f, transfer, local_f = map(jnp.asarray, (f, transfer, local_f))
    q = case["fft_psd_factor"]
    nb, days = len(positions), len(case["time_tcb_s"])
    group = np.tile(np.repeat(np.arange(nb*days), 3), 2)
    block_mask = jnp.asarray(group[:, None] == group)
    local_complex_mask = jnp.asarray(group[:size//2, None] == group[None, :size//2])
    local_matrix_index = (jnp.asarray(group[:size//2] % nb), jnp.asarray(np.arange(size//2) % 3))

    def galaxy(theta, gal):
        a1, alpha1, a2, alpha2 = theta[2:6]
        logomega = np.log(10)*a1 + alpha1*logx - jnp.logaddexp(0, np.log(10)*a2 + alpha2*logx)
        ratios = jnp.sum(jnp.exp(logomega)*kernel, axis=1)
        return jnp.einsum("b,bij->ij", ratios, gal)

    def common_local(theta, local_signal, local_acc, local_oms):
        omega = spectrum_components(local_f, theta, jnp)[1:].sum(axis=0)
        block = q * (local_signal * omega[:, None, None] + theta[0]**2*local_acc + theta[1]**2*local_oms)
        idx, chan = local_matrix_index
        col = jnp.where(local_complex_mask, block[idx[:, None], chan[:, None], chan[None, :]].conj(), 0)
        return jnp.block([[col.real, -col.imag], [col.imag, col.real]]) / 2

    def common_finite(theta, response, acc, oms):
        omega = spectrum_components(f, theta, jnp)[1:].sum(axis=0)
        gw = stationary_real_covariance(transfer, response*omega[:, None, None], n, dt, jnp)
        return gw + theta[0]**2*acc + theta[1]**2*oms

    def evaluator(mode):
        def assemble(theta, basis):
            gal, acc, oms, response, local_signal, local_acc, local_oms = basis
            foreground = galaxy(theta, gal)
            if mode == MODES[0]:
                result = common_local(theta, local_signal, local_acc, local_oms) + jnp.where(block_mask, foreground, 0)
            else:
                result = common_finite(theta, response, acc, oms) + foreground
                if mode == MODES[1]:
                    result = jnp.where(block_mask, result, 0)
            return (result + result.T)/2

        covariance = jax.jit(lambda theta: assemble(theta, xyz_basis))
        conditioned_covariance = jax.jit(lambda theta: assemble(theta, solve_basis))

        @jax.jit
        def evaluate(theta):
            cov = conditioned_covariance(theta)
            scale = jnp.sqrt(jnp.diag(cov))
            chol = jnp.linalg.cholesky(cov / (scale[:, None]*scale))
            diagonal = jnp.diag(chol)
            solved = jax.scipy.linalg.solve_triangular(chol, y_solve / scale, lower=True)
            loglike = -0.5*(size*np.log(2*np.pi) + 2*jnp.sum(jnp.log(diagonal) + jnp.log(scale))
                            + jnp.sum(solved**2)) + log_jacobian
            return jnp.where(jnp.isfinite(loglike), loglike, -jnp.inf)

        def loglike(theta):
            if not np.isfinite(log_uniform_prior(theta, bounds)):
                return -np.inf
            return evaluate(np.asarray(theta, dtype=float))

        def checked_covariance(theta):
            if not np.isfinite(log_uniform_prior(theta, bounds)):
                raise ValueError("Covariance evaluation outside the frozen TDC II parameter domain")
            return covariance(np.asarray(theta, dtype=float))

        def checked_conditioned(theta):
            if not np.isfinite(log_uniform_prior(theta, bounds)):
                raise ValueError("Conditioned covariance outside the frozen TDC II parameter domain")
            return conditioned_covariance(np.asarray(theta, dtype=float))

        if include_conditioned:
            return CorrelatedGaussian(loglike, checked_covariance, checked_conditioned)
        return MatchedGaussian(loglike, checked_covariance)

    return registered, {mode: evaluator(mode) for mode in MODES}
