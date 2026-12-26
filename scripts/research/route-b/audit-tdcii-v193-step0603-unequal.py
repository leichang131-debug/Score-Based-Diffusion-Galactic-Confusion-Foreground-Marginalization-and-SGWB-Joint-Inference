#!/usr/bin/env python3
"""Check the nonperiodic unequal-arm OMS response without sharing a midpoint law."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.fft import irfft, rfft
from scipy.linalg import cholesky, cho_solve, toeplitz

from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
from sgwb_diffusion.likelihoods.tdcii_stationary_operator import (
    ObservationOperator,
    PeriodicStationaryCovariance,
    one_sided_multiplier,
)
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_oms import LINKS, OMSLinkTDI
from sgwb_diffusion.physics.tdcii_oms_response import OMSResponseOperator
from sgwb_diffusion.physics.tdcii_pn import toeplitz_spectrum

from Triangle.Noise import InstrumentalPSDs
from Triangle.Orbit import Orbit


P62 = Path("scripts/research/route-b/verify-tdcii-p6-oms.py")
PROTOCOL = Path("configs/research/route-b/v193-step0603/protocol.json")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def error(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def symmetry_inner(x, ax, y, ay):
    denominator = np.linalg.norm(x)*np.linalg.norm(ay) + np.linalg.norm(y)*np.linalg.norm(ax)
    return float(abs(np.vdot(x, ay) - np.vdot(ax, y)) / denominator)


def time_reference_rows(driver, starts, nfft, bins):
    """Use the old projection-row path as the independent OMS covariance reference."""
    t = np.arange(nfft)
    taper = np.hanning(nfft)
    rows = np.zeros((len(starts)*len(bins), len(driver.time_tcb_s)), dtype=complex)
    tone = np.exp(-2j * np.pi * bins[:, None] * t / nfft)*taper
    for day, start in enumerate(starts):
        rows[day*len(bins):(day+1)*len(bins), start:start+nfft] = tone-tone.mean(axis=-1, keepdims=True)
    ref = runpy.run_path(str(P62))["projection_rows"](driver, rows)
    stable = np.einsum("ij,ajln->ailn", XYZ_BASIS, ref)
    packed = np.concatenate((stable.real, -stable.imag), axis=1)
    return packed.reshape(len(starts)*len(bins)*6, len(LINKS), len(driver.time_tcb_s))


def check(protocol, output):
    cfg = json.loads(protocol.read_text())
    spec = cfg["verification_matrix"]["time_varying"]
    raw = spec["raw_samples_per_day"]
    days = spec["days"]
    length = days * raw
    dt = spec["cadence_s"]
    crop = spec["crop_each_side"]
    nfft = raw - 2*crop
    starts = np.arange(days)*raw + crop
    bins = np.array(spec["fft_bins"])
    obs = ObservationOperator(length, nfft, starts, bins)
    times = spec["raw_start_tcb_s"] + dt*np.arange(length)
    orbit_path = Path("external/triangle-simulator/OrbitData/MicroSateOrbitEclipticTCB")
    orbit = Orbit(str(orbit_path), tstart=0, pn_order=2)
    driver = OMSLinkTDI.from_orbit(orbit, times, dt)
    start = perf_counter()
    response = OMSResponseOperator(driver)
    setup_time = perf_counter()-start

    rng = np.random.default_rng(np.random.SeedSequence([
        cfg["development_rng"]["root"], cfg["development_rng"]["roles"]["unequal_arm"]]))
    nobs = days * len(bins) * 6
    link_probes = np.stack([rng.standard_normal((length, len(LINKS))) for _ in range(2)])
    link_probes[1, 2:-2] = 0
    rng_y = rng.standard_normal((5, nobs))
    edge_pick = np.eye(nobs)[[0, nobs-1]]
    near_null = np.zeros(nobs)
    near_null[2::6] = 1
    probes = np.concatenate((rng_y, edge_pick, near_null[None]))
    direct = []
    transpose = []
    response_check = []
    for links in link_probes:
        original = driver.project(dict(zip(LINKS, links.T, strict=True)))
        actual = response.forward(links)
        direct.append(original)
        response_check.append(error(actual, original))
        projection = obs.forward(actual)
        for y in probes:
            adj = response.adjoint(obs.adjoint(y))
            scale = np.linalg.norm(projection)*np.linalg.norm(y) + np.linalg.norm(links)*np.linalg.norm(adj)
            transpose.append(float(abs(np.vdot(projection, y)-np.vdot(links, adj))/scale))

    freq = np.fft.rfftfreq(length, dt)
    calibrated = InstrumentalPSDs().PSD_RO(freq[1:-1], sro=cfg["physical_theta"][1]*1e-12)
    psd = np.pad(calibrated, (1, 1))
    # Independent explicit positive-frequency cosine sum for the base link kernel.
    lag_index = np.arange(length)
    base = np.cos(2*np.pi*lag_index[:, None]*(np.arange(1, length//2)[None, :])/length) @ calibrated / (length*dt)
    amp = np.exp(spec["oms_sigma"]**2*np.expm1(-lag_index*dt/spec["oms_tau_s"]))
    lags = base * amp
    predicted, n_pad = toeplitz_spectrum(irfft(psd, n=length)/(2*dt)*amp)
    kernel = toeplitz(lags)
    ref = time_reference_rows(driver, starts, nfft, bins)
    expected_projection = ref.reshape(nobs, -1) @ link_probes[0].T.ravel()
    reference_row_error = error(expected_projection, obs.forward(direct[0]))
    expected = sum((channel @ kernel) @ channel.T for channel in ref.transpose(1, 0, 2))

    def action(y, modulated=True):
        pull = response.adjoint(obs.adjoint(y))
        if modulated:
            correlated = irfft(rfft(pull, n=n_pad, axis=0)*predicted[:,None],
                               n=n_pad, axis=0)[:length]
        else:
            correlated = irfft(rfft(pull, axis=0)*(psd[:,None]/(2*dt)),
                               n=length, axis=0)
        return obs.forward(response.forward(correlated))

    start = perf_counter()
    columns = np.column_stack([action(i) for i in np.eye(nobs)])
    reconstruction_time = perf_counter() - start
    actual = np.stack([action(y) for y in probes])
    expected_probes = probes @ expected.T
    true_error = [error(a, b) for a, b in zip(actual, expected_probes, strict=True)]
    symmetry = max(symmetry_inner(a, ca, b, cb)
                   for a, ca in zip(probes, actual, strict=True)
                   for b, cb in zip(probes, actual, strict=True))
    diagonal = np.sqrt(np.diag(expected))
    scaled = columns / diagonal[:,None] / diagonal
    chol = cholesky((scaled+scaled.T)/2, lower=True)

    # A frozen analytic midpoint circulant preconditioner omits modulation and
    # variation of the six delays. Always evaluate residuals against action().
    mid = midpoint_sensitivity(orbit, times[0], length*dt)
    ops = [mid.TDI_P_ij(links, freq[1:-1]) for links in xyz2_p_strings()]
    oms_only = type(mid)(mid.Ri, mid.nij, mid.dij, L=mid.L, S_ACC=0, S_OMS=1)
    none = np.array([[oms_only.TDI_noise_CSD(freq[1:-1], P_ij=a, Q_ij=b) for b in ops]
                     for a in ops]).transpose(2,0,1) * (cfg["physical_theta"][1]*1e-12)**2
    full = np.pad(none, ((1,1),(0,0),(0,0)))
    approx = PeriodicStationaryCovariance(obs, one_sided_multiplier(full, dt, length))
    approx_dense = np.column_stack([approx.matvec(vec) for vec in np.eye(nobs)])
    s = np.sqrt(np.diag(approx_dense))
    approx_scaled = approx_dense/s[:,None]/s
    factor = cholesky((approx_scaled+approx_scaled.T)/2, lower=True)
    static_guess = cho_solve((factor, True), probes.T/s[:,None])/s[:,None]
    direct_solution = cho_solve((chol, True), probes.T/diagonal[:,None])/diagonal[:,None]
    static_residuals = [error(action(x), y) for x,y in zip(static_guess.T,probes,strict=True)]
    true_residuals = [error(action(x), y) for x,y in zip(direct_solution.T,probes,strict=True)]
    cyclic = np.column_stack([action(i, modulated=False) for i in np.eye(nobs)])
    metrics = dict(
        native_forward_relative_l2=max(response_check),
        native_row_replay_relative_l2=reference_row_error,
        normalized_adjoint=max(transpose),
        dense_relative_frobenius=error(columns, expected),
        selected_max_relative_l2=max(true_error),
        normalized_symmetry=symmetry,
        true_dense_solve_residual=max(true_residuals),
    )
    minimum = float(np.linalg.eigvalsh((scaled+scaled.T)/2)[0])
    finite = all(np.isfinite(x).all() for x in (actual,columns,chol,predicted))
    tolerance = cfg["acceptance"]["vector_relative_l2_max"]
    output.mkdir(parents=True,exist_ok=False)
    evidence = output/"unequal-response.npz"
    np.savez_compressed(evidence, exact_dense=expected, operator_dense=columns,
                        midpoint_dense=approx_dense, periodic_unmodulated_dense=cyclic,
                        probes=probes, obs_action=actual, left_psd=psd,
                        covariance_lags=lags, time_tcb_s=times, bins=bins)
    result = dict(
        passed=bool(max(metrics.values()) <= tolerance and finite and minimum>0),
        protocol_sha256=sha(protocol), archive_sha256=sha(evidence), n_time=length,
        dimension=nobs, local_csd_only="six-link OMS; replacement for the stationary XYZ OMS term",
        geometry="unequal-arm text grid, PN2, 31st-order delay interpolation",
        midnight_join_tcb_s=float(times[raw]), padding_length=n_pad,
        exact_metrics=metrics, finite_output=bool(finite),
        complete_small_oms_cholesky=bool(minimum>0), minimum_scaled_eigenvalue=minimum,
        stationary_midpoint_frobenius_error=error(approx_dense, expected),
        unmodulated_periodic_oms_frobenius_error=error(cyclic, expected),
        max_actual_relative_residual_from_midpoint_direct_solve=max(static_residuals),
        measured_delay_range_s={key:[float(x.min()),float(x.max())] for key,x in driver.delays.items()},
        setup_wall_seconds=setup_time, full_matrix_via_operator_wall_seconds=reconstruction_time,
    )
    (output/"unequal-response.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    if not result["passed"]:
        raise ValueError("Unequal-arm OMS response or covariance failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.protocol, args.output)
