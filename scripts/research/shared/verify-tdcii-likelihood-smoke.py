#!/usr/bin/env python3
"""Run the P1.7 XYZ likelihood and exact coloured Gaussian controls."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import platform
import resource
import runpy
import sys
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/shared/tdcii-p1-likelihood-smoke.json"
SIM = ROOT / "external/triangle-simulator"
sys.path[:0] = [str(ROOT / "src"), str(SIM)]

from sgwb_diffusion.data.route_b_features import fft_real_covariance, pack_xyz
from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings

TABLES = ("response", "acc_transfer", "oms_transfer")
MODES = ("equal_arm_td", "unequal_arm_td")


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def data_hash(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def geometry_check(sensitivity, f, sky, actual):
    from Triangle.Constants import C, MOSA_labels

    # Use one sensitivity response at a time and independent link-PSD formulas.
    operators = [sensitivity.TDI_P_ij(terms, f) for terms in xyz2_p_strings()]
    raw_response = np.asarray([
        sum(w * sensitivity.TDI_response_function(lon, lat, f, P_ij=operator) for lon, lat, w in sky)
        for operator in operators
    ]).T
    acc = np.zeros((len(f), 3, 3), dtype=np.complex128)
    oms = np.zeros_like(acc)
    for link in MOSA_labels:
        p = np.array([op[link] for op in operators]).T
        reverse = np.array([op[link[::-1]] for op in operators]).T
        delay = np.exp(-2j * np.pi * f * sensitivity.dij[link[::-1]])
        acceleration = p + delay[:, None] * reverse
        acc += acceleration.conj()[:, :, None] * acceleration[:, None, :]
        oms += p.conj()[:, :, None] * p[:, None, :]
    acc *= ((1 + (0.0004 / f)**2) * (1 + (f / 0.008)**4) / (2 * np.pi * f * C)**2)[:, None, None]
    oms *= (((2 * np.pi * f / C)**2) * (1 + (0.002 / f)**4))[:, None, None]
    measured = (np.diagonal(actual["response"], axis1=-2, axis2=-1),
                actual["acc_transfer"], actual["oms_transfer"])
    discrepancies = {}
    for name, observed, expected in zip(TABLES, measured, (raw_response, acc, oms)):
        norm = np.max(np.abs(expected), axis=tuple(range(1, expected.ndim)), keepdims=True)
        error = float(np.max(np.abs(observed - expected) / norm))
        np.testing.assert_array_less(error, 3e-12)
        discrepancies[name] = error
    return discrepancies


def make_tables(config, inputs, detector, layout, destination):
    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit

    original = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-detector.py")))
    sky = original["sky_quadrature"]()
    frequency = layout["frequency_grid_hz"][layout["rfft_bin_indices"]]
    cadence = layout["cadence_s"]
    duration = cadence * layout["raw_samples_per_segment"]
    payload = {"frequency": frequency, "start_tcb_s": layout["raw_start_indices"] * cadence}
    checks = {}
    previous = read(ROOT / "results/research/shared/p1-tdcii-input-contract/local-inputs.json")
    for name in MODES:
        path = SIM / "OrbitData" / inputs["configurations"][name]["orbit_subdirectory"]
        for filename, meta in previous["products"][name]["text_orbit"].items():
            np.testing.assert_equal(file_hash(path / filename), meta["sha256"])
        orbit = Orbit(str(path), pn_order=detector["time_domain"][name]["pn_order"])
        all_tables = []
        all_checks = []
        for t in payload["start_tcb_s"]:
            sensitivity = midpoint_sensitivity(orbit, t, duration)
            snapshot = snapshot_xyz_tables(sensitivity, frequency, sky)
            all_checks.append(geometry_check(sensitivity, frequency, sky, snapshot))
            snapshot["response"] *= config["sgwb_response_multiplier"]
            all_tables.append(snapshot)
        for field in TABLES:
            payload[f"{name}/{field}"] = np.stack([element[field] for element in all_tables])
        checks[name] = all_checks
    payload["metadata_json"] = np.array(json.dumps({
        "configuration_sha256": file_hash(CONFIG), "sky_quadrature_nodes": len(sky), "response_diagonal_and_noise_matrix_checks": checks,
    }))
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **payload)


def direct_complex(fft, covariance):
    u = fft.conj()
    chol = np.linalg.cholesky(covariance)
    v = np.linalg.solve(chol, u[..., None])[..., 0]
    logdet = 2 * np.log(np.diagonal(chol, axis1=-1, axis2=-2).real).sum(axis=-1)
    return float((-np.sum(np.abs(v)**2, axis=-1) - logdet - 3 * np.log(np.pi)).sum())


def block_check(fft, packed, csd, frequency, tables, factor, theta, parameters, h0):
    from sgwb_diffusion.inference.route_b_target import RouteBTarget
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, standard_normal_logpdf

    cov = covariance_xyz(frequency, theta, *tables, h0)
    raw = cov * factor
    expected = direct_complex(fft, raw)
    calls = []
    for day in range(len(fft)):
        arrays = {"frequency": frequency, "data/obs_csd_star": csd[day:day + 1]}
        arrays.update({f"tables/{key}": value[day] for key, value in zip(TABLES, tables)})
        calls.append(float(make_gaussian_loglike(arrays, factor, h0)(theta)))
    measured = sum(calls)
    # Fixed invertible fit-free transform for the interface test. Evaluate the
    # same reference in RouteBTarget's existing transformed real coordinates.
    scale = np.sqrt(np.max(raw.diagonal(axis1=-1, axis2=-2).real))
    whitening = FixedWhitening(np.diag(np.linspace(0.8, 1.2, 6) / scale),
                              scale * np.linspace(-0.02, 0.02, 6), (*fft.shape[:2], 6))
    schedule = VPSchedule(0.1, 99.9)

    def covariance_at(candidate):
        return covariance_xyz(frequency, candidate, *tables, h0)

    target = RouteBTarget(packed, whitening, covariance_at, parameters, factor, schedule,
                          FlowSettings(), None, standard_normal_logpdf)
    reference = target.prepare_reference(theta)
    real = reference.evaluate(whitening.apply(packed), 0).logpdf + whitening.log_abs_det
    np.testing.assert_allclose([measured, real], expected, rtol=2e-12, atol=3e-9)
    return {"shape": list(fft.shape), "fft_factor": factor, "fft_sha256": data_hash(fft, "<c16"),
            "packed_sha256": data_hash(packed, "<f8"), "covariance_psd_sha256": data_hash(cov, "<c16"),
            "minimum_scaled_cholesky_diagonal": float(np.min(np.linalg.cholesky(
                cov / np.max(np.abs(cov), axis=(-2, -1), keepdims=True)
            ).diagonal(axis1=-1, axis2=-2).real)),
            "direct_complex_logpdf": expected, "route_a_csd_logpdf": measured,
            "route_b_real_logpdf_with_jacobian": float(real),
            "route_a_absolute_error": abs(measured - expected), "route_b_absolute_error": abs(real - expected)}


def coloured_control(layout, seed):
    from scipy.stats import multivariate_normal

    # Real stationary MA(1) with delayed cross-channel drivers.
    rng = np.random.default_rng(seed)
    n = layout["fft_samples"]
    count = layout["raw_samples_per_segment"]
    crop = (count - n) // 2
    bins = layout["rfft_bin_indices"]
    locations = np.arange(len(bins) // 2, len(bins) // 2 + 2)
    selected = bins[locations]
    a = np.array([[1., 0., 0.], [0.2, 1.2, 0.], [-0.3, 0.1, 0.9]])
    b = np.array([[0.5, -0.2, 0.1], [0.4, 0.1, -0.2], [0.1, 0.3, -0.4]])
    driving = rng.standard_normal((count + 1, 3))
    xyz = (driving[1:] @ a.T + driving[:-1] @ b.T)[None]
    processed = tdcii_spectra(xyz, layout)
    d = processed.fft_xyz[0, locations]
    j = np.arange(n)
    hann = (1 - np.cos(2 * np.pi * j / (n - 1))) / 2
    kernels = hann * np.exp(2j * np.pi / n * selected[:, None] * j)
    kernels -= kernels.mean(axis=1, keepdims=True)
    ma = np.zeros((len(selected), 3, n + 1, 3), complex)
    ma[:, :, 1:] = kernels[:, None, :, None] * a[None, :, None, :]
    ma[:, :, :-1] += kernels[:, None, :, None] * b[None, :, None, :]
    z = d.conj().ravel()
    design = ma.reshape(len(z), -1)
    np.testing.assert_allclose(design @ driving[crop:crop + n + 1].ravel(), z, rtol=1e-11, atol=1e-11)
    exact_real_design = np.concatenate((design.real, design.imag))
    explicit_covariance = exact_real_design @ exact_real_design.T
    real_obs = np.concatenate((z.real, z.imag))
    scipy = float(multivariate_normal.logpdf(real_obs, cov=explicit_covariance))
    c = design @ design.conj().T
    pseudo = design @ design.T
    augmented = np.block([[c, pseudo], [pseudo.conj(), c.conj()]])
    joint = np.concatenate((z, z.conj()))
    sign, logdet = np.linalg.slogdet(augmented)
    np.testing.assert_allclose(sign, 1, atol=1e-14)
    augmented_logpdf = float(-len(z) * np.log(np.pi) - 0.5 * (logdet + np.vdot(joint, np.linalg.solve(augmented, joint)).real))
    np.testing.assert_allclose(augmented_logpdf, scipy, rtol=0, atol=2e-11)
    block_cov = np.stack([c[3*i:3*i + 3, 3*i:3*i + 3] for i in range(len(selected))])[None]
    factor = processed.fft_psd_factor
    effective_psd = block_cov / factor
    raw_real = fft_real_covariance(effective_psd, factor)
    packed = np.moveaxis(pack_xyz(d[None]), 0, -1)[0]
    proper_complex = direct_complex(d[None], block_cov)
    proper_real = sum(float(multivariate_normal.logpdf(p, cov=m)) for p, m in zip(packed, raw_real[0]))
    np.testing.assert_allclose(proper_complex, proper_real, rtol=0, atol=2e-11)
    differences = {name: direct_complex(d[None], block_cov * ratio) - proper_complex
                   for name, ratio in (("factor_missing", 1 / factor), ("factor_twice", factor))}
    np.testing.assert_array_less(1, np.abs(list(differences.values())))
    coherence = c[0, 3] / np.sqrt((c[0, 0] * c[3, 3]).real)
    np.testing.assert_array_less(0.3, abs(coherence))
    return {"seed": seed, "rfft_bin_indices": selected.tolist(), "fft_factor": factor,
            "adjacent_x_complex_coherence": [float(coherence.real), float(coherence.imag)],
            "pseudocovariance_relative_norm": float(np.linalg.norm(pseudo) / np.linalg.norm(c)),
            "correlated_real_exact_logpdf": scipy, "correlated_augmented_complex_logpdf": augmented_logpdf,
            "block_proper_complex_logpdf": proper_complex, "block_proper_real_logpdf": proper_real,
            "wrong_factor_logpdf_differences": differences}


def verify(config, inputs, layouts, source):
    from sgwb_diffusion.physics.parameters import ParameterContract

    parameters = ParameterContract.load(ROOT / inputs["parameter_contract"])
    theta = np.array(parameters.injection)
    rng = np.random.default_rng(config["known_answer_seed"])
    provenance = read(ROOT / inputs["reference_provenance"])
    fd = provenance["cases"][config["fd_reference"]]["author_posterior"]
    archived = ROOT / "external/taiji-sgwb-time-domain" / fd["path_under_upstream"]
    np.testing.assert_equal(file_hash(archived), fd["sha256"])
    with h5py.File(archived) as file:
        chosen = config["fd_probe_indices"]
        frequency = file["frequency"][chosen]
        static = tuple(file[f"tables/{name}"][chosen][None] for name in TABLES)
        factor = float(file.attrs["likelihood_factor"])
    h0 = config["hubble_si"]
    model = covariance_xyz(frequency, theta, *static, h0)
    normal = (rng.normal(size=(1, len(chosen), 3)) + 1j * rng.normal(size=(1, len(chosen), 3))) / np.sqrt(2)
    fft = np.einsum("dfij,dfj->dfi", np.linalg.cholesky(model * factor).conj(), normal)
    fd_result = block_check(fft, pack_xyz(fft), fft.conj()[..., :, None] * fft[..., None, :],
                            frequency, static, factor, theta, parameters, h0)

    layout = layouts[config["td_preset"]]
    observations = {}
    previous = read(ROOT / "results/research/shared/p1-tdcii-preprocessing/verification.json")
    with np.load(source, allow_pickle=False) as tables:
        metadata = json.loads(str(tables["metadata_json"]))
        np.testing.assert_equal(metadata["configuration_sha256"], file_hash(CONFIG))
        for name in MODES:
            case = inputs["configurations"][name]
            path = ROOT / inputs["data_roots"]["local_" + case["product_root"]] / case["tdcii_product"]
            sha = file_hash(path)
            np.testing.assert_equal(sha, previous["published_observations"][name]["file_sha256"])
            starts = layout["raw_start_indices"]
            count = layout["raw_samples_per_segment"]
            with h5py.File(path, "r") as file:
                slices = []
                for first in starts:
                    np.testing.assert_array_equal(file["data/time"][first:first + count],
                                                  (first + np.arange(count)) * layout["cadence_s"])
                    slices.append(file["data/XYZ"][:, first:first + count].T)
            output = tdcii_spectra(np.stack(slices), layout)
            np.testing.assert_array_equal(output.frequency, tables["frequency"])
            np.testing.assert_array_equal(starts * layout["cadence_s"], tables["start_tcb_s"])
            checks = block_check(output.fft_xyz, output.packed_xyz, output.obs_csd_star, output.frequency,
                                 tuple(tables[f"{name}/{key}"] for key in TABLES), output.fft_psd_factor,
                                 theta, parameters, h0)
            historical_fft = previous["published_observations"][name]["presets"][config["td_preset"]]["fft_xyz_sha256"]
            np.testing.assert_equal(checks["fft_sha256"], historical_fft)
            observations[name] = {"file": path.name, "sha256": sha, "checks": checks}
    return {"status": "pass", "configuration_sha256": file_hash(CONFIG), "static_equal_arm_fd": fd_result,
            "detector_table_metadata": metadata, "published_td": observations,
            "known_coloured_gaussian": coloured_control(layouts[config["colour_preset"]], config["known_answer_seed"])}


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tables", "verify"))
    parser.add_argument("table_path", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    config = read(CONFIG)
    windows = read(ROOT / config["windows"])
    inputs = read(ROOT / windows["input_contract"])
    detector = read(ROOT / windows["detector_contract"])
    original = read(ROOT / inputs["reference_observation_contract"])
    arm, c = detector["static_fd"]["nominal_arm_length_m"], original["speed_of_light_m_per_s"]
    layouts = {name: tdcii_window(windows, name, arm, c) for name in (config["td_preset"], config["colour_preset"])}
    if args.mode == "tables":
        make_tables(config, inputs, detector, layouts[config["td_preset"]], args.table_path)
    else:
        print(json.dumps(verify(config, inputs, layouts, args.table_path), indent=2, allow_nan=False))
    if args.metrics:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.metrics.write_text(json.dumps({
            "phase": args.mode, "wall_seconds": time.perf_counter() - start,
            "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "host_platform": platform.platform(), "python": platform.python_version(),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
