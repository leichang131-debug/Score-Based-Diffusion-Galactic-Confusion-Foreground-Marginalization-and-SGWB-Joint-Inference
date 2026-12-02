#!/usr/bin/env python3
"""Generate and validate the first paired P2-TDCII short-window observation."""

import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.route_b_features import pack_xyz, unpack_xyz
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.physics.foreground import source_amplitude_weights
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
from sgwb_diffusion.physics.tdcii_pair import complex_unit_draws, draw_stationary_xyz, sample_foreground_pair
from sgwb_diffusion.physics.tdcii_population import source_phases
from sgwb_diffusion.physics.tdcii_sgwb import POLARIZATION_AVERAGE_TO_SUM, sgwb_xyz_psd

SHARED = ROOT / "configs/research/shared"
ROUTE = ROOT / "configs/research/route-a"
RESULTS = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p2-paired.json"


def read_pinned(path, revision):
    expected = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path.relative_to(ROOT)}"])
    if path.read_bytes() != expected:
        raise ValueError(f"File differs from the registered P2.5 revision: {path.name}")
    return read(path)


def rel_peak(value, reference):
    if not np.isfinite(value).all() or not np.isfinite(reference).all() or not np.any(reference):
        raise ValueError("Expected finite arrays and a nonzero reference")
    return float(np.max(np.abs(value - reference)) / np.max(np.abs(reference)))


def enforce(name, error, tolerance):
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"{name}: {error:g} exceeds {tolerance:g}")
    return error


def seed_for(config, label):
    return [config["root_seed"], config["streams"][label], config["realization"]]


def generator(config, label):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed_for(config, label))))


def gaussian_known_answer():
    # Complex, non-real cross terms catch a left/right conjugation error.
    base = np.array([[2, 0.2 + 0.8j, -0.3j], [0.2 - 0.8j, 1.5, 0.3], [0.3j, 0.3, 1]])
    expected = np.stack([base, 0.7 * base, 0.4 * base])
    rng = np.random.default_rng(260229)
    length, cadence = 8, 5
    observed = np.zeros_like(expected)
    for _ in range(2048):
        fft = np.fft.rfft(draw_stationary_xyz(rng, expected, length, cadence), axis=0)[1:-1]
        observed += fft.conj()[..., :, None] * fft[..., None, :]
    error = rel_peak(observed * (2 * cadence / (2048 * length)), expected)
    return enforce("complex PSD draw known answer", error, 0.08)


def check_sgwb_psds(sensitivity, frequencies, sky, theta, hubble, model):
    """Build independent + and × PSDs on interior frequencies with physical spectra."""
    indices = np.searchsorted(frequencies, [0.001, 0.002, 0.003, 0.004, 0.0056, 0.010])
    f = frequencies[indices]
    operators = [sensitivity.TDI_P_ij(links, f) for links in xyz2_p_strings()]
    plus = np.zeros((len(f), 3, 3), dtype=np.complex128)
    cross = np.zeros_like(plus)
    for lon, lat, weight in sky:
        p, c = np.moveaxis(np.array([
            sensitivity.TDI_response_function_plus_cross(lon, lat, f, P_ij=op)
            for op in operators]), 1, 0)
        plus += weight * np.einsum("if,jf->fij", p.conj(), p)
        cross += weight * np.einsum("if,jf->fij", c.conj(), c)
    x = f / (10**theta[9])
    spectra = {"AST": 10**theta[6] * (f / 0.001)**theta[7],
               "SW": 10**theta[8] * x**3 * (7 / (4 + 3 * x**2))**3.5}
    results = {}
    for name, omega in spectra.items():
        strain = (3 * (hubble / np.pi)**2 / 4 * omega / f**3)[:, None, None]
        expected = (strain * plus) + (strain * cross)
        observed = model[name][indices]
        closure = enforce(f"{name} independent polarization sum", rel_peak(observed, expected), 1e-12)
        if rel_peak(observed / 2, expected) < 0.49:
            raise ValueError(f"{name} is insensitive to the missing-polarization negative control")
        results[name] = {"response_psd_relative_peak_error": closure,
                         "half_power_control_relative_peak_error": rel_peak(observed / 2, expected)}
    return {"frequency_hz": f.tolist(), "by_component": results}


def common_draws(config, orbit, times, theta, layout, hubble):
    length = len(times)
    cadence = layout["cadence_s"]
    pos = np.fft.rfftfreq(length, d=cadence)[1:-1]
    lat, weights = np.polynomial.legendre.leggauss(config["sky_quadrature"]["latitude_nodes"])
    longitude_count = config["sky_quadrature"]["longitude_nodes"]
    sky = [(2 * np.pi * i / longitude_count, np.arcsin(x), w / (2 * longitude_count))
           for i in range(longitude_count) for x, w in zip(lat, weights)]
    start = perf_counter()
    sensitivity = midpoint_sensitivity(orbit, times[0], length * cadence)
    tables = snapshot_xyz_tables(sensitivity, pos, sky)
    _, ast, sw = spectrum_components(pos, theta)
    model = {
        "ACC": tables["acc_transfer"] * (theta[0] * 1e-15)**2,
        "OMS": tables["oms_transfer"] * (theta[1] * 1e-12)**2,
        "AST": sgwb_xyz_psd(pos, ast, tables["response"], hubble),
        "SW": sgwb_xyz_psd(pos, sw, tables["response"], hubble),
    }
    physical_check = check_sgwb_psds(sensitivity, pos, sky, theta, hubble, model)
    setup = perf_counter() - start
    shape = (len(layout["raw_start_indices"]), layout["raw_samples_per_segment"], 3)
    raw, fft, timing = {}, {}, {}
    for label, psd in model.items():
        start = perf_counter()
        raw[label] = draw_stationary_xyz(generator(config, label), psd, length, cadence).reshape(shape)
        fft[label] = tdcii_spectra(raw[label], layout)
        timing[label] = perf_counter() - start
    return raw, fft, timing, setup, physical_check


def write_pair(path, groups, audit):
    """Persist each view separately and verify all tracked arrays on readback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.dumps(audit, sort_keys=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("run_manifest", data=manifest, dtype=h5py.string_dtype())
        for name, arrays in groups.items():
            group = file.create_group(name)
            for label, value in arrays.items():
                group.create_dataset(label, data=value, track_times=False)
    with h5py.File(path, "r") as file:
        if file["run_manifest"].asstr()[()] != manifest:
            raise ValueError("Archived run manifest changed")
        for name, arrays in groups.items():
            for label, value in arrays.items():
                np.testing.assert_array_equal(file[name][label][()], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--convergence-archive", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--realization", type=int)
    args = parser.parse_args()
    start = perf_counter()
    config = read(CONFIG)
    if args.realization is not None:
        config["realization"] = args.realization
    if config["realization"] < 0 or len(set(config["streams"].values())) != len(config["streams"]):
        raise ValueError("Invalid or repeated RNG stream")
    revision = config["p2_5_revision"]
    convergence = read_pinned(RESULTS / "p2-tdcii-convergence/verification.json", revision)
    checked = read_pinned(RESULTS / "p2-tdcii-convergence/artifact-check.json", revision)
    engine_config = read_pinned(ROUTE / "tdcii-p2-convergence.json", revision)
    calibration = read_pinned(RESULTS / "p2-tdcii-calibration/controlled.json", revision)
    pilot, handoff, inputs, catalogue, _ = frozen_inputs(args.bright_map)
    if (convergence["status"] != "pass_two_day_equal_arm" or checked["status"] != "pass"
            or any(config[key] != engine_config[key] for key in ("preset", "geometry"))
            or file_digest(args.convergence_archive) != convergence["artifact_sha256"]):
        raise ValueError("Convergence artifact or configuration mismatch")
    rec = convergence["recommendation"]
    point = config["point"]
    with np.load(args.convergence_archive, allow_pickle=False) as p25:
        row_ids = p25["recommended_guarded_row_ids"]
        uncut_power = p25["recommended_uncut_band_power"]
        expected_csd = p25[point + "_recommended_csd"]
        expected_frequency = p25["frequency_hz"]
    np.testing.assert_equal(digest(row_ids, "<i8"), rec["guarded_row_ids_sha256"])

    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB

    detector = read(ROOT / handoff["detector_contract"])
    windows = read(ROOT / handoff["window_contract"])
    layout = tdcii_window(windows, config["preset"], detector["static_fd"]["nominal_arm_length_m"], C)
    count = layout["raw_samples_per_segment"]
    time_axis = (layout["raw_start_indices"][:, None] + np.arange(count)) * layout["cadence_s"]
    times = time_axis.ravel()
    frequency = layout["frequency_grid_hz"][layout["rfft_bin_indices"]]
    np.testing.assert_array_equal(frequency, expected_frequency)
    if len(time_axis) != 2 or np.any(np.diff(layout["rfft_bin_indices"]) != 1):
        raise ValueError("Expected the continuous two-day observation mask")
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][config["geometry"]]["orbit_subdirectory"]
    for name, sha in calibration["orbit_sha256"].items():
        if file_digest(orbit_dir / name) != sha:
            raise ValueError("Orbit differs from calibration")
    for name, sha in calibration["triangle_source_sha256"].items():
        if file_digest(SIMULATOR / name) != sha:
            raise ValueError("Triangle source differs from calibration")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][config["geometry"]]["pn_order"])
    x, y, z = xyz2_p_strings()

    def make_response(grid, sparse):
        return TDIFlyGB(orbit, [x, y, z], grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    parameters = read(ROOT / inputs["parameter_contract"])["parameters"]
    names = np.array([item["name"].encode("ascii") for item in parameters])
    theta = np.array([item["injection_code"] for item in parameters])
    np.testing.assert_array_equal(theta[2:6], calibration["physical_points"][point]["theta_gb"])
    reference = read(ROOT / pilot["calibration"]["reference_config"])
    hubble, f0 = reference["target_hubble_s_inv"], reference["target_reference_frequency_hz"]
    edges = np.array(calibration["bands_hz"])
    band_weights = controlled_band_weights(theta[2:6], edges, uncut_power, calibration["parameter_box_code"],
                                           hubble, f0)
    rows = catalogue[row_ids].copy()
    rows[:, 0] *= source_amplitude_weights(rows[:, 1], edges, band_weights)
    rows[:, 5] = 0
    phase = np.exp(1j * source_phases(row_ids, *seed_for(config, "foreground_P")))
    amp = complex_unit_draws(generator(config, "foreground_G"), len(rows))
    mid = len(frequency) // 2
    probes = np.array([0, 1, mid, mid + 1, len(frequency) - 1])
    began = perf_counter()
    g, p, foreground_csd, phase_cov, phase_pseudo, gauss_cov, gauss_pseudo = sample_foreground_pair(
        make_response, layout, times, rows, phase, amp, engine_config["spectral_engine"], probes)
    foreground_seconds = perf_counter() - began
    cov_tolerance = config["covariance_replay_tolerance"]
    cov_gate = {
        "p2_5_diagonal_frequency_block_replay": enforce("P2.5 CSD replay", rel_peak(foreground_csd, expected_csd),
                                                      cov_tolerance),
        "probe_covariance": enforce("probe covariance", rel_peak(gauss_cov, phase_cov), cov_tolerance),
        "probe_pseudocovariance_in_covariance_units": enforce("probe pseudocovariance",
            float(np.max(np.abs(gauss_pseudo - phase_pseudo)) / np.max(np.abs(phase_cov))), cov_tolerance),
    }
    probe_diag = np.array([foreground_csd[day, idx] for day in range(len(time_axis)) for idx in probes])
    block_index = np.arange(len(probe_diag))[:, None, None] * 3
    block_index = block_index + np.arange(3)[None, :, None]
    columns = np.arange(len(probe_diag))[:, None, None] * 3 + np.arange(3)[None, None, :]
    cov_gate["probe_csd_alignment"] = enforce("probe frequency block",
        rel_peak(phase_cov[block_index, columns], probe_diag), cov_tolerance)

    known_answer = gaussian_known_answer()
    likelihood_config = read(ROOT / handoff["likelihood_smoke_contract"])
    if likelihood_config["sgwb_response_multiplier"] != POLARIZATION_AVERAGE_TO_SUM:
        raise ValueError("SGWB response convention disagrees with the pinned P1 likelihood contract")
    raw, fft, common_timing, table_seconds, physical_psd = common_draws(config, orbit, times, theta, layout, hubble)
    common = tdcii_spectra(sum(raw.values()), layout)
    tolerance = config["relative_closure_tolerance"]
    closure = {"shared_fft_linearity": enforce("common FFT", rel_peak(
        sum(x.fft_xyz for x in fft.values()), common.fft_xyz), tolerance)}
    common_hashes = {label: {"xyz_sha256": digest(raw[label], "<f8"),
                             "fft_sha256": digest(fft[label].fft_xyz, "<c16")} for label in raw}
    groups = {"common": {"time_tcb_s": time_axis, "frequency": frequency,
                         "fft_xyz": common.fft_xyz, "fft_psd_factor": np.asarray(common.fft_psd_factor)}}
    for label, fg in (("G", g), ("P", p)):
        if not np.isfinite(fg).all() or not np.any(fg):
            raise ValueError("Foreground must be finite and nonzero")
        total = common.fft_xyz + fg
        packed = pack_xyz(total)
        np.testing.assert_array_equal(unpack_xyz(packed), total)
        csd = total.conj()[..., :, None] * total[..., None, :]
        if total.shape != (2, 395, 3) or csd.shape != (2, 395, 3, 3) or not np.isfinite(csd).all():
            raise ValueError("Unexpected observation shape or nonfinite spectral values")
        groups[label] = {"theta": theta, "parameter_names": names, "time_tcb_s": time_axis,
                         "frequency": frequency, "fft_xyz": total, "obs_csd_star": csd, "packed_xyz": packed,
                         "fft_psd_factor": np.asarray(common.fft_psd_factor), "foreground_fft_xyz": fg,
                         "common_fft_xyz": common.fft_xyz,
                         **{f"{name}_fft_xyz": value.fft_xyz for name, value in fft.items()}}
        closure[label + "_pointwise_fft_component_sum"] = enforce("total Fourier sum",
            rel_peak(sum((value.fft_xyz for value in fft.values()), fg.copy()), total), tolerance)
    closure["G_minus_P_foreground_only"] = enforce("pair difference", rel_peak(
        groups["G"]["fft_xyz"] - groups["P"]["fft_xyz"], g - p), tolerance)
    for name in raw:
        np.testing.assert_array_equal(groups["G"][name + "_fft_xyz"], groups["P"][name + "_fft_xyz"])
    if np.array_equal(g, p):
        raise ValueError("The G and P foreground draws coincide")
    groups["component_time_series"] = {name: series for name, series in raw.items()}
    groups["foreground_second_moments"] = {
        "per_frequency_left_csd": foreground_csd, "probe_bin_positions": probes,
        "probe_covariance": phase_cov, "probe_pseudocovariance": phase_pseudo,
    }

    paths = (Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/physics/tdcii_pair.py",
             ROOT / "src/sgwb_diffusion/physics/tdcii_sgwb.py",
             ROOT / "src/sgwb_diffusion/physics/tdcii_convergence.py",
             ROOT / "src/sgwb_diffusion/physics/tdcii_detector.py", ROOT / "src/sgwb_diffusion/data/tdcii_preprocessing.py")
    manifest = {
        "status": "pass_first_controlled_gp_pair", "scope": "two-day equal-arm observation in the frozen FFT coordinates",
        "p2_5_revision": revision, "configuration_sha256": file_digest(CONFIG),
        "local_code_sha256": {str(p.relative_to(ROOT)): file_digest(p) for p in paths},
        "parent_archive_sha256": convergence["artifact_sha256"],
        "catalogue_sha256": calibration["catalogue_sha256"]["full"],
        "orbit_sha256": calibration["orbit_sha256"], "point": point, "theta": theta.tolist(),
        "parameter_names": [name.decode("ascii") for name in names], "foreground_rows": len(row_ids),
        "source_rows_sha256": rec["guarded_row_ids_sha256"], "amplitude_weights_by_band": band_weights.tolist(),
        "time_sha256": digest(time_axis, "<i8"), "frequency_sha256": digest(frequency, "<f8"),
        "analysis_frequency_band_hz": windows["presets"][config["preset"]]["band_hz"],
        "fft_shape": list(groups["G"]["fft_xyz"].shape), "csd_shape": list(groups["G"]["obs_csd_star"].shape),
        "fft_psd_factor": common.fft_psd_factor, "seeds": {label: seed_for(config, label) for label in config["streams"]},
        "rng": "SeedSequence + PCG64; P uses original row IDs; G draws in frozen row order; phases and amplitudes shared over days",
        "common_components": common_hashes, "closure_relative_peak": closure,
        "foreground_second_moment_gate": cov_gate, "known_answer_common_draw_relative_error": known_answer,
        "foreground_gaussianization": "identical analytic branches with proper complex unit Gaussian versus unit phasor",
        "matching_scope": "joint real and imaginary covariance of both days, all retained bins and all three channels for the shared finite-window model",
        "common_generator": "one continuous two-day Gaussian draw per component, static response at equal-arm observation midpoint",
        "sgwb_polarization_average_to_sum": POLARIZATION_AVERAGE_TO_SUM,
        "sgwb_psd_polarization_gate": physical_psd,
        "array_sha256": {key: {name: digest(model[name], "<c16") for name in
                                ("fft_xyz", "obs_csd_star", "foreground_fft_xyz")}
                         for key, model in groups.items() if key in ("G", "P")},
    }
    began = perf_counter()
    write_pair(args.artifact, groups, manifest)
    write_read_seconds = perf_counter() - began
    rss_scale = 1 if sys.platform == "darwin" else 1024
    result = {**manifest, "hdf5_artifact": {"filename": args.artifact.name, "sha256": file_digest(args.artifact),
                                           "bytes": args.artifact.stat().st_size, "readback": "pass"},
              "runtime": {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                          "foreground_seconds": foreground_seconds, "common_tables_seconds": table_seconds,
                          "common_component_seconds": common_timing,
                          "hdf5_write_readback_seconds": write_read_seconds, "wall_seconds": perf_counter() - start,
                          "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_scale}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["status"], flush=True)


if __name__ == "__main__":
    main()
