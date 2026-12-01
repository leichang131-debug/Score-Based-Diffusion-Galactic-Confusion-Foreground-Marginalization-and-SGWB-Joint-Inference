#!/usr/bin/env python3
"""Replay the P1-TDCII.4 orbit, TDI and spectral-response checks."""

from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
import subprocess

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/shared/tdcii-detector-contract.json"
SIM = ROOT / "external/triangle-simulator"
sys.path[:0] = [str(ROOT / "src"), str(SIM)]

from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sky_quadrature():
    latitudes, weights = np.polynomial.legendre.leggauss(8)
    return [(2 * np.pi * index / 16, np.arcsin(lat), weight / 32)
            for index in range(16) for lat, weight in zip(latitudes, weights)]


def matrix_check(matrix):
    require(np.isfinite(matrix).all(), "Nonfinite spectral matrix")
    norm = np.max(np.abs(matrix), axis=(-2, -1), keepdims=True)
    scaled = matrix / np.where(norm > 0, norm, 1)
    defect = float(np.max(np.abs(scaled - scaled.swapaxes(-1, -2).conj())))
    eigen = float(np.min(np.linalg.eigvalsh(scaled)))
    require(defect < 1e-12 and eigen > -1e-12, "Invalid Hermitian PSD matrix")
    return {"shape": list(matrix.shape), "relative_hermitian_defect": defect, "minimum_scaled_eigenvalue": eigen}


def static_fd(config, inputs):
    from Triangle.Constants import C, MOSA_labels
    from Triangle.TDI import MultiChannelSensitivity

    settings = config["static_fd"]
    length = settings["nominal_arm_length_m"]
    centers = np.asarray(settings["first_null_indices"]) * C / (4 * length)
    frequency = np.concatenate([centers, centers + settings["off_null_offset_hz"]])
    positions = {"1": np.zeros(3), "2": np.array([length, 0, 0]),
                 "3": length * np.array([0.5, np.sqrt(3) / 2, 0])}
    arms = {link: (positions[link[0]] - positions[link[1]]) / length for link in MOSA_labels}
    model = MultiChannelSensitivity(positions, arms, dict.fromkeys(MOSA_labels, length / C), L=length)
    tables = snapshot_xyz_tables(model, frequency, sky_quadrature())
    ratios = {}
    for name, values in tables.items():
        peak = np.max(np.abs(values), axis=(-2, -1))
        n = len(centers)
        require(np.all(peak[n:] > 0), "Off-null spectral probe is zero")
        ratio = peak[:n] / peak[n:]
        require(np.max(ratio) < 1e-20, "Expected static equal-arm nulls not recovered")
        ratios[name] = ratio.tolist()

    provenance = read(ROOT / inputs["reference_provenance"])["cases"]["fit_079"]
    archive = ROOT / "external/taiji-sgwb-time-domain" / provenance["author_posterior"]["path_under_upstream"]
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == provenance["author_posterior"]["sha256"],
            "Figure 8 FD archive differs")
    with h5py.File(archive, "r") as file:
        grid = file["frequency"][:]
        original = read(ROOT / inputs["reference_observation_contract"])
        halfwidth = original["frequency_mask"]["notch_half_width_hz_inclusive"]
        all_centers = np.arange(1, int(original["sample_rate_hz"] / 2 / centers[0]) + 1) * centers[0]
        clearance = float(np.min(np.abs(grid[:, None] - all_centers)))
        require(clearance > halfwidth, "Archived fit_079 contains a notched frequency")
        archived_checks = {name: matrix_check(file[f"tables/{name}"][:]) for name in tables}
    return {"analytic_nulls_hz": centers.tolist(), "null_to_off_null_peak_ratio": ratios,
            "fit_079_retained_bins": len(grid), "fit_079_closest_null_distance_hz": clearance,
            "fit_079_notch_halfwidth_hz": halfwidth, "archived_matrices": archived_checks}


def deterministic_tdi(expected_sign):
    from Triangle.Constants import MOSA_labels
    from Triangle.Data import MOSADict
    from Triangle.TDI import TDI

    count = 512
    fs = 0.2
    links = tuple(sorted(MOSA_labels))
    shifts = {link: 1 + i % 3 for i, link in enumerate(links)}
    delays = MOSADict({link: np.full(count, shifts[link] / fs) for link in links})
    impulses = {link: np.zeros(count) for link in links}
    for i, link in enumerate(links):
        impulses[link][128 + 24 * i] = i + 1
    model = TDI({"eta": MOSADict(impulses)}, delays, fs, order=31, delay_order=5)
    model.FastMichelson(channel="XYZ", doppler=False)
    channel_checks = {}
    for channel, strings in zip(("X2", "Y2", "Z2"), xyz2_p_strings()):
        result = np.zeros(count)
        for i, link in enumerate(links):
            for sign, path in strings[link]:
                result[128 + 24 * i + sum(shifts[hop] for hop in path)] += sign * (i + 1)
        measured = model.measurements[channel]
        np.testing.assert_array_equal(measured, expected_sign * result)
        channel_checks[channel] = {"nonzero_samples": int(np.count_nonzero(measured)),
                                   "matches_p_string": True}

    explicit_path = TDI({"eta": MOSADict(impulses)}, delays, fs, order=31, delay_order=5)
    explicit_path.CalculateBasicTDI(channel="X2", doppler=False)
    path_x2 = explicit_path.measurements["X2"]
    fast_x2 = model.measurements["X2"]
    np.testing.assert_array_equal(path_x2, fast_x2)

    time = np.arange(count) / fs
    rates = {link: (index + 1) * 1e-4 for index, link in enumerate(links)}
    affine = MOSADict({link: 10 + rates[link] * time for link in links})
    moving = TDI({"eta": MOSADict(impulses)}, affine, fs, order=31, delay_order=5)
    path = "12131"
    exact = time.copy()
    for left, right in zip(path[:-1], path[1:]):
        exact -= 10 + rates[left + right] * exact
    trim = slice(96, -96)
    calculated = moving.CalculateNestedDelay(path, time, doppler=False)
    np.testing.assert_allclose(calculated[trim], exact[trim], rtol=0, atol=1e-9)
    return {"impulse_sample_spacing_s": 1 / fs, "channels": channel_checks,
            "explicit_x2_path_sign_relative_to_fast": 1, "affine_delay_path": path, "affine_ramp_max_error_s": float(np.max(np.abs(calculated[trim] - exact[trim])))}


def verify_orbit(config, case, orbit, published_time):
    from Triangle.Constants import MOSA_labels

    probe = config["coverage_probe"]
    links = orbit.LTTfunctions()
    for link in MOSA_labels:
        np.testing.assert_allclose(links[link](orbit.LTT_time_int[link]),
                                   orbit.LTT_data_int[link], rtol=0, atol=2e-13)
    lo = max(float(orbit.tdata[0]), *(float(orbit.LTT_time_int[link][0]) for link in links))
    hi = min(float(orbit.tdata[-1]), *(float(orbit.LTT_time_int[link][-1]) for link in links))
    query = np.append(np.arange(lo, hi, probe["delay_sampling_s"]), hi)
    delay = np.asarray([links[key](query) for key in MOSA_labels])
    require(np.isfinite(delay).all() and np.min(delay) > 0, "Invalid orbital light times")
    cadence = probe["cadence_s"]
    max_paths = max(len(path) for terms in xyz2_p_strings() for entries in terms.values() for _, path in entries)
    require(max_paths == probe["maximum_path_delays"], "Changed P-string maximum path length")
    guarded_delay = np.max(delay) * (1 + probe["light_time_margin_fraction"])
    margin = (max_paths + probe["additional_emission_delays"]) * guarded_delay + cadence * probe["order31_interpolation_half_stencil_samples"]
    padding = int(np.ceil(margin / cadence))
    # Upper edge also reserves the inclusive one-past-last TDIFly sparse endpoint.
    safe = [float(np.ceil(lo / cadence) * cadence + padding * cadence),
            float(np.floor(hi / cadence) * cadence - (padding + 1) * cadence)]
    require(safe[0] < safe[1], f"No safe sampling window for {case}")
    windows = {}
    for label, start, stop in (
        ("published_full", *published_time),
        ("first_midnight_probe", 85120, 87675),
        ("guarded_90_day_candidate", safe[0], safe[0] + 90 * 86400 - cadence),
    ):
        covered = safe[0] <= start <= stop <= safe[1]
        if label != "published_full":
            require(covered, f"Required orbit coverage failed for {case}/{label}")
        windows[label] = {"requested_tcb_s": [float(start), float(stop)], "inside_guarded_range": bool(covered),
                          "left_margin_from_safe_start_s": float(start - safe[0]),
                          "right_margin_to_safe_end_s": float(safe[1] - stop)}
    return {"orbit_nodes": int(len(orbit.tdata)), "common_interpolation_support_tcb_s": [lo, hi],
            "light_time_range_s": [float(delay.min()), float(delay.max())],
            "interpolation_probe_step_s": probe["delay_sampling_s"], "guard_samples_each_side": padding,
            "safe_input_sample_range_tcb_s": safe, "windows": windows}


def segment_tables(config, orbit, safe_start, varies):
    probe = config["response_probe"]
    duration = probe["segment_seconds"]
    days = probe["day_indices_zero_based"]
    freq = probe["frequency_hz"]
    sky = sky_quadrature()
    snapshots = {}
    for day in days:
        start = safe_start + day * duration
        sensitivity = midpoint_sensitivity(orbit, start, duration)
        tables = snapshot_xyz_tables(sensitivity, freq, sky)
        snapshots[day] = {"midpoint": start + duration / 2, "delays": sensitivity.dij, "tables": tables}
    a, b = (snapshots[days[i]]["tables"] for i in (0, -1))
    change = {name: float(np.linalg.norm(b[name] - matrix) / np.linalg.norm(matrix)) for name, matrix in a.items()}
    if varies:
        require(all(value > 1e-6 for value in change.values()), "Unequal orbit segment lookup did not change")
    return {"frequency_hz": freq, "sky_quadrature_nodes": len(sky), "relative_day_0_to_89_change": change,
            "zero_based_segments": {
                str(day): {"midpoint_tcb_s": item["midpoint"], "directed_light_times_s": item["delays"],
                           "checks": {name: matrix_check(matrix) for name, matrix in item["tables"].items()},
                           "left_conjugate_xy_at_3mHz": {name: [float(matrix[1, 0, 1].real), float(matrix[1, 0, 1].imag)]
                                                         for name, matrix in item["tables"].items()}}
                for day, item in snapshots.items()}}


def main():
    config = read(CONFIG)
    inputs = read(ROOT / config["input_contract"])
    require(config["channels"] == inputs["channels"] and config["tdi_generation"] == inputs["tdi_generation"],
            "Observation-channel contract mismatch")
    head = subprocess.check_output(["git", "-C", str(SIM), "rev-parse", "HEAD"], text=True).strip()
    require(head == inputs["triangle_simulator_commit"], "Triangle-Simulator source pin differs")
    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit

    previous = read(ROOT / "results/research/shared/p1-tdcii-input-contract/local-inputs.json")
    results = {}
    for name, details in config["time_domain"].items():
        case = inputs["configurations"][name]
        path = SIM / "OrbitData" / case["orbit_subdirectory"]
        for filename, entry in previous["products"][name]["text_orbit"].items():
            require(hashlib.sha256((path / filename).read_bytes()).hexdigest() == entry["sha256"],
                    f"Orbit changed: {filename}")
        orbit = Orbit(str(path), tstart=config["coverage_probe"]["orbit_tstart_s"], pn_order=details["pn_order"])
        hdf5 = ROOT / inputs["data_roots"]["local_" + case["product_root"]] / case["tdcii_product"]
        with h5py.File(hdf5, "r") as file:
            time = file["data/time"]
            limits = (float(time[0]), float(time[-1]))
        coverage = verify_orbit(config, name, orbit, limits)
        if "orbit_hdf5" in case:
            diagnostic_path = hdf5.parent / case["orbit_hdf5"]
            checksum = hashlib.sha256(diagnostic_path.read_bytes()).hexdigest()
            require(checksum == previous["products"][name]["orbit_hdf5"]["sha256"], "HDF5 orbit hash mismatch")
            with h5py.File(diagnostic_path, "r") as file:
                grid = file["tcb/t"][:]
                require(np.isfinite(grid).all() and np.all(np.diff(grid) > 0), "Invalid HDF5 orbit time grid")
            coverage["separate_hdf5_orbit_grid"] = {
                "time_range_tcb_s": [float(grid[0]), float(grid[-1])],
                "sha256": checksum,
                "used_for_triangle_text_orbit_lookup": False,
            }
        results[name] = {"pn_order": details["pn_order"], "orbit": coverage,
                         "response": segment_tables(config, orbit, coverage["safe_input_sample_range_tcb_s"][0],
                                                    varies=name == "unequal_arm_td")}
    report = {"status": "pass", "configuration_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
              "triangle_simulator_commit": inputs["triangle_simulator_commit"], "static_fd": static_fd(config, inputs),
              "deterministic_tdi": deterministic_tdi(config["frozen_eta_p_string_sign_relative_to_fast_michelson"]),
              "time_domain": results}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
