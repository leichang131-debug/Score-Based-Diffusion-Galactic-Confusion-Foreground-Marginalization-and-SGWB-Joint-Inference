#!/usr/bin/env python3
"""Check the physical scope of the corrected two-day TDC II observations."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.physics.foreground import source_amplitude_weights
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

CONFIG = ROOT / "configs/research/route-a/tdcii-p2-validity-scope.json"
ROUTE = ROOT / "results/research/route-a"


def pinned(path, revision):
    old = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path.relative_to(ROOT)}"])
    if path.read_bytes() != old:
        raise ValueError(f"Audit input changed: {path.name}")
    return read(path)


def sky_grid(lat_n, lon_n):
    nodes, weights = np.polynomial.legendre.leggauss(lat_n)
    return [(2 * np.pi * k / lon_n, np.arcsin(x), w / (2 * lon_n))
            for k in range(lon_n) for x, w in zip(nodes, weights)]


def covariance_components(orbit, time, f, sky, theta, hubble):
    tf = snapshot_xyz_tables(midpoint_sensitivity(orbit, time, 0), f, sky)
    _, ast, sw = spectrum_components(f, theta)
    return {"ACC": (theta[0] * 1e-15)**2 * tf["acc_transfer"],
            "OMS": (theta[1] * 1e-12)**2 * tf["oms_transfer"],
            "AST": sgwb_xyz_psd(f, ast, tf["response"], hubble),
            "SW": sgwb_xyz_psd(f, sw, tf["response"], hubble)}


def deviation(a, base, transform):
    relative = np.linalg.norm(a - base, axis=(-2, -1)) / np.linalg.norm(base, axis=(-2, -1))
    diagonal = np.einsum("ci,fij,cj->fc", transform.conj(), a, transform).real
    base_diagonal = np.einsum("ci,fij,cj->fc", transform.conj(), base, transform).real
    if not np.all(np.isfinite(relative)) or np.any(base_diagonal <= 0):
        raise ValueError("Invalid covariance for per-channel comparisons")
    return {"max_per_bin_xyz_relative_frobenius": float(np.max(relative)),
            "max_per_bin_aet_relative_psd": np.max(np.abs(diagonal / base_diagonal - 1), axis=0).tolist()}


def check_midpoint(orbit, layout, config, pair_config, theta, hubble):
    from Triangle.TDI import AETfromXYZ

    transform = np.asarray(AETfromXYZ(*np.eye(3)))
    f = layout["frequency_grid_hz"][layout["rfft_bin_indices"]]
    step = layout["cadence_s"]
    start = int(layout["raw_start_indices"][0] * step)
    duration = step * layout["raw_samples_per_segment"] * len(layout["raw_start_indices"])
    quadrature = pair_config["sky_quadrature"]
    nominal_sky = sky_grid(quadrature["latitude_nodes"], quadrature["longitude_nodes"])
    refined_sky = sky_grid(*config["refined_sky_nodes"])
    center = start + duration / 2
    baseline = covariance_components(orbit, center, f, nominal_sky, theta, hubble)
    refined = covariance_components(orbit, center, f, refined_sky, theta, hubble)
    refinement = {key: deviation(baseline[key], refined[key], transform) for key in baseline}
    comparisons = []
    for fraction in config["window_fractions"]:
        time = start + fraction * duration
        snapshot = covariance_components(orbit, time, f, refined_sky, theta, hubble)
        comparisons.append({"tcb_s": time, "components": {
            key: deviation(snapshot[key], baseline[key], transform) for key in baseline}})
    checks = [refinement] + [item["components"] for item in comparisons]
    passed = all(
        value["max_per_bin_xyz_relative_frobenius"] <= config["maximum_relative_csd_change"]
        and max(value["max_per_bin_aet_relative_psd"]) <= config["maximum_relative_aet_diagonal_change"]
        for item in checks for value in item.values())
    return {"status": "pass_snapshot_comparison" if passed else "snapshot_threshold_exceeded",
            "frequency_sha256": digest(f, "<f8"), "retained_bins": len(f),
            "sky_refinement_same_midpoint": refinement, "time_comparisons": comparisons,
            "scope": "instantaneous frequency-domain covariance comparison, not an end-to-end moving-link simulation"}


def check_noise(catalogue, pool, convergence, band_edges, calibration, reference, generator, noise_points, nominal):
    with np.load(pool, allow_pickle=False) as data, np.load(convergence, allow_pickle=False) as c:
        pool_ids = data["row_ids"][:]
        base_snr = data["base_screening_snr"][:]
        ids = c["recommended_guarded_row_ids"][:]
        uncut_power = c["recommended_uncut_band_power"][:]
    index = np.searchsorted(pool_ids, ids)
    np.testing.assert_array_equal(pool_ids[index], ids)
    f = catalogue[ids, 1]
    corner = calibration["physical_points"]["max_target_box_corner"]["theta_gb"]
    weights = controlled_band_weights(corner, band_edges, uncut_power, calibration["parameter_box_code"],
                                       reference["target_hubble_s_inv"], reference["target_reference_frequency_hz"])
    weighted = base_snr[index] * source_amplitude_weights(f, band_edges, weights)
    threshold = calibration["screening_snr_limit_after_margin"]

    def psd(noise):
        return generator.PSD_A2(f, sacc=noise[0] * 1e-15, soms=noise[1] * 1e-12)

    nominal_psd = psd(nominal)
    measurements = []
    for noise in noise_points:
        rho = weighted * np.sqrt(nominal_psd / psd(noise))
        measurements.append({"noise_code": noise, "max_snr": float(max(rho)),
                             "sources_at_or_above_margin_threshold": int(np.sum(rho >= threshold)),
                             "sources_at_or_above_snr_7": int(np.sum(rho >= 7))})
    return {"status": "reference_scope_only", "tested_guarded_sources": len(ids), "max_power_theta_gb": corner,
            "margin_threshold": threshold, "nominal_noise_code": nominal,
            "minimum_common_noise_amplitude_scale_for_same_screening_cut": float(max(weighted) / threshold),
            "measurements": measurements,
            "scope": "same approximate carrier-frequency A/E instrumental PSD statistic used for P2.4"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--convergence", required=True, type=Path)
    parser.add_argument("--pair", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(CONFIG)
    revision = cfg["paired_revision"]
    pair = pinned(ROUTE / "p2-tdcii-paired/verification.json", revision)
    p24 = pinned(ROUTE / "p2-tdcii-calibration/controlled.json", revision)
    p25 = pinned(ROUTE / "p2-tdcii-convergence/verification.json", revision)
    pair_cfg = pinned(ROOT / "configs/research/route-a/tdcii-p2-paired.json", revision)
    pilot, handoff, inputs, catalogue, _ = frozen_inputs(args.bright_map)
    if (file_digest(args.pool) != p24["pool"]["sha256"] or file_digest(args.convergence) != p25["artifact_sha256"]
            or file_digest(args.pair) != pair["hdf5_artifact"]["sha256"] or pair["sgwb_polarization_average_to_sum"] != 2):
        raise ValueError("Expected the pinned source pool, convergence data and corrected P2.6 pair")
    for key in ("geometry", "preset"):
        if cfg["scope"][key] != pair_cfg[key]:
            raise ValueError("Audit observation scope differs from P2.6")
    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB

    detector = read(ROOT / handoff["detector_contract"])
    windows = read(ROOT / handoff["window_contract"])
    geometry = cfg["scope"]["geometry"]
    if cfg["scope"]["noise_definition"] != "figure_8_injection":
        raise ValueError("The registered source pool uses the Figure 8 reference noise")
    arm = detector["static_fd"]["nominal_arm_length_m"]
    layout = tdcii_window(windows, cfg["scope"]["preset"], arm, C)
    tcb = ((layout["raw_start_indices"][:, None] + np.arange(layout["raw_samples_per_segment"]))
           * layout["cadence_s"]).ravel()
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for name, expected in p24["orbit_sha256"].items():
        if file_digest(orbit_dir / name) != expected:
            raise ValueError(f"Unexpected orbit file: {name}")
    for name, expected in p24["triangle_source_sha256"].items():
        if file_digest(SIMULATOR / name) != expected:
            raise ValueError(f"Unexpected Triangle implementation: {name}")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    generator = TDIFlyGB(orbit, xyz2_p_strings(), tcb, Nsparse=16, drop_points=pilot["waveform_drop_points"])
    reference = read(ROOT / pilot["calibration"]["reference_config"])
    theta = np.asarray(pair["theta"])
    midpoint = check_midpoint(orbit, layout, cfg["midpoint_audit"], pair_cfg, theta, reference["target_hubble_s_inv"])
    if midpoint["frequency_sha256"] != pair["frequency_sha256"]:
        raise ValueError("Midpoint audit frequency grid differs from P2.6")
    noise = check_noise(catalogue, args.pool, args.convergence, p24["bands_hz"], p24, reference, generator,
                        cfg["noise_audit_points_code"], theta[:2].tolist())
    nominal = [p for p in noise["measurements"] if p["noise_code"] == noise["nominal_noise_code"]]
    if len(nominal) != 1 or nominal[0]["sources_at_or_above_margin_threshold"]:
        raise ValueError("Reference noise source screening failed")

    parameters = read(ROOT / inputs["parameter_contract"])["parameters"]
    box = np.array(p24["parameter_box_code"])
    prior = np.array([p["prior_bounds_code"] for p in parameters[2:6]])
    at_boundary = (theta[2:6] == box[:, 0]) | (theta[2:6] == box[:, 1])
    interior = np.array(p24["physical_points"]["box_midpoint"]["theta_gb"])
    if not np.all((box[:, 0] < interior) & (interior < box[:, 1])):
        raise ValueError("Registered interior point is outside the calibrated box")
    peak = 10**theta[-1]
    frequency_scope = {}
    for preset in (cfg["scope"]["preset"], cfg["expanded_frequency_diagnostic"]):
        window = tdcii_window(windows, preset, arm, C)
        frequency = window["frequency_grid_hz"][window["rfft_bin_indices"]]
        frequency_scope[preset] = {"retained_bins_per_day": len(frequency),
                                   "frequency_min_hz": float(min(frequency)), "frequency_max_hz": float(max(frequency)),
                                   "bins_below_peak": int(np.sum(frequency < peak)),
                                   "bins_above_peak": int(np.sum(frequency > peak))}
    report = {
        "status": "pass_two_day_engineering_scope" if midpoint["status"] == "pass_snapshot_comparison" else "hold",
        "paired_revision": revision, "scope": cfg["scope"], "config_sha256": file_digest(CONFIG),
        "audit_code_sha256": file_digest(Path(__file__)), "corrected_pair_sha256": file_digest(args.pair),
        "pool_sha256": file_digest(args.pool), "convergence_sha256": file_digest(args.convergence),
        "midpoint": midpoint, "source_detectability": noise,
        "galactic_calibration": {"parameter_names": p24["parameter_names"], "local_bounds_code": box.tolist(),
                                 "prior_volume_fraction": float(np.prod(np.diff(box) / np.diff(prior))),
                                 "figure_8_is_on_boundary_by_coordinate": at_boundary.tolist(),
                                 "available_strictly_interior_point_code": interior.tolist()},
        "sound_wave_peak_hz": float(peak), "frequency_coverage": frequency_scope,
        "coverage_decision": {"current_peak_frequency_recovery": "outside_verified_scope",
                              "expanded_window_pair": "requires_its_own_source_screening_and_response_validation",
                              "formal_original_prior_training": "requires_physical_calibration_or_a_restricted_inference_prior",
                              "moving_link_long_duration": "requires_independent_validation"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"])


if __name__ == "__main__":
    main()
