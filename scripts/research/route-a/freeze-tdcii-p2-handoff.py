#!/usr/bin/env python3
"""Freeze verified two-day TDC II inputs and an independent official comparison."""

import argparse
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

from verify_tdcii_p2_pilot import ROOT, SHARED, SIMULATOR, digest, file_digest, read
from sgwb_diffusion.data.tdcii_p3_handoff import load_controlled_case
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables
from sgwb_diffusion.physics.tdcii_sgwb import POLARIZATION_AVERAGE_TO_SUM

ROUTE = ROOT / "configs/research/route-a"
RESULTS = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p3-handoff.json"

REPORTS = {
    "P2-TDCII.1–.3": ("p2-tdcii-pilot/response.json", "pass"),
    "P2-TDCII.4": ("p2-tdcii-calibration/controlled.json", "pass_controlled_two_day_equal_arm"),
    "P2-TDCII.5": ("p2-tdcii-convergence/verification.json", "pass_two_day_equal_arm"),
    "P2-TDCII.5_archive": ("p2-tdcii-convergence/artifact-check.json", "pass"),
    "P2-TDCII.6": ("p2-tdcii-paired/verification.json", "pass_first_controlled_gp_pair"),
    "P2-TDCII.6_normalization": ("p2-tdcii-paired/sgwb-normalization.json", "pass"),
    "P2-TDCII.6_scope": ("p2-tdcii-validity-scope/verification.json", "pass_two_day_engineering_scope"),
    "P2-TDCII.7": ("p2-tdcii-ensemble/verification.json", "pass_two_day_ensemble"),
    "P2-TDCII.7_replay": ("p2-tdcii-ensemble/replay.json", "pass"),
}


def freeze_evidence(revision):
    reports, fingerprints = {}, {}
    for key, (suffix, expected) in REPORTS.items():
        path = RESULTS / suffix
        relative = str(path.relative_to(ROOT))
        frozen = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{relative}"])
        if path.read_bytes() != frozen:
            raise ValueError(f"Evidence at {relative} differs from the registered revision")
        report = read(path)
        if report["status"] != expected:
            raise ValueError(f"{key} has not passed")
        reports[key] = report
        fingerprints[key] = {"path": relative, "status": expected, "sha256": file_digest(path)}
    return reports, fingerprints


def released_observations(policy, configs, layout, times, frequency, expected):
    """Read separately labelled release data with their own original metadata."""
    count = layout["raw_samples_per_segment"]
    components = ("XYZ", "foreground", "noise", "sgwb")
    all_fft, details = [], {}
    for geometry in policy["official_geometries"]:
        settings = configs["configurations"][geometry]
        path = ROOT / configs["data_roots"]["local_" + settings["product_root"]] / settings["tdcii_product"]
        sha = file_digest(path)
        if sha != expected[geometry]["sha256"]:
            raise ValueError(f"Official data differs from P2.7: {geometry}")
        with h5py.File(path, "r") as h5:
            spectra = []
            for j, start in enumerate(layout["raw_start_indices"]):
                np.testing.assert_array_equal(h5["data/time"][start:start + count], times[j])
            for key in components:
                xyz = np.stack([h5[f"data/{key}"][:, a:a + count].T for a in layout["raw_start_indices"]])
                d = tdcii_spectra(xyz, layout)
                np.testing.assert_array_equal(d.frequency, frequency)
                spectra.append(d.fft_xyz)
        error = np.max(np.abs(sum(spectra[1:]) - spectra[0])) / np.max(np.abs(spectra[0]))
        if error > 1e-12:
            raise ValueError(f"Official Fourier closure failed: {geometry}")
        all_fft.append(spectra)
        details[geometry] = {"product": path.name, "sha256": sha, "truth_location": "data/parameters",
                             "synthetic_ten_parameter_truth": None,
                             "relative_fourier_closure": float(error)}
    return np.array(all_fft), details, np.array(components)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--convergence", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = read(CONFIG)
    reports, evidence = freeze_evidence(policy["p2_evidence_revision"])
    cal, conv, pair, ens = (reports[f"P2-TDCII.{stage}"] for stage in (4, 5, 6, 7))
    corrected_sha = pair["hdf5_artifact"]["sha256"]
    if (corrected_sha != ens["p2_6_pair_sha256"]
            or corrected_sha != reports["P2-TDCII.6_normalization"]["corrected_hdf5_sha256"]
            or corrected_sha != reports["P2-TDCII.6_scope"]["corrected_pair_sha256"]
            or conv["artifact_sha256"] != ens["p2_5_archive_sha256"]
            or conv["artifact_sha256"] != pair["parent_archive_sha256"]
            or conv["artifact_sha256"] != reports["P2-TDCII.5_archive"]["archive_sha256"]
            or ens["artifact"]["sha256"] != reports["P2-TDCII.7_replay"]["archived_run_sha256"]
            or not all(conv["gates"].values())
            or not all(ens["statistical_checks"][key] for key in ("compatibility_pass", "auto_band_precision_pass"))
            or pair["sgwb_polarization_average_to_sum"] != policy["sgwb_average_to_sum"]
            or ens["physical_sgwb_polarization_convention"] != policy["sgwb_average_to_sum"]):
        raise ValueError("P2 evidence chain or acceptance gates disagree")
    for asset, checksum in ((args.pair, corrected_sha), (args.ensemble, ens["artifact"]["sha256"]),
                            (args.convergence, conv["artifact_sha256"])):
        if file_digest(asset) != checksum:
            raise ValueError(f"Frozen input hash mismatch: {asset}")

    inputs = read(SHARED / "tdcii-p1-input-contract.json")
    windows = read(SHARED / "tdcii-observation-windows.json")
    detector = read(SHARED / "tdcii-detector-contract.json")
    pair_cfg = read(ROUTE / "tdcii-p2-paired.json")
    if policy["preset"] != pair_cfg["preset"] or policy["controlled_geometry"] != pair_cfg["geometry"]:
        raise ValueError("P3 fixture geometry or window differs from P2.6")
    params = read(ROOT / inputs["parameter_contract"])["parameters"]
    names = np.array([p["name"] for p in params])
    pilot = read(ROUTE / "tdcii-p2-pilot.json")
    physical_reference = read(ROOT / pilot["calibration"]["reference_config"])
    if file_digest(ROOT / pilot["calibration"]["reference_config"]) != cal["foreground_reference_sha256"]:
        raise ValueError("The physical foreground constants differ from P2.4")

    from Triangle.Constants import C
    from Triangle.Orbit import Orbit

    geometry = policy["controlled_geometry"]
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for directory, hashes in ((orbit_dir, cal["orbit_sha256"]), (SIMULATOR, cal["triangle_source_sha256"])):
        for name, sha in hashes.items():
            if file_digest(directory / name) != sha:
                raise ValueError(f"Pinned Triangle input changed: {name}")
    layout = tdcii_window(windows, policy["preset"], detector["static_fd"]["nominal_arm_length_m"], C)
    frequency = layout["frequency_grid_hz"][layout["rfft_bin_indices"]]
    times = (layout["raw_start_indices"][:, None]+np.arange(layout["raw_samples_per_segment"]))*layout["cadence_s"]
    if (digest(frequency, "<f8") != ens["frequency_sha256"]
            or digest(times, "<i8") != pair["time_sha256"] or len(frequency) != 395):
        raise ValueError("The P1 time/frequency grid differs from P2")
    with np.load(args.ensemble, allow_pickle=False) as data, np.load(args.convergence, allow_pickle=False) as cached:
        np.testing.assert_array_equal(data["frequency"], frequency)
        np.testing.assert_array_equal(data["time_tcb_s"], times)
        np.testing.assert_array_equal(data["parameter_names"], names)
        np.testing.assert_array_equal(data["theta"], ens["theta"])
        if policy["points"] != ens["points"] or policy["laws"] != ["G", "P"]:
            raise ValueError("Point or law order differs from P2.7")
        ids = np.array(policy["representative_realization_ids"])
        select = np.searchsorted(data["realization_id"], ids)
        np.testing.assert_array_equal(data["realization_id"][select], ids)
        shared = data["common_component_fft_xyz"][:, select]
        fg = np.stack([data[law + "_fft_xyz"][:, select] for law in ("foreground_G", "foreground_P")], axis=2)
        total = np.stack([data[law + "_fft_xyz"][:, select] for law in policy["laws"]], axis=2)
        np.testing.assert_array_equal(total, fg + shared.sum(axis=2)[:, :, None])
        if not np.isfinite(total).all():
            raise ValueError("Nonfinite fixture FFT")
        q = data["fft_psd_factor"].item()
        if abs(q - policy["fft_psd_factor"]) > 1e-12:
            raise ValueError("Unexpected Hann FFT factor")
        theta = data["theta"]
        foreground_cov = data["analytic_foreground_csd_star"]
        cache = np.array([cached[point + "_recommended_csd"] for point in policy["points"]])
        cov_error = float(np.max(np.abs(foreground_cov - cache)) / np.max(np.abs(cache)))
        if cov_error > 1e-10:
            raise ValueError("P2.7 foreground covariance disagrees with P2.5")
        probes = {name: data[name] for name in ("probe_covariance", "probe_pseudocovariance")}

    ns = pair_cfg["sky_quadrature"]
    nodes, weights = np.polynomial.legendre.leggauss(ns["latitude_nodes"])
    lon_n = ns["longitude_nodes"]
    sky = [(2*np.pi*i/lon_n, np.arcsin(x), w/(2*lon_n))
           for i in range(lon_n) for x, w in zip(nodes, weights)]
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    tables = snapshot_xyz_tables(midpoint_sensitivity(orbit, times[0, 0], times.size*layout["cadence_s"]),
                                 frequency, sky)
    if POLARIZATION_AVERAGE_TO_SUM != policy["sgwb_average_to_sum"]:
        raise ValueError("Unexpected SGWB response conversion")
    tables["response"] *= POLARIZATION_AVERAGE_TO_SUM
    official, released_report, released_components = released_observations(
        policy, inputs, layout, times, frequency, ens["official_comparison"]["published"])
    fixed = {
        "points": np.array(policy["points"]), "realization_ids": ids, "laws": np.array(policy["laws"]),
        "parameter_names": names, "theta": theta, "time_tcb_s": times, "frequency": frequency,
        "fft_psd_factor": np.asarray(q), "controlled_fft_xyz": total, "controlled_foreground_fft_xyz": fg,
        "controlled_shared_component_fft_xyz": shared, "foreground_csd_star_at_truth": foreground_cov,
        "official_fft_xyz": official, "official_geometries": np.array(policy["official_geometries"]),
        "official_components": released_components, "probe_bin_positions": np.array(ens["probe_bin_positions"]),
        "hubble_si": np.asarray(physical_reference["target_hubble_s_inv"]),
        "galactic_parameter_box_code": np.array(cal["parameter_box_code"]),
        **{f"table_{name}": value for name, value in tables.items()}, **probes,
    }
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.archive, **fixed)
    with np.load(args.archive, allow_pickle=False) as restored:
        for key, value in fixed.items():
            np.testing.assert_array_equal(restored[key], value)
    for i, j, k in np.ndindex(*total.shape[:3]):
        d = load_controlled_case(args.archive, policy["points"][i], ids[j], policy["laws"][k])
        np.testing.assert_array_equal(d["data/fft_xyz"], total[i, j, k])
        np.testing.assert_array_equal(d["parameters_true"], theta[i])
    result = {
        "status": "frozen_two_day_engineering_inputs", "configuration_sha256": file_digest(CONFIG),
        "p2_evidence_revision": policy["p2_evidence_revision"], "audited_gates": evidence,
        "code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in (
            Path(__file__).resolve(), ROOT/"src/sgwb_diffusion/data/tdcii_p3_handoff.py")},
        "parent_input_sha256": {"ensemble": ens["artifact"]["sha256"], "pair": corrected_sha,
                                "convergence": conv["artifact_sha256"]},
        "conditions": {"geometry": geometry, "preset": policy["preset"], "noise_code": theta[0, :2].tolist(),
                       "frequency_sha256": digest(frequency, "<f8"), "time_sha256": digest(times, "<i8"),
                       "fft_psd_factor": q, "sgwb_average_to_sum": POLARIZATION_AVERAGE_TO_SUM,
                       "covariance_fft_relative_error_vs_p2_5": cov_error},
        "controlled": {"points": policy["points"], "representative_ids": ids.tolist(), "laws": policy["laws"],
                       "full_pairs_per_point_in_parent_archive": ens["rng"]["independent_pairs_per_point"],
                       "source_rows_sha256": ens["source_row_ids_sha256"]},
        "official_diagnostics": {"physical_definition": inputs["published_benchmark"], "releases": released_report},
        "likelihood_scope": {"original": "static midpoint PSD tables with summed polarization",
                             "matched_reference": "three fixed injected parameter points only",
                             "correlated_reference": "probe moments for diagnostics; full likelihood is a P3 task"},
        "archive": {"file": args.archive.name, "sha256": file_digest(args.archive),
                    "shapes": {name: list(value.shape) for name, value in fixed.items()}, "readback": "exact"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["status"])


if __name__ == "__main__":
    main()
