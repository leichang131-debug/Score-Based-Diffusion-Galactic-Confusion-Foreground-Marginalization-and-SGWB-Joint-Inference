#!/usr/bin/env python3
"""Verify the registered observation, prior and comparison contracts for P3-TDCII.1."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from verify_tdcii_p2_pilot import ROOT, SHARED, digest, file_digest, read
from sgwb_diffusion.data.route_b_features import unpack_xyz
from sgwb_diffusion.data.tdcii_p3_matrix import load_experiment, log_uniform_prior, prior_bounds
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = ROOT / "configs/research/route-a/tdcii-p3-experiment-matrix.json"
EVIDENCE = ROOT / "results/research/route-a/p2-tdcii-handoff"


def pinned(path, revision):
    relative = str(path.relative_to(ROOT))
    old = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{relative}"])
    if path.read_bytes() != old:
        raise ValueError(f"Frozen dependency differs from {revision}: {relative}")
    return file_digest(path)


def verify_prior(cfg, names, published, calibrated, theta):
    bounds = prior_bounds(cfg, names)
    np.testing.assert_array_equal(bounds[:2], published[:2])
    np.testing.assert_array_equal(bounds[2:6], calibrated)
    np.testing.assert_array_equal(bounds[6:], published[6:])
    if np.any(bounds[:, 0] < published[:, 0]) or np.any(bounds[:, 1] > published[:, 1]):
        raise ValueError("Local prior exceeds the paper parameter bounds")
    if not all(np.isfinite(log_uniform_prior(x, bounds)) for x in theta):
        raise ValueError("A registered truth lies outside the prior")
    center = bounds.mean(axis=1)
    for i, (lo, hi) in enumerate(bounds):
        for side, value in ((-1, lo), (1, hi)):
            control = center.copy()
            control[i] = value
            if not np.isfinite(log_uniform_prior(control, bounds)):
                raise ValueError("Closed engineering boundary rejected")
            control[i] = np.nextafter(value, side*np.inf)
            if log_uniform_prior(control, bounds) != -np.inf:
                raise ValueError("Out-of-domain point accepted")
    for invalid in (np.full(10, np.nan), np.full(10, np.inf), np.zeros(9)):
        if log_uniform_prior(invalid, bounds) != -np.inf:
            raise ValueError("Invalid parameter vector accepted")
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(CONFIG)
    revision = cfg["p2_handoff_revision"]
    parameter_path = SHARED / "parameters.json"
    code = ROOT / "src/sgwb_diffusion/data"
    dependencies = [
        EVIDENCE / "verification.json", EVIDENCE / "likelihood-smoke.json", EVIDENCE / "replay.json",
        parameter_path, code / "tdcii_p3_handoff.py",
        ROOT / cfg["likelihoods"]["A-original"]["implementation"],
        ROOT / "results/research/route-a/p2-tdcii-convergence/verification.json",
        SHARED / "tdcii-observation-windows.json",
    ]
    inputs = {str(path.relative_to(ROOT)): pinned(path, revision) for path in dependencies}
    handoff = read(dependencies[0])
    smoke = read(dependencies[1])
    checksum = file_digest(args.archive)
    ensemble_checksum = file_digest(args.ensemble)
    if (handoff["status"] != "frozen_two_day_engineering_inputs" or smoke["status"] != "pass"
            or smoke["manifest_sha256"] != file_digest(dependencies[0])
            or checksum != handoff["archive"]["sha256"] or checksum != smoke["archive_sha256"]
            or ensemble_checksum != handoff["parent_input_sha256"]["ensemble"]):
        raise ValueError("P2.8 manifest, smoke report or frozen observations do not agree")
    scope = cfg["scope"]
    conditions = handoff["conditions"]
    convergence = read(dependencies[-2])["recommendation"]
    window = read(dependencies[-1])["presets"][scope["preset"]]
    if (scope["source_count"] != convergence["guarded_rows"]
            or scope["source_guard_each_edge_hz"] != convergence["carrier_guard_each_edge_hz"]
            or handoff["controlled"]["source_rows_sha256"] != convergence["guarded_row_ids_sha256"]
            or scope["requested_band_hz"] != window["band_hz"]):
        raise ValueError("Source selection or analysis band differs from P2")
    if (scope["geometry"] != conditions["geometry"] or scope["preset"] != conditions["preset"]
            or scope["source_screening_noise_code"] != conditions["noise_code"]
            or scope["sgwb_polarization_average_to_sum"] != conditions["sgwb_average_to_sum"]
            or abs(scope["fft_psd_factor"] - conditions["fft_psd_factor"]) > 1e-12):
        raise ValueError("P3 scope disagrees with the frozen P2 inputs")
    contract = ParameterContract.load(parameter_path)
    names = list(contract.names)
    with np.load(args.archive, allow_pickle=False) as a, np.load(args.ensemble, allow_pickle=False) as cohort:
        theta = a["theta"]
        frequency, time = a["frequency"], a["time_tcb_s"]
        np.testing.assert_array_equal(a["parameter_names"], names)
        np.testing.assert_array_equal(a["points"], handoff["controlled"]["points"])
        np.testing.assert_array_equal(a["realization_ids"], handoff["controlled"]["representative_ids"])
        np.testing.assert_array_equal(theta[0], contract.injection)
        np.testing.assert_array_equal(theta, cohort["theta"])
        np.testing.assert_array_equal(frequency, cohort["frequency"])
        np.testing.assert_array_equal(time, cohort["time_tcb_s"])
        bounds = verify_prior(cfg, names, np.array(contract.prior_bounds), a["galactic_parameter_box_code"], theta)
        if (not np.all(np.diff(time.ravel()) == scope["cadence_seconds"])
                or time.shape[0] != scope["days"] or len(frequency) != scope["retained_bins_per_day"]
                or np.any(np.diff(frequency) <= 0)
                or not np.all((frequency >= scope["requested_band_hz"][0]) & (frequency <= scope["requested_band_hz"][1]))
                or digest(time, "<i8") != conditions["time_sha256"]
                or digest(frequency, "<f8") != conditions["frequency_sha256"]):
            raise ValueError("Invalid time or frequency coordinates for this matrix")
        if cfg["observations"]["regression_points"] != [str(a["points"][0]), str(a["points"][2])]:
            raise ValueError("Regression point order differs from frozen injections")
        ids = cohort["realization_id"]
        if len(ids) != handoff["controlled"]["full_pairs_per_point_in_parent_archive"]:
            raise ValueError("Unexpected parent cohort size")
        select = np.searchsorted(ids, a["realization_ids"])
        np.testing.assert_array_equal(ids[select], a["realization_ids"])
        for i, law in enumerate(("G", "P")):
            np.testing.assert_array_equal(a["controlled_fft_xyz"][:, :, i], cohort[law + "_fft_xyz"][:, select])
    models = ("A-original", "A-matched", "A-correlated")
    expected_matrix = [(f"E{i}", law, model) for i, (model, law) in enumerate(
        ((model, law) for model in models for law in ("G", "P")), 1)]
    if [(e["id"], e["law"], e["likelihood"]) for e in cfg["experiments"]] != expected_matrix:
        raise ValueError("Expected the six registered matched comparisons")
    seeds = [cfg["sampling"][key] for key in ("smoke_seed", "primary_seed", "repeat_seed")]
    if len(set(seeds)) != 3 or cfg["finite_window_ablation"]["allow_different_coordinates_in_comparison"]:
        raise ValueError("Repeated sampler seed or unmatched ablation coordinates")
    selected_ids = [cfg["observations"][key]["realization_id"]
                    for key in ("primary_interior_pair", "secondary_interior_pair")]
    if selected_ids != handoff["controlled"]["representative_ids"] or len(set(selected_ids)) != 2:
        raise ValueError("Diagnostic cases must use both frozen independent realization IDs")
    evidence = {}
    for selection in ("primary_interior_pair", "secondary_interior_pair"):
        observations, evidence[selection] = {}, {}
        expected_selection = cfg["observations"][selection]
        if expected_selection["point"] != "box_midpoint":
            raise ValueError("Diagnostic pair must use the registered interior point")
        for eid, law, name in expected_matrix:
            loaded = load_experiment(CONFIG, args.archive, eid, selection)
            d = loaded["case"]
            fft = d["data/fft_xyz"]
            np.testing.assert_array_equal(unpack_xyz(d["data/packed_xyz"]), fft)
            np.testing.assert_array_equal(d["data/obs_csd_star"], fft.conj()[..., :, None]*fft[..., None, :])
            truth = d["parameters_true"]
            if not np.all((truth > bounds[:, 0]) & (truth < bounds[:, 1])):
                raise ValueError("P3 diagnostic truth is not strictly interior")
            np.testing.assert_array_equal(loaded["prior_bounds_code"], bounds)
            obs_sha = digest(fft, "<c16")
            if observations.setdefault(law, obs_sha) != obs_sha:
                raise ValueError("A likelihood was assigned a different observation")
            evidence[selection][eid] = {"law": law, "likelihood": name, "fft_sha256": obs_sha,
                                        "truth_code": truth.tolist(), "likelihood_state": loaded["likelihood_state"]}
        if observations["G"] == observations["P"]:
            raise ValueError("G and P must be distinct observations")

    official = handoff["official_diagnostics"]
    if any(entry["synthetic_ten_parameter_truth"] is not None for entry in official["releases"].values()):
        raise ValueError("Official benchmark cannot inherit controlled truth")
    report = {
        "status": "pass_matrix_and_parameter_domain_frozen", "p2_handoff_revision": revision,
        "config_sha256": file_digest(CONFIG), "pinned_dependency_sha256": inputs,
        "fixture_sha256": checksum, "ensemble_sha256": ensemble_checksum, "scope": scope,
        "code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in (
            Path(__file__).resolve(), code / "tdcii_p3_matrix.py")},
        "frequency_sha256": conditions["frequency_sha256"], "time_sha256": conditions["time_sha256"],
        "source_rows_sha256": handoff["controlled"]["source_rows_sha256"],
        "parameter_names": names, "prior_bounds_code": bounds.tolist(),
        "prior_boundary_controls": {"exact_boundaries_accepted": 20, "adjacent_outside_points_rejected": 20,
                                    "invalid_vectors_rejected": 3},
        "obs_comparisons": evidence, "sampler_seeds": cfg["sampling"], "official_diagnostics": official,
        "next_gate": "P3-TDCII.2",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"])


if __name__ == "__main__":
    main()
