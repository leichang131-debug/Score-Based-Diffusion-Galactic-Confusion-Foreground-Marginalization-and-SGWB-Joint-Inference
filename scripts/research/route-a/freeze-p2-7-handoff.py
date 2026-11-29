#!/usr/bin/env python3
"""Package the verified four-day G/P pair and test the P3 Gaussian interface."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from pilot_inputs import MANIFEST, ROOT, UPSTREAM, digest, read_json, require
from sgwb_diffusion.likelihoods.gaussian import make_gaussian_loglike
from sgwb_diffusion.physics.parameters import ParameterContract


CONFIG = ROOT / "configs/research/route-a/p2.7-p3-handoff.json"
SHARED = ROOT / "configs/research/shared"
RESULTS = ROOT / "results/research"
ROUTE = RESULTS / "route-a"
TABLE_KEYS = ("response", "acc_transfer", "oms_transfer")


def checked_evidence(folder, status):
    evidence = read_json(folder / "verification.json")
    require(evidence["status"] == status, f"Unexpected verification status: {folder}")
    return evidence


def load_pair(config):
    manifest = read_json(MANIFEST)
    multiday = checked_evidence(ROUTE / "p2.3-256-source-multiday", "pass_256_sources_four_days")
    p22 = checked_evidence(ROUTE / "p2.2-64-source-day", "pass_dwd_only_64_sources_one_day")
    require(manifest["status"] == "pass_frozen_launch_inputs"
            and multiday["input"]["p2_1_manifest_sha256"] == p22["input"]["p2_1_manifest_sha256"] == digest(MANIFEST),
            "Earlier pilot provenance mismatch")
    guard_dir, pair_dir, ensemble_dir = (ROUTE / name for name in
        ("p2.4-frequency-guard", "p2.5-paired-observations", "p2.6-ensemble-validation"))
    guard = checked_evidence(guard_dir, "pilot_band_identified")
    pair = checked_evidence(pair_dir, "pass_first_gaussian_population_pair")
    ensemble = checked_evidence(ensemble_dir, "pass_ensemble_moments")
    require(ensemble["guard_status"] == "pass" and len(ensemble["cases"]) == 3,
            "P2.6 ensemble acceptance mismatch")
    require(guard["days"] == pair["scope"]["days"] == config["days_one_based"], "Days changed")
    require(guard["reference_fit"] == pair["reference_fit"] == config["reference_fit"], "Fit changed")
    require(guard["p2_3_coefficients_sha256"] == multiday["artifacts"]["multiday-coefficients.npz"]["sha256"],
            "Guard multiday provenance mismatch")
    require(pair["inputs"]["p2_1_manifest_sha256"] == digest(MANIFEST)
            and pair["inputs"]["guard_report_sha256"] == digest(guard_dir / "verification.json")
            and ensemble["p2_5_report_sha256"] == digest(pair_dir / "verification.json"),
            "P2 dependency hash mismatch")
    guard_path = guard_dir / guard["artifact"]["file"]
    pair_path = pair_dir / "paired-coefficients.npz"
    stats_path = ensemble_dir / "ensemble-moments.npz"
    require(digest(guard_path) == guard["artifact"]["sha256"] == pair["inputs"]["guard_archive_sha256"],
            "Guard archive changed")
    require(digest(pair_path) == pair["artifacts"][pair_path.name]["sha256"], "Pair archive changed")
    require(digest(stats_path) == ensemble["artifacts"][stats_path.name]["sha256"], "Ensemble archive changed")
    require(pair["scope"]["source_count"] == config["population_sources"] == ensemble["sources"]["base"]
            and pair["inputs"]["guarded_rows"] == ensemble["base_rows"],
            "Population source list mismatch")
    with np.load(guard_path, allow_pickle=False) as g:
        all_frequency, mask = g["frequency_hz"], g["recommended_mask"]
        require(int(g["guard_half_widths_microhz"][-1]) == config["source_guard_half_width_microhz"],
                "Guard half width changed")
    require(mask.dtype == np.bool_ and mask.shape == all_frequency.shape, "Invalid shared mask")
    indices = np.flatnonzero(mask)
    index_hash = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
    require(index_hash == guard["recommended_index_sha256"] == pair["inputs"]["pilot_mask_index_sha256"],
            "Mask index hash mismatch")
    require(len(indices) == config["pilot_frequency_bins"], "Wrong mask size")
    with np.load(pair_path, allow_pickle=False) as p, np.load(stats_path, allow_pickle=False) as e:
        frequency = all_frequency[indices]
        np.testing.assert_array_equal(p["frequency_hz"], frequency)
        np.testing.assert_array_equal(e["frequency_hz"], frequency)
        np.testing.assert_array_equal(p["days_one_based"], config["days_one_based"])
        values = {case: p[case] for case in config["cases"]}
        for case, foreground in zip(config["cases"], ("galactic_gaussian", "galactic_population"), strict=True):
            expected = p["shared"] + p[foreground]
            error = float(np.max(np.abs(values[case] - expected)) / np.max(np.abs(values[case])))
            require(error <= 1e-10, f"Shared component mismatch: {case}")
    manifest_paths = (MANIFEST, ROUTE/"p2.2-64-source-day/verification.json",
                      ROUTE/"p2.3-256-source-multiday/verification.json",
                      guard_dir/"verification.json", pair_dir/"verification.json",
                      ensemble_dir/"verification.json", guard_path, pair_path, stats_path)
    return all_frequency, indices, values, pair, {str(p.relative_to(ROOT)): digest(p) for p in manifest_paths}


def load_tables(fit, expected_frequency, indices):
    p11 = read_json(RESULTS / "shared/p1.1-figure-8-provenance/audit.json")
    original = p11["cases"][fit]["author_posterior"]
    h5_path = UPSTREAM / original["path_under_upstream"]
    require(digest(h5_path) == original["sha256"], "Unexpected author HDF5")
    with h5py.File(h5_path, "r") as h5:
        np.testing.assert_array_equal(h5["frequency"][:], expected_frequency)
        require(bool(h5.attrs["table_segment_independent"]), "Expected segment-shared tables")
        views = {}
        for name in TABLE_KEYS:
            full = h5[f"tables/{name}"][:]
            require(full.shape == (len(expected_frequency), 3, 3) and np.isfinite(full).all(),
                    f"Invalid response table: {name}")
            views[name] = full[indices]
        factor = float(h5.attrs["likelihood_factor"])
    return views, factor, {"upstream_path": original["path_under_upstream"],
                           "sha256": original["sha256"], "kind": "fit_081_author_HDF5_response_tables"}


def run_points(config, arrays, point_config, contract, factor, infer):
    truth = np.asarray(contract.injection)
    bounds = np.asarray(contract.prior_bounds)
    evaluation = {}
    for case, packed in arrays.items():
        original = infer.make_loglike(packed, {"likelihood_factor": factor, "segment_days": 1}, backend="jax")
        implementation = make_gaussian_loglike(packed, factor, infer.H0)
        rows = {}
        for key, changes in point_config["points"].items():
            theta = truth.copy()
            for name, value in changes.items():
                theta[contract.names.index(name)] = value
            require(np.all((theta > bounds[:, 0]) & (theta < bounds[:, 1])), f"Outside prior: {key}")
            actual, reference = float(implementation(theta)), float(original(theta))
            error = abs(actual - reference)
            require(np.isfinite([actual, reference]).all() and error <= config["absolute_loglike_tolerance"],
                    f"Invalid likelihood comparison: {case}/{key}")
            rows[key] = {"theta_code": theta.tolist(), "shared_loglike": actual, "upstream_loglike": reference,
                         "absolute_error": error}
        origin = rows["paper_injection"]
        for key, point in rows.items():
            point["shared_delta_from_injection"] = point["shared_loglike"] - origin["shared_loglike"]
            point["upstream_delta_from_injection"] = point["upstream_loglike"] - origin["upstream_loglike"]
            error = abs(point["shared_delta_from_injection"] - point["upstream_delta_from_injection"])
            require(error <= config["absolute_delta_loglike_tolerance"], f"Delta mismatch: {case}/{key}")
            point["absolute_delta_error"] = error
        evaluation[case] = rows
    return evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(CONFIG)
    require(config["cases"] == ["G", "P"] and config["reference_fit"] == "fit_081", "Unexpected comparison")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    all_f, indices, z, pair, evidence = load_pair(config)
    tables, factor, table_source = load_tables(config["reference_fit"], all_f, indices)
    obs = read_json(SHARED / "observation.json")
    np.testing.assert_equal(factor, obs["likelihood_factor"])
    contract = ParameterContract.load(SHARED / "parameters.json")
    np.testing.assert_array_equal(contract.injection, [pair["input_parameters_code"][n] for n in contract.names])
    csd = {case: value.conj()[..., :, None] * value[..., None, :] for case, value in z.items()}
    frequency = all_f[indices]
    arrays = {case: {"frequency": frequency, "data/obs_csd_star": values,
                     **{f"tables/{name}": table for name, table in tables.items()}}
              for case, values in csd.items()}
    expected = (len(config["days_one_based"]), len(indices), 3, 3)
    for case, value in csd.items():
        require(value.shape == expected and np.isfinite(value).all(), f"Invalid CSD: {case}")
        np.testing.assert_allclose(value, value.conj().swapaxes(-1, -2), rtol=1e-13, atol=0)
    sys.path.insert(0, str(UPSTREAM))
    import infer
    import jax
    np.testing.assert_array_equal(contract.names, infer.NAMES)
    p16 = read_json(RESULTS / "shared/p1.6-gaussian-baseline/production-verification.json")
    require(digest(UPSTREAM / "infer.py") == p16["upstream_file_sha256"]["infer.py"],
            "Pinned upstream likelihood changed")
    point_config = SHARED / "gaussian-baseline-check.json"
    comparison = run_points(config, arrays, read_json(point_config), contract, factor, infer)

    values = {"frequency_hz": frequency, "original_retained_bin_indices": indices,
              "days_one_based": np.array(config["days_one_based"]), "likelihood_factor": np.array(factor),
              "hubble_s_inv": np.array(infer.H0),
              "parameter_names": np.array(contract.names), "injection_code": np.array(contract.injection),
              "prior_bounds_code": np.array(contract.prior_bounds),
              **tables, **{f"{case}_csd": array for case, array in csd.items()}}
    archive = out / "p3-engineering-inputs.npz"
    np.savez_compressed(archive, **values)
    with np.load(archive, allow_pickle=False) as check:
        for name, array in values.items():
            np.testing.assert_array_equal(array, check[name])

    result = {"status": "pass_p3_engineering_handoff", "p3_likelihood": config["likelihood"],
              "reference_fit": config["reference_fit"], "backend": f"jax_{jax.default_backend()}_float64",
              "config_sha256": digest(CONFIG), "evidence_sha256": evidence,
              "p1_6_candidate_points_sha256": digest(point_config),
              "response_tables": table_source, "likelihood_factor": factor,
              "population_rows_zero_based": pair["inputs"]["guarded_rows"],
              "component_seed_schedule": pair["seed_schedule_uint32"],
              "shared_xyz_sha256_by_day": [r["shared_xyz_sha256"] for r in pair["pair_checks"]],
              "mask_index_sha256": pair["inputs"]["pilot_mask_index_sha256"],
              "frequency_endpoints_hz": [float(frequency[0]), float(frequency[-1])],
              "shapes": {"observation_per_case": list(expected), "table_per_component": list(tables["response"].shape)},
              "points": comparison, "planned_additional_control": config["planned_additional_control"],
              "artifact": {"file": archive.name, "bytes": archive.stat().st_size, "sha256": digest(archive)}}
    (out / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out}/verification.json")


if __name__ == "__main__":
    main()
