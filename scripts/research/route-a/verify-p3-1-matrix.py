#!/usr/bin/env python3
"""Verify the frozen Route A diagnostic matrix against the P2.7 handoff."""

import hashlib
import json

import numpy as np

from pilot_inputs import ROOT, digest, read_json, require
from sgwb_diffusion.physics.parameters import ParameterContract


CONFIG = ROOT / "configs/research/route-a/p3.1-experiment-matrix.json"


def array_sha256(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes(order="C")).hexdigest()


def main():
    config = read_json(CONFIG)
    pins = config["inputs"]
    paths = {name: ROOT / entry["path"] for name, entry in pins.items()}
    for name, path in paths.items():
        require(digest(path) == pins[name]["sha256"], f"Pinned input changed: {name}")

    handoff = read_json(paths["handoff_verification"])
    ensemble = read_json(paths["ensemble_verification"])
    ensemble_recipe = read_json(paths["ensemble_recipe"])
    observation = read_json(paths["observation_contract"])
    parameters = ParameterContract.load(paths["parameter_contract"])
    scope = config["scope"]
    require(handoff["status"] == "pass_p3_engineering_handoff", "Handoff not accepted")
    require(handoff["reference_fit"] == config["reference_fit"] == observation["primary_case"],
            "Reference fit changed")
    require(pins["handoff_archive"]["sha256"] == handoff["artifact"]["sha256"], "Handoff hash disagreement")
    for name in ("guard_archive", "paired_coefficients", "ensemble_verification"):
        require(pins[name]["sha256"] == handoff["evidence_sha256"][pins[name]["path"]],
                f"Handoff evidence hash disagreement: {name}")
    require(ensemble["status"] == "pass_ensemble_moments" and ensemble["guard_status"] == "pass",
            "Ensemble not accepted")
    require(ensemble["base_rows"] == handoff["population_rows_zero_based"]
            and len(ensemble["base_rows"]) == scope["catalogue_rows"], "Catalogue cohort changed")
    require(ensemble["config_sha256"] == pins["ensemble_recipe"]["sha256"], "Ensemble recipe changed")

    cases = config["observations"]
    control = cases["G_matched"]
    seeds = [control["seed"], config["sampling"]["diagnostic_seed"], config["sampling"]["repeat_seed"],
             ensemble_recipe["phase_seed"], ensemble_recipe["gaussian_seed"]]
    require(len(set(seeds)) == len(seeds), "P3 and ensemble seeds must be distinct")
    require(control["status"] == "planned_p3.3"
            and config["likelihoods"]["A-matched"]["status"] == "planned_p3.4", "Unexpected readiness")
    require(len({case["id"] for case in cases.values()}) == len(cases), "Duplicate observation ID")
    expected_matrix = [
        ("E1", "G", "A-original"), ("E2", "P", "A-original"),
        ("E3", "G_matched", "A-original"), ("E4", "G_matched", "A-matched"), ("E5", "P", "A-matched"),
    ]
    require([(r["id"], r["observation"], r["likelihood"]) for r in config["experiments"]] == expected_matrix,
            "Comparison matrix changed")

    verified_observations = {}
    with (np.load(paths["handoff_archive"], allow_pickle=False) as data,
          np.load(paths["guard_archive"], allow_pickle=False) as guard,
          np.load(paths["paired_coefficients"], allow_pickle=False) as pair):
        frequency = data["frequency_hz"]
        indices = data["original_retained_bin_indices"]
        require(len(indices) == scope["frequency_bins"] and np.all(np.diff(frequency) > 0),
                "Invalid retained frequencies")
        np.testing.assert_array_equal(indices, np.flatnonzero(guard["recommended_mask"]))
        np.testing.assert_array_equal(frequency, guard["frequency_hz"][indices])
        np.testing.assert_array_equal(frequency, pair["frequency_hz"])
        np.testing.assert_array_equal(data["days_one_based"], scope["days_one_based"])
        np.testing.assert_array_equal(data["days_one_based"], pair["days_one_based"])
        np.testing.assert_equal(guard["guard_half_widths_microhz"][-1], scope["source_guard_half_width_microhz"])
        np.testing.assert_equal(data["likelihood_factor"], observation["likelihood_factor"])
        np.testing.assert_array_equal(data["parameter_names"], parameters.names)
        np.testing.assert_array_equal(data["prior_bounds_code"], parameters.prior_bounds)
        np.testing.assert_array_equal(data["injection_code"], parameters.injection)
        mask_hash = array_sha256(indices, "<i8")
        require(mask_hash == handoff["mask_index_sha256"], "Retained mask hash changed")

        shared = pair[control["shared_component_key"]]
        for label in ("G", "P"):
            case = cases[label]
            csd = data[case["archive_key"]]
            z = pair[label]
            require(case["status"] == "frozen" and list(csd.shape) == handoff["shapes"]["observation_per_case"]
                    and np.isfinite(csd).all(), f"Invalid observation: {label}")
            np.testing.assert_array_equal(csd, z.conj()[..., :, None] * z[..., None, :])
            verified_observations[label] = {
                **case, "shape": list(csd.shape), "csd_sha256_complex128_le": array_sha256(csd, "<c16"),
            }

    print(json.dumps({
        "status": "pass_p3_1_experiment_matrix",
        "reference_revision": config["reference_revision"],
        "reference_fit": config["reference_fit"],
        "matrix_sha256": digest(CONFIG),
        "verifier_sha256": digest(ROOT / "scripts/research/route-a/verify-p3-1-matrix.py"),
        "input_sha256_verified": {name: entry["sha256"] for name, entry in pins.items()},
        "scope": scope,
        "parameter_order": list(parameters.names),
        "prior_bounds_code": np.asarray(parameters.prior_bounds).tolist(),
        "injection_code": np.asarray(parameters.injection).tolist(),
        "likelihood_factor": observation["likelihood_factor"],
        "frequency_endpoints_hz": [float(frequency[0]), float(frequency[-1])],
        "frequency_sha256_float64_le": array_sha256(frequency, "<f8"),
        "mask_index_sha256_int64_le": mask_hash,
        "observations": {**verified_observations, "G_matched": control},
        "shared_coefficients_sha256_complex128_le": array_sha256(shared, "<c16"),
        "experiments_ready_for_p3_2": ["E1", "E2"],
        "experiments_pending": {"E3": ["P3.3"], "E4": ["P3.3", "P3.4"], "E5": ["P3.4"]},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
