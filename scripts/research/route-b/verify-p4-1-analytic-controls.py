#!/usr/bin/env python3
"""Freeze and verify the known-answer controls for Route B P4."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b/p4.1-analytic-controls.json"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_replay(paths, replay_dir):
    subprocess.run(
        [sys.executable, str(paths["handoff_verifier"]), "--output", str(replay_dir)],
        cwd=ROOT, check=True,
    )
    report = read_json(replay_dir / "verification.json")
    frozen_report = read_json(paths["handoff_report"])
    require(
        report["status"] == frozen_report["status"] == "pass_p3_8_engineering_handoff_ready_for_p4"
        and report["verified_input_count"] == frozen_report["verified_input_count"],
        "P3.8 replay did not reproduce the accepted status and input count",
    )
    with np.load(paths["handoff_fixtures"], allow_pickle=False) as frozen, np.load(
        replay_dir / frozen_report["artifact"]["name"], allow_pickle=False
    ) as replay:
        require(set(frozen.files) == set(replay.files), "P3.8 fixture keys changed")
        for key in frozen.files:
            np.testing.assert_array_equal(replay[key], frozen[key], err_msg=key)
        fixtures = dict(frozen)
    return fixtures, report


def register_candidates(fixtures, legacy, e5, spec):
    names = fixtures["parameter_names"]
    anchor = fixtures["injection_code"]
    lower, upper = fixtures["prior_bounds_code"].T
    width = upper - lower
    points = {spec["anchor"]: ("anchor", anchor)}
    if spec["include_all_handoff_points"]:
        points.update(
            (key, ("handoff", np.asarray(row["theta_code"])))
            for key, row in legacy.items() if key != "paper_injection"
        )
        np.testing.assert_array_equal(legacy["paper_injection"]["theta_code"], anchor)

    fraction = spec["boundary_offset_fraction"]
    for index, name in enumerate(names):
        for side, value in (("lower", lower[index] + fraction * width[index]),
                            ("upper", upper[index] - fraction * width[index])):
            theta = anchor.copy()
            theta[index] = value
            points[f"edge_{name}_{side}"] = ("axis_edge", theta)

    with np.load(e5, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["parameter_names"], names)
        samples, weights = data["samples"], data["weights"].copy()
    require(np.isfinite(samples).all() and np.isfinite(weights).all()
            and (weights >= 0).all() and weights.sum() > 0, "Invalid E5 weights or samples")
    weights /= weights.sum()
    ridge = [names.tolist().index(name) for name in spec["ridge_coordinates"]]
    center_full = np.average(samples, axis=0, weights=weights)
    centered = (samples[:, ridge] - center_full[ridge]) / width[ridge]
    covariance = (centered * weights[:, None]).T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # Orient the principal direction toward increasing log_fp.
    direction = eigenvectors[:, -1] * np.sign(eigenvectors[-1, -1])
    require(direction[-1] > 0 and eigenvalues[-1] > 0, "Undefined E5 ridge direction")
    for step, label in zip(spec["ridge_steps_prior_scaled_sd"], ("minus", "plus"), strict=True):
        theta = center_full.copy()
        theta[ridge] += step * np.sqrt(eigenvalues[-1]) * direction * width[ridge]
        points[f"e5_sound_wave_ridge_{label}"] = ("E5 pilot ridge", theta)

    peak_index = names.tolist().index("log_fp")
    for value, label in zip(spec["tail_log_fp"], ("lower", "upper"), strict=True):
        theta = center_full.copy()
        theta[peak_index] = value
        points[f"e5_peak_frequency_tail_{label}"] = ("E5-inspired tail stress point", theta)

    require(all(theta.shape == anchor.shape and np.all((theta > lower) & (theta < upper))
                for _, theta in points.values()), "An in-prior candidate falls outside the open prior box")
    require(len({tuple(theta) for _, theta in points.values()}) == len(points), "Duplicate candidates")
    exterior = anchor.copy()
    outside = spec["outside_prior_probe"]
    index = names.tolist().index(outside["coordinate"])
    exterior[index] = lower[index] - outside["fraction_below_lower_edge"] * width[index]
    require(not np.all((exterior >= lower) & (exterior <= upper)), "Outside-prior control is inside")
    return {
        "parameter_names": names.tolist(),
        "prior_bounds_code": fixtures["prior_bounds_code"].tolist(),
        "anchor": spec["anchor"],
        "points": {name: {"role": role, "theta_code": theta.tolist()}
                   for name, (role, theta) in points.items()},
        "outside_prior_probe": {"theta_code": exterior.tolist(), "expected_status": "outside_prior"},
        "ridge_construction": {
            "coordinates": spec["ridge_coordinates"], "center_theta_code": center_full.tolist(),
            "principal_direction_prior_units": direction.tolist(),
            "principal_variance_prior_units": float(eigenvalues[-1]),
        },
    }


def dense_logpdf(value, mean, covariance):
    delta = value - mean
    sign, logdet = np.linalg.slogdet(covariance)
    require(sign == 1, "Nonpositive determinant in analytic fixture")
    quadratic = delta @ np.linalg.solve(covariance, delta)
    return float(-0.5 * (value.size * np.log(2 * np.pi) + logdet + quadratic))


def analytic_controls(spec, affine, tolerances):
    variances = np.asarray(spec["variances"])
    reference = np.diag(variances)
    target = reference.copy()
    pairs = spec["cross_block_pairs"]
    for pair in pairs:
        i, j = pair["indices"]
        target[i, j] = target[j, i] = pair["correlation"] * np.sqrt(variances[i] * variances[j])
    np.linalg.cholesky(target)
    W = np.kron(np.eye(2), affine["matrix"])
    center = np.tile(affine["scaled_center"], 2)
    transformed_mean = -W @ center
    log_jacobian = np.linalg.slogdet(W)[1]
    zero = np.zeros_like(center)
    cases = {}
    atol = tolerances["toy_log_density_absolute"]
    for name, probe in spec["probes"].items():
        y = np.asarray(probe)
        z = y / np.sqrt(variances)
        # Independent closed forms in stored coordinates. Each distinct pair
        # replaces two scalar Gaussian factors by their bivariate density.
        log_g = float(-0.5 * np.sum(np.log(2 * np.pi * variances) + z**2))
        log_r = 0.0
        for pair in pairs:
            i, j = pair["indices"]
            rho = pair["correlation"]
            log_r -= 0.5 * (
                np.log1p(-rho**2)
                + (rho**2 * (z[i]**2 + z[j]**2) - 2 * rho * z[i] * z[j]) / (1 - rho**2)
            )
        x = W @ (y - center)
        WGW, WTW = W @ reference @ W.T, W @ target @ W.T
        direct_g = dense_logpdf(y, zero, reference)
        direct_target = dense_logpdf(y, zero, target)
        affine_g = dense_logpdf(x, transformed_mean, WGW) + log_jacobian
        affine_target = dense_logpdf(x, transformed_mean, WTW) + log_jacobian
        zero_correction = dense_logpdf(y, zero, reference.copy()) - direct_g
        np.testing.assert_allclose([direct_g, affine_g], log_g, rtol=0, atol=atol)
        np.testing.assert_allclose([direct_target, affine_target], log_g + log_r, rtol=0, atol=atol)
        np.testing.assert_allclose(
            [direct_target - direct_g, affine_target - affine_g], log_r, rtol=0, atol=atol
        )
        np.testing.assert_allclose(zero_correction, 0.0, rtol=0, atol=atol)
        cases[name] = {
            "y": y.tolist(), "x": x.tolist(), "expected_log_g": log_g,
            "expected_log_null": log_g, "expected_log_r_null": 0.0,
            "expected_log_target": float(log_g + log_r), "expected_log_r_correlated": float(log_r),
            "observed_log_r_null": zero_correction,
            "direct_correlated_log_r_error": float(abs(direct_target - direct_g - log_r)),
            "affine_correlated_log_r_error": float(abs(affine_target - affine_g - log_r)),
            "affine_reference_density_error": abs(affine_g - log_g),
            "affine_target_density_error": float(abs(affine_target - (log_g + log_r))),
            "omitted_center_error": abs(dense_logpdf(x, zero, WGW) + log_jacobian - log_g),
            "omitted_jacobian_error": abs(affine_g - log_jacobian - log_g),
        }
    minimum_error = tolerances["minimum_negative_control_error"]
    for control in ("omitted_center_error", "omitted_jacobian_error"):
        require(max(row[control] for row in cases.values()) > minimum_error,
                f"Negative control failed to expose {control}")
    require(min(row["expected_log_r_correlated"] for row in cases.values()) < 0
            < max(row["expected_log_r_correlated"] for row in cases.values()),
            "Cross-block probes must test both correction signs")
    return {
        "coordinates": spec["coordinates"], "reference_mean": zero.tolist(),
        "reference_covariance": reference.tolist(), "null_covariance": reference.tolist(),
        "correlated_target_covariance": target.tolist(), "test_W": W.tolist(),
        "test_center": center.tolist(), "transformed_mean": transformed_mean.tolist(),
        "log_abs_det_W": float(log_jacobian), "probes": cases,
    }


def verify_pilot(fixtures, handoff, config, candidates, helpers, replay_report):
    # Reuse the pinned P3.8 assembly and block density. The correlated toy
    # above has a separate closed-form reference and a dense verification.
    load = helpers["load"]
    archive = helpers["archive"]
    inputs = {key: ROOT / value["path"] for key, value in handoff["inputs"].items()}
    reference = archive(inputs["gaussian_inputs"])
    base = archive(inputs["band_covariance"])
    base.update({key: reference[key] for key in ("response", "acc_transfer", "oms_transfer")})
    expanded = archive(inputs["expanded_covariance"])
    factor, h0 = float(fixtures["likelihood_factor"]), float(reference["hubble_s_inv"])
    cal, calibration = load(inputs["foreground"]), load(inputs["band_calibration"])
    atol = config["tolerances"]["pilot_log_density_absolute"]
    affine = config["test_affine_map"]
    W = affine["pilot_scale"] * np.asarray(affine["matrix"])
    center = np.asarray(affine["scaled_center"]) / affine["pilot_scale"]
    results = {}
    for name, cache in (("P", base), ("G_matched", base), ("expanded-00", expanded),
                        ("known_gaussian", base)):
        y = fixtures[f"{name}_packed"]
        blocks = y.shape[1] * y.shape[2]
        x = np.einsum("ij,jdf->idf", W, y - center[:, None, None])
        mean_x = -W @ center
        jacobian = blocks * np.linalg.slogdet(W)[1]
        observed = helpers["unpack_xyz"](y)
        packed, options = helpers["assemble"](observed, cache, cal, calibration)
        model = helpers["make_matched_gaussian"](packed, factor, h0, **options)
        row = {}
        for candidate, item in candidates["points"].items():
            theta = np.asarray(item["theta_code"])
            covariance = helpers["fft_real_covariance"](model.covariance(theta), factor)
            log_g = float(model.loglike(theta))
            require(np.isfinite(log_g), f"Nonfinite in-prior pilot likelihood: {name}/{candidate}")
            real = helpers["real_logpdf"](y, covariance)
            transformed = helpers["real_logpdf"](
                x - mean_x[:, None, None], W @ covariance @ W.T
            ) + jacobian
            np.testing.assert_allclose([real, transformed], log_g, rtol=0, atol=atol)
            if candidate in replay_report["fixture_checks"].get(name, {}).get("points", {}):
                archived = replay_report["fixture_checks"][name]["points"][candidate]
                np.testing.assert_allclose(log_g, archived["matched_gaussian_loglike"], rtol=0, atol=atol)
            row[candidate] = {
                "matched_gaussian_loglike": log_g,
                "packed_absolute_error": abs(real - log_g),
                "affine_absolute_error": abs(transformed - log_g),
            }
        if name == "known_gaussian":
            np.testing.assert_allclose(
                row[candidates["anchor"]]["matched_gaussian_loglike"],
                replay_report["analytic_block_null"]["exact_loglike"], rtol=0, atol=atol,
            )
        anchor = row[candidates["anchor"]]["matched_gaussian_loglike"]
        for item in row.values():
            item["delta_log_g_from_anchor"] = item["matched_gaussian_loglike"] - anchor
        results[name] = {"shape": list(y.shape), "points": row}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    paths = {}
    for name, item in config["inputs"].items():
        path = ROOT / item["path"]
        require(digest(path) == item["sha256"], f"Pinned input changed: {path}")
        paths[name] = path

    args.output.mkdir(parents=True, exist_ok=False)
    fixtures, replay = verify_replay(paths, args.output / "p3.8-replay")
    handoff = read_json(paths["handoff_config"])
    legacy_path = ROOT / handoff["inputs"]["p2_handoff"]["path"]
    candidates = register_candidates(fixtures, read_json(legacy_path)["points"]["P"],
                                     paths["exposed_e5_samples"], config["candidate_registration"])
    analytic = analytic_controls(config["analytic_cases"], config["test_affine_map"], config["tolerances"])
    helpers = runpy.run_path(str(paths["handoff_verifier"]))
    pilot = verify_pilot(fixtures, handoff, config, candidates, helpers, replay)
    cases_path = args.output / "analytic-fixtures.json"
    points_path = args.output / "candidate-points.json"
    write_json(cases_path, analytic)
    write_json(points_path, candidates)
    maximum = max(max(item["packed_absolute_error"], item["affine_absolute_error"])
                  for sample in pilot.values() for item in sample["points"].values())
    report = {
        "status": "pass_p4_1_frozen_analytic_controls",
        "scope": config["scope"],
        "source_revision": config["source_revision"],
        "config_sha256": digest(args.config),
        "verifier_sha256": digest(Path(__file__)),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "jax": jax.__version__, "backend": jax.default_backend(),
                    "machine": platform.machine()},
        "p3_8_replay": {"status": replay["status"], "checked_input_count": replay["verified_input_count"],
                        "fixture_arrays_exactly_replayed": len(fixtures),
                        "known_gaussian_direct_error": replay["analytic_block_null"]["absolute_error"]},
        "candidate_count_in_prior": len(candidates["points"]),
        "outside_prior_probe_count": 1,
        "toy_probe_count": len(analytic["probes"]),
        "maximum_pilot_absolute_log_density_error": maximum,
        "pilot_checks": pilot,
        "artifact_sha256": {path.name: digest(path) for path in (cases_path, points_path)},
    }
    write_json(args.output / "verification.json", report)
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
