#!/usr/bin/env python3
"""Validate the VP schedule and analytic Gaussian reference in float64."""

import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import platform
import runpy
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian_reference import (
    GaussianVPReference,
    ReferenceError,
    prepare_matched_reference,
)
from sgwb_diffusion.models.vp import VPSchedule


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked_paths(entries):
    paths = {}
    for name, entry in entries.items():
        path = ROOT / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Pinned input changed: {path}")
        paths[name] = path
    return paths


def assert_status(expected, call):
    try:
        call()
    except ReferenceError as error:
        if error.status != expected:
            raise AssertionError(f"{error.status} != {expected}") from error
        return error.status
    raise AssertionError(f"Expected {expected}")


def verify_schedule(schedule, times, tolerance):
    expected = {}
    for time in times:
        with localcontext() as ctx:
            ctx.prec = 70
            t, start, end = map(lambda x: Decimal(str(x)), (time, schedule.beta_start, schedule.beta_end))
            rate = start + (end - start) * t
            integrated = t * (start + rate) / 2
            expected[time] = tuple(map(float, (rate, (-integrated / 2).exp(),
                                               (-integrated).exp(), 1 - (-integrated).exp())))
        beta, alpha, signal2, noise2 = expected[time]
        actual = schedule.coefficients(time)
        np.testing.assert_allclose(
            [actual.beta, actual.alpha, actual.signal_variance, actual.noise_variance],
            expected[time], rtol=tolerance, atol=0,
        )
        np.testing.assert_allclose(actual.signal_variance + actual.noise_variance, 1.0,
                                   rtol=tolerance, atol=0)
        x, noise = np.array([0., -1.5]), np.array([1., 0.75])
        np.testing.assert_allclose(schedule.perturb(x, noise, time), alpha * x + np.sqrt(noise2) * noise,
                                   rtol=tolerance, atol=0)
    for invalid in (-0.01, 1.01, float("nan")):
        try:
            schedule.coefficients(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid VP time accepted")
    return expected


def direct_logpdf_jax(x, mean, cov):
    delta = x - mean
    return -0.5 * (x.size * jnp.log(2 * jnp.pi) + jnp.linalg.slogdet(cov)[1]
                   + delta @ jnp.linalg.solve(cov, delta))


def verify_toy(fixture, schedule, coefficients, tolerance):
    autodiff_score = jax.jit(jax.grad(direct_logpdf_jax))
    autodiff_hessian = jax.jit(jax.hessian(direct_logpdf_jax))
    W = np.asarray(fixture["test_W"])
    m = np.asarray(fixture["transformed_mean"])
    results = {}
    for role, covariance_key, expected_key in (
        ("exact_null", "null_covariance", "expected_log_null"),
        ("correlated_target", "correlated_target_covariance", "expected_log_target"),
    ):
        cov = W @ np.asarray(fixture[covariance_key]) @ W.T
        reference = GaussianVPReference(m, cov, schedule)
        errors = {"score": 0., "divergence": 0., "moments": 0., "t0_density": 0.}
        for time, (_, alpha, signal2, noise2) in coefficients.items():
            mean_t = alpha * m
            cov_t = signal2 * cov + noise2 * np.eye(m.size)
            actual_mean, actual_cov = reference.moments(time)
            moment_error = max(np.max(abs(actual_mean - mean_t)), np.max(abs(actual_cov - cov_t)))
            errors["moments"] = max(errors["moments"], float(moment_error))
            for case in fixture["probes"].values():
                x = np.asarray(case["x"])
                actual = reference.evaluate(x, time)
                score = np.asarray(autodiff_score(x, mean_t, cov_t))
                divergence = float(jnp.trace(autodiff_hessian(x, mean_t, cov_t)))
                errors["score"] = max(errors["score"], float(np.max(abs(actual.score - score))))
                errors["divergence"] = max(errors["divergence"], abs(actual.divergence - divergence))
                if time == 0:
                    error = abs(actual.logpdf + fixture["log_abs_det_W"] - case[expected_key])
                    errors["t0_density"] = max(errors["t0_density"], error)
        np.testing.assert_array_less(list(errors.values()), tolerance)
        results[role] = errors
    return results


def direct_block_evaluation(delta, covariance):
    """Independent normalized Cholesky evaluation of the real block likelihood."""
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, delta[..., None])
    # The Frobenius norm squared of L^{-1} equals tr(C^{-1}).
    inverse_factor = np.linalg.solve(chol, np.broadcast_to(np.eye(delta.shape[-1]), chol.shape))
    score = -np.linalg.solve(chol.swapaxes(-1, -2), whitened)[..., 0]
    divergence = -float(np.sum(inverse_factor**2))
    logpdf = -0.5 * float(delta.size * np.log(2 * np.pi)
                          + 2 * np.sum(np.log(np.diagonal(chol, axis1=-2, axis2=-1)))
                          + np.sum(whitened**2))
    return score, divergence, logpdf


def scaled_error(value, expected):
    return float(np.max(abs(value - expected)) / max(1., np.max(abs(expected))))


def score_backward_error(covariance, score, delta):
    residual = (covariance @ score[..., None])[..., 0] + delta
    scale = (np.linalg.norm(covariance, ord=np.inf, axis=(-2, -1))
             * np.max(abs(score), axis=-1) + np.max(abs(delta), axis=-1))
    return float(np.max(np.max(abs(residual), axis=-1) / np.maximum(scale, np.finfo(float).tiny)))


def verify_pilot(fixtures, handoff_inputs, config, p4_1, candidates, archived, helpers,
                 schedule, coefficients):
    archive = helpers["archive"]
    reference = archive(handoff_inputs["gaussian_inputs"])
    base = archive(handoff_inputs["band_covariance"])
    base.update({key: reference[key] for key in ("response", "acc_transfer", "oms_transfer")})
    expanded = archive(handoff_inputs["expanded_covariance"])
    calibration = [load(handoff_inputs[key]) for key in ("foreground", "band_calibration")]
    factor, h0 = float(fixtures["likelihood_factor"]), float(reference["hubble_s_inv"])
    spec = p4_1["test_affine_map"]
    W = spec["pilot_scale"] * np.asarray(spec["matrix"])
    center = np.asarray(spec["scaled_center"]) / spec["pilot_scale"]
    bounds = np.asarray(candidates["prior_bounds_code"])
    limits = config["tolerances"]
    results = {}
    for name, cache in (("P", base), ("G_matched", base), ("expanded-00", expanded),
                        ("known_gaussian", base)):
        y = fixtures[f"{name}_packed"]
        packed, options = helpers["assemble"](helpers["unpack_xyz"](y), cache, *calibration)
        model = helpers["make_matched_gaussian"](packed, factor, h0, **options)
        mean = -W @ center
        x = np.einsum("ij,jdf->dfi", W, y - center[:, None, None])
        point_rows = {}
        for candidate, point in candidates["points"].items():
            theta = np.asarray(point["theta_code"])
            # Evaluate the physical table once for both reference preparations.
            physical = model.covariance(theta)

            def covariance_at(_theta):
                return physical

            matched = prepare_matched_reference(covariance_at, theta, bounds, factor, schedule,
                                                transform=W, center=center)
            raw = prepare_matched_reference(covariance_at, theta, bounds, factor, schedule)
            np.testing.assert_allclose(matched.transform_observation(y), x, rtol=1e-14, atol=1e-14)
            raw_density = raw.gaussian.evaluate(raw.transform_observation(y), 0.).logpdf
            upstream = archived["pilot_checks"][name]["points"][candidate]["matched_gaussian_loglike"]
            np.testing.assert_allclose(raw_density, upstream, rtol=0, atol=limits["pilot_log_density_absolute"])
            cov = W @ helpers["fft_real_covariance"](physical, factor) @ W.T
            times = {}
            for time, (_, alpha, signal2, noise2) in coefficients.items():
                actual = matched.gaussian.evaluate(x, time)
                actual_mean, actual_cov = matched.gaussian.moments(time)
                mean_t = alpha * mean
                cov_t = signal2 * cov + noise2 * np.eye(6)
                score, divergence, logpdf = direct_block_evaluation(x - mean_t, cov_t)
                condition = matched.gaussian.condition_number(time)
                forward_bound = min(limits["pilot_forward_error_ceiling"], max(
                    limits["pilot_forward_error_floor"],
                    limits["pilot_forward_error_condition_multiplier"] * np.finfo(float).eps * condition,
                ))
                errors = {
                    "mean_scaled_error": scaled_error(actual_mean, mean_t),
                    "covariance_scaled_error": scaled_error(actual_cov, cov_t),
                    "score_scaled_error": scaled_error(actual.score, score),
                    "divergence_relative_error": abs(actual.divergence - divergence) / abs(divergence),
                    "logpdf_absolute_error": abs(actual.logpdf - logpdf),
                    "score_backward_error": score_backward_error(cov_t, actual.score, x - mean_t),
                }
                np.testing.assert_array_less(
                    list(errors.values()),
                    [limits["pilot_moment_scaled_error"]] * 2 + [forward_bound] * 2
                    + [limits["pilot_log_density_absolute"], limits["pilot_score_backward_error"]],
                    err_msg=f"{name}/{candidate}/t={time}, condition={condition:g}",
                )
                times[str(time)] = {
                    **errors, "block_condition": condition, "score_divergence_forward_bound": forward_bound,
                }
            transformed = matched.gaussian.evaluate(x, 0.).logpdf + matched.log_abs_det
            np.testing.assert_allclose(transformed, upstream, rtol=0, atol=limits["pilot_log_density_absolute"])
            point_rows[candidate] = {
                "max_raw_block_condition": raw.gaussian.max_block_condition,
                "max_transformed_block_condition": matched.gaussian.max_block_condition,
                "t0_raw_logpdf_absolute_error": abs(raw_density - upstream),
                "t0_transformed_logpdf_absolute_error": abs(transformed - upstream),
                "time_checks": times,
            }
        results[name] = {"shape": list(y.shape), "points": point_rows}
    return results


def verify_failures(candidates, schedule, factor):
    theta = candidates["points"][candidates["anchor"]]["theta_code"]
    bounds = candidates["prior_bounds_code"]
    outside = candidates["outside_prior_probe"]["theta_code"]

    def unused(_theta):
        raise AssertionError("Outside-prior candidate reached covariance provider")

    def check_block(block):
        return prepare_matched_reference(lambda q: block[None, None, :, :],
                                         theta, bounds, factor, schedule)

    reference = GaussianVPReference(np.zeros(2), np.eye(2), schedule)
    return {
        "outside_prior": assert_status(
            "outside_prior", lambda: prepare_matched_reference(unused, outside, bounds, factor, schedule)
        ),
        "malformed_candidate": assert_status(
            "invalid_parameter", lambda: prepare_matched_reference(unused, theta[:-1], bounds, factor, schedule)
        ),
        "singular_covariance": assert_status("invalid_covariance", lambda: check_block(np.diag([1., 1., 0.]))),
        "indefinite_covariance": assert_status("invalid_covariance", lambda: check_block(np.diag([1., 1., -1.]))),
        "nonhermitian_covariance": assert_status("invalid_covariance", lambda: check_block(np.triu(np.ones((3, 3))))),
        "overflow_in_density": assert_status(
            "numerical_failure", lambda: reference.evaluate([1e200, 1e200], 0.)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/route-b/p4.2-vp-reference.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    config = load(args.config)
    paths = checked_paths(config["inputs"])
    p4_1 = load(paths["p4_1_config"])
    prior_paths = checked_paths(p4_1["inputs"])
    handoff_inputs = checked_paths(load(prior_paths["handoff_config"])["inputs"])
    archived = load(paths["p4_1_report"])
    if archived["status"] != "pass_p4_1_frozen_analytic_controls":
        raise ValueError("P4.1 input has no accepted verdict")
    candidates = load(paths["candidate_points"])
    fixture = load(paths["analytic_fixtures"])
    with np.load(prior_paths["handoff_fixtures"], allow_pickle=False) as data:
        fixtures = dict(data)
    helpers = runpy.run_path(str(prior_paths["handoff_verifier"]))
    schedule = VPSchedule(**config["schedule"])
    coefficients = verify_schedule(schedule, config["times"], config["tolerances"]["schedule_relative"])
    toy = verify_toy(fixture, schedule, coefficients, config["tolerances"]["toy_absolute"])
    pilot = verify_pilot(fixtures, handoff_inputs, config, p4_1, candidates, archived, helpers,
                         schedule, coefficients)
    failures = verify_failures(candidates, schedule, float(fixtures["likelihood_factor"]))
    points = [point for case in pilot.values() for point in case["points"].values()]
    time_rows = [row for point in points for row in point["time_checks"].values()]
    summary = {
        "physical_observation_parameter_pairs": len(points),
        "physical_diffusion_time_checks": len(time_rows),
        "maximum_by_time_metric": {key: max(row[key] for row in time_rows) for key in time_rows[0]},
        "maximum_by_candidate_metric": {
            key: max(point[key] for point in points) for key in points[0] if key != "time_checks"
        },
    }
    report = {
        "status": "pass_p4_2_analytic_vp_reference",
        "scope": config["scope"], "source_revision": config["source_revision"],
        "runtime": {"machine": platform.machine(), "python": platform.python_version(),
                    "numpy": np.__version__, "jax": jax.__version__, "backend": jax.default_backend(),
                    "jax_enable_x64": bool(jax.config.jax_enable_x64)},
        "config_sha256": digest(args.config), "verifier_sha256": digest(Path(__file__)),
        "implementation_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
            ROOT / "src/sgwb_diffusion/models/vp.py",
            ROOT / "src/sgwb_diffusion/likelihoods/gaussian_reference.py",
        )},
        "schedule": {str(time): schedule.coefficients(time).__dict__ for time in coefficients},
        "toy_autodiff_max_absolute_errors": toy,
        "failure_status_checks": failures,
        "summary": summary,
        "pilot_checks": pilot,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
