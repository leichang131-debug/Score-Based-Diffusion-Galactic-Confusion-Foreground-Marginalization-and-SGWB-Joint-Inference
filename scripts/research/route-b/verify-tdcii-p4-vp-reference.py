#!/usr/bin/env python3
"""Check the TDC II Gaussian VP oracle through the production reference and DSM adapters."""

import argparse
import csv
from decimal import Decimal, localcontext
from hashlib import file_digest
import json
from pathlib import Path
import platform
import subprocess
import sys

import jax
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference, ReferenceError
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, standard_normal_logpdf
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_tdcii_route_b_reference
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import prepare_target_dsm_example
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = Path("configs/research/route-b/tdcii-p4-vp-reference.json")
P4_1_CFG = Path("configs/research/route-b/tdcii-p4-analytic-controls.json")
P4_1 = Path("results/research/route-b/p4-tdcii-analytic-controls")
P3_8_CFG = Path("configs/research/route-b/tdcii-p3-handoff.json")
P3_8 = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
PREFLIGHT = Path("results/research/route-b/p4-tdcii-interface/verification.json")
PARAMS = Path("configs/research/shared/parameters.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pinned(path, revision):
    content = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path}"])
    if content != (ROOT / path).read_bytes():
        raise ValueError(f"Upstream evidence changed: {path}")
    return json.loads(content)


def require(metrics, gates, context):
    for name, value in metrics.items():
        if not np.isfinite(value) or value > gates[name]:
            raise ValueError(f"{context}: {name}={value:.12g} exceeds {gates[name]:.12g}")


def absolute(a, b):
    return float(np.max(np.abs(np.asarray(a) - b)))


def relative(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def expected_schedule(schedule, times, tolerance):
    result = {}
    for time in times:
        with localcontext() as context:
            context.prec = 70
            t, begin, end = map(lambda x: Decimal(str(x)), (time, schedule.beta_start, schedule.beta_end))
            beta = begin + (end - begin) * t
            exponent = -(begin + beta) * t / 2
            expected = tuple(map(float, (beta, (exponent / 2).exp(), exponent.exp(), 1 - exponent.exp())))
        actual = schedule.coefficients(time)
        np.testing.assert_allclose(
            [actual.beta, actual.alpha, actual.signal_variance, actual.noise_variance],
            expected, rtol=tolerance, atol=0.0)
        np.testing.assert_allclose(actual.signal_variance + actual.noise_variance, 1., rtol=tolerance, atol=0.)
        result[time] = expected
    return result


def check_toy(toy, schedule, coefficients, tolerance):
    fields = {name: GaussianVPReference(toy[f"{name}_mean"], toy[f"{name}_covariance"], schedule)
              for name in ("reference", "target")}
    maxima = {"mean": 0., "covariance": 0., "score": 0., "divergence": 0., "logpdf": 0.}
    for row in toy["known_answers"]:
        time = row["time"]
        _, alpha, signal2, noise2 = coefficients[time]
        x = toy["evaluation_points"][row["point_index"]]
        for name, ref in fields.items():
            mean, cov = ref.moments(time)
            actual = ref.evaluate(x, time)
            errors = {
                "mean": absolute(mean, alpha * np.asarray(toy[f"{name}_mean"])),
                "covariance": absolute(cov, signal2 * np.asarray(toy[f"{name}_covariance"]) + noise2 * np.eye(len(x))),
                "score": absolute(actual.score, row[f"{name}_score"]),
                "divergence": absolute(actual.divergence, row[f"{name}_divergence"]),
                "logpdf": absolute(actual.logpdf, row[f"{name}_logpdf"]),
            }
            require(errors, dict.fromkeys(errors, tolerance), f"dense {name} at t={time}")
            for metric, error in errors.items():
                maxima[metric] = max(maxima[metric], error)
    return maxima


def affine_for_mode(mode, anchor_cov, shape, cfg):
    # These scales use the analytic anchor only. No observation participates in fitting.
    variance = np.diagonal(anchor_cov, axis1=-2, axis2=-1)
    if mode == "shared":
        variance = np.median(variance, axis=(0, 1))
    elif mode == "frequency":
        variance = np.median(variance, axis=0)
    scale = np.sqrt(variance)
    mixing = np.eye(6)
    for row, column, value in cfg["conditioned_mix"]:
        mixing[row, column] = value
    matrix = (mixing / scale[..., None, :]) @ CHANNEL_BASIS
    center_shape = (*matrix.shape[:-2], 6, 1)
    center = np.broadcast_to(np.asarray(cfg["engineering_center_in_model_coordinates"])[..., None], center_shape)
    center = np.linalg.solve(matrix, center)[..., 0]
    return FixedWhitening(matrix, center, shape)


def oracle(delta, initial_root, alpha, sigma):
    # Factor [alpha L, sigma I] with QR. This obtains the marginal root without forming
    # a near-singular covariance or calling the production SVD or analytic scorer.
    identity = np.broadcast_to(np.eye(delta.shape[-1]), initial_root.shape)
    factors = np.concatenate((alpha * initial_root, sigma * identity), axis=-1)
    upper = np.linalg.qr(factors.swapaxes(-2, -1), mode="r")
    lower = upper.swapaxes(-2, -1)
    white = np.linalg.solve(lower, delta[..., None])
    score = -np.linalg.solve(upper, white)[..., 0]
    trace = -float(np.sum(np.linalg.solve(lower, identity)**2))
    logdet = 2 * np.log(np.abs(np.diagonal(upper, axis1=-2, axis2=-1))).sum()
    logpdf = -0.5 * float(delta.size * np.log(2 * np.pi) + logdet + np.sum(white**2))
    return score, trace, logpdf


def score_backward_error(cov, score, delta):
    residual = (cov @ score[..., None])[..., 0] + delta
    scale = (np.linalg.norm(cov, ord=np.inf, axis=(-2, -1)) * np.max(abs(score), axis=-1)
             + np.max(abs(delta), axis=-1))
    return float(np.max(np.max(abs(residual), axis=-1) / np.maximum(scale, np.finfo(float).tiny)))


def covariance_error(actual, expected):
    return float(np.max(np.linalg.norm(actual - expected, axis=(-2, -1))
                        / np.linalg.norm(expected, axis=(-2, -1))))


def expect_rejection(action, status=None):
    try:
        action()
    except ReferenceError as error:
        if status is None or error.status != status:
            raise
    except ValueError:
        if status is not None:
            raise
    else:
        raise AssertionError(f"Accepted invalid input {status or 'time'}")


def check_candidate(target, conditioned, theta, label, mode, case_key, expected_raw, noise,
                    coefficients, gates, p3_config, writer):
    white = target.whitening
    reference = target.prepare_reference(theta)
    # Independent congruence from the common-mode basis to the requested model coordinates.
    transform = np.linalg.solve(CHANNEL_BASIS.T, white.matrix.swapaxes(-2, -1)).swapaxes(-2, -1)
    clean_root = transform @ np.linalg.cholesky(conditioned)
    clean_cov = clean_root @ clean_root.swapaxes(-2, -1)
    mean0 = np.broadcast_to(-np.einsum("...ij,...j->...i", white.matrix, white.center), target.initial_state.shape)
    noise_case = label.startswith("joint_low_noise_")
    clean_gate = gates["clean_low_noise_absolute"] if noise_case else gates["density_absolute"]
    if label == "zero_oms":
        clean_gate += p3_config["zero_oms_relative_log_density_tolerance"] * abs(expected_raw)
    raw_error = absolute(reference.evaluate(target.initial_state, 0.0).logpdf + white.log_abs_det, expected_raw)
    require({"clean_density": raw_error}, {"clean_density": clean_gate}, f"{case_key}/{mode}/{label}")

    for time, (_, alpha, a2, sigma2) in coefficients.items():
        context = f"{case_key}/{mode}/{label}/t={time}"
        sigma = np.sqrt(sigma2)
        xt = alpha * target.initial_state + sigma * noise
        cov = a2 * clean_cov + sigma2 * np.eye(6)
        mean = alpha * mean0
        delta = xt - mean
        direct_score, direct_trace, direct_logpdf = oracle(delta, clean_root, alpha, sigma)
        actual_mean, actual_cov = reference.moments(time)
        actual = reference.evaluate(xt, time)
        tiny_score = np.linalg.norm(direct_score) < gates["score_near_zero_norm"]
        score_key = "score_near_zero_absolute" if tiny_score else "score_relative"
        score_error = absolute(actual.score, direct_score) if tiny_score else relative(actual.score, direct_score)
        errors = {
            "mean_absolute": absolute(actual_mean, mean),
            "covariance_block_relative": covariance_error(actual_cov, cov),
            score_key: score_error,
            "score_backward_relative": score_backward_error(cov, actual.score, delta),
            "divergence_relative": relative(actual.divergence, direct_trace),
        }
        require(errors, gates, context)
        density_error = absolute(actual.logpdf, direct_logpdf)
        density_gate = gates["density_absolute"] + gates["noised_log_density_relative"] * abs(direct_logpdf)
        if time == 0.0 and noise_case:
            density_gate = gates["clean_low_noise_absolute"]
        require({"normalized_density": density_error}, {"normalized_density": density_gate}, context)

        dsm_error = ""
        if time > 0.0:
            dsm_x, dsm_t, condition, score, dsm_sigma, dsm_noise = prepare_target_dsm_example(
                target, theta, noise, time)
            dsm_error = absolute(dsm_x, xt)
            require({"dsm_state_absolute": dsm_error}, gates, context)
            np.testing.assert_array_equal(condition, target.parameters.code_to_network(theta))
            np.testing.assert_array_equal(dsm_noise, noise)
            np.testing.assert_allclose(dsm_sigma, sigma, rtol=gates["schedule_relative"], atol=0.)
            assert dsm_t == time
            np.testing.assert_array_equal(score, reference.evaluate(dsm_x, time).score)
        if time == 1.0:
            endpoint_mean = float(np.linalg.norm(actual_mean))
            endpoint_cov = absolute(actual_cov, np.eye(6))
            require({"endpoint_mean_norm": endpoint_mean, "endpoint_max_covariance_deviation": endpoint_cov},
                    gates, context)
        else:
            endpoint_mean = endpoint_cov = ""

        writer.writerow({
            "observation": case_key, "whitening": mode, "candidate": label, "vp_time": time,
            "max_condition": reference.condition_number(time), "raw_clean_density_error": raw_error if time == 0.0 else "",
            "density_absolute_error": density_error, "density_gate": density_gate,
            "oracle_logpdf": direct_logpdf, "dsm_state_absolute": dsm_error,
            "score_metric": score_key, "score_error": score_error, "mean_absolute": errors["mean_absolute"],
            "covariance_block_relative": errors["covariance_block_relative"],
            "score_backward_relative": errors["score_backward_relative"],
            "divergence_relative": errors["divergence_relative"],
            "endpoint_mean_norm": endpoint_mean, "endpoint_max_covariance_deviation": endpoint_cov,
        })


COLUMNS = (
    "observation", "whitening", "candidate", "vp_time", "max_condition",
    "raw_clean_density_error", "density_absolute_error", "density_gate", "oracle_logpdf", "dsm_state_absolute",
    "score_metric", "score_error", "mean_absolute", "covariance_block_relative",
    "score_backward_relative", "divergence_relative", "endpoint_mean_norm", "endpoint_max_covariance_deviation",
)


def verify(args):
    cfg = json.loads((ROOT / CONFIG).read_text())
    revision = cfg["source_revision"]
    registry_path, answers_path = P4_1 / "candidate-registry.json", P4_1 / "known-answers.json"
    p4_report_path, p4_replay_path = P4_1 / "verification.json", P4_1 / "replay.json"
    inputs = (registry_path, answers_path, p4_report_path, p4_replay_path, P4_1_CFG, P3_8_CFG, P3_8, PREFLIGHT, PARAMS, MATRIX)
    frozen = {path: pinned(path, revision) for path in inputs}
    registry, known = frozen[registry_path], frozen[answers_path]
    p4_report, handoff, preflight = frozen[p4_report_path], frozen[P3_8], frozen[PREFLIGHT]
    p3_cfg = frozen[P3_8_CFG]
    if (p4_report["status"] != "pass_tdcii_p4_1_frozen_validation_matrix_and_oracles"
            or preflight["status"] != "pass_tdcii_p4_preflight_shared_reference"
            or not cfg["scope"] == known["scope"] == p4_report["scope"] == preflight["scope"]):
        raise ValueError("Failed upstream acceptance or incompatible scope")
    for filename, sha in p4_report["outputs"].items():
        if digest(ROOT / P4_1 / filename) != sha:
            raise ValueError(f"Wrong P4.1 product hash: {filename}")
    if digest(args.fixture) != p4_report["fixture_sha256"]:
        raise ValueError("Changed TDC II fixture")
    hashes = handoff["fixture_and_cache_hashes"]
    fingerprints = {key: hashes[key] for key in (
        "expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")}
    paths = (ROOT / MATRIX, args.fixture, ROOT / CACHE)
    schedule = VPSchedule(p3_cfg["vp_control"]["beta_start"], p3_cfg["vp_control"]["beta_end"])
    gates = cfg["gates"]
    times = frozen[P4_1_CFG]["vp_times"]
    coefficients = expected_schedule(schedule, times, gates["schedule_relative"])
    toy = check_toy(known["dense_gaussian_toy"], schedule, coefficients, gates["toy_absolute"])
    params = ParameterContract.load(ROOT / PARAMS)
    if list(params.names) != registry["parameter_names"]:
        raise ValueError("Shared parameter order differs from P4.1")
    points = {key: np.array(registry["candidates"][key]) for key in registry["candidate_order"]}
    anchor = points[registry["anchor"]]
    seed = cfg["noise_seed"]
    if seed in p3_cfg["held_out_namespaces"].values():
        raise ValueError("Engineering noise seed overlaps held-out seeds")
    shape = tuple(cfg["scope"]["block_shape"])
    noise = np.random.default_rng(seed).standard_normal(shape)
    args.output.mkdir(parents=True, exist_ok=False)
    near_zero_errors = []
    with (args.output / "vp-cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for key, observed in known["observation_controls"].items():
            selection, experiment = key.split("/")
            _, stable = load_tdcii_route_b_reference(*paths, experiment, selection, **fingerprints)
            anchor_cov = stable.conditioned_covariance(anchor)
            conditioned = {label: stable.conditioned_covariance(point) for label, point in points.items()}
            for mode in cfg["affine_modes"]:
                white = affine_for_mode(mode, anchor_cov, shape, cfg)
                target = RouteBTarget.from_tdcii(
                    *paths, experiment, selection=selection, whitening=white, parameters=params,
                    schedule=schedule, settings=FlowSettings(),
                    bind_residual=lambda _: zero_residual,
                    terminal_logpdf=lambda theta, state, time: standard_normal_logpdf(state, time),
                    **fingerprints,
                )
                np.testing.assert_array_equal(target.parameters.prior_bounds, registry["prior_bounds_code"])
                for label, point in points.items():
                    check_candidate(target, conditioned[label], point, label, mode, key,
                                    observed["full_log_g"][label], noise, coefficients, gates, p3_cfg, writer)
                prepared = target.prepare_reference(anchor)
                # The analytically known model-coordinate mean must give a score of zero.
                mean = -(white.matrix @ white.center[..., None])[..., 0]
                x_center = np.broadcast_to(mean, shape)
                error = absolute(prepared.evaluate(x_center, 0.).score, 0.0)
                require({"score_near_zero_absolute": error}, gates, f"{key}/{mode}/center")
                near_zero_errors.append(error)
                for bad_time in (-0.01, 1.01, float("nan")):
                    expect_rejection(lambda: prepared.evaluate(target.initial_state, bad_time))
                outside = np.array(registry["outside_prior"]["outside_log_A1_lower"])
                expect_rejection(lambda: target.prepare_reference(outside), "outside_prior")
                expect_rejection(lambda: prepare_target_dsm_example(target, outside, noise, .1), "outside_prior")
                expect_rejection(lambda: prepare_target_dsm_example(target, anchor, noise, 0.))
                expect_rejection(lambda: target.prepare_reference(np.full(10, np.nan)), "invalid_parameter")
    with (args.output / "vp-cases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    n = len(known["observation_controls"]) * len(cfg["affine_modes"]) * len(points) * len(times)
    if len(rows) != n:
        raise ValueError(f"Incomplete VP matrix: {len(rows)} of {n}")

    def maximum(column, subset=rows):
        return max(float(row[column]) for row in subset if row[column] != "")

    clean = [row for row in rows if float(row["vp_time"]) == 0.0]
    worst_density = max(rows, key=lambda row: float(row["density_absolute_error"]))
    worst_density_info = {k: worst_density[k] for k in ("observation", "whitening", "candidate")}
    worst_density_info.update({k: float(worst_density[k]) for k in
                               ("vp_time", "oracle_logpdf", "density_absolute_error", "density_gate")})
    worst_density_info["relative_error"] = (worst_density_info["density_absolute_error"]
                                           / abs(worst_density_info["oracle_logpdf"]))
    pressure = [row for row in rows if row["candidate"].startswith("joint_low_noise_")]
    report = {
        "status": "pass_tdcii_p4_2_analytic_vp_reference_and_adapters",
        "source_revision": revision, "scope": cfg["scope"],
        "runtime": {"system": platform.system(), "architecture": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "jax": jax.__version__, "backend": jax.default_backend(),
                    "jax_x64": jax.config.x64_enabled},
        "input_sha256": {str(path): digest(ROOT / path) for path in (*inputs, CACHE, CONFIG)},
        "fixture_sha256": digest(args.fixture),
        "code_sha256": {str(path): digest(ROOT / path) for path in (
            Path(__file__).resolve().relative_to(ROOT),
            Path("src/sgwb_diffusion/inference/route_b_target.py"),
            Path("src/sgwb_diffusion/data/route_b_whitening.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py"),
            Path("src/sgwb_diffusion/likelihoods/gaussian_reference.py"),
            Path("src/sgwb_diffusion/models/vp.py"),
            Path("src/sgwb_diffusion/models/residual_training.py"),
        )},
        "maxima": {key: maximum(key) for key in (
            "max_condition", "raw_clean_density_error", "density_absolute_error", "dsm_state_absolute",
            "mean_absolute", "covariance_block_relative", "score_backward_relative", "divergence_relative",
            "endpoint_mean_norm", "endpoint_max_covariance_deviation",
        )},
        "clean_density_oracle_max_absolute_error": maximum("density_absolute_error", clean),
        "worst_density_case": worst_density_info,
        "maximum_density_error_fraction_of_gate": max(float(row["density_absolute_error"]) /
                                                       float(row["density_gate"]) for row in rows),
        "score_relative_error": maximum("score_error", [row for row in rows if row["score_metric"] == "score_relative"]),
        "zero_score_absolute_error": max(near_zero_errors), "zero_score_checks": len(near_zero_errors),
        "joint_low_noise": {"rows": len(pressure), "raw_clean_absolute_error": maximum("raw_clean_density_error", pressure),
                            "score_backward_relative": maximum("score_backward_relative", pressure)},
        "frozen_dense_toy": toy, "frozen_dense_toy_comparisons": 2 * len(known["dense_gaussian_toy"]["known_answers"]),
        "coefficients": {str(t): dict(zip(("beta", "alpha", "signal_variance", "noise_variance"), val))
                         for t, val in coefficients.items()},
        "physical_rows": len(rows), "dsm_examples": sum(row["dsm_state_absolute"] != "" for row in rows),
        "invalid_time_nonfinite_candidate_and_outside_prior_rejected": True,
        "preflight_exact_terminal_inference_cases": sum(len(case["zero_residual_flow"])
                                                        for case in preflight["cases"].values()),
        "engineering_affine_map": "deterministic from analytic midpoint covariance; no observations used in fitting",
        "gates": gates, "csv_sha256": digest(args.output / "vp-cases.csv"),
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args())
