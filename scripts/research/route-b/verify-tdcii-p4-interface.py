#!/usr/bin/env python3
"""Verify the TDC II inference and DSM entry points against the P3.8 handoff."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.data.tdcii_p3_matrix import log_uniform_prior
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.gaussian_reference import ReferenceError
from sgwb_diffusion.likelihoods.probability_flow import FlowSettings, standard_normal_logpdf
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_tdcii_route_b_reference
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import prepare_target_dsm_example
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

REVISION = "614a202a031eccb4431f1bf174f15b39c9020d46"
HANDOFF = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
CONFIG = Path("configs/research/route-b/tdcii-p3-handoff.json")
PARAMETERS = Path("configs/research/shared/parameters.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pinned(path):
    frozen = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REVISION}:{path}"])
    if frozen != (ROOT / path).read_bytes():
        raise ValueError(f"Changed P3.8 input: {path}")
    return json.loads(frozen)


def close(value, expected, tolerance):
    np.testing.assert_allclose(value, expected, atol=tolerance, rtol=0)
    return float(np.max(np.abs(np.asarray(value) - expected)))


def expect_failure(action, status):
    try:
        action()
    except ReferenceError as error:
        if error.status != status:
            raise
    except ValueError as error:
        if status not in str(error):
            raise
    else:
        raise AssertionError(f"Expected rejection: {status}")


def check_case(key, fixture, handoff, cfg, base_parameters):
    selection, experiment = key.split("/")
    hashes = handoff["fixture_and_cache_hashes"]
    fingerprints = {key: hashes[key] for key in
                    ("expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")}
    paths = (ROOT / MATRIX, fixture, ROOT / CACHE)
    entry, stable = load_tdcii_route_b_reference(*paths, experiment, selection, **fingerprints)
    case = entry["case"]
    anchor = case["parameters_true"]
    bounds = entry["prior_bounds_code"]
    schedule = VPSchedule(cfg["vp_control"]["beta_start"], cfg["vp_control"]["beta_end"])
    settings = FlowSettings(terminal_time=0.1, rtol=1e-13, state_atol=1e-15, integral_atol=1e-15)

    # Fixed engineering transform built from the analytic anchor, with a nonzero center.
    # In particular it does not use observed values or fit an affine map on this fixture.
    matrix = np.linalg.solve(np.linalg.cholesky(stable.conditioned_covariance(anchor)), CHANNEL_BASIS)
    center = np.linalg.solve(matrix, np.full((*stable.data_shape, 1), 0.13))[..., 0]
    white = FixedWhitening(matrix, center, stable.data_shape)

    # Candidate reference used only to supply the exact Gaussian terminal in this test.
    # The production adapter still builds its own reference through its public entry point.
    terminal_reference = None
    conditioned = []

    def terminal(theta, state, t):
        return terminal_reference.evaluate(state, t).logpdf

    def bind(theta_net):
        conditioned.append(theta_net.copy())
        return zero_residual

    def build(whitening, parameters):
        return RouteBTarget.from_tdcii(
            *paths, experiment, selection=selection, whitening=whitening, parameters=parameters,
            schedule=schedule, settings=settings, bind_residual=bind,
            terminal_logpdf=terminal, **fingerprints,
        )

    target = build(white, base_parameters)
    np.testing.assert_array_equal(target.parameters.prior_bounds, bounds)
    np.testing.assert_array_equal(target.parameters.injection, anchor)
    np.testing.assert_array_equal(target.initial_state, white.apply(case["data/packed_xyz"]))
    assert not target.initial_state.flags.writeable
    lower, upper = bounds.T
    for point, expected_condition in ((lower, -1.0), (upper, 1.0)):
        close(target.parameters.code_to_network(point), expected_condition, 0.0)

    clean = []
    for row in handoff["observed_density_checks"][key]:
        point = np.asarray(row["theta"])
        log_g = target.prepare_reference(point).evaluate(target.initial_state, 0.0).logpdf + white.log_abs_det
        expected = row["route_a_logpdf"]
        tolerance = cfg["absolute_log_density_tolerance"]
        if row["candidate"] == "zero_oms":
            tolerance += cfg["zero_oms_relative_log_density_tolerance"] * abs(expected)
        clean.append({"candidate": row["candidate"], "absolute_error": close(log_g, expected, tolerance)})

    low_noise = []
    for row in handoff["low_noise_checks"][key]:
        fraction = row["both_amplitudes_fraction_of_midpoint"]
        point = anchor.copy()
        point[:2] *= fraction
        value = target.prepare_reference(point).evaluate(target.initial_state, 0.0).logpdf + white.log_abs_det
        low_noise.append({"noise_fraction": fraction, "absolute_error": close(
            value, row["reference_logpdf"], cfg["low_noise_absolute_log_density_tolerance"])})

    dsm, flows = [], []
    rng = np.random.default_rng(260408)
    noise = rng.standard_normal(target.initial_state.shape)
    for name, point in (("box_midpoint", anchor), ("zero_acc_and_oms", np.r_[0., 0., anchor[2:]])):
        terminal_reference = stable.prepare(point, schedule, whitening=white).gaussian
        # Compute the DSM expected score from a direct positive-time covariance solve.
        cov = stable.conditioned_covariance(point)
        from_basis = np.linalg.solve(CHANNEL_BASIS.T, white.matrix.swapaxes(-1, -2)).swapaxes(-1, -2)
        cov = from_basis @ cov @ from_basis.swapaxes(-1, -2)
        mean = -(white.matrix @ white.center[..., None])[..., 0]
        condition = 2 * (point - lower) / (upper - lower) - 1
        for time in (1e-8, 0.1, 0.5):
            xt, returned_time, theta_net, score, sigma, returned_noise = prepare_target_dsm_example(
                target, point, noise, time)
            coefficients = schedule.coefficients(time)
            cov_t = coefficients.signal_variance * cov + coefficients.noise_variance * np.eye(6)
            score_expected = -np.linalg.solve(cov_t, (xt - coefficients.alpha * mean)[..., None])[..., 0]
            relative_error = float(np.linalg.norm(score - score_expected) / np.linalg.norm(score_expected))
            if not np.isfinite(relative_error) or relative_error > 1e-9:
                raise ValueError(f"DSM reference score mismatch: {key} {name} {time} {relative_error}")
            close(returned_time, time, 0.0)
            close(theta_net, condition, 0.0)
            close(returned_noise, noise, 0.0)
            close(sigma, np.sqrt(coefficients.noise_variance), 0.0)
            close(xt, coefficients.alpha * target.initial_state + sigma * noise, 0.0)
            dsm.append({"candidate": name, "time": time, "score_relative_error": relative_error})

        result = target.evaluate(point)
        posterior = target.log_posterior(point)
        np.testing.assert_array_equal(conditioned[-1], condition)
        assert result.status == "ok" and result.flow.nfe > 0
        expected = (handoff["low_noise_checks"][key][0]["reference_logpdf"] if name == "zero_acc_and_oms"
                    else next(row["route_a_logpdf"] for row in handoff["observed_density_checks"][key]
                              if row["candidate"] == name))
        flows.append({
            "candidate": name,
            "baseline_absolute_error": close(result.log_g, expected, 1e-6),
            "corrected_absolute_error": close(result.log_b, expected, 1e-3),
            "residual_absolute_error": close(result.log_r, 0.0, 1e-3),
            "posterior_absolute_error": close(posterior, expected + log_uniform_prior(point, bounds), 1e-3),
            "nfe": result.flow.nfe,
        })

    outside = anchor.copy()
    outside[2] = np.nextafter(lower[2], -np.inf)
    assert base_parameters.prior_bounds[2][0] < outside[2]

    def bad_residual(_):
        raise AssertionError("The residual was called for an excluded candidate")

    rejected_target = replace(target, bind_residual=bad_residual)
    assert rejected_target.log_posterior(outside) == -np.inf
    expect_failure(lambda: prepare_target_dsm_example(target, outside, noise, 0.1), "outside_prior")
    expect_failure(lambda: target.evaluate(np.full(10, np.nan)), "invalid_parameter")
    return target, {
        "observation_id": entry["observation"]["realization_id"], "shape": list(target.initial_state.shape),
        "clean_density": clean, "low_noise_density": low_noise, "dsm_score": dsm, "zero_residual_flow": flows,
        "outside_local_prior_rejected_in_both_paths": True, "invalid_parameters_surfaced": True,
    }


def verify(args):
    cfg, handoff = pinned(CONFIG), pinned(HANDOFF)
    base_parameters = ParameterContract.load(ROOT / PARAMETERS)
    pinned(PARAMETERS)
    results = {}
    for key in handoff["observed_density_checks"]:
        target, results[key] = check_case(key, args.fixture, handoff, cfg, base_parameters)

    packed = np.zeros((6, 1, 1))
    white = FixedWhitening(np.eye(6), np.zeros(6), (1, 1, 6))
    generic = RouteBTarget(packed, white, lambda _: 2 * np.eye(3)[None, None], base_parameters,
                           1.0, target.schedule, FlowSettings(), lambda _: zero_residual,
                           lambda theta, state, t: standard_normal_logpdf(state, t))
    result = generic.evaluate(base_parameters.injection)
    generic_error = close(result.log_b, -3 * np.log(2 * np.pi), 1e-10)

    # Deliberately malformed factory inputs exercise the configuration boundary.
    paths = (ROOT / MATRIX, args.fixture, ROOT / CACHE)
    hashes = handoff["fixture_and_cache_hashes"]
    opts = dict(schedule=target.schedule, settings=target.settings, bind_residual=target.bind_residual,
                terminal_logpdf=target.terminal_logpdf,
                **{name: hashes[name] for name in ("expected_matrix_sha256", "expected_fixture_sha256",
                                                   "expected_cache_sha256")})
    expect_failure(lambda: RouteBTarget.from_tdcii(*paths, "E3", parameters=base_parameters,
                                                  whitening=white, **opts), "whitening does not match")
    reverse = replace(base_parameters, names=base_parameters.names[::-1])
    expect_failure(lambda: RouteBTarget.from_tdcii(*paths, "E3", parameters=reverse,
                                                  whitening=target.whitening, **opts), "parameter order")
    report = {
        "status": "pass_tdcii_p4_preflight_shared_reference",
        "handoff_commit": REVISION,
        "scope": cfg["scope"],
        "control": {"terminal_time": target.settings.terminal_time, "settings": vars(target.settings),
                    "terminal": "exact Gaussian", "residual": "zero"},
        "hashes": {str(path): digest(ROOT / path) for path in (
            CONFIG, HANDOFF, PARAMETERS, MATRIX, CACHE,
            Path(__file__).resolve().relative_to(ROOT),
            Path("src/sgwb_diffusion/inference/route_b_target.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py"),
            Path("src/sgwb_diffusion/likelihoods/probability_flow.py"),
            Path("src/sgwb_diffusion/models/residual_training.py"),
        )},
        "fixture_sha256": digest(args.fixture),
        "cases": results, "generic_constructor_absolute_error": generic_error,
        "misordered_parameters_and_wrong_grid_rejected": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args())
