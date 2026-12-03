#!/usr/bin/env python3
"""Validate normalized probability-flow density against P4-TDCII Gaussian answers."""

import argparse
import csv
from dataclasses import replace
from importlib.metadata import version
import json
from math import erfc, sqrt
from pathlib import Path
import platform
import runpy
import sys

import jax
import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.tdcii_p3_matrix import log_uniform_prior
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowSettings, evaluate_corrected_likelihood, integrate_probability_flow, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import load_tdcii_route_b_reference
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = Path("configs/research/route-b/tdcii-p4-probability-flow.json")
VP_DRIVER = Path("scripts/research/route-b/verify-tdcii-p4-vp-reference.py")
HISTORICAL_DRIVER = Path("scripts/research/route-b/verify-p4-4-probability-flow.py")
P4_1 = Path("results/research/route-b/p4-tdcii-analytic-controls")
VP_CFG = Path("configs/research/route-b/tdcii-p4-vp-reference.json")
VP_REPORT = Path("results/research/route-b/p4-tdcii-vp-reference/verification.json")
RESIDUAL = Path("results/research/route-b/p4-tdcii-residual-score/verification.json")
HANDOFF = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")
PARAMS = Path("configs/research/shared/parameters.json")


def absolute(a, b):
    return float(np.max(np.abs(np.asarray(a) - b)))


def check(errors, limit, context):
    for key, value in errors.items():
        if not np.isfinite(value) or value > limit:
            raise ValueError(f"{context}: {key}={value:.12g} exceeds {limit:.12g}")
    return errors


def direct_logpdf(x, m, c):
    """Independent Gaussian oracle using Cholesky solves in the stated coordinates."""
    root = np.linalg.cholesky(c)
    delta = np.linalg.solve(root, (x - m)[..., None])
    return -0.5 * float(x.size * np.log(2 * np.pi) + np.sum(delta**2)
                        + 2 * np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum())


def errors_for(result, direct_g, direct_b, log_jacobian):
    return {
        "log_g_absolute": absolute(result.log_g, direct_g),
        "log_b_absolute": absolute(result.log_b, direct_b),
        "log_r_absolute": absolute(result.log_r, direct_b - direct_g),
        "path_identity_absolute": absolute(result.flow.integral_identity_logpdf + log_jacobian, direct_b),
        "additive_identity_absolute": absolute(result.log_b, result.log_g + result.log_r),
    }


def corrected_flow(x, g, p, schedule, settings, log_jacobian=0.):
    residual = zero_residual if p is g else GaussianScoreDifference(g, p)
    field = CorrectedScore(g, residual)
    return evaluate_corrected_likelihood(
        x, g, field, schedule, lambda state, t: p.evaluate(state, t).logpdf, settings,
        log_abs_det=log_jacobian, check_integral_identity=True,
    )


def verify_dense(known, cfg, schedule, exact_endpoint):
    toy = known["dense_gaussian_toy"]
    mu_g, cov_g, mu_p, cov_p = (np.asarray(toy[k]) for k in (
        "reference_mean", "reference_covariance", "target_mean", "target_covariance"))
    dim = len(mu_g)
    transform = np.diag(np.linspace(.87, 1.21, dim))
    transform[0, 7] = .13
    center = np.linspace(-.15, .21, dim)
    rows = []
    worst_negative = 0.
    for label, W, offset in (("stored", np.eye(dim), np.zeros(dim)), ("fixed_affine", transform, center)):
        log_jac = np.linalg.slogdet(W)[1]
        g = GaussianVPReference(W @ (mu_g - offset), W @ cov_g @ W.T, schedule)
        for kind, mu, cov in (("zero_residual", mu_g, cov_g), ("gaussian_residual", mu_p, cov_p)):
            mean_x, cov_x = W @ (mu - offset), W @ cov @ W.T
            p = g if kind == "zero_residual" else GaussianVPReference(mean_x, cov_x, schedule)
            for i, raw in enumerate(np.asarray(toy["evaluation_points"])):
                x = W @ (raw - offset)
                direct_g = direct_logpdf(raw, mu_g, cov_g)
                direct_b = direct_logpdf(raw, mu, cov)
                if kind == "gaussian_residual":
                    frozen = next(row for row in toy["known_answers"] if row["point_index"] == i and row["time"] == 0.)
                    check({"frozen_reference": absolute(direct_g, frozen["reference_logpdf"]),
                           "frozen_target": absolute(direct_b, frozen["target_logpdf"])}, 1e-12, "P4.1 dense answers")
                for end in cfg["control_terminal_times"]:
                    settings = FlowSettings(terminal_time=end, **cfg["solver"])
                    actual = corrected_flow(x, g, p, schedule, settings, log_jac)
                    endpoint, jac = exact_endpoint(x, mean_x, cov_x, end, schedule)
                    errors = errors_for(actual, direct_g, direct_b, log_jac)
                    errors.update(endpoint_absolute=absolute(actual.flow.terminal_state, endpoint),
                                  divergence_integral_absolute=absolute(actual.flow.divergence_integral, jac))
                    check(errors, cfg["tolerances"]["absolute"], f"{label}/{kind}/{i}/T={end}")
                    terminal_gap = absolute(actual.flow.terminal_logpdf,
                                            standard_normal_logpdf(actual.flow.terminal_state, end))
                    if end == min(cfg["control_terminal_times"]):
                        worst_negative = max(worst_negative, terminal_gap)
                    rows.append({"coordinates": label, "control": kind, "point": i, "terminal_time": end,
                                 "log_g": actual.log_g, "log_r": actual.log_r, "log_b": actual.log_b,
                                 "standard_terminal_gap": terminal_gap, "nfe": actual.flow.nfe, **errors})
    if worst_negative <= cfg["tolerances"]["min_negative_control_gap"]:
        raise ValueError("An incorrect finite-time standard normal terminal was not detected")
    return rows


def verify_normalization(cfg, schedule):
    spec, gates = cfg["normalization"], cfg["tolerances"]
    mean, sd, W, center = (spec[key] for key in ("mean", "standard_deviation", "affine_scale", "affine_center"))
    mu = np.array([W * (mean - center)])
    cov = np.array([[(W * sd)**2]])
    g = GaussianVPReference(np.zeros(1), np.eye(1), schedule)
    p = GaussianVPReference(mu, cov, schedule)
    log_jac = np.log(abs(W))
    settings = FlowSettings(terminal_time=1., **cfg["solver"])
    field = CorrectedScore(g, GaussianScoreDifference(g, p))

    def evaluate(y):
        return evaluate_corrected_likelihood(
            np.array([W * (y - center)]), g, field, schedule, lambda state, t: p.evaluate(state, t).logpdf,
            settings, log_abs_det=log_jac,
        )

    radius = spec["radius_sd"]
    lo, hi = mean - radius * sd, mean + radius * sd
    mass, quad_error = quad(lambda y: np.exp(evaluate(y).log_b), lo, hi,
                            epsabs=spec["quadrature_tolerance"], epsrel=spec["quadrature_tolerance"])
    tail = erfc(radius / sqrt(2))
    check({"total_mass_gap": abs(1 - mass), "interior_mass_gap": abs((1 - tail) - mass),
           "quadrature_error_estimate": quad_error, "analytic_tail": tail},
          gates["normalization_mass_absolute"], "1-D normalization")
    y = mean + .85 * sd
    x = np.array([W * (y - center)])
    target = direct_logpdf(x, mu, cov) + log_jac
    result = evaluate(y)
    gap = {
        "reversed_divergence": absolute(result.flow.terminal_logpdf - result.flow.divergence_integral + log_jac, target),
        "omitted_affine_jacobian": absolute(result.flow.model_logpdf, target),
        "double_counted_gaussian": absolute(result.log_b + result.log_g, target),
    }
    start = cfg["positive_start_probe"]
    end = settings.terminal_time
    positive = replace(settings, start_time=start)
    terminal = lambda state, t: p.evaluate(state, t).logpdf
    try:
        evaluate_corrected_likelihood(x, g, field, schedule, terminal, positive, log_abs_det=log_jac)
    except ValueError as rejected:
        if "must start at t=0" not in str(rejected):
            raise
    else:
        raise AssertionError("The clean likelihood accepted a positive start time")
    prefix = integrate_probability_flow(x, field, schedule, terminal, replace(settings, terminal_time=start))
    shifted = integrate_probability_flow(prefix.terminal_state, field, schedule, terminal, positive)
    same_state_start = integrate_probability_flow(x, field, schedule, terminal, positive)
    transported_error = check(
        {"transported_density_error": absolute(shifted.model_logpdf + prefix.divergence_integral + log_jac, target),
         "positive_time_marginal_error": absolute(same_state_start.model_logpdf, terminal(x, start)),
         "clean_density_error": absolute(result.log_b, target)}, gates["absolute"], "positive start")
    gap["same_untransported_state_positive_start"] = absolute(same_state_start.model_logpdf + log_jac, target)
    if min(gap.values()) <= gates["min_negative_control_gap"]:
        raise ValueError(f"Negative control is too weak: {gap}")
    return {"mass": mass, "quadrature_error_estimate": quad_error, "analytic_tail": tail,
            "tail_adjusted_mass": mass + tail, "integration_interval": [lo, hi],
            "negative_controls": gap, "positive_start": start, "positive_start_rejected_by_likelihood": True,
            **transported_error}


def verify_probe(known, path, cfg, schedule):
    rows = []
    settings = FlowSettings(terminal_time=cfg["probe_terminal_time"], **cfg["solver"])
    with np.load(path, allow_pickle=False) as data:
        for key, case in known["observation_controls"].items():
            prefix = key.replace("/", "_")
            matched = data[f"{prefix}_matched_probe_covariance"]
            correlated = data[f"{prefix}_correlated_probe_covariance"]
            root = np.linalg.cholesky(matched)
            W = np.linalg.solve(root, np.eye(len(matched)))
            log_jac = -float(np.log(np.diag(root)).sum())
            x = W @ data[f"{prefix}_probe_observation"]
            mean = np.zeros(x.size)
            cov_g, cov_b = [(c + c.T) / 2. for c in (W @ matched @ W.T, W @ correlated @ W.T)]
            g, p = (GaussianVPReference(mean, c, schedule) for c in (cov_g, cov_b))
            result = corrected_flow(x, g, p, schedule, settings, log_jac)
            oracle = case["probe_at_anchor"]
            errors = errors_for(result, oracle["matched_logpdf"], oracle["correlated_logpdf"], log_jac)
            rows.append({"observation": key, "dimensions": x.size, "log_r": result.log_r,
                         "reference_log_r": oracle["log_r"], "nfe": result.flow.nfe,
                         **check(errors, cfg["tolerances"]["absolute"], key)})
    return rows


def shifted_reference(reference, cfg, schedule):
    mean, cov = reference.moments(0.)
    scale = np.array(cfg["physical_scale_by_feature"])
    shift = np.array(cfg["physical_shift_in_marginal_sd"])
    target_mean = mean + shift * np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    target_cov = cov * scale[:, None] * scale[None, :]
    return GaussianVPReference(target_mean, target_cov, schedule), target_mean, target_cov


def verify_physical(known, registry, handoff, params, paths, cfg, vp_cfg, schedule, affine):
    rows = []
    mode = cfg["physical_affine_mode"]
    settings = FlowSettings(terminal_time=cfg["physical_terminal_time"], **cfg["physical_solver"])
    fingerprints = {k: handoff["fixture_and_cache_hashes"][k] for k in (
        "expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")}
    anchor = np.array(registry["candidates"][registry["anchor"]])
    bounds = np.asarray(registry["prior_bounds_code"])
    for key, case in known["observation_controls"].items():
        selection, experiment = key.split("/")
        _, stable = load_tdcii_route_b_reference(*paths, experiment, selection, **fingerprints)
        white = affine(mode, stable.conditioned_covariance(anchor), stable.data_shape, vp_cfg)
        log_jac = white.log_abs_det
        target = RouteBTarget.from_tdcii(
            *paths, experiment, selection=selection, whitening=white, parameters=params,
            schedule=schedule, settings=settings, bind_residual=lambda _: zero_residual,
            terminal_logpdf=lambda theta, x, t: standard_normal_logpdf(x, t),
            **fingerprints,
        )
        variants = (("zero_residual", cfg["physical_zero_candidates"]),
                    ("gaussian_residual", cfg["physical_nonzero_candidates"]))
        for kind, labels in variants:
            for label in labels:
                theta = np.array(registry["candidates"][label])
                g = target.prepare_reference(theta)
                x = target.initial_state
                direct_g = case["full_log_g"][label]
                if kind == "zero_residual":
                    p, direct_b = g, direct_g
                    residual = zero_residual
                else:
                    p, mean, cov = shifted_reference(g, cfg, schedule)
                    direct_b = direct_logpdf(x, mean, cov) + log_jac
                    residual = GaussianScoreDifference(g, p)
                ready = replace(target, bind_residual=lambda _: residual,
                                terminal_logpdf=lambda theta, state, time: p.evaluate(state, time).logpdf)
                actual = ready.evaluate(theta)
                identity = corrected_flow(x, g, p, schedule, settings, log_jac)
                errors = errors_for(identity, direct_g, direct_b, log_jac)
                errors.update(
                    entry_g_absolute=absolute(actual.log_g, direct_g),
                    entry_b_absolute=absolute(actual.log_b, direct_b),
                    entry_r_absolute=absolute(actual.log_r, direct_b - direct_g),
                    entry_additive_identity_absolute=absolute(actual.log_b, actual.log_g + actual.log_r),
                    entry_vs_identity_absolute=absolute(actual.log_b, identity.log_b),
                )
                # Check the sampler-facing entry on one nonzero case per observation as well.
                posterior_absolute = None
                if kind == "gaussian_residual" and label == registry["anchor"]:
                    prior = log_uniform_prior(theta, bounds)
                    posterior_absolute = absolute(ready.log_posterior(theta), direct_b + prior)
                    check({"posterior_absolute": posterior_absolute},
                          cfg["tolerances"]["physical_absolute"], key)
                if actual.status != "ok":
                    raise ValueError("Physical inference returned a failed status")
                rows.append({
                    "observation": key, "candidate": label, "control": kind,
                    "dimensions": x.size, "raw_log_g_oracle": direct_g, "raw_log_b_oracle": direct_b,
                    "entry_log_g": actual.log_g, "entry_log_r": actual.log_r, "entry_log_b": actual.log_b,
                    "max_condition_t0": g.max_block_condition, "nfe": actual.flow.nfe,
                    "identity_nfe": identity.flow.nfe, "posterior_absolute": posterior_absolute,
                    **check(errors, cfg["tolerances"]["physical_absolute"], f"{key}/{kind}/{label}"),
                })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with path.open() as stream:
        if len(list(csv.DictReader(stream))) != len(rows):
            raise ValueError("Incomplete CSV readback")


def main(args):
    cfg = json.loads((ROOT / CONFIG).read_text())
    if not jax.config.x64_enabled:
        raise ValueError("This normalized density audit requires JAX_ENABLE_X64=1")
    vp_helpers = runpy.run_path(str(ROOT / VP_DRIVER))
    historical = runpy.run_path(str(ROOT / HISTORICAL_DRIVER))
    digest, pinned = vp_helpers["digest"], vp_helpers["pinned"]
    registry_path, known_path = P4_1 / "candidate-registry.json", P4_1 / "known-answers.json"
    p4_1_report = P4_1 / "verification.json"
    p4_3_replay = RESIDUAL.with_name("replay.json")
    inputs = (p4_1_report, registry_path, known_path, VP_CFG, VP_REPORT, RESIDUAL, p4_3_replay, HANDOFF, MATRIX, PARAMS)
    frozen = {path: pinned(path, cfg["source_revision"]) for path in inputs}
    vp, previous = frozen[VP_REPORT], frozen[RESIDUAL]
    report_41 = frozen[p4_1_report]
    if (report_41["status"] != "pass_tdcii_p4_1_frozen_validation_matrix_and_oracles"
            or vp["status"] != "pass_tdcii_p4_2_analytic_vp_reference_and_adapters"
            or previous["status"] != "pass_tdcii_p4_3_residual_interface_and_divergence"
            or not cfg["scope"] == vp["scope"] == previous["scope"] == report_41["scope"]
            or digest(ROOT / RESIDUAL) != frozen[p4_3_replay]["verification_sha256"]
            or digest(ROOT / VP_REPORT) != frozen[p4_3_replay]["p4_tdcii_2_output_sha256"]["verification.json"]
            or not digest(args.fixture) == vp["fixture_sha256"] == previous["fixture_sha256"]
                                       == report_41["fixture_sha256"]):
        raise ValueError("Mismatch in accepted upstream scope or fixture")
    flow_path = "src/sgwb_diffusion/likelihoods/probability_flow.py"
    flow_revision = getattr(args, "revalidate_flow_sha256", None)
    for path, expected in previous["code_sha256"].items():
        required = flow_revision if path == flow_path and flow_revision is not None else expected
        if digest(ROOT / path) != required:
            raise ValueError(f"Changed validated residual or flow implementation: {path}")
    for filename, expected in report_41["outputs"].items():
        if digest(ROOT / P4_1 / filename) != expected:
            raise ValueError(f"Changed P4.1 artifact: {filename}")
    known, registry = frozen[known_path], frozen[registry_path]
    coeffs = vp["coefficients"]
    schedule = VPSchedule(coeffs["0.0"]["beta"], coeffs["1.0"]["beta"])
    linear = historical["verify_linear"](cfg, schedule)
    failures = historical["verify_failures"](schedule)
    dense = verify_dense(known, cfg, schedule, historical["gaussian_endpoint"])
    normalization = verify_normalization(cfg, schedule)
    posterior_rows, posterior = historical["posterior_grid"](cfg, schedule)
    fixtures = ROOT / P4_1 / "probe-and-grid-fixtures.npz"
    probe = verify_probe(known, fixtures, cfg, schedule)
    physical = verify_physical(
        known, registry, frozen[HANDOFF], ParameterContract.load(ROOT / PARAMS),
        (ROOT / MATRIX, args.fixture, ROOT / CACHE), cfg, frozen[VP_CFG], schedule, vp_helpers["affine_for_mode"],
    )
    count = len(known["observation_controls"])
    if len(physical) != count * (len(cfg["physical_zero_candidates"]) + len(cfg["physical_nonzero_candidates"])):
        raise ValueError("Incomplete full-grid coverage")
    args.output.mkdir(parents=True, exist_ok=False)
    outputs = {"posterior-grid.csv": posterior_rows, "physical-flow.csv": physical}
    for name, rows in outputs.items():
        write_csv(args.output / name, rows)
    report = {
        "status": "pass_tdcii_p4_4_probability_flow_and_normalized_likelihood",
        "source_revision": cfg["source_revision"], "scope": cfg["scope"],
        "runtime": {"system": platform.system(), "architecture": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__, "scipy": version("scipy"),
                    "jax": jax.__version__, "backend": jax.default_backend(), "jax_x64": jax.config.x64_enabled},
        "fixture_sha256": digest(args.fixture), "tolerances": cfg["tolerances"],
        "solver": cfg["solver"], "physical_solver": cfg["physical_solver"],
        "input_sha256": {str(p): digest(ROOT / p) for p in (*inputs, CONFIG, CACHE, fixtures.relative_to(ROOT))},
        "code_sha256": {str(p): digest(ROOT / p) for p in (
            VP_DRIVER, HISTORICAL_DRIVER, Path(__file__).resolve().relative_to(ROOT),
            Path("src/sgwb_diffusion/inference/route_b_target.py"),
            Path("src/sgwb_diffusion/likelihoods/probability_flow.py"),
            Path("src/sgwb_diffusion/likelihoods/residual_reference.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py"))},
        "linear_sign_control": linear, "solver_failure_paths": failures, "dense_gaussians": dense,
        "one_dimensional_normalization": normalization, "posterior_grid": posterior,
        "same_coordinate_physical_probe": probe,
        "physical_summary": {
            "counts": {kind: sum(row["control"] == kind for row in physical)
                       for kind in ("zero_residual", "gaussian_residual")},
            "maximum_absolute_entry_g_error": max(row["entry_g_absolute"] for row in physical),
            "maximum_absolute_entry_b_error": max(row["entry_b_absolute"] for row in physical),
            "maximum_absolute_entry_r_error": max(row["entry_r_absolute"] for row in physical),
            "maximum_absolute_path_identity_error": max(row["path_identity_absolute"] for row in physical),
            "maximum_absolute_posterior_error": max(row["posterior_absolute"] for row in physical
                                                     if row["posterior_absolute"] is not None),
            "worst_entry_case": max(physical, key=lambda row: row["entry_b_absolute"]),
        },
        "outputs_sha256": {name: digest(args.output / name) for name in outputs},
    }
    if flow_revision is not None:
        report["revalidated_flow_sha256"] = flow_revision
    with (args.output / "verification.json").open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revalidate-flow-sha256", help="Explicit fingerprint for a new flow implementation")
    main(parser.parse_args())
