#!/usr/bin/env python3
"""Verify forward probability flow against analytic density and posterior controls."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowError,
    FlowSettings,
    evaluate_corrected_likelihood,
    integrate_probability_flow,
    standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.models.residual_score import ScoreEvaluation, zero_residual
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/p4.4-probability-flow.json"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Pinned input changed: {path}")
    return path


def gaussian_endpoint(x0, mean, cov, time, schedule):
    """Exact endpoint and log Jacobian of the VP Gaussian transport."""
    vp = schedule.coefficients(time)
    variances, vectors = np.linalg.eigh(cov)
    variance_t = vp.signal_variance * variances + vp.noise_variance
    scale = np.sqrt(variance_t / variances)
    x_t = vp.alpha * mean + vectors @ (scale * (vectors.T @ (x0 - mean)))
    return x_t, float(np.log(scale).sum())


def controls(fixture, schedule, config):
    solver, gates = config["solver"], config["tolerances"]
    W = np.asarray(fixture["test_W"])
    mean = np.asarray(fixture["reference_mean"])
    cov_g = np.asarray(fixture["reference_covariance"])
    cov_target = np.asarray(fixture["correlated_target_covariance"])
    rows = []
    for coordinate_system in ("stored", "centered_affine"):
        affine = coordinate_system == "centered_affine"
        transform = W if affine else np.eye(mean.size)
        log_det = fixture["log_abs_det_W"] if affine else 0.0
        mu = np.asarray(fixture["transformed_mean"]) if affine else mean
        reference = GaussianVPReference(mu, transform @ cov_g @ transform.T, schedule)
        for label, cov_original in (("null", cov_g), ("correlated", cov_target)):
            cov = transform @ cov_original @ transform.T
            target = GaussianVPReference(mu, cov, schedule)
            residual = zero_residual if label == "null" else GaussianScoreDifference(reference, target)
            field = CorrectedScore(reference, residual)
            for probe_name, probe in fixture["probes"].items():
                init = np.asarray(probe["x"] if affine else probe["y"])
                exact_g = probe["expected_log_g"]
                exact_r = probe["expected_log_r_null" if label == "null" else "expected_log_r_correlated"]
                exact_b = exact_g + exact_r
                for end in config["control_terminal_times"]:
                    settings = FlowSettings(terminal_time=end, **solver)
                    actual = evaluate_corrected_likelihood(
                        init, reference, field, schedule, lambda state, t: target.evaluate(state, t).logpdf,
                        settings, log_abs_det=log_det, check_integral_identity=True,
                    )
                    flow = actual.flow
                    expected_state, expected_divergence = gaussian_endpoint(init, mu, cov, end, schedule)
                    errors = {
                        "log_g_abs": abs(actual.log_g - exact_g),
                        "log_r_abs": abs(actual.log_r - exact_r),
                        "log_b_abs": abs(actual.log_b - exact_b),
                        "additive_identity_abs": abs(actual.log_g + actual.log_r - actual.log_b),
                        "terminal_state_max_abs": float(np.max(abs(flow.terminal_state - expected_state))),
                        "divergence_integral_abs": abs(flow.divergence_integral - expected_divergence),
                        "path_identity_abs": abs(flow.integral_identity_logpdf + log_det - exact_b),
                    }
                    np.testing.assert_array_less(list(errors.values()), gates["absolute"])
                    wrong_terminal = standard_normal_logpdf(flow.terminal_state, end)
                    rows.append({"coordinates": coordinate_system, "target": label, "probe": probe_name,
                                 "terminal_time": end, "expected_log_r": exact_r,
                                 "flow_log_r": actual.log_r, "divergence_integral": flow.divergence_integral,
                                 "standard_terminal_offset": wrong_terminal - flow.terminal_logpdf,
                                 "nfe": flow.nfe, "accepted_steps": flow.accepted_steps, **errors})
    early = min(config["control_terminal_times"])
    early_offsets = [abs(row["standard_terminal_offset"]) for row in rows if row["terminal_time"] == early]
    if max(early_offsets) <= gates["min_negative_control_gap"]:
        raise AssertionError("Known finite-time terminal density does not distinguish the standard normal")
    return rows


def verify_linear(config, schedule):
    spec = config["linear_control"]
    initial = np.asarray(spec["initial"])
    rate, end = spec["rate"], spec["terminal_time"]
    def field(state, time):
        coefficient = -1.0 - 2.0 * rate / schedule.coefficients(time).beta
        return ScoreEvaluation(coefficient * state, coefficient * state.size)

    flow = integrate_probability_flow(
        initial, field, schedule, standard_normal_logpdf,
        FlowSettings(terminal_time=end, **config["solver"]), check_integral_identity=True,
    )
    expected_state = np.exp(rate * end) * initial
    expected_divergence = rate * end * initial.size
    expected_logpdf = float(-0.5 * (expected_state @ expected_state
                                    + initial.size * np.log(2 * np.pi)) + expected_divergence)
    errors = {"state_max_abs": float(np.max(abs(flow.terminal_state - expected_state))),
              "divergence_abs": abs(flow.divergence_integral - expected_divergence),
              "logpdf_abs": abs(flow.model_logpdf - expected_logpdf),
              "identity_abs": abs(flow.integral_identity_logpdf - expected_logpdf)}
    np.testing.assert_array_less(list(errors.values()), config["tolerances"]["absolute"])
    return {"expected_divergence": expected_divergence, "computed_divergence": flow.divergence_integral,
            "nfe": flow.nfe, **errors}


def posterior_grid(config, schedule):
    spec = config["posterior_grid"]
    x = np.asarray(spec["observation"])
    variance = np.asarray(spec["variances"])
    reference = GaussianVPReference(np.zeros(2), np.diag(variance), schedule)
    settings = FlowSettings(terminal_time=spec["terminal_time"], **config["solver"])
    a = np.linspace(*spec["correlation_bounds"], spec["grid_counts"][0])
    b = np.linspace(*spec["mean_bounds"], spec["grid_counts"][1])
    # Constant spacing cancels in the normalized posterior. The end bins
    # retain trapezoid weights, with uniform priors over both parameter axes.
    wa, wb = np.ones_like(a), np.ones_like(b)
    wa[[0, -1]], wb[[0, -1]] = 0.5, 0.5
    log_weights = np.log(np.outer(wa, wb).ravel())
    rows = []
    for rho in a:
        for mean in b:
            cross = rho * np.sqrt(np.prod(variance))
            cov = np.array([[variance[0], cross], [cross, variance[1]]])
            mu = np.array([mean, 0.0])
            target = GaussianVPReference(mu, cov, schedule)
            field = CorrectedScore(reference, GaussianScoreDifference(reference, target))
            result = evaluate_corrected_likelihood(
                x, reference, field, schedule, lambda state, time: target.evaluate(state, time).logpdf,
                settings,
            )
            # Independent closed-form correlated bivariate density at t=0.
            z0, z1 = (x - mu) / np.sqrt(variance)
            direct = -(np.log(2 * np.pi) + 0.5 * np.log(np.prod(variance) * (1 - rho**2))
                       + 0.5 * (z0**2 + z1**2 - 2 * rho * z0 * z1) / (1 - rho**2))
            rows.append({"rho": float(rho), "mean": float(mean), "analytic_log_b": float(direct),
                         "flow_log_b": result.log_b, "nfe": result.flow.nfe})
    direct = np.array([row["analytic_log_b"] for row in rows])
    actual = np.array([row["flow_log_b"] for row in rows])
    p = np.exp(direct + log_weights - logsumexp(direct + log_weights))
    q = np.exp(actual + log_weights - logsumexp(actual + log_weights))
    abs_error = float(np.max(abs(direct - actual)))
    tv = float(0.5 * np.sum(abs(p - q)))
    np.testing.assert_array_less([abs_error, tv],
                                [config["tolerances"]["absolute"], config["tolerances"]["posterior_total_variation"]])
    for row, analytic_mass, flow_mass in zip(rows, p, q, strict=True):
        row.update(analytic_posterior_mass=float(analytic_mass), flow_posterior_mass=float(flow_mass))
    coordinates = np.array([[row["rho"], row["mean"]] for row in rows])
    return rows, {"points": len(rows), "maximum_absolute_log_density_error": abs_error,
                  "posterior_total_variation": tv, "analytic_mass_sum": float(p.sum()),
                  "flow_mass_sum": float(q.sum()), "analytic_means": (p @ coordinates).tolist(),
                  "flow_means": (q @ coordinates).tolist()}


def verify_failures(schedule):
    def blowup(x, t):
        beta = schedule.coefficients(t).beta
        return ScoreEvaluation(-x - 2 * x**2 / beta, -1.0 - 4.0 * float(x[0]) / beta)
    cases = (
        ("invalid_field", lambda x, t: ScoreEvaluation(x[:-1], 0.0), standard_normal_logpdf),
        ("numerical_failure", zero_residual, lambda x, t: np.nan),
        ("solver_failure", blowup, standard_normal_logpdf),
    )
    statuses = {}
    for status, field, terminal in cases:
        try:
            integrate_probability_flow([2.0], field, schedule, terminal, FlowSettings())
        except FlowError as error:
            if error.status != status or error.nfe < 1:
                raise AssertionError(f"Expected {status}, received {error.status}") from error
            statuses[status] = error.nfe
        else:
            raise AssertionError(f"Expected {status}")
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    inputs = {name: checked(ROOT / row["path"], row["sha256"]) for name, row in config["inputs"].items()}
    prior_verdicts = {
        "p4_2_report": "pass_p4_2_analytic_vp_reference",
        "p4_3_report": "pass_p4_3_prepared_residual_and_divergence",
    }
    for name, expected in prior_verdicts.items():
        prior = json.loads(inputs[name].read_text())
        if prior["status"] != expected:
            raise ValueError(f"{name} has no accepted verdict")
        for path, sha in prior["implementation_sha256"].items():
            checked(ROOT / path, sha)
    schedule = VPSchedule(**json.loads(inputs["p4_2_config"].read_text())["schedule"])
    fixture = json.loads(inputs["analytic_fixtures"].read_text())
    rows = controls(fixture, schedule, config)
    linear = verify_linear(config, schedule)
    grid_rows, grid = posterior_grid(config, schedule)
    failures = verify_failures(schedule)
    args.output.mkdir(parents=True, exist_ok=False)
    table = args.output / "posterior-grid.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=grid_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(grid_rows)
    report = {"status": "pass_p4_4_normalized_probability_flow", "scope": config["scope"],
              "source_revision": config["source_revision"], "config_sha256": digest(args.config),
              "verifier_sha256": digest(Path(__file__)), "implementation_sha256": {
                  "src/sgwb_diffusion/likelihoods/probability_flow.py":
                      digest(ROOT / "src/sgwb_diffusion/likelihoods/probability_flow.py"),
              },
              "runtime": {"machine": platform.machine(), "python": platform.python_version(),
                          "numpy": np.__version__, "scipy": version("scipy"), "precision": "float64"},
              "prior_verdicts": prior_verdicts, "density_checks": rows, "linear_sign_control": linear,
              "posterior_grid": {**grid, "csv_sha256": digest(table)}, "intentional_failure_nfe": failures}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
