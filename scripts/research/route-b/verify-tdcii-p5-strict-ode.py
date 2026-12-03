#!/usr/bin/env python3
"""Check strict probability-flow integration of the frozen P5.6 learned fields."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from sgwb_diffusion.data.route_b_whitening import FixedWhitening
from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowError, FlowSettings, evaluate_corrected_likelihood, integrate_probability_flow,
    standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.residual_training import load_inference
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/research/route-b"
MATRIX = RESULTS / "p5-tdcii-likelihood-matrix/matrix.json"
HANDOFF = RESULTS / "p4-tdcii-b2-handoff/p5-interface.json"
PARAMETERS = ROOT / "configs/research/shared/parameters.json"


def digest(path, expected=None):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Incorrect SHA-256: {path}")
    return actual


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def trace_check(model, weights, state, condition, time):
    flat = jnp.asarray(state.ravel())

    def score(value):
        return model.evaluate(weights, value.reshape(state.shape), time, condition)[0].ravel()

    # Sum exact JVP diagonal entries in blocks. This avoids a dense Jacobian.
    _, derivative = jax.linearize(score, flat)

    @jax.jit
    def diagonal(indices):
        basis = jax.nn.one_hot(indices, flat.size, dtype=flat.dtype)
        return jax.vmap(derivative)(basis)[jnp.arange(len(indices)), indices]

    indices = np.minimum(np.arange(((flat.size + 31) // 32) * 32), flat.size - 1)
    entries = np.concatenate([np.asarray(diagonal(batch)) for batch in indices.reshape(-1, 32)])
    independent = entries[:flat.size].sum()
    declared = float(model.evaluate(weights, state, time, condition)[1])
    return {"time": time, "analytic": declared, "jvp": float(independent),
            "absolute_error": abs(float(independent) - declared)}


def record(result, jac):
    flow = result.flow
    return {"log_g": result.log_g, "log_r": result.log_r, "log_b": result.log_b,
            "nfe": flow.nfe, "accepted_steps": flow.accepted_steps,
            "elapsed_seconds": result.elapsed_seconds, "terminal_logpdf": flow.terminal_logpdf,
            "divergence_integral": flow.divergence_integral,
            "path_identity_error_nat": abs(flow.integral_identity_logpdf + jac - result.log_b)}


def check_start(state, ref, field, schedule, settings, jac, direct, terminal):
    split = 1e-3
    try:
        evaluate_corrected_likelihood(
            state, ref, field, schedule, terminal, replace(settings, start_time=split), log_abs_det=jac)
    except ValueError as error:
        if "must start at t=0" not in str(error):
            raise
    else:
        raise AssertionError("Clean likelihood accepted a positive start")
    prefix = integrate_probability_flow(state, field, schedule, terminal, replace(settings, terminal_time=split))
    suffix = integrate_probability_flow(prefix.terminal_state, field, schedule, terminal,
                                        replace(settings, start_time=split))
    return {"split_time": split, "untransported_start_rejected": True,
            "prefix_nfe": prefix.nfe, "suffix_nfe": suffix.nfe,
            "split_vs_direct_abs_nat": abs(suffix.model_logpdf + prefix.divergence_integral + jac - direct)}


def pair_span(errors):
    """Maximum absolute difference across all unordered pairs."""
    return float(np.ptp(errors))


def summary(rows, gates):
    strict_errors = [r["strict"]["log_r"] - r["strict_comparison"]["log_r"] for r in rows]
    terminal_errors = [r["earlier_terminal"]["log_r"] - r["strict_comparison"]["log_r"] for r in rows]
    result = {"points": len(rows),
              "strict_abs_max_nat": max(map(abs, strict_errors)),
              "strict_pair_max_nat": pair_span(strict_errors),
              "terminal_abs_max_nat": max(map(abs, terminal_errors)),
              "terminal_pair_max_nat": pair_span(terminal_errors),
              "path_identity_abs_max_nat": max(ev["path_identity_error_nat"] for row in rows
                                               for name, ev in row.items() if name in
                                               ("strict", "strict_comparison", "earlier_terminal", "exact_terminal")),
              "reference_path_identity_abs_max_nat": max(
                  r.get("identity_refinement", r["strict_comparison"])["path_identity_error_nat"] for r in rows),
              "identity_refinements": sum("identity_refinement" in r for r in rows),
              "start_abs_max_nat": max(r["start"]["split_vs_direct_abs_nat"] for r in rows if "start" in r)}
    passed = (result["strict_pair_max_nat"] < gates["strict_pair_max_abs_nat_lt"]
              and result["terminal_pair_max_nat"] < gates["physical_terminal_pair_sensitivity_max_abs_nat_lt"]
              and result["start_abs_max_nat"] < 0.01
              and result["reference_path_identity_abs_max_nat"] < 1e-8)
    if "exact_terminal" in rows[0]:
        residuals = [r["exact_terminal"]["log_r"] for r in rows]
        result |= {"zero_abs_max_nat": max(map(abs, residuals)), "zero_pair_max_nat": pair_span(residuals)}
        passed &= (result["zero_abs_max_nat"] < gates["zero_residual_oracle_max_abs_log_r_nat_lt"]
                   and result["zero_pair_max_nat"] < gates["zero_residual_oracle_pair_max_abs_nat_lt"])
    else:
        result["trace_abs_max"] = max(t["absolute_error"] for r in rows for t in r.get("trace", []))
        passed &= result["trace_abs_max"] < 1e-8
    return result | {"passed": bool(passed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    matrix = json.loads(MATRIX.read_text())
    spec = matrix["protocol"]
    for path, expected in matrix["input_sha256"].items():
        digest(ROOT / path, expected)
    handoff = json.loads(HANDOFF.read_text())["observation"]
    digest(args.cohort / "fit-manifest.json", matrix["fit_manifest_sha256"])
    white_path = args.cohort / "whitening-frequency.npz"
    digest(white_path, matrix["whitening_file_sha256"])
    white = FixedWhitening.load(white_path)
    if white.fingerprint != matrix["whitening_fingerprint"]:
        raise ValueError("Unexpected whitening coordinates")
    paths = [ROOT / handoff["paths"][k] for k in ("matrix", "engineering_fixture", "band_cache")]
    params = ParameterContract.load(PARAMETERS)
    schedule = VPSchedule(**matrix["vp_schedule"])
    solver = spec["solver"]
    settings = {key: FlowSettings(terminal_time=solver["terminal_time"], start_time=solver["start_time"],
                                  **solver[key]) for key in ("strict", "strict_comparison")}
    settings["earlier_terminal"] = replace(settings["strict_comparison"],
                                           terminal_time=solver["terminal_sensitivity_time"])
    identity_settings = replace(settings["strict_comparison"], rtol=1e-13, state_atol=1e-15,
                                integral_atol=1e-15)
    smoke, = (row for row in matrix["observations"] if row["smoke"])
    models = {"A-matched": (None, None, None)}
    for name, spec_model in matrix["models"].items():
        path = ROOT / spec_model["path"]
        digest(path, spec_model["sha256"])
        model, weights = load_inference(path, spec_model["training_identity"], whitening=white)
        models[name] = model, weights, jax.jit(model.evaluate)

    args.run_dir.mkdir(parents=True, exist_ok=False)
    report_path = args.run_dir / "verification.json"
    report = {"matrix_sha256": digest(MATRIX), "runner_sha256": digest(Path(__file__)),
              "parameters_sha256": digest(PARAMETERS), "jax": jax.__version__, "scipy": scipy.__version__,
              "backend": jax.default_backend(), "x64": jax.config.jax_enable_x64, "realization_id": smoke["id"],
              "archive_sha256": smoke["sha256"], "settings": solver,
              "checks": {"split_start_time": 1e-3, "split_absolute_nat_lt": 0.01,
                         "reference_path_identity_absolute_nat_lt": 1e-8,
                         "identity_refinement": {"rtol": 1e-13, "state_atol": 1e-15, "integral_atol": 1e-15},
                         "full_trace_absolute_lt": 1e-8},
              "locked_test_accessed": False, "observations": {}, "failures": [], "status": "running"}
    for law in spec["laws"]:
        fields = report["observations"][law] = {}
        target = RouteBTarget.from_tdcii_paired(
            *paths, args.cohort / smoke["archive"], smoke["id"], law,
            whitening=white, parameters=params, schedule=schedule, settings=settings["strict"],
            bind_residual=lambda theta: zero_residual, terminal_logpdf=lambda theta, x, t: standard_normal_logpdf(x, t),
            expected_observation_sha256=smoke["sha256"], expected_role="validation",
            expected_seed_namespace=matrix["validation_seed_namespace"], **handoff["fingerprints"])
        np.testing.assert_array_equal(target.parameters.prior_bounds, matrix["prior_bounds_code"])
        state = target.initial_state
        jac = white.log_abs_det
        for name, (model, weights, evaluator) in models.items():
            entry = fields[name] = {"rows": []}
            for index, point in enumerate(smoke["points"]):
                theta = np.asarray(point["theta_code"])
                ref = target.prepare_reference(theta)
                condition = target.parameters.code_to_network(theta)
                field = CorrectedScore(ref, zero_residual if model is None else
                                       model.bind(weights, condition, evaluator=evaluator))
                row = {"label": point["label"]}
                methods = {key: (value, standard_normal_logpdf) for key, value in settings.items()}
                if model is None:
                    methods["exact_terminal"] = (settings["strict_comparison"],
                                                 lambda x, t: ref.evaluate(x, t).logpdf)
                try:
                    for key, (step, terminal) in methods.items():
                        result = evaluate_corrected_likelihood(
                            state, ref, field, schedule, terminal, step,
                            log_abs_det=jac, check_integral_identity=True)
                        row[key] = record(result, jac)
                    if row["strict_comparison"]["path_identity_error_nat"] >= 1e-8:
                        refined = evaluate_corrected_likelihood(
                            state, ref, field, schedule, standard_normal_logpdf, identity_settings,
                            log_abs_det=jac, check_integral_identity=True)
                        row["identity_refinement"] = record(refined, jac)
                    if index < 2:
                        terminal = methods.get("exact_terminal", methods["strict_comparison"])[1]
                        direct = row.get("exact_terminal", row["strict_comparison"])["log_b"]
                        row["start"] = check_start(state, ref, field, schedule, settings["strict_comparison"],
                                                   jac, direct, terminal)
                        if model is not None:
                            row["trace"] = [trace_check(model, weights, state, condition, t) for t in (0., 0.1, 1.)]
                except FlowError as error:
                    report["failures"].append({"law": law, "model": name, "point": point["label"],
                                               "status": error.status, "nfe": error.nfe,
                                               "elapsed_seconds": error.elapsed_seconds, "message": str(error)})
                    report["status"] = "failed"
                    save(report_path, report)
                    raise
                entry["rows"].append(row)
                if index == 1:
                    entry["initial_smoke"] = summary(entry["rows"], spec["gates"])
                    save(report_path, report)
                    if not entry["initial_smoke"]["passed"]:
                        report["status"] = "failed"
                        save(report_path, report)
                        raise SystemExit(f"Initial smoke gate failed for {law} {name}")
            entry["summary"] = summary(entry["rows"], spec["gates"])
            save(report_path, report)
            print(law, name, entry["summary"], flush=True)
    passed = all(e["summary"]["passed"] for group in report["observations"].values() for e in group.values())
    report["status"] = "passed" if passed else "failed"
    save(report_path, report)
    if not passed:
        raise SystemExit("Full first-pair strict ODE scans failed")


if __name__ == "__main__":
    main()
