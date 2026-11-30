#!/usr/bin/env python3
"""Separate VP endpoint, positive-start and solver errors on fixed pilot cases."""

import argparse
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
import runpy
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian_reference import GaussianVPReference, prepare_matched_reference
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowSettings, evaluate_corrected_likelihood, integrate_probability_flow, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/p4.5-error-budget.json"
P4_2_SCRIPT = ROOT / "scripts/research/route-b/verify-p4-2-vp-reference.py"


@dataclass(frozen=True)
class Case:
    sample: str
    control: str
    point: str
    x: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    target: GaussianVPReference
    reference: GaussianVPReference
    field: CorrectedScore
    log_abs_det: float
    direct: float

    def terminal(self, state, time):
        return self.target.evaluate(state, time).logpdf

    def solve(self, schedule, settings):
        return evaluate_corrected_likelihood(
            self.x, self.reference, self.field, schedule, self.terminal,
            settings, log_abs_det=self.log_abs_det,
        )

    def row(self, variant, value, exact, nfe):
        return {"sample": self.sample, "control": self.control, "point": self.point,
                "variant": variant, "log_density": value, "reference_log_density": exact,
                "signed_error": value - exact, "nfe": nfe}


def pilot_cases(config, inputs, helpers, schedule):
    load, checked_paths = helpers["load"], helpers["checked_paths"]
    prior = checked_paths(load(inputs["p4_2_config"])["inputs"])
    p4_1 = load(prior["p4_1_config"])
    upstream = checked_paths(p4_1["inputs"])
    handoff = load(upstream["handoff_config"])
    physical = checked_paths(handoff["inputs"])
    p3 = runpy.run_path(str(upstream["handoff_verifier"]))
    archive = p3["archive"]
    fixtures = archive(upstream["handoff_fixtures"])
    raw = archive(physical["gaussian_inputs"])
    base = archive(physical["band_covariance"])
    base.update({key: raw[key] for key in ("response", "acc_transfer", "oms_transfer")})
    expanded = archive(physical["expanded_covariance"])
    calibration = [load(physical[key]) for key in ("foreground", "band_calibration")]
    factor, h0 = float(fixtures["likelihood_factor"]), float(raw["hubble_s_inv"])
    candidates = load(prior["candidate_points"])
    archived = load(prior["p4_1_report"])["pilot_checks"]
    spec = p4_1["test_affine_map"]
    W = spec["pilot_scale"] * np.asarray(spec["matrix"])
    center = np.asarray(spec["scaled_center"]) / spec["pilot_scale"]
    mu = -W @ center
    bounds = candidates["prior_bounds_code"]
    for name, null_label in config["observations"].items():
        y = fixtures[f"{name}_packed"]
        cache = expanded if name == "expanded-00" else base
        assembled, options = p3["assemble"](p3["unpack_xyz"](y), cache, *calibration)
        model = p3["make_matched_gaussian"](assembled, factor, h0, **options)
        for point, row in candidates["points"].items():
            theta = np.asarray(row["theta_code"])
            blocks = p3["fft_real_covariance"](model.covariance(theta), factor)
            covariance = W @ blocks @ W.T
            candidate = prepare_matched_reference(
                model.covariance, theta, bounds, factor, schedule, transform=W, center=center
            )
            x = candidate.transform_observation(y)
            direct = helpers["direct_block_evaluation"](x - mu, covariance)[2] + candidate.log_abs_det
            np.testing.assert_allclose(direct, archived[name]["points"][point]["matched_gaussian_loglike"],
                                       rtol=0, atol=1e-5)
            yield Case(name, null_label, point, x, mu, covariance, candidate.gaussian,
                       candidate.gaussian, CorrectedScore(candidate.gaussian, zero_residual),
                       candidate.log_abs_det, direct)
            if name in config["shift_controls"]:
                sign = np.where(np.arange(x.size).reshape(x.shape) % 2 == 0, 1., -1.)
                # Fix the perturbation in Cholesky-whitened coordinates so a
                # poorly conditioned block cannot amplify its Mahalanobis norm.
                shift = config["mean_shift_in_cholesky_coordinates"] * np.einsum(
                    "...ij,...j->...i", np.linalg.cholesky(covariance), sign
                )
                mean = mu + shift
                target = GaussianVPReference(mean, covariance, schedule)
                direct_target = helpers["direct_block_evaluation"](x - mean, covariance)[2]
                yield Case(name, "known_mean_shift", point, x, mean, covariance, target, candidate.gaussian,
                           CorrectedScore(candidate.gaussian, GaussianScoreDifference(candidate.gaussian, target)),
                           candidate.log_abs_det, direct_target + candidate.log_abs_det)


def analytic_transport(case, schedule, time):
    # Form the known Gaussian transport using a separate block spectral
    # calculation. The Jacobian is for the deterministic flow, not VP noise.
    chol = np.linalg.cholesky(case.covariance)
    vectors, roots, _ = np.linalg.svd(chol, full_matrices=False)
    vp = schedule.coefficients(time)
    variance = roots**2
    log_ratio = np.log1p(vp.noise_variance * (1.0 / variance - 1.0))
    ratio = np.exp(0.5 * log_ratio)
    coefficients = np.einsum("...ji,...j->...i", vectors, case.x - case.mean)
    state = vp.alpha * case.mean + np.einsum("...ij,...j->...i", vectors, ratio * coefficients)
    return state, 0.5 * float(np.sum(log_ratio))


def summarize(rows, anchor):
    errors = {}
    for row in rows:
        label = (row["sample"], row["control"], row["variant"])
        errors.setdefault(label, {})[row["point"]] = row["signed_error"]
    summary = {}
    for (sample, control, variant), points in errors.items():
        delta = {p: abs(v - points[anchor]) for p, v in points.items()}
        worst = max(delta, key=delta.get)
        summary.setdefault(variant, {})[f"{sample}/{control}"] = {
            "points": len(points), "maximum_absolute_error": max(map(abs, points.values())),
            "maximum_anchored_delta_error": delta[worst], "worst_delta_point": worst,
        }
    return summary


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    helpers = runpy.run_path(str(P4_2_SCRIPT))
    load, digest, checked_paths = (helpers[key] for key in ("load", "digest", "checked_paths"))
    config = load(args.config)
    inputs = checked_paths(config["inputs"])
    if load(inputs["p4_4_report"])["status"] != "pass_p4_4_normalized_probability_flow":
        raise ValueError("Expected accepted P4.4 evidence")
    p4_2 = load(inputs["p4_2_config"])
    schedule = VPSchedule(**p4_2["schedule"])
    candidates_path = checked_paths(p4_2["inputs"])["candidate_points"]
    anchor = load(candidates_path)["anchor"]
    terminal_time = max(config["terminal_scan"])
    strict = FlowSettings(terminal_time=terminal_time, **config["reference_solver"])
    tight_gate = config["gates"]["strict_absolute"]
    delta_gate = config["gates"]["delta_loglike_absolute"]

    args.output.mkdir(parents=True, exist_ok=False)
    cases, exact_rows = [], []
    for case in pilot_cases(config, inputs, helpers, schedule):
        exact = case.solve(schedule, strict)
        exact_rows.append(case.row("strict_vs_direct_t0", exact.log_b, case.direct, exact.flow.nfe))
        cases.append((case, exact.log_b))
    write_csv(args.output / "strict-reference.csv", exact_rows)
    if max(abs(row["signed_error"]) for row in exact_rows) >= tight_gate:
        raise RuntimeError("Strict ODE failed its independent direct-density gate")
    print(f"Strict reference passed for {len(cases)} cases", flush=True)

    terminal_rows, start_rows, transported_rows = [], [], []
    for case, exact in cases:
        if case.point not in config["sentinels"]:
            continue
        for time in config["terminal_scan"]:
            result = case.solve(schedule, FlowSettings(terminal_time=time, **config["reference_solver"]))
            offset = standard_normal_logpdf(result.flow.terminal_state, time) - result.flow.terminal_logpdf
            terminal_rows.append(case.row(f"standard_only_T={time:g}", result.log_b + offset,
                                          result.log_b, result.flow.nfe))
            if abs(result.log_b - exact) >= tight_gate:
                raise RuntimeError("Changing exact terminal time changed the strict answer")
        for start in config["start_scan"]:
            settings = FlowSettings(terminal_time=terminal_time, start_time=start, **config["reference_solver"])
            raw = integrate_probability_flow(case.x, case.field, schedule, case.terminal, settings)
            log_epsilon = case.target.evaluate(case.x, start).logpdf + case.log_abs_det
            np.testing.assert_allclose(raw.model_logpdf + case.log_abs_det, log_epsilon, rtol=0, atol=tight_gate)
            start_rows.append(case.row(f"same_state_at_t={start:g}", log_epsilon, case.direct, raw.nfe))
            state, early_jacobian = analytic_transport(case, schedule, start)
            transported = integrate_probability_flow(state, case.field, schedule, case.terminal, settings)
            value = transported.model_logpdf + early_jacobian + case.log_abs_det
            transported_rows.append(case.row(f"transported_t={start:g}", value, exact, transported.nfe))
    write_csv(args.output / "terminal-scan.csv", terminal_rows)
    write_csv(args.output / "same-state-start-scan.csv", start_rows)
    write_csv(args.output / "transported-start-scan.csv", transported_rows)
    if max(abs(row["signed_error"]) for row in transported_rows) >= tight_gate:
        raise RuntimeError("Transported restart failed to recover its time-zero density")
    print("Separated terminal and start sweeps passed their reference checks", flush=True)

    tolerance_rows, combined_rows = [], []
    for name, options in config["fast_solvers"].items():
        settings = FlowSettings(terminal_time=terminal_time, **options)
        for case, exact in cases:
            fast = case.solve(schedule, settings)
            tolerance_rows.append(case.row(name, fast.log_b, exact, fast.flow.nfe))
            offset = standard_normal_logpdf(fast.flow.terminal_state, terminal_time) - fast.flow.terminal_logpdf
            combined_rows.append(case.row(name, fast.log_b + offset, exact, fast.flow.nfe))
        print(f"Completed full candidate sweep for {name}", flush=True)
    write_csv(args.output / "solver-tolerance-scan.csv", tolerance_rows)
    write_csv(args.output / "combined-scan.csv", combined_rows)
    combined = summarize(combined_rows, anchor)
    isolated = summarize(tolerance_rows, anchor)
    worst_by_variant = {name: max(row["maximum_anchored_delta_error"] for row in per_case.values())
                        for name, per_case in combined.items()}
    isolated_worst = {name: max(row["maximum_anchored_delta_error"] for row in per_case.values())
                      for name, per_case in isolated.items()}
    passing = [name for name in config["combined_selection_order"]
               if max(worst_by_variant[name], isolated_worst[name]) < delta_gate]
    if not passing:
        raise RuntimeError("No registered combined setting met the anchored likelihood-difference gate")
    chosen = passing[0]
    tables = sorted(args.output.glob("*.csv"))
    report = {
        "status": "pass_p4_5_engineering_error_budget", "scope": config["scope"],
        "source_revision": config["source_revision"], "config_sha256": digest(args.config),
        "verifier_sha256": digest(Path(__file__)),
        "implementation_sha256": {"src/sgwb_diffusion/likelihoods/probability_flow.py":
                                  digest(ROOT / "src/sgwb_diffusion/likelihoods/probability_flow.py")},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": version("scipy"), "jax": jax.__version__, "machine": platform.machine()},
        "case_counts": {"strict": len(exact_rows), "terminal": len(terminal_rows),
                        "same_state_start": len(start_rows), "transported_start": len(transported_rows),
                        "tolerances": len(tolerance_rows), "combined": len(combined_rows)},
        "gates": config["gates"], "anchor": anchor,
        "strict_reference": summarize(exact_rows, anchor),
        "terminal_only": summarize(terminal_rows, anchor),
        "same_state_smoothed_density": summarize(start_rows, anchor),
        "transported_start_plus_early_jacobian": summarize(transported_rows, anchor),
        "solver_only": isolated, "combined": combined,
        "combined_max_anchored_delta_by_variant": worst_by_variant,
        "solver_only_max_anchored_delta_by_variant": isolated_worst,
        "selected": {"label": chosen, "terminal": "standard_normal", "terminal_time": terminal_time,
                     "start_time": 0.0, **config["fast_solvers"][chosen]},
        "table_sha256": {table.name: digest(table) for table in tables},
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
