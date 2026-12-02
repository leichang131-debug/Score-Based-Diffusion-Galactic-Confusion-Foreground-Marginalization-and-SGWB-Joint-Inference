#!/usr/bin/env python3
"""Measure disjoint P4-TDCII.5 error sources and audit all registered parameter pairs."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
import runpy
from statistics import median
import sys
from time import perf_counter

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.inference.route_b_target import RouteBTarget
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowError, FlowSettings, integrate_probability_flow, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.likelihoods.tdcii_route_b_reference import CHANNEL_BASIS, load_tdcii_route_b_reference
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.vp import VPSchedule
from sgwb_diffusion.physics.parameters import ParameterContract

CONFIG = Path("configs/research/route-b/tdcii-p4-error-budget.json")
VP_DRIVER = Path("scripts/research/route-b/verify-tdcii-p4-vp-reference.py")
VP_CFG = Path("configs/research/route-b/tdcii-p4-vp-reference.json")
VP_REPORT = Path("results/research/route-b/p4-tdcii-vp-reference/verification.json")
P4_1 = Path("results/research/route-b/p4-tdcii-analytic-controls")
P4_4 = Path("results/research/route-b/p4-tdcii-probability-flow")
HANDOFF = Path("results/research/route-b/p3-tdcii-handoff/verification.json")
MATRIX = Path("configs/research/route-a/tdcii-p3-experiment-matrix.json")
CACHE = Path("results/research/route-a/p3-tdcii-matched/band-csd.npz")
PARAMS = Path("configs/research/shared/parameters.json")


@dataclass(frozen=True)
class ShiftedReference:
    base: object
    schedule: VPSchedule
    shift: np.ndarray

    def evaluate(self, x, time):
        return self.base.evaluate(x - self.schedule.coefficients(time).alpha * self.shift, time)


@dataclass(frozen=True)
class Case:
    observation: str
    control: str
    candidate: str
    x: np.ndarray
    target: object
    field: object
    mean: np.ndarray
    root: np.ndarray
    log_jacobian: float
    direct: float
    preparation_seconds: float

    def terminal(self, x, t):
        return self.target.evaluate(x, t).logpdf

    def row(self, **metrics):
        return {"observation": self.observation, "control": self.control, "candidate": self.candidate,
                **metrics}


def cases(args, known, registry, vp_cfg, handoff, cfg, helpers, schedule):
    params = ParameterContract.load(ROOT / PARAMS)
    paths = (ROOT / MATRIX, args.fixture, ROOT / CACHE)
    hashes = handoff["fixture_and_cache_hashes"]
    fingerprints = {k: hashes[k] for k in (
        "expected_matrix_sha256", "expected_fixture_sha256", "expected_cache_sha256")}
    anchor = np.array(registry["candidates"][registry["anchor"]])
    for key, observation in known["observation_controls"].items():
        selection, experiment = key.split("/")
        _, stable = load_tdcii_route_b_reference(*paths, experiment, selection, **fingerprints)
        white = helpers["affine_for_mode"](cfg["affine_mode"], stable.conditioned_covariance(anchor),
                                           stable.data_shape, vp_cfg)
        target = RouteBTarget.from_tdcii(
            *paths, experiment, selection=selection, whitening=white, parameters=params,
            schedule=schedule, settings=FlowSettings(),
            bind_residual=lambda _: zero_residual,
            terminal_logpdf=lambda theta, x, t: standard_normal_logpdf(x, t),
            **fingerprints,
        )
        x = target.initial_state
        log_jacobian = white.log_abs_det
        mean = np.broadcast_to(-(white.matrix @ white.center[..., None])[..., 0], x.shape)
        transform = np.linalg.solve(CHANNEL_BASIS.T, white.matrix.swapaxes(-2, -1)).swapaxes(-2, -1)
        for label in registry["candidate_order"]:
            theta = np.array(registry["candidates"][label])
            start = perf_counter()
            g = target.prepare_reference(theta)
            preparation_seconds = perf_counter() - start
            root = transform @ np.linalg.cholesky(stable.conditioned_covariance(theta))
            marginal_sd = np.sqrt(np.sum(root**2, axis=-1))
            shift = np.asarray(cfg["mean_shift_in_marginal_sd"]) * marginal_sd
            baseline = observation["full_log_g"][label]
            clean_base = helpers["oracle"](x - mean, root, 1., 0.)[2] + log_jacobian
            clean_fit_error = abs(clean_base - baseline)
            if clean_fit_error > cfg["gates"]["clean_gaussian_oracle_absolute"]:
                raise ValueError(f"Independent clean Gaussian disagrees with P4.1: {key}/{label} {clean_fit_error}")
            for control in cfg["controls"]:
                if control == "zero_residual":
                    p, m, direct, residual = g, mean, baseline, zero_residual
                else:
                    p = ShiftedReference(g, schedule, shift)
                    m = mean + shift
                    direct = helpers["oracle"](x - m, root, 1., 0.)[2] + log_jacobian
                    residual = GaussianScoreDifference(g, p)
                yield Case(key, control, label, x, p, CorrectedScore(g, residual), m, root,
                           log_jacobian, direct, preparation_seconds)


def settings(cfg, solver, time=None, start=0.):
    end = max(cfg["terminal_scan"]) if time is None else time
    return FlowSettings(terminal_time=end, start_time=start, **solver)


def solve(case, schedule, setting, x=None, prefix=0.):
    flow = integrate_probability_flow(case.x if x is None else x, case.field, schedule, case.terminal, setting)
    exact = flow.model_logpdf + prefix + case.log_jacobian
    offset = standard_normal_logpdf(flow.terminal_state, setting.terminal_time) - flow.terminal_logpdf
    return exact, float(offset), flow


def analytic_transport(case, factors, schedule, time):
    vectors, roots, projected = factors
    vp = schedule.coefficients(time)
    # expm1-based VP variance and log1p retain precision at very small t.
    log_ratio = np.log1p(vp.noise_variance * (1 / roots**2 - 1))
    state = vp.alpha * case.mean + np.einsum("...ij,...j->...i", vectors, np.exp(0.5 * log_ratio) * projected)
    return state, 0.5 * float(log_ratio.sum())


def separated_scans(case, schedule, cfg, oracle):
    if case.candidate not in cfg["sentinels"]:
        return [], []
    vectors, roots, _ = np.linalg.svd(case.root, full_matrices=False)
    factors = (vectors, roots, np.einsum("...ji,...j->...i", vectors, case.x - case.mean))
    terminals, starts = [], []
    gate = cfg["gates"]["strict_absolute"]
    for end in cfg["terminal_scan"]:
        state, prefix = analytic_transport(case, factors, schedule, end)
        vp = schedule.coefficients(end)
        exact = oracle(state - vp.alpha * case.mean, case.root, vp.alpha, np.sqrt(vp.noise_variance))[2]
        direct_error = abs(exact + prefix + case.log_jacobian - case.direct)
        if direct_error >= gate:
            raise ValueError(f"Analytic terminal transport error: {case.candidate}, t={end}, {direct_error}")
        terminals.append(case.row(terminal_time=end, exact_transport_absolute_error=direct_error,
                                  standard_terminal_signed_error=standard_normal_logpdf(state, end) - exact))
    for start in cfg["start_scan"]:
        vp = schedule.coefficients(start)
        marginal = lambda state: oracle(state - vp.alpha * case.mean, case.root,
                                         vp.alpha, np.sqrt(vp.noise_variance))[2]
        naive = marginal(case.x) + case.log_jacobian
        state, prefix = analytic_transport(case, factors, schedule, start)
        transported = marginal(state) + prefix + case.log_jacobian
        analytic_error = abs(transported - case.direct)
        naive_error, transported_error, naive_nfe, transported_nfe = None, None, None, None
        if case.candidate in cfg["restart_ode_sentinels"] and start in cfg["restart_ode_times"]:
            solver = settings(cfg, cfg["refined"], start=start)
            naive_flow, _, f1 = solve(case, schedule, solver)
            transported_flow, _, f2 = solve(case, schedule, solver, state, prefix)
            naive_error, transported_error = abs(naive_flow - naive), abs(transported_flow - case.direct)
            naive_nfe, transported_nfe = f1.nfe, f2.nfe
            if max(naive_error, transported_error) >= gate:
                raise ValueError(f"Positive-time restart disagreement: {case.candidate} t={start}: "
                                 f"{naive_error}, {transported_error}")
        if analytic_error >= gate:
            raise ValueError(f"Analytically transported restart disagrees at {start}: {analytic_error}")
        starts.append(case.row(start_time=start, same_state_signed_error=naive - case.direct,
                               transported_analytic_absolute_error=analytic_error,
                               same_state_ode_marginal_absolute_error=naive_error,
                               transported_ode_absolute_error=transported_error,
                               same_state_nfe=naive_nfe, transported_nfe=transported_nfe))
    return terminals, starts


def pair_audit(rows, pairs, candidate_order, lhs, rhs):
    groups = defaultdict(dict)
    for row in rows:
        group = (row["observation"], row["control"])
        if row["candidate"] in groups[group]:
            raise ValueError("Duplicate candidate in pair comparison")
        groups[group][row["candidate"]] = (row[lhs], row[rhs])
    result = {}
    for (obs, control), group in groups.items():
        if list(group) != candidate_order:
            raise ValueError("Pair audit does not match the frozen candidate order")
        a = np.array([group[point][0] for point in candidate_order])
        b = np.array([group[point][1] for point in candidate_order])
        positions = {point: i for i, point in enumerate(candidate_order)}
        ij = np.array([[positions[left], positions[right]] for left, right in pairs])
        errors = (a[ij[:, 0]] - a[ij[:, 1]]) - (b[ij[:, 0]] - b[ij[:, 1]])
        worst = int(np.argmax(np.abs(errors)))
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite likelihood difference")
        result[f"{obs}/{control}"] = {"pairs": len(errors), "maximum_absolute_error": abs(float(errors[worst])),
                                      "worst_pair": pairs[worst], "worst_signed_error": float(errors[worst])}
    return result


def worst(audit):
    group, row = max(audit.items(), key=lambda item: item[1]["maximum_absolute_error"])
    return {"group": group, **row}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timed_solve(case, schedule, setting, label, timings):
    start = perf_counter()
    try:
        exact, offset, flow = solve(case, schedule, setting)
    except FlowError as exc:
        elapsed = perf_counter() - start
        row = case.row(solver=label, status=exc.status, exact_logpdf=None, terminal_signed_error=None,
                       combined_logpdf=None, direct_logpdf=case.direct, nfe=exc.nfe, accepted_steps=None)
    else:
        elapsed = perf_counter() - start
        row = case.row(solver=label, status="ok", exact_logpdf=exact, terminal_signed_error=offset,
                       combined_logpdf=exact + offset, direct_logpdf=case.direct, nfe=flow.nfe,
                       accepted_steps=flow.accepted_steps)
    timings.append(case.row(solver=label, status=row["status"], nfe=row["nfe"],
                            preparation_seconds=case.preparation_seconds, flow_seconds=elapsed))
    return row


def endpoint_start_summary(terminals, starts):
    terminal_summary = {}
    for time in sorted({r["terminal_time"] for r in terminals}):
        picked = [r for r in terminals if r["terminal_time"] == time]
        terminal_summary[str(time)] = {
            "cases": len(picked),
            "maximum_terminal_approximation_absolute_error": max(abs(r["standard_terminal_signed_error"]) for r in picked),
            "maximum_exact_transport_absolute_error": max(r["exact_transport_absolute_error"] for r in picked),
        }
    start_summary = {}
    for time in sorted({r["start_time"] for r in starts}):
        picked = [r for r in starts if r["start_time"] == time]
        ode = [r for r in picked if r["transported_ode_absolute_error"] is not None]
        start_summary[str(time)] = {
            "cases": len(picked), "ode_restarts": len(ode),
            "maximum_same_state_absolute_error": max(abs(r["same_state_signed_error"]) for r in picked),
            "maximum_transported_analytic_absolute_error": max(r["transported_analytic_absolute_error"] for r in picked),
            "maximum_transported_ode_absolute_error": max((r["transported_ode_absolute_error"] for r in ode), default=None),
            "maximum_same_state_ode_marginal_absolute_error": max(
                (r["same_state_ode_marginal_absolute_error"] for r in ode), default=None),
        }
    return terminal_summary, start_summary


def main(args):
    if not jax.config.x64_enabled:
        raise ValueError("The strict TDC II budget requires JAX_ENABLE_X64=1")
    cfg = json.loads((ROOT / CONFIG).read_text())
    gates = cfg["gates"]
    helpers = runpy.run_path(str(ROOT / VP_DRIVER))
    digest, pinned = helpers["digest"], helpers["pinned"]
    upstream = (P4_1 / "verification.json", P4_1 / "known-answers.json", P4_1 / "candidate-registry.json",
                VP_CFG, VP_REPORT, P4_4 / "verification.json", P4_4 / "replay.json", HANDOFF, MATRIX, PARAMS)
    inputs = {path: pinned(path, cfg["source_revision"]) for path in upstream}
    vp = inputs[VP_REPORT]
    first = inputs[P4_1 / "verification.json"]
    fourth = inputs[P4_4 / "verification.json"]
    fixture_hash = digest(args.fixture)
    if (first["status"] != "pass_tdcii_p4_1_frozen_validation_matrix_and_oracles"
            or vp["status"] != "pass_tdcii_p4_2_analytic_vp_reference_and_adapters"
            or fourth["status"] != "pass_tdcii_p4_4_probability_flow_and_normalized_likelihood"
            or not cfg["scope"] == first["scope"] == vp["scope"] == fourth["scope"]
            or not fixture_hash == first["fixture_sha256"] == vp["fixture_sha256"] == fourth["fixture_sha256"]
            or digest(ROOT / P4_4 / "verification.json") != inputs[P4_4 / "replay.json"]["outputs_sha256"]["verification.json"]):
        raise ValueError("Inconsistent P4 upstream acceptance or fixture fingerprint")
    for path, expected in fourth["code_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Changed P4.4 implementation: {path}")
    for name, expected in fourth["outputs_sha256"].items():
        if digest(ROOT / P4_4 / name) != expected:
            raise ValueError(f"Changed P4.4 output: {name}")

    known = inputs[P4_1 / "known-answers.json"]
    registry = inputs[P4_1 / "candidate-registry.json"]
    order, pairs = registry["candidate_order"], registry["pairs"]
    coefficients = vp["coefficients"]
    schedule = VPSchedule(coefficients["0.0"]["beta"], coefficients["1.0"]["beta"])
    trials = {entry["label"]: {k: v for k, v in entry.items() if k != "label"} for entry in cfg["fast_solvers"]}
    all_solvers = {"strict": cfg["strict"], "refined": cfg["refined"], **trials}
    flow_settings = {label: settings(cfg, solver) for label, solver in all_solvers.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    strict_rows, terminals, starts, timings = [], [], [], []
    solver_rows = defaultdict(list)
    n_cases = len(known["observation_controls"]) * len(cfg["controls"]) * len(order)
    for count, case in enumerate(cases(args, known, registry, inputs[VP_CFG], inputs[HANDOFF], cfg, helpers,
                                       schedule), 1):
        strict = timed_solve(case, schedule, flow_settings["strict"], "strict", timings)
        refined = timed_solve(case, schedule, flow_settings["refined"], "refined", timings)
        if strict["status"] != "ok" or refined["status"] != "ok":
            raise ValueError(f"Strict reference failure: {strict}, {refined}")
        e1 = abs(strict["exact_logpdf"] - case.direct)
        e2 = abs(refined["exact_logpdf"] - case.direct)
        if max(e1, e2) >= gates["strict_absolute"]:
            raise ValueError(f"Strict ODE vs direct exceeds gate: {case.observation}/{case.control}/{case.candidate}: "
                             f"{e1:.12g}, {e2:.12g}, nfe={strict['nfe']}/{refined['nfe']}")
        strict_rows.append(case.row(direct_logpdf=case.direct, strict_logpdf=strict["exact_logpdf"],
                                    refined_logpdf=refined["exact_logpdf"], strict_absolute_error=e1,
                                    refined_absolute_error=e2, strict_nfe=strict["nfe"], refined_nfe=refined["nfe"]))
        term_rows, start_rows = separated_scans(case, schedule, cfg, helpers["oracle"])
        terminals.extend(term_rows)
        starts.extend(start_rows)
        for label in trials:
            row = timed_solve(case, schedule, flow_settings[label], label, timings)
            solver_rows[label].append({**row, "strict_logpdf": strict["exact_logpdf"]})
        if count % 40 == 0:
            print(f"TDC II error budget: {count}/{n_cases} cases", flush=True)
    if len(strict_rows) != n_cases:
        raise ValueError("Incomplete candidate sweep")

    refinement = pair_audit(strict_rows, pairs, order, "strict_logpdf", "refined_logpdf")
    strict_oracle = pair_audit(strict_rows, pairs, order, "strict_logpdf", "direct_logpdf")
    refined_oracle = pair_audit(strict_rows, pairs, order, "refined_logpdf", "direct_logpdf")
    if max(worst(audit)["maximum_absolute_error"] for audit in
           (refinement, strict_oracle, refined_oracle)) >= gates["strict_refinement_pair"]:
        raise ValueError("Strict-reference pairwise stability gate failed")
    sections = {}
    for label, rows in solver_rows.items():
        if len(rows) != n_cases:
            raise ValueError("Missing solver observations")
        failures = [r for r in rows if r["status"] != "ok"]
        audits = {}
        if not failures:
            for category, column in (("solver_only", "exact_logpdf"), ("combined", "combined_logpdf")):
                for basis in ("strict_logpdf", "direct_logpdf"):
                    name = f"{category}_vs_{basis}"
                    audits[name] = pair_audit(rows, pairs, order, column, basis)
        sections[label] = {
            "settings": trials[label], "failed": len(failures), "median_nfe": median(r["nfe"] for r in rows),
            "maximum_nfe": max(r["nfe"] for r in rows),
            "maximum_terminal_offset": max((abs(r["terminal_signed_error"]) for r in rows
                                            if r["terminal_signed_error"] is not None), default=None),
            "pairwise_worst": {name: worst(audit) for name, audit in audits.items()},
            "per_group": audits,
            "passed": not failures and all(worst(audit)["maximum_absolute_error"] < gates["pair_absolute"]
                                           for audit in audits.values()),
        }
    selected = next((label for label in trials if sections[label]["passed"]), None)
    terminal_summary, start_summary = endpoint_start_summary(terminals, starts)
    tables = {
        "strict-reference.csv": strict_rows, "terminal-scan.csv": terminals, "start-scan.csv": starts,
        "solver-scan.csv": [row for label in trials for row in solver_rows[label]],
    }
    for name, rows in tables.items():
        write_csv(args.output / name, rows)
    write_csv(args.output / "timings.csv", timings)
    timing_summary = {}
    for label in all_solvers:
        matching = [r for r in timings if r["solver"] == label]
        timing_summary[label] = {
            "calls": len(matching), "median_flow_seconds": median(r["flow_seconds"] for r in matching),
            "median_reference_preparation_seconds": median(r["preparation_seconds"] for r in matching),
            "maximum_flow_seconds": max(r["flow_seconds"] for r in matching),
            "median_nfe": median(r["nfe"] for r in matching),
        }
    (args.output / "timing-summary.json").write_text(json.dumps(timing_summary, indent=2, allow_nan=False) + "\n")
    report = {
        "status": "pass_tdcii_p4_5_error_budget_and_fast_solver" if selected else "blocked_no_solver_passed",
        "source_revision": cfg["source_revision"], "scope": cfg["scope"],
        "runtime": {"system": platform.system(), "architecture": platform.machine(),
                    "python": platform.python_version(), "numpy": np.__version__, "scipy": version("scipy"),
                    "jax": jax.__version__, "backend": jax.default_backend(), "jax_x64": jax.config.x64_enabled},
        "fixture_sha256": fixture_hash, "gates": gates,
        "input_sha256": {str(p): digest(ROOT / p) for p in (*upstream, CONFIG, CACHE)},
        "code_sha256": {str(p): digest(ROOT / p) for p in (
            VP_DRIVER, Path(__file__).resolve().relative_to(ROOT),
            Path("src/sgwb_diffusion/inference/route_b_target.py"),
            Path("src/sgwb_diffusion/likelihoods/probability_flow.py"),
            Path("src/sgwb_diffusion/likelihoods/tdcii_route_b_reference.py"),
            Path("src/sgwb_diffusion/likelihoods/residual_reference.py"))},
        "case_counts": {"cases": n_cases, "pair_groups": len(strict_oracle),
                        "parameter_pairs_per_group": len(pairs),
                        "pairwise_comparisons_per_audit": len(pairs) * len(strict_oracle),
                        "terminal_rows": len(terminals), "start_rows": len(starts)},
        "reference": {
            "strict_settings": cfg["strict"], "refined_settings": cfg["refined"],
            "strict_max_absolute_error_vs_direct": max(r["strict_absolute_error"] for r in strict_rows),
            "refined_max_absolute_error_vs_direct": max(r["refined_absolute_error"] for r in strict_rows),
            "strict_vs_refined_pair": worst(refinement), "strict_vs_direct_pair": worst(strict_oracle),
            "refined_vs_direct_pair": worst(refined_oracle),
        },
        "terminal_only": terminal_summary, "start_only_and_transported": start_summary,
        "trial_solvers": sections,
        "selected": None if selected is None else {
            "label": selected, "terminal": "standard_normal", "terminal_time": max(cfg["terminal_scan"]),
            "start_time": 0.0, **trials[selected],
        },
        "outputs_sha256": {name: digest(args.output / name) for name in tables},
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if selected is None:
        raise RuntimeError("No registered solver passed every candidate pair")
    print(report["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
