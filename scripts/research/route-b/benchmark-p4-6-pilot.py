#!/usr/bin/env python3
"""Time the approved Route B likelihood paths in isolated CPU processes."""

import argparse
import csv
from collections import defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.likelihoods.gaussian_reference import (
    GaussianVPReference, ReferenceError, prepare_matched_reference,
)
from sgwb_diffusion.likelihoods.probability_flow import (
    FlowSettings, evaluate_corrected_likelihood, standard_normal_logpdf,
)
from sgwb_diffusion.likelihoods.residual_reference import CorrectedScore, GaussianScoreDifference
from sgwb_diffusion.models.residual_score import zero_residual
from sgwb_diffusion.models.vp import VPSchedule

CONFIG = ROOT / "configs/research/route-b/p4.6-pilot-timing.json"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def hardware():
    if sys.platform != "darwin":
        return {"machine": platform.machine(), "os": platform.platform()}
    result = subprocess.run(["system_profiler", "SPHardwareDataType", "-json"],
                            capture_output=True, text=True, check=True)
    spec = json.loads(result.stdout)["SPHardwareDataType"][0]
    fields = ("machine_name", "machine_model", "chip_type", "number_processors", "physical_memory")
    return {key: spec[key] for key in fields if key in spec} | {"os": platform.platform()}


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def checked_packs(config_path):
    # Load the same pinned chain of inputs used by the P4.5 verifier.
    lookup = runpy.run_path(str(ROOT / "scripts/research/route-b/verify-p4-2-vp-reference.py"))
    load, checked, digest = (lookup[name] for name in ("load", "checked_paths", "digest"))
    config = load(config_path)
    inputs = checked(config["inputs"])
    stress_config, stress = load(inputs["stress_config"]), load(inputs["stress_report"])
    if stress["status"] != "pass_p4_5_original_stress_and_pairwise_audit":
        raise ValueError("P4.5 stress verdict is unavailable")
    stress_inputs = checked(stress_config["inputs"])
    base = load(inputs["p4_5_config"])
    baseline = load(stress_inputs["p4_5_report"])
    tables = stress_inputs["p4_5_report"].parent
    for name in ("strict-reference.csv", "combined-scan.csv"):
        if digest(tables / name) != baseline["table_sha256"][name]:
            raise ValueError(f"P4.5 evidence changed: {name}")
    stress_table = inputs["stress_report"].parent / "original-stress-scan.csv"
    if digest(stress_table) != stress["stress_csv_sha256"]:
        raise ValueError("P4.5 stress numerical evidence changed")
    p4_inputs = checked(base["inputs"])
    p4_2 = load(p4_inputs["p4_2_config"])
    p4_1_assets = checked(p4_2["inputs"])
    p4_1 = load(p4_1_assets["p4_1_config"])
    upstream = checked(p4_1["inputs"])
    p3 = runpy.run_path(str(upstream["handoff_verifier"]))
    physical = checked(load(upstream["handoff_config"])["inputs"])
    return (config, base, CPUInputs(
        p3, physical, upstream["handoff_fixtures"], load(p4_1_assets["candidate_points"]),
        p4_1["test_affine_map"], stress["selected"], stress_config["stress_marginal_sd_fraction"],
        VPSchedule(**p4_2["schedule"]), tables, stress_table, load(p4_1_assets["p4_1_report"]),
    ))


class CPUInputs:
    def __init__(self, helpers, physical, fixtures, candidates, affine, selected, stress_scale, schedule,
                 tables, stress_table, p4_1):
        self.helpers = helpers
        self.physical = physical
        self.fixtures = fixtures
        self.candidates = candidates
        self.affine = affine
        self.selected = selected
        self.stress_scale = stress_scale
        self.schedule = schedule
        self.tables = tables
        self.stress_table = stress_table
        self.p4_1 = p4_1

    def setup(self, observation):
        helpers = self.helpers
        raw = helpers["archive"](self.physical["gaussian_inputs"])
        if observation == "expanded-00":
            cache = helpers["archive"](self.physical["expanded_covariance"])
        else:
            cache = helpers["archive"](self.physical["band_covariance"])
            cache.update({key: raw[key] for key in ("response", "acc_transfer", "oms_transfer")})
        with np.load(self.fixtures, allow_pickle=False) as archive:
            y = archive[f"{observation}_packed"]
            factor = float(archive["likelihood_factor"])
        calibration = [helpers["load"](self.physical[key]) for key in ("foreground", "band_calibration")]
        packed, opts = helpers["assemble"](helpers["unpack_xyz"](y), cache, *calibration)
        return y, factor, helpers["make_matched_gaussian"](packed, factor, float(raw["hubble_s_inv"]), **opts)

    def expected(self, observation, method, control):
        if method == "direct":
            return {point: row["matched_gaussian_loglike"]
                    for point, row in self.p4_1["pilot_checks"][observation]["points"].items()}
        if control == "original_marginal_axis_shift":
            path = self.stress_table
            variant = "strict_vs_direct" if method == "strict" else self.selected["label"]
        elif method == "strict":
            path, variant = self.tables / "strict-reference.csv", "strict_vs_direct_t0"
        else:
            path, variant = self.tables / "combined-scan.csv", self.selected["label"]
        return {row["point"]: float(row["log_density"]) for row in csv_rows(path)
                if row["sample"] == observation and row["control"] == control and row["variant"] == variant}


def timed_one(y, factor, model, inputs, theta, method, control, settings):
    parts = defaultdict(float)
    nfe, steps = 0, 0
    start = perf_counter()
    try:
        if method == "direct":
            direct = float(model.loglike(theta))  # Synchronize the JAX result.
            log_b, log_g, log_r = direct, direct, 0.0
        else:
            physical = None

            def covariance_at(point):
                nonlocal physical
                before = perf_counter()
                physical = np.asarray(model.covariance(point))  # Include device synchronization.
                parts["covariance_seconds"] += perf_counter() - before
                return physical

            spec = inputs.affine
            W = spec["pilot_scale"] * np.asarray(spec["matrix"])
            center = np.asarray(spec["scaled_center"]) / spec["pilot_scale"]
            before = perf_counter()
            prepared = prepare_matched_reference(
                covariance_at, theta, inputs.candidates["prior_bounds_code"], factor, inputs.schedule,
                transform=W, center=center,
            )
            target = prepared.gaussian
            residual = zero_residual
            if control == "original_marginal_axis_shift":
                cov = W @ inputs.helpers["fft_real_covariance"](physical, factor) @ W.T
                sign = np.where(np.arange(y.size).reshape(cov.shape[:-1]) % 2 == 0, 1., -1.)
                mu = -W @ center + inputs.stress_scale * sign * np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
                target = GaussianVPReference(mu, cov, inputs.schedule)
                residual = GaussianScoreDifference(prepared.gaussian, target)
            x = prepared.transform_observation(y)
            parts["factorization_and_transform_seconds"] = perf_counter() - before - parts["covariance_seconds"]
            field = CorrectedScore(prepared.gaussian, residual)

            def timed_field(state, t):
                begin = perf_counter()
                result = field(state, t)
                parts["score_divergence_seconds"] += perf_counter() - begin
                return result

            def timed_terminal(state, t):
                begin = perf_counter()
                if method == "strict":
                    value = target.evaluate(state, t).logpdf
                else:
                    value = standard_normal_logpdf(state, t)
                parts["terminal_seconds"] += perf_counter() - begin
                return value

            result = evaluate_corrected_likelihood(
                x, prepared.gaussian, timed_field, inputs.schedule, timed_terminal, settings,
                log_abs_det=prepared.log_abs_det,
            )
            nfe, steps = result.flow.nfe, result.flow.accepted_steps
            log_b, log_g, log_r = result.log_b, result.log_g, result.log_r
            parts["integration_other_seconds"] = (
                result.flow.elapsed_seconds - parts["score_divergence_seconds"] - parts["terminal_seconds"]
            )
        if not np.isfinite(log_b):
            raise ReferenceError("numerical_failure", "Nonfinite log likelihood")
        status, message = "ok", ""
    except ReferenceError as error:
        status, message = error.status, str(error)
        nfe = getattr(error, "nfe", nfe)
        log_b = log_g = log_r = None
    timings = {key: parts.get(key, 0.0) for key in (
        "covariance_seconds", "factorization_and_transform_seconds", "score_divergence_seconds",
        "terminal_seconds", "integration_other_seconds",
    )}
    return {"wall_seconds": perf_counter() - start, **timings, "nfe": nfe,
            "accepted_steps": steps, "log_b": log_b, "log_g": log_g, "log_r": log_r,
            "status": status, "message": message}


def worker(config_path, path, observation, method, control):
    start = perf_counter()
    jax.config.update("jax_enable_x64", True)
    config, base, data = checked_packs(config_path)
    y, factor, model = data.setup(observation)
    expected = data.expected(observation, method, control)
    points = data.candidates["points"]
    order = config["candidate_order"]
    settings = None
    if method != "direct":
        keys = ("rtol", "state_atol", "integral_atol")
        options = base["reference_solver"] if method == "strict" else {k: data.selected[k] for k in keys}
        settings = FlowSettings(terminal_time=data.selected["terminal_time"], **options)
    setup_seconds = perf_counter() - start
    before_bytes = peak_rss_bytes()
    rows = []
    for phase, iterations in (("cold", 1), ("warmup", config["warmup_passes"]),
                              ("steady", config["steady_passes"])):
        for repeat in range(iterations):
            names = [data.candidates["anchor"]] if phase == "cold" else (order[repeat:] + order[:repeat])
            for point in names:
                result = timed_one(y, factor, model, data, points[point]["theta_code"], method, control, settings)
                difference = abs(result["log_b"] - expected[point]) if result["status"] == "ok" else None
                if difference is not None and difference >= config["likelihood_replay_absolute_tolerance"]:
                    result.update(status="likelihood_mismatch", message="Result differs from pinned P4.5 evidence")
                rows.append({"observation": observation, "method": method, "control": control, "phase": phase,
                             "repeat": repeat, "point": point, "absolute_replay_error": difference, **result})
    payload = {
        "observation": observation, "method": method, "control": control, "shape": list(y.shape),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "jax": jax.__version__,
                    "scipy": version("scipy"), "backend": jax.default_backend(),
                    "jax_enable_x64": bool(jax.config.jax_enable_x64)},
        "setup_seconds": setup_seconds, "peak_rss_before_calls_bytes": before_bytes,
        "peak_rss_bytes": peak_rss_bytes(), "rows": rows,
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def summarize(records):
    groups = []
    for record in records:
        rows = [row for row in record["rows"] if row["phase"] == "steady" and row["status"] == "ok"]
        group = {key: value for key, value in record.items() if key not in ("rows", "runtime")}
        group["cold"] = next(row for row in record["rows"] if row["phase"] == "cold")
        group["steady_successes"] = len(rows)
        if rows:
            times = np.array([row["wall_seconds"] for row in rows])
            group["steady_wall_seconds"] = dict(zip(("p10", "median", "p90"),
                                                   np.quantile(times, [0.1, 0.5, 0.9]).tolist()))
            group["steady_maximum_replay_error"] = max(row["absolute_replay_error"] for row in rows)
            group["steady_nfe"] = {"minimum": min(row["nfe"] for row in rows),
                                   "median": float(np.median([row["nfe"] for row in rows])),
                                   "maximum": max(row["nfe"] for row in rows)}
            group["steady_components_seconds_median"] = {
                key: float(np.median([row[key] for row in rows])) for key in rows[0]
                if key.endswith("_seconds") and key != "wall_seconds"
            }
        groups.append(group)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", nargs=3, metavar=("OBSERVATION", "METHOD", "CONTROL"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.config, args.output, *args.worker)
        return
    config, _, inputs = checked_packs(args.config)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_COMPILATION_CACHE="false")
    env.update({name: str(config["threads_per_library"]) for name in THREAD_VARIABLES})
    records = []
    for observation in config["observations"]:
        for group in config["groups"]:
            method, control = group["method"], group["control"]
            worker_path = out / f"{observation}-{method}-{control}.json"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--config", str(args.config.resolve()),
                            "--output", str(worker_path), "--worker", observation, method, control],
                           cwd=ROOT, env=env, check=True)
            records.append(json.loads(worker_path.read_text()))
            print(f"Measured {observation} {method} {control}", flush=True)
    rows = [row for record in records for row in record["rows"]]
    failures = [row for row in rows if row["status"] != "ok"]
    target = config["steady_passes"] * len(config["candidate_order"])
    groups = summarize(records)
    if any(group["steady_successes"] != target for group in groups) and not failures:
        raise ValueError("Incomplete benchmark with no recorded failure")
    table = out / "timings.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    digest = runpy.run_path(str(ROOT / "scripts/research/route-b/verify-p4-2-vp-reference.py"))["digest"]
    verdict = "pass_p4_6_four_and_eight_day_cpu_timing" if not failures else "fail_p4_6_timing_or_likelihood"
    report = {"status": verdict, "source_revision": config["source_revision"],
              "config_sha256": digest(args.config), "benchmark_sha256": digest(Path(__file__)),
              "timings_csv_sha256": digest(table), "hardware": hardware(), "runtime": records[0]["runtime"],
              "worker_environment": {key: env[key] for key in (*THREAD_VARIABLES, "JAX_PLATFORMS",
                                                              "JAX_ENABLE_COMPILATION_CACHE")},
              "fast_solver": inputs.selected, "rows": len(rows), "failures": failures, "groups": groups}
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(verdict, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
