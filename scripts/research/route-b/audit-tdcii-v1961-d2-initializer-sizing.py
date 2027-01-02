#!/usr/bin/env python3
"""Recompute D2 screening and prospective sizing without a confirmation stream."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import runpy
from statistics import mean

from tdcii_v194_d2_r2_common import digest, require


SCRIPTS = Path("scripts/research/route-b")
RECHECK = "v1961-d2-initializer-recheck"
PROTOCOL = Path("configs/research/route-b") / RECHECK / "protocol.json"
EVIDENCE = Path("results/research/route-b") / RECHECK
JAN_PLAN = Path("configs/research/route-b/v1961-jan04-07/d2/protocol.json")
VARIANCE_PLAN = Path("configs/research/route-b/v1961-d2-variance-pilot/protocol.json")
VARIANCE_AUDIT = SCRIPTS / "verify-tdcii-v1961-d2-variance.py"
JAN_AUDIT = SCRIPTS / "verify-tdcii-v1961-jan04-d2.py"
OPTIMIZER_AUDIT = SCRIPTS / "verify-tdcii-v1961-d2-r8-engineering.py"
PHASE = "initializer_recheck_development"


def check_protocol(path, previous):
    plan = previous["read"](path)
    require(plan["schema"] == "tdcii-v1961-d2-initializer-recheck-v1", "Wrong sizing protocol")
    january = previous["read"](JAN_PLAN)
    prior, limits = previous["verify_protocol"](VARIANCE_PLAN)
    for file, expected in plan["inputs_sha256"].items():
        require(digest(file) == expected, f"Changed frozen input: {file}")
    require(plan["acceptance"] == january["acceptance"] == prior["acceptance"],
            "Changed original scientific gates")
    require(plan["roster"] == january["roster"] == prior["roster"], "Changed development roster")
    require(plan["restrictions"] == january["restrictions"] == prior["restrictions"],
            "Changed hold or stream state")
    require(plan["arms"] == list(previous["ARMS"]) and plan["candidate_priority"] == ["reinit"],
            "Changed candidate order or comparison arms")
    sizing = plan["sizing"]
    require(sizing["primary_uniform_repeats"] == limits["confirmation_replicate_grid"] ==
            [2, 4, 8, 12, 16], "Changed v1.9.6.1 primary power grid")
    require(sizing["stratified_issue_rule"] == "first_robust_pass_preregistered",
            "Changed stratified alternative rule")
    require(all(sizing[key] == value for key, value in january["sizing"].items()),
            "Changed January sizing designs")
    histories = plan["disjoint"]["development_archives"]
    require(set(january["disjoint"]["development_archives"]).issubset(histories)
            and "results/research/route-b/v1961-jan04-07/d2/development.json.gz" in histories,
            "Incomplete development exclusion list")
    return plan, limits


def validate_evidence(plan_path, data_path, engineering_path, lock_path, plan, previous, runner_path):
    raw = previous["read"](data_path)
    eng = previous["read"](engineering_path)
    lock = previous["read"](lock_path)
    binding = {"protocol": digest(plan_path), "runner": raw["runner_sha256"],
               "stream_key": [plan["rng"]["root"], plan["rng"]["development"]],
               "restrictions": plan["restrictions"]}
    require(eng["passed"] is True and eng["protocol_sha256"] == binding["protocol"]
            and eng["runner_sha256"] == binding["runner"], "Unbound or failed engineering")
    require(previous["is_hash"](binding["runner"]) and
            (runner_path is None or digest(runner_path) == binding["runner"]), "Changed executor")
    require(all(lock[k] == v for k, v in binding.items()) and raw["lock_sha256"] == digest(lock_path),
            "Wrong development lock")
    require(raw["phase"] == PHASE and raw["protocol_sha256"] == binding["protocol"]
            and raw["stream_key"] == binding["stream_key"] and raw["restrictions"] == binding["restrictions"]
            and raw["arms"] == plan["arms"], "Changed development phase, key, scope or arms")
    families = raw["families"]
    roster = plan["roster"]
    require(set(families) == set(previous["FAMILIES"]) and
            raw["episode_counts"] == roster["expected_family_counts"] ==
            {family: len(rows) for family, rows in families.items()}, "Incomplete family denominator")
    keys, fingerprints = previous["historical_denylist"](plan)
    prior_restart = plan["disjoint"].get("additional_key_and_panel_manifest")
    if prior_restart is not None:
        require(digest(prior_restart) == plan["inputs_sha256"][prior_restart],
                "Changed prior restart fingerprint manifest")
        for record in previous["read"](Path(prior_restart))["restart"].values():
            keys.add(record["key"])
            fingerprints.add(record["fingerprint"])
    history_counts = (len(keys), len(fingerprints))
    check_trace = runpy.run_path(str(OPTIMIZER_AUDIT))["trace"]
    expected_rows = previous["roster"](plan)
    supplied_rows = ((family, row) for family in previous["FAMILIES"] for row in families[family])
    updates = 0
    peak_gradient = 0.
    cell_counts = Counter()
    for expected, (family, row) in zip(expected_rows, supplied_rows, strict=True):
        key = row["episode_seed"]
        panel = row["paired_input_sha256"]
        unit = row["episode_id"]
        cell = row["cell"]
        require(expected == (family, cell, row["replica"], key, unit), f"Wrong stratum or key: {unit}")
        require(key not in keys and previous["is_hash"](panel) and panel not in fingerprints,
                f"Reused key or observation: {unit}")
        keys.add(key)
        fingerprints.add(panel)
        cell_counts[family, cell] += 1
        require(list(row["arms"]) == list(row["calibration"]) == plan["arms"], f"Missing arm: {unit}")
        previous["verify_label_probes"](row["label_probes"], roster["held_rows"], roster["fit_rows"])
        require(list(row["cpu_seconds_by_arm"]) == plan["arms"]
                and all(math.isfinite(v) and v >= 0 for v in row["cpu_seconds_by_arm"].values())
                and math.isfinite(row["calibration_cpu_seconds"])
                and row["calibration_cpu_seconds"] >= 0, f"Invalid timing: {unit}")
        for arm, run in row["arms"].items():
            where = f"{unit}/{arm}"
            calibration = row["calibration"][arm]
            caps = [b.get("static_fraction", b.get("fit_scale_q_max"))
                    for b in calibration["blocks"].values()] if "blocks" in calibration else [
                        calibration["fit_scale_q_max"]]
            require(all(isinstance(v, (int, float)) and 0 <= v <= .25 for v in caps),
                    f"Invalid static auxiliary budget: {where}")
            require(previous["is_hash"](run["terminal_sha256"]), f"Missing terminal fingerprint: {where}")
            trace = run["guard_and_axis_block_trace"]
            steps = roster["steps_per_arm"]
            require(run["updates"] == steps and [step["update"] for step in trace] ==
                    list(range(1, steps + 1)), f"Changed optimizer budget: {where}")
            for metric in previous["METRICS"]:
                values = run["endpoint_rows"][metric]
                require(len(values) == roster["held_rows"] and
                        all(math.isfinite(v) and v >= 0 for v in values), f"Invalid {metric} rows: {where}")
                aggregate = max if metric.startswith(("zero_", "strong_")) else mean
                previous["require_close"](run[metric], aggregate(values), f"{metric} reduction: {where}")
            for step in trace:
                peak_gradient = max(peak_gradient, check_trace(step, False))
            updates += run["updates"]
    require(len(cell_counts) == 45 and sum(cell_counts.values()) == roster["episodes"],
            "Incomplete fixed cells")
    require(updates == raw["updates"] == roster["total_updates"], "Incomplete optimizer denominator")
    cpu = math.fsum(row["calibration_cpu_seconds"] + math.fsum(row["cpu_seconds_by_arm"].values())
                    for rows in families.values() for row in rows)
    previous["require_close"](raw["cpu_seconds"], cpu, "Sum of CPU costs")
    require(math.isfinite(raw["wall_seconds"]) and raw["wall_seconds"] > 0, "Invalid wall time")
    return raw, cell_counts, {
        "episodes": sum(cell_counts.values()), "cells": len(cell_counts), "optimizer_updates": updates,
        "excluded_prior_keys": history_counts[0], "excluded_prior_fingerprints": history_counts[1],
        "maximum_realized_gradient_fraction": peak_gradient,
    }


def primary_grid(analysis, counts, plan, limits, previous, stress_plan):
    candidates = []
    weighted_variance = {
        (cell["family"], cell["cell"]): cell["weight"] ** 2 * cell["variance"]
        for cell in analysis["primary"]["cells"]
    }
    stress_cells = sorted(set(map(tuple, stress_plan["named"] + stress_plan["estimated_two_largest"])))
    gap = stress_plan["planning_gap"]
    for replicas in plan["sizing"]["primary_uniform_repeats"]:
        allocation = dict.fromkeys(counts, replicas)
        power = previous["power_for_design"]
        nominal = power(allocation, weighted_variance, gap, limits["alpha"])
        stressed = {":".join(cell): power(allocation, weighted_variance, gap, limits["alpha"],
                                          stressed_cell=cell)
                    for cell in stress_cells}
        worst_key = min(stressed, key=lambda key: stressed[key]["power"])
        worst = min(nominal["power"], stressed[worst_key]["power"])
        candidates.append({
            "design": f"uniform-{replicas:03d}", "replicates_per_cell": replicas,
            "episodes": len(counts) * replicas, "updates": len(counts) * replicas * 24 * 3,
            "nominal": nominal, "stress": stressed, "worst_stress": worst_key, "minimum_power": worst,
            "nominal_passed": gap > 0 and nominal["power"] >= limits["power_target"],
            "power_passed": gap > 0 and worst >= limits["power_target"],
        })
    return candidates


def choose_design(scientific_pass, primary, secondary):
    nominal = next((row for row in primary if row["nominal_passed"]), None)
    robust_primary = next((row for row in primary if row["power_passed"]), None)
    robust_secondary = next((row for row in secondary if row["power_passed"]), None)
    recommendation = None
    if scientific_pass:
        if robust_primary is not None:
            recommendation = {"route": "v1.9.6.1_uniform_grid", "design": robust_primary}
        elif robust_secondary is not None:
            recommendation = {"route": "preregistered_alternative", "design": robust_secondary}
    return {
        "first_original_nominal_pass": nominal,
        "first_original_robust_pass": robust_primary,
        "first_alternative_robust_pass": robust_secondary,
        "recommended_size": recommendation,
        "may_open_confirmation_stream": False,
    }


def audit(protocol_path, development, engineering, lock_path, runner):
    previous = runpy.run_path(str(VARIANCE_AUDIT))
    plan, limits = check_protocol(protocol_path, previous)
    raw, counts, integrity = validate_evidence(
        protocol_path, development, engineering, lock_path, plan, previous, runner)
    january_size = runpy.run_path(str(JAN_AUDIT))["robust_design"]
    candidate, = plan["candidate_priority"]
    analysis = previous["assess"](raw["families"], limits, candidate)
    alternate = january_size(analysis, counts, plan, previous, limits)
    expected_gap = (limits["planned_effect_fraction"] - limits["weak_improvement_min"]) * analysis["baseline_risk"]
    require(alternate["planning_gap"] == expected_gap and not alternate["actual_estimate_used_as_gap"],
            "Used observed candidate improvement for the planning effect")
    primary = primary_grid(analysis, counts, plan, limits, previous, alternate)
    alternative_designs = sorted(alternate["tested"], key=lambda row: (row["episodes"], row["design"]))
    require(len(alternative_designs) == 16, "Incomplete preregistered alternative grid")
    decision = choose_design(analysis["development_passed"], primary, alternative_designs)
    sparse = previous["group_cells"](raw["families"])["sparse_weak"]
    focal = {}
    for cell in ("0.49|3e-06|0", "1.57079632679|3e-06|0"):
        rows = sparse[cell]
        under = [r["arms"][candidate]["undershoot"] - r["arms"]["baseline"]["undershoot"] for r in rows]
        record = next(row for row in analysis["primary"]["cells"]
                      if row["family"] == "sparse_weak" and row["cell"] == cell)
        focal[cell] = {"episodes": len(rows), "adjusted_excess_paired_mean": record["mean"],
                       "adjusted_excess_positive": len(rows) - record["count_nonpositive"],
                       "undershoot_paired_mean": mean(under),
                       "undershoot_worsened": sum(value > 0 for value in under)}
    return {
        "schema": "tdcii-v1961-d2-initializer-sizing-v1",
        "protocol_sha256": digest(protocol_path), "development_sha256": digest(development),
        "engineering_sha256": digest(engineering), "lock_sha256": digest(lock_path),
        "sizing_verifier_sha256": digest(__file__), "candidate": candidate, "integrity": integrity,
        "performance": analysis, "focal_cell_diagnostics": focal,
        "design_effect_fraction": limits["planned_effect_fraction"],
        "acceptance_improvement_fraction": limits["weak_improvement_min"], "planning_gap": expected_gap,
        "forecast_target_probability": limits["power_target"], "observed_effect_used_for_power": False,
        "primary_uniform_grid": primary, "preregistered_alternative_grid": alternative_designs,
        "decision": decision, "synthetic_confirmation_opened": False, "restrictions": raw["restrictions"],
        "statistical_known_answers": previous["unequal_control"](),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--development", type=Path, default=EVIDENCE / "development.json.gz")
    parser.add_argument("--engineering", type=Path)
    parser.add_argument("--development-lock", type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    folder = args.development.parent
    result = audit(args.protocol, args.development, args.engineering or folder / "engineering.json",
                   args.development_lock or folder / "execution-lock.json", args.runner)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
