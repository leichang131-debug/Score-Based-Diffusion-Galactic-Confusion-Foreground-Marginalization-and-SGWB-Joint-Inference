#!/usr/bin/env python3
"""Bind the follow-up evidence and issue its frozen terminal decision."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

WORK = Path("results/research/route-b/v1961-d3-followup")
PLAN = Path("configs/research/route-b/v1961-d3-followup/protocol.json")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close():
    cohort = WORK / "cohort"
    files = {"protocol": PLAN, "registry": cohort / "registry.json", "generation": cohort / "generation.json",
             "isolation": cohort / "isolation.json", "axis_manifest": cohort / "feasible-input.json",
             "axis_audit": cohort / "axes/formal-axis-audit.json",
             "axis_rational_archive": cohort / "axes/independent-bounds.json",
             "joint_feasible": WORK / "joint-feasible.json",
             "independent_joint_feasible": WORK / "joint-feasible-independent.json",
             "joint_feasible_token": WORK / "joint-feasible-token.json",
             "engineering": WORK / "fit-engineering.json", "execution_lock": WORK / "execution-lock.json"}
    bundle = {name: read(path) for name, path in files.items()}
    plan, axis = bundle["protocol"], bundle["axis_audit"]
    require(len(bundle["registry"]["centers"]) == bundle["generation"]["centers"] == 48
            and bundle["generation"]["pairs"] == 768 and bundle["isolation"]["passed"]
            and bundle["isolation"]["duplicate_count"] == 0, "Physical cohort identity is incomplete")
    require(axis["formal_axis_condition_passed"] and axis["terminal_centers"] == 48
            and axis["axes_passed"] == 12288 and axis["original_sha256_failure_preserved"]
            and not axis["any_held_prior_stream_opened"], "Original axis gate or data hold differs")
    reread = bundle["axis_rational_archive"]
    require(reread["formal_axis_audit_sha256"] == digest(files["axis_audit"])
            and reread["exact_rational_replay_passed"] and reread["n_axes"] == 12288,
            "Full numerical axis reread is missing")
    token = bundle["joint_feasible_token"]
    joint = bundle["independent_joint_feasible"]
    require(token["input_sha256"] == digest(files["axis_manifest"])
            and token["result_sha256"] == digest(files["joint_feasible"])
            and token["independent_sha256"] == digest(files["independent_joint_feasible"])
            and token["verified_centers"] == 48
            and token["passed_centers"] == joint["passed_centers"]
            and token["fully_passed"] == (token["passed_centers"] == 48),
            "Joint feasibility token is unbound")
    gate = {"passed": token["fully_passed"], "verified_centers": 48,
            "passed_centers": token["passed_centers"], "held_centers": joint["held_centers"],
            "methods": dict(Counter(row["method"] for row in joint["centers"].values())),
            "maximum_bracket_width": max((row["reported_joint_width"] for row in joint["centers"].values()
                                           if row["reported_joint_width"] is not None), default=None)}
    require(bundle["engineering"]["passed"] and bundle["engineering"]["protocol_sha256"] == digest(PLAN),
            "Fit engineering checks are missing")
    fit_path, audit_path = WORK / "fit.json", WORK / "independent-audit.json"
    training = {"started": False, "retest_replayed": False}
    if token["fully_passed"]:
        files.update(fit=fit_path, fit_input=WORK/"fit-input.json", selection=WORK/"selection.json",
                     selection_lock=WORK/"selection-lock.json", independent_retest=WORK/"independent-retest.json",
                     independent_audit=audit_path)
        fit, audit = read(fit_path), read(audit_path)
        require(fit["paired_updates"] == 1920 and len(fit["model_states"]) == 10
                and audit["fit_sha256"] == digest(fit_path)
                and audit["protocol_sha256"] == digest(PLAN)
                and audit["selection_lock_sha256"] == digest(files["selection_lock"])
                and audit["joint_feasible_independent_sha256"] == digest(files["independent_joint_feasible"])
                and not audit["may_start_D4"] and audit["held"] == plan["held"], "Fit or independent audit differs")
        selection, retest = read(files["selection"]), read(files["independent_retest"])
        require(audit["locked_candidate"] == selection["locked_candidate"] == retest["locked_candidate"],
                "Independent retest selection changed")
        training = {"started": True, "updates_total": fit["paired_updates"], "arms": 5, "seeds": 2,
                    "selection_centers": len(selection["centers"]), "retest_centers": len(retest["centers"]),
                    "retest_replayed": True, "locked_candidate": audit["locked_candidate"],
                    "promoted": audit["promoted"], "amplitude_closed": audit["amplitude_closed"],
                    "fit_wall_seconds": sum(x["wall_seconds"] for x in fit["records"].values()),
                    "fit_cpu_seconds": sum(x["cpu_seconds"] for x in fit["records"].values()),
                    "selection_wall_seconds": selection["wall_seconds"], "retest_wall_seconds": retest["wall_seconds"]}
        direction = audit["D4_reason"]
    else:
        require(not fit_path.exists() and not audit_path.exists(), "Fitting proceeded after joint gate failure")
        direction = "joint_fixed_axis_feasibility_not_certified"
    return {"schema": "tdcii-v1961-d3-followup-closeout-v1",
            "evidence_sha256": {key: digest(path) for key, path in files.items()},
            "centers": 48, "observation_pairs": 768, "axis_endpoints": 12288,
            "axis_relative_upper_maxima": reread["observed_max_relative_bounds"],
            "timing": {"axis_median_center_seconds": median(r["wall_seconds"] for r in axis["centers"].values()),
                       "axis_total_center_seconds": sum(r["wall_seconds"] for r in axis["centers"].values()),
                       "axis_cpu_seconds": sum(r["cpu_seconds"] for r in axis["centers"].values()),
                       "observation_generation_wall_seconds": bundle["generation"]["wall_seconds"]},
            "joint_feasibility": gate, "training_and_retest": training,
            "may_start_D4": False, "D4_reason": direction,
            "historical_source_sha256_failure_preserved": True, "held": plan["held"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    result = close()
    with options.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
