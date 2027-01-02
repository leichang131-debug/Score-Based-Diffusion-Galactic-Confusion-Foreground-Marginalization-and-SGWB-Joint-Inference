#!/usr/bin/env python3
"""Assemble the independently audited D3 teacher closeout and explicit retest status."""

import argparse
import json
import math
from pathlib import Path
import runpy
from statistics import median

CHECKER = Path("scripts/research/route-b/audit-tdcii-v1961-d3-teacher.py")
AUDIT = runpy.run_path(str(CHECKER))
PLAN, WORK, read, sha, require = (AUDIT[key] for key in ("PLAN", "WORK", "read", "sha", "require"))


def role_evidence(role, files):
    folder = WORK / "cohort" / role
    relative = {
        "registry": "registry.json", "generation": "generation.json", "isolation": "isolation.json",
        "axis_audit": "axes/formal-axis-audit.json", "axis_rational": "axes/independent-bounds.json",
        "manifest": "feasible-input.json", "joint": "joint-feasible.json",
        "joint_verify": "joint-feasible-independent.json", "joint_token": "joint-feasible-token.json",
    }
    evidence = {key: folder/name for key, name in relative.items()}
    files.update({role+"_"+key: path for key, path in evidence.items()})
    count, pairs = 16, 256
    generation = read(evidence["generation"])
    isolation = read(evidence["isolation"])
    axis = read(evidence["axis_audit"])
    endpoints = read(evidence["axis_rational"])
    joint = read(evidence["joint_verify"])
    token = read(evidence["joint_token"])
    require(generation["pairs"] == pairs and isolation["passed"] and axis["terminal_centers"] == count
            and axis["axes_passed"] == 4096 and axis["formal_axis_condition_passed"]
            and not axis["any_held_prior_stream_opened"] and axis["original_sha256_failure_preserved"]
            and endpoints["exact_rational_replay_passed"] and endpoints["n_axes"] == axis["axes_passed"]
            and endpoints["formal_axis_audit_sha256"] == sha(evidence["axis_audit"]),
            f"{role} scope, source lineage or numerical verification failed")
    require(token["independent_sha256"] == sha(evidence["joint_verify"])
            and token["result_sha256"] == sha(evidence["joint"])
            and token["input_sha256"] == sha(evidence["manifest"])
            and joint["fully_passed"] and joint["verified_centers"] == joint["passed_centers"] == count,
            f"{role} joint feasibility is unbound")
    sign_max = {sign: max(row["verified_weak_risk"][sign][1] for row in joint["centers"].values())
                for sign in ("positive", "negative")}
    return dict(centers=count, gp_pairs=pairs, axis_endpoints=axis["axes_passed"], joint_centers=joint["passed_centers"],
                maximum_relative_endpoint_bounds=endpoints["observed_max_relative_bounds"],
                maximum_joint_sign_upper=sign_max,
                max_joint_bracket_width=max(row["reported_joint_width"] for row in joint["centers"].values()),
                median_axis_seconds=median(x["wall_seconds"] for x in axis["centers"].values()),
                total_axis_cpu_seconds=math.fsum(x["cpu_seconds"] for x in axis["centers"].values()))


def close():
    assessment = WORK/"independent-audit.json"
    check, plan = read(assessment), read(PLAN)
    require(check["protocol_sha256"] == sha(PLAN) and check["held"] == plan["held"]
            and check["selection_lock_sha256"] == sha(WORK/"selection-lock.json")
            and check["fit_sha256"] == sha(WORK/"fit.json") and not check["may_start_D4"],
            "Closeout requires the independently replayed decision")
    files = dict(protocol=PLAN, audit=assessment, audited_with=CHECKER)
    files.update({name.replace("-", "_"): WORK/(name+".json")
                  for name in ("execution-lock","fit-engineering","fit","fit-input","selection","selection-lock")})
    reports = {name: role_evidence(name, files) for name in ("fit", "selection")}
    files["fit_only_labels"] = WORK/"cohort/fit/teacher-labels.json"
    require(sha(files["fit_only_labels"]) == check["fit_only_teacher_sha256"]
            and read(files["fit_engineering"])["passed"], "Fit-only label or engineering evidence changed")
    if check["retest_opened"]:
        reports["independent_retest"] = role_evidence("independent_retest", files)
        files["independent_retest"] = WORK/"independent-retest.json"
    else:
        require(check["locked_candidate"] is None and not (WORK/"cohort/independent_retest").exists(),
                "No retest files may exist without qualified selection")
    fit = read(files["fit"])
    return dict(schema="tdcii-v1961-d3-teacher-closeout-v1", evidence_sha256={k:sha(v) for k,v in files.items()},
                numerical_roles=reports, provisional_development_centers=sum(v["centers"] for v in reports.values()),
                arms=5, seeds=2, updates=fit["paired_updates"], updates_per_arm_per_seed=192,
                fit_cpu_seconds=math.fsum(row["cpu_seconds"] for row in fit["records"].values()),
                fit_wall_seconds=math.fsum(row["wall_seconds"] for row in fit["records"].values()),
                locked_candidate=check["locked_candidate"], retest_opened=check["retest_opened"],
                candidate_promoted=check["promoted"], amplitude_closed=check["amplitude_closed"],
                may_start_D4=False, D4_reason=check["D4_reason"],
                historical_source_sha256_failure_preserved=True, held=plan["held"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    result = close()
    with opts.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
