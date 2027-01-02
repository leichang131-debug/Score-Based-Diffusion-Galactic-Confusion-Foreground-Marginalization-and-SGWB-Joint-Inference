#!/usr/bin/env python3
"""Assemble the immutable coverage-round disposition after independent replay."""

import argparse
from pathlib import Path
import runpy
from statistics import median

CHECKER = Path("scripts/research/route-b/audit-tdcii-v1961-d3-coverage.py")
AUDIT = runpy.run_path(str(CHECKER))
PLAN, WORK, read, sha, require, write = (AUDIT[k] for k in ("PLAN", "WORK", "read", "sha", "require", "write"))


def numerical_role(role):
    root = WORK / "cohort" / role
    names = ("registry.json", "generation.json", "isolation.json", "axes/formal-axis-audit.json",
             "axes/independent-bounds.json", "feasible-input.json", "joint-feasible.json",
             "joint-feasible-independent.json", "joint-feasible-token.json")
    paths = [root / name for name in names]
    registry, generation, isolation, axes, reread, _, _, joint, token = map(read, paths)
    count = len(registry["centers"])
    require(count == 22 and generation["pairs"] == 16*count and isolation["passed"]
            and axes["terminal_centers"] == reread["n_centers"] == joint["verified_centers"] == count
            and axes["axes_passed"] == reread["n_axes"] == count*256
            and token["independent_sha256"] == sha(paths[-2]) and joint["fully_passed"] and token["fully_passed"]
            and not axes["any_held_prior_stream_opened"] and axes["original_sha256_failure_preserved"],
            f"Incomplete numerical or independent witness receipt for {role}")
    panel = WORK / "panel" / f"{role}-preparation.json"
    paths.append(panel)
    if role in ("fit", "fit_targeted"):
        label = root / "teacher-labels.json"
        require(token["fit_labels_sha256"] == sha(label), f"Changed fit-only teacher for {role}")
        paths.append(label)
    return dict(pins={str(path): sha(path) for path in paths}, centers=count, pairs=generation["pairs"],
                axis_endpoints=axes["axes_passed"], joint_centers=joint["passed_centers"],
                max_relative_endpoint_bounds=reread["observed_max_relative_bounds"],
                median_axis_wall_seconds=median(entry["wall_seconds"] for entry in axes["centers"].values()),
                axis_cpu_seconds=sum(entry["cpu_seconds"] for entry in axes["centers"].values()),
                observation_wall_seconds=generation["wall_seconds"], panel_wall_seconds=read(panel)["wall_seconds"])


def closeout():
    result_path = WORK / "independent-audit.json"
    disposition = read(result_path)
    fit = read(WORK / "fit.json")
    lock = read(WORK / "selection-lock.json")
    require(disposition["schema"] == "tdcii-v1961-d3-coverage-independent-audit-v1"
            and disposition["protocol_sha256"] == sha(PLAN)
            and disposition["fit_sha256"] == sha(WORK / "fit.json")
            and disposition["continuity_sha256"] == sha(WORK / "continuity.json")
            and disposition["selection_lock_sha256"] == sha(WORK / "selection-lock.json")
            and disposition["locked_candidate"] == lock["locked_candidate"]
            and disposition["held"] == read(PLAN)["held"] and not disposition["may_start_D4"],
            "Closeout requires the independently reproduced coverage disposition")
    roles = ["fit", "fit_targeted", "selection"]
    retest = WORK / "cohort" / "independent_retest"
    if disposition["retest_opened"]:
        require(disposition["locked_candidate"] is not None and retest.is_dir(), "Independent retest is unauthorized")
        roles.append("independent_retest")
    else:
        require(disposition["locked_candidate"] is None and not retest.exists(), "Open or unresolved retest")
    reports = {role: numerical_role(role) for role in roles}
    paths = [PLAN, CHECKER, CHECKER.with_name("replay-tdcii-v1961-d3-coverage.py"), result_path] + [WORK / (key+".json") for key in (
        "execution-lock", "fit-engineering", "continuity", "fit-input", "fit", "selection", "selection-lock",
        "evaluation-adapter-lock",
    )]
    if disposition["retest_opened"]:
        paths.append(WORK / "independent-retest.json")
    return dict(schema="tdcii-v1961-d3-coverage-closeout-v1", evidence_pins={str(p): sha(p) for p in paths},
                numerical_roles=reports, arms=6, seeds=2, paired_updates=fit["paired_updates"],
                batch_size=16, axes_per_group=128, width=16, continuation_applied_to_selection=False,
                fitting_wall_seconds=sum(x["wall_seconds"] for x in fit["records"].values()),
                fitting_cpu_seconds=sum(x["cpu_seconds"] for x in fit["records"].values()),
                **{key: disposition[key] for key in ("locked_candidate", "retest_opened", "promoted",
                    "amplitude_closed", "may_start_D4", "D4_reason", "held")},
                historical_source_sha256_failure_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write(args.out, closeout())


if __name__ == "__main__":
    main()
