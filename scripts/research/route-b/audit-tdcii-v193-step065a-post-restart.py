#!/usr/bin/env python3
"""Audit completed development-A execution across explicitly documented unclean stops."""

import argparse
from datetime import datetime
from hashlib import file_digest
import json
from math import fsum
from pathlib import Path
import runpy

SCRIPTS = Path("scripts/research/route-b")
AUDITOR = SCRIPTS / "audit-tdcii-v193-step065a-formal.py"


def chronological(records, where):
    times = [datetime.fromisoformat(row["utc"]) for row in records]
    if any(time.utcoffset() is None for time in times) or times != sorted(times):
        raise ValueError(f"Unzoned or unordered journal in {where}")
    return times


def lane_journal(audit, path):
    rows = audit["timing_rows"](path)
    audit["check"](bool(rows), f"Empty invocation journal at {path}")
    times = chronological(rows, path)
    ongoing, exited, missing = None, [], []
    for row, instant in zip(rows, times, strict=True):
        audit["require_fields"](row, {"mode": "production"}, path)
        pid = row["pid"]
        audit["check"](type(pid) is int and pid > 0, f"Wrong production process ID in {path}")
        if row["event"] == "start":
            if ongoing is not None:
                lost_pid, lost_start = ongoing
                audit["check"](pid != lost_pid and instant > lost_start,
                               f"Restart does not identify a later process in {path}")
                missing.append({"pid": lost_pid, "start_utc": lost_start.isoformat(),
                                "later_start_utc": instant.isoformat(),
                                "wall_seconds": None, "exit_evidence": "missing"})
            ongoing = pid, instant
        else:
            audit["check"](row["event"] == "exit" and ongoing is not None and pid == ongoing[0],
                          f"Unregistered process exit in {path}")
            elapsed = audit["nonnegative"](row["wall_seconds"], path)
            audit["check"]((instant - ongoing[1]).total_seconds() <= elapsed + .01,
                          f"Monotonic wall duration inconsistent with UTC journal in {path}")
            exited.append({"pid": pid, "start_utc": ongoing[1].isoformat(), "exit_utc": instant.isoformat(),
                           "wall_seconds": elapsed})
            ongoing = None
    audit["check"](ongoing is None and bool(exited), f"Final production invocation remains open in {path}")
    return {"first_utc": times[0], "last_utc": times[-1], "closed": exited, "unclean": missing}


def validate_restarts(audit, path, plan_sha, journals):
    """Require archived observations independently recording each unclean interval."""
    expected = {(lane, row["pid"], row["start_utc"], row["later_start_utc"])
                for lane, journal in journals.items() for row in journal["unclean"]}
    if not expected and path is None:
        return None
    audit["check"](path is not None, "Unclosed invocation requires a restart evidence manifest")
    manifest = audit["read"](path)
    audit["require_fields"](manifest, {"schema": "tdcii-v193-step065a-formal-recorded-restarts-v1",
                                      "executor_plan_sha256": plan_sha}, path)
    found = set()
    for row in manifest["restarts"]:
        identity = row["lane"], row["pid"], row["start_utc"], row["later_start_utc"]
        audit["check"](identity not in found, "Duplicate restart identity")
        found.add(identity)
        observed = datetime.fromisoformat(row["observed_utc"])
        start, later_start = map(datetime.fromisoformat, (row["start_utc"], row["later_start_utc"]))
        audit["check"](start <= observed <= later_start, "External restart observation is outside the missing interval")
        evidence = audit["inside"](path.parent, row["evidence_file"])
        audit["check"](audit["digest"](evidence) == audit["valid_sha"](row["evidence_sha256"]),
                      "External restart observation is missing or changed")
        audit["check"](bool(row["reason"].strip()), "Restart reason was not registered")
    audit["check"](found == expected, "Restart evidence does not cover exactly the unmatched starts")
    return audit["digest"](path)


def run(args):
    with args.registration.open("rb") as stream:
        plan = json.load(stream)
    with AUDITOR.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != plan["independent_auditor_sha256"]:
            raise ValueError("Frozen numerical auditor has changed")
    audit = runpy.run_path(str(AUDITOR))
    plan, jobs, plan_sha = audit["verify_registration"](args.registration)
    pilot = audit["verify_pilot"](args.pilot, plan, plan_sha, jobs, allow_compact=args.allow_compact)
    plan_lanes = plan["production_lanes"]
    lanes = [args.results / f"worker-{index}" for index in range(len(plan_lanes))]
    audit["check"]({d.name for d in args.results.iterdir() if d.is_dir()} == {d.name for d in lanes},
                   "Missing or extra production lane")
    journals, center_rows, binary_omissions = {}, [], 0
    for lane, identifiers in zip(lanes, plan_lanes, strict=True):
        registration = audit["verify_run_registration"](lane, plan, plan_sha, "production", identifiers)
        audit["require_fields"](registration, {"resume_evidence_sha256": pilot["receipt_sha256"]}, lane)
        audit["check"]({d.name for d in lane.iterdir() if d.is_dir()} == set(identifiers), "Wrong lane center denominator")
        certificates = {center: audit["read_center"](lane, plan, plan_sha, center, jobs[center],
                                                      allow_compact=args.allow_compact) for center in identifiers}
        accumulated, _ = audit["audit_timings"](lane / "timings.jsonl", certificates)
        times = audit["timing_rows"](lane / "timings.jsonl")
        journal = lane_journal(audit, lane / "invocations.jsonl")
        stage_times = chronological(times, lane)
        audit["check"](all(journal["first_utc"] <= utc <= journal["last_utc"] for utc in stage_times),
                       f"Timing event is outside witnessed invocation periods at {lane}")
        covered = {stage: False for stage in audit["STAGES"]}
        chronology = [(datetime.fromisoformat(rec["start_utc"]), datetime.fromisoformat(rec["exit_utc"]))
                      for rec in journal["closed"]]
        chronology.extend([(datetime.fromisoformat(rec["start_utc"]), datetime.fromisoformat(rec["later_start_utc"]))
                           for rec in journal["unclean"]])
        for row, utc in zip(times, stage_times, strict=True):
            audit["check"](any(start <= utc <= exit_ for start, exit_ in chronology),
                           f"Timing event falls in a known deliberate idle gap at {lane}")
            covered[row["stage"]] = True
        audit["check"](all(covered.values()), f"Missing stage timing categories at {lane}")
        journal["invocations_sha256"] = audit["digest"](lane / "invocations.jsonl")
        journal["timings_sha256"] = audit["digest"](lane / "timings.jsonl")
        journals[lane.name] = journal
        for center, receipt in certificates.items():
            omitted = len(receipt["compact_artifacts_without_local_bytes"])
            binary_omissions += omitted
            center_rows.append({"center": center, "layer": jobs[center]["layer"],
                                "receipt_sha256": receipt["receipt_sha256"],
                                "passed": receipt["scientific_passed"], "numeric": receipt["numeric"],
                                "omitted_binary_artifacts": omitted, **accumulated[center]})
    restart_sha = validate_restarts(audit, args.restart_evidence, plan_sha, journals)
    start = min(entry["first_utc"] for entry in journals.values())
    end = max(entry["last_utc"] for entry in journals.values())
    passed = sum(row["passed"] is True for row in center_rows)
    audit["check"](len(center_rows) == len(audit["CENTERS"]), "Scientific audit denominator changed")
    result = {"schema": "tdcii-v193-step065a-formal-post-restart-audit-v1",
              "executor_plan_sha256": plan_sha, "numerical_auditor_sha256": audit["digest"](AUDITOR),
              "implementation_sha256": audit["digest"](Path(__file__)), "pilot_receipt_sha256": pilot["receipt_sha256"],
              "external_restart_manifest_sha256": restart_sha,
              "passed": passed == len(center_rows), "passed_centers": passed, "centers": len(center_rows),
              "compact_mode": args.allow_compact, "omitted_binary_artifacts": binary_omissions,
              "end_to_end_wall_seconds": (end - start).total_seconds(),
              "known_invocation_worker_seconds": fsum(rec["wall_seconds"] for data in journals.values()
                                                      for rec in data["closed"]),
              "unknown_invocation_count": sum(len(data["unclean"]) for data in journals.values()),
              "lane_journals": {name: {**obj, "first_utc": obj["first_utc"].isoformat(),
                                      "last_utc": obj["last_utc"].isoformat()} for name, obj in journals.items()},
              "rows": sorted(center_rows, key=lambda row: row["center"]), **audit["HOLDS"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("registration", "pilot", "results", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--restart-evidence", type=Path)
    parser.add_argument("--allow-compact", action="store_true")
    args = parser.parse_args()
    result = run(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
