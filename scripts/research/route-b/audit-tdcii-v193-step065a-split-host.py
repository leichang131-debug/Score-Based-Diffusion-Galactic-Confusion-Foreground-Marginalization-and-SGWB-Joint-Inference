#!/usr/bin/env python3
"""Audit full production artifacts in place, then combine compact, audited lanes."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from fcntl import LOCK_NB, LOCK_SH, flock
from math import fsum
from pathlib import Path
import platform
import re
import runpy
import shutil
from tempfile import TemporaryDirectory
import json

ROUTE = Path("scripts/research/route-b")
AUDITOR = ROUTE / "audit-tdcii-v193-step065a-formal.py"
PACKAGER = ROUTE / "package-tdcii-v193-step065a-formal.py"
LANE_REPORT = "lane-independent-audit.json"
LANES = ("worker-0", "worker-1")
TIMINGS = ("compute_wall_seconds", "reuse_validation_wall_seconds", "interrupted_wall_seconds")


def save(path, report):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def stamp(raw, audit):
    value = datetime.fromisoformat(raw)
    audit["check"](value.utcoffset() is not None, "Journal timestamp lacks timezone")
    return value


def journal(audit, directory):
    histories, walls = audit["audit_invocations"](directory, "production")
    invocations = audit["timing_rows"](directory / "invocations.jsonl")
    audit["check"](len(walls) > 0 and len(histories) == len(invocations) == 2 * len(walls),
                   "Expected at least one closed production invocation")
    parsed = [stamp(row["utc"], audit) for row in invocations]
    audit["check"](parsed == sorted(parsed), "Invocation UTC journal runs backwards")
    intervals = list(zip(parsed[::2], parsed[1::2], strict=True))
    for row in audit["timing_rows"](directory / "timings.jsonl"):
        instant = stamp(row["utc"], audit)
        audit["check"](any(low <= instant <= high for low, high in intervals),
                       "Stage timestamp is outside every production invocation")
    return {
        "first_utc": parsed[0].isoformat(), "last_utc": parsed[-1].isoformat(),
        "invocations": [{"started_utc": start["utc"], "exited_utc": stop["utc"], "pid": start["pid"],
                         "monotonic_wall_seconds": wall}
                        for start, stop, wall in zip(invocations[::2], invocations[1::2], walls, strict=True)],
        "known_invocation_wall_seconds": fsum(walls),
        "invocations_sha256": audit["digest"](directory / "invocations.jsonl"),
        "timings_sha256": audit["digest"](directory / "timings.jsonl"),
    }


def enrolled(args):
    audit = runpy.run_path(str(AUDITOR))
    pack = runpy.run_path(str(PACKAGER))
    plan, jobs, pin = audit["verify_registration"](args.plan)
    pilot = audit["verify_pilot"](args.pilot, plan, pin, jobs, allow_compact=args.pilot_compact)
    registration = Path(plan["admission_receipt"])
    audit["check"](audit["digest"](registration) == pilot["receipt_sha256"],
                   "Pilot evidence and enrolled production admission differ")
    audit["check"](pilot["passed"] is True, "Pilot admission did not pass")
    audit["check"]((plan["independent_auditor_sha256"] == audit["digest"](AUDITOR)),
                   "Frozen numerical auditor bytes differ")
    return audit, pack, plan, jobs, pin, pilot


@contextmanager
def quiescent_lane(directory):
    lock = directory / ".executor.lock"
    if lock.is_symlink() or not lock.is_file():
        raise ValueError(f"Expected the original executor lock file at {directory}")
    with lock.open("rb") as stream:
        try:
            flock(stream, LOCK_SH | LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Cannot archive a currently locked production lane: {directory}") from error
        yield


def collect(args):
    directory = args.production / args.lane
    with quiescent_lane(directory):
        return collect_locked(args, directory)


def collect_locked(args, directory):
    audit, pack, plan, jobs, pin, pilot = enrolled(args)
    expected = plan["production_lanes"][LANES.index(args.lane)]
    audit["check"](args.production.name == "production", "Pass the original production directory")
    reg = audit["verify_run_registration"](directory, plan, pin, "production", expected)
    audit["require_fields"](reg, {"resume_evidence_sha256": pilot["receipt_sha256"]}, directory)
    audit["check"]({d.name for d in directory.iterdir() if d.is_dir()} == set(expected),
                   f"{args.lane} does not have exactly all 26 original centers")
    clock = journal(audit, directory)
    records = {name: audit["read_center"](directory, plan, pin, name, jobs[name]) for name in expected}
    elapsed, _ = audit["audit_timings"](directory / "timings.jsonl", records)
    outcomes = {name: found["scientific_passed"] for name, found in records.items()}
    audit["check"](len(outcomes) == 26 and all(type(value) is bool for value in outcomes.values()),
                   "A lane bundle requires all 26 terminal independent receipts")
    rows = [{"center": name, "layer": jobs[name]["layer"], "completed_stages": rec["completed"],
             "receipt_sha256": rec["receipt_sha256"], "passed": outcomes[name], "numeric": rec["numeric"],
             "verified_artifacts": rec["validated_artifact_count"], **elapsed[name]}
            for name, rec in records.items()]
    audit["check"](all(not x["compact_artifacts_without_local_bytes"] for x in records.values()),
                   "All production binaries must be present during the originating-host audit")
    counts = {"passed": sum(outcomes.values()), "failed": 26 - sum(outcomes.values()),
              "in_progress": 0, "not_started": 0}
    check_destination(args.out, (args.production.parent, args.pilot))
    with TemporaryDirectory(prefix=".065a-split-lane-", dir=args.out.parent) as temporary:
        bundle = Path(temporary) / "archive"
        bundle.mkdir()
        snapshot = pack["Snapshot"](args.production.parent, bundle)
        relative = Path("production") / args.lane
        results, complete = snapshot.lane(relative, expected, "production", pin, plan["bank_manifest_sha256"],
                                          pilot["receipt_sha256"])
        audit["check"](complete and {k: v["passed_in_worker_receipt"] for k, v in results.items()} == outcomes,
                       "Package does not reflect the independently verified lane")
        audit["check"](journal(audit, directory) == clock, "Timing journals changed during independent audit")
        snapshot.stable()
        report = {
            "schema": "tdcii-v193-step065a-split-host-lane-audit-v1",
            "lane": args.lane, "final_artifact_host": args.host_label,
            "final_artifact_platform": f"{platform.system()}-{platform.machine()}",
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "executor_plan_sha256": pin, "bank_manifest_sha256": plan["bank_manifest_sha256"],
            "pilot_receipt_sha256": pilot["receipt_sha256"], "pilot_audited_in_compact_mode": args.pilot_compact,
            "numerical_auditor_sha256": audit["digest"](AUDITOR),
            "packager_sha256": audit["digest"](PACKAGER),
            "split_host_helper_sha256": audit["digest"](Path(__file__)),
            "all_26_terminal_receipts_present": True, "all_production_binary_bytes_rehashed_here": True,
            "passed": counts["failed"] == 0, "counts": counts, "rows": rows, "timing": clock,
            "summed_stage_worker_seconds": {key: fsum(row[key] for row in rows) for key in TIMINGS},
            "filename_sha256": snapshot.text,
            "binary_sha256_rehashed_at_collection_and_held_outside_bundle": snapshot.binaries,
            **audit["HOLDS"],
        }
        save(bundle / LANE_REPORT, report)
        checked = check_package(audit, bundle, args.lane, plan, jobs, pin, pilot)
        audit["check"](checked == report, "Packaged audit failed its own custody replay")
        check_destination(args.out, (args.production.parent, args.pilot))
        bundle.rename(args.out)
    return {"lane": args.lane, "counts": counts, "passed": report["passed"], "out": str(args.out)}


def check_destination(path, sources):
    if path.exists() or path.is_symlink() or not path.parent.is_dir() or any(
            path.resolve().is_relative_to(source.resolve()) for source in sources):
        raise ValueError("Choose a new output folder outside all inputs, with an existing parent")


def check_package(audit, bundle, lane, plan, jobs, pin, pilot):
    path = bundle / LANE_REPORT
    report = audit["read"](path)
    expected = plan["production_lanes"][LANES.index(lane)]
    audit["require_fields"](report, {
        "schema": "tdcii-v193-step065a-split-host-lane-audit-v1", "lane": lane,
        "executor_plan_sha256": pin, "bank_manifest_sha256": plan["bank_manifest_sha256"],
        "pilot_receipt_sha256": pilot["receipt_sha256"], "numerical_auditor_sha256": audit["digest"](AUDITOR),
        "packager_sha256": audit["digest"](PACKAGER), "split_host_helper_sha256": audit["digest"](Path(__file__)),
        "all_26_terminal_receipts_present": True, "all_production_binary_bytes_rehashed_here": True,
    }, path)
    audit["check_holds"](report, path)
    audit["check"](valid_label(report["final_artifact_host"])
                   and isinstance(report["final_artifact_platform"], str)
                   and stamp(report["collected_utc"], audit).utcoffset() is not None,
                   "Incomplete collection platform metadata")
    text, missing = report["filename_sha256"], report["binary_sha256_rehashed_at_collection_and_held_outside_bundle"]
    audited_text, unexpected = audit["check_hashes"](text, bundle)
    audit["check"](not unexpected and audit["scan_files"](bundle) == set(audited_text) | {LANE_REPORT},
                   "Compact text package is missing bytes or contains unregistered files")
    relative = Path("production") / lane
    audit["check"](all(Path(name).is_relative_to(relative) for name in (*text, *missing)),
                   "Package includes data outside the enrolled lane")
    directory = bundle / relative
    reg = audit["verify_run_registration"](directory, plan, pin, "production", expected)
    audit["require_fields"](reg, {"resume_evidence_sha256": pilot["receipt_sha256"]}, directory)
    records = {name: audit["read_center"](directory, plan, pin, name, jobs[name], allow_compact=True)
               for name in expected}
    elapsed, _ = audit["audit_timings"](directory / "timings.jsonl", records)
    independently_missing = {
        (relative / name / p).as_posix(): digest
        for name, rec in records.items() for p, digest in rec["compact_artifacts_without_local_bytes"].items()}
    audit["check"](independently_missing == missing, "Binary custody map differs from published checkpoint pins")
    rows = []
    for name, rec in records.items():
        rows.append({"center": name, "layer": jobs[name]["layer"], "completed_stages": rec["completed"],
                     "receipt_sha256": rec["receipt_sha256"], "passed": rec["scientific_passed"], "numeric": rec["numeric"],
                     "verified_artifacts": rec["validated_artifact_count"] + len(rec["compact_artifacts_without_local_bytes"]),
                     **elapsed[name]})
    counts = {"passed": sum(x["passed"] is True for x in rows), "failed": sum(x["passed"] is False for x in rows),
              "in_progress": 0, "not_started": 0}
    audit["require_fields"](report, {"rows": rows, "counts": counts, "passed": counts["passed"] == 26,
                                     "timing": journal(audit, directory),
                                     "summed_stage_worker_seconds": {k: fsum(row[k] for row in rows) for k in TIMINGS}},
                            path)
    return report


def merge(args):
    audit, _, plan, jobs, pin, pilot = enrolled(args)
    sources = (args.worker_0_bundle, args.worker_1_bundle)
    check_destination(args.out, (args.pilot, *sources))
    reports = {lane: check_package(audit, source, lane, plan, jobs, pin, pilot)
               for lane, source in zip(LANES, sources, strict=True)}
    with TemporaryDirectory(prefix=".065a-split-final-", dir=args.out.parent) as temporary:
        root = Path(temporary) / "archive"
        root.mkdir()
        (root / "production").mkdir()
        (root / "lane-audits").mkdir()
        for lane, source in zip(LANES, sources, strict=True):
            shutil.copytree(source / "production" / lane, root / "production" / lane)
            shutil.copyfile(source / LANE_REPORT, root / "lane-audits" / f"{lane}.json")
        complete = audit["verify_production"](root / "production", plan, pin, jobs, allow_compact=True,
                                              allow_partial=False, pilot_receipt_sha=pilot["receipt_sha256"])
        audit["check"](len(complete["rows"]) == 52 and
                       complete["counts"]["passed"] + complete["counts"]["failed"] == 52,
                       "Merged denominator must reproduce all 52 terminal receipts")
        first = min(stamp(row["timing"]["first_utc"], audit) for row in reports.values())
        last = max(stamp(row["timing"]["last_utc"], audit) for row in reports.values())
        for lane in LANES:
            for name, digest in reports[lane]["filename_sha256"].items():
                audit["check"](audit["digest"](root / name) == digest, "Merged text changed after validation")
        result = {"schema": "tdcii-v193-step065a-split-host-final-audit-v1",
                  "executor_plan_sha256": pin, "bank_manifest_sha256": plan["bank_manifest_sha256"],
                  "numerical_auditor_sha256": audit["digest"](AUDITOR),
                  "split_host_helper_sha256": audit["digest"](Path(__file__)),
                  "passed": complete["passed"], "production": complete, "pilot_receipt_sha256": pilot["receipt_sha256"],
                  "final_cross_host_utc_elapsed_seconds_including_gaps": (last - first).total_seconds(),
                  "earliest_production_start_utc": first.isoformat(), "latest_production_exit_utc": last.isoformat(),
                  "sum_recorded_invocation_worker_seconds": fsum(
                      row["timing"]["known_invocation_wall_seconds"] for row in reports.values()),
                  "lane_audit_sha256": {lane: audit["digest"](root / "lane-audits" / f"{lane}.json") for lane in LANES},
                  "binary_custody": {lane: {"host": row["final_artifact_host"],
                                            "rehashed_artifacts": len(row["binary_sha256_rehashed_at_collection_and_held_outside_bundle"])}
                                     for lane, row in reports.items()},
                  "pilot_compact_mode": args.pilot_compact,
                  "final_merged_replay_compact": True, **audit["HOLDS"]}
        save(root / "independent-audit.json", result)
        check_destination(args.out, (args.pilot, *sources))
        root.rename(args.out)
    return {"counts": complete["counts"], "passed": complete["passed"], "out": str(args.out)}


def valid_label(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value) is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    collect_cmd = modes.add_parser("collect", help="Audit and package all 26 receipts on the originating host")
    collect_cmd.add_argument("--production", type=Path, required=True)
    collect_cmd.add_argument("--lane", choices=LANES, required=True)
    collect_cmd.add_argument("--host-label", required=True)
    merge_cmd = modes.add_parser("merge", help="Verify both origin audits and their combined compact 52-center replay")
    merge_cmd.add_argument("--worker-0-bundle", type=Path, required=True)
    merge_cmd.add_argument("--worker-1-bundle", type=Path, required=True)
    for cmd in (collect_cmd, merge_cmd):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--pilot", type=Path, required=True)
        cmd.add_argument("--pilot-compact", action="store_true")
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "collect" and not valid_label(args.host_label):
        parser.error("Provide a short public label for the originating host")
    print(json.dumps(collect(args) if args.action == "collect" else merge(args)))


if __name__ == "__main__":
    main()
