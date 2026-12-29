#!/usr/bin/env python3
"""Collect and replay an immutable 06.5a snapshot without stopping either lane."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import runpy
from tempfile import TemporaryDirectory

ROUTE = Path("scripts/research/route-b")
AUDITOR = ROUTE / "audit-tdcii-v193-step065a-formal.py"
PACKAGER = ROUTE / "package-tdcii-v193-step065a-formal.py"
REPORT = "origin-independent-audit.json"
SCHEMA = "tdcii-v193-step065a-live-independent-snapshot-v1"
LANES = ("worker-0", "worker-1")
BINARY = {".npy", ".npz", ".so", ".dylib"}


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def enroll(args):
    audit = runpy.run_path(str(AUDITOR))
    pack = runpy.run_path(str(PACKAGER))
    plan, jobs, pin = audit["verify_registration"](args.plan)
    pilot = audit["verify_pilot"](args.pilot, plan, pin, jobs, allow_compact=args.pilot_compact)
    check = audit["check"]
    check(pilot["passed"] and audit["digest"](Path(plan["admission_receipt"])) == pilot["receipt_sha256"],
          "Production admission differs from the enrolled pilot")
    check(audit["digest"](AUDITOR) == plan["independent_auditor_sha256"], "Frozen auditor bytes changed")
    return audit, pack, plan, jobs, pin, pilot


def utc(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Journal event needs a UTC offset")
    return stamp


def journal_prefix(path, cutoff, pack):
    """Copy exact append-only rows before cutoff, ignoring an unfinished tail."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or indirect operation journal {path}")
    rows, raw = [], bytearray()
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        entry = pack["parse"](line, path)
        if utc(entry["utc"]) <= cutoff:
            raw.extend(line)
            rows.append(entry)
    if [utc(row["utc"]) for row in rows] != sorted(utc(row["utc"]) for row in rows):
        raise ValueError(f"Operation journal runs backwards at {path}")
    return bytes(raw), rows


def copy_journal_prefixes(source, target, cutoff, snap, pack):
    timings, invocations = {}, {}
    for name in ("timings.jsonl", "invocations.jsonl"):
        data, rows = journal_prefix(source / name, cutoff, pack)
        (snap.staging / target / name).write_bytes(data)
        snap.text[(target / name).as_posix()] = sha256(data).hexdigest()
        if name == "timings.jsonl":
            for event in rows:
                timings.setdefault(event["center"], []).append(event)
        else:
            invocations = rows
    return timings, invocations


def worker_status(source, invocations):
    """Record process presence separately from terminal numerical dispositions."""
    event = invocations[-1] if invocations else None
    if not event or event["event"] != "start":
        return {"latest_invocation_open": False, "pid": None, "observed_alive_on_origin": False}
    pid = event["pid"]
    proc = Path("/proc") / str(pid)
    alive = None
    if Path("/proc/self/cmdline").is_file():
        try:
            state = next(line for line in (proc / "status").read_text().splitlines()
                         if line.startswith("State:")).split()[1]
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            actual = [item.decode(errors="replace") for item in argv]
            owns_lane = "--out" in actual and Path(actual[actual.index("--out") + 1]).resolve() == source.resolve()
            alive = state != "Z" and owns_lane and any(
                name.endswith("/run-tdcii-v193-step065a-development-executor.py") for name in actual)
        except (FileNotFoundError, ProcessLookupError, StopIteration, IndexError):
            alive = False
        except PermissionError:
            alive = None
    return {"latest_invocation_open": True, "pid": pid, "observed_alive_on_origin": alive}


def copy_prefix(snap, audit, production, relative, plan, jobs, pin, ids, timings, cutoff):
    source = production / relative.name
    selected = set(timings) | {name for name in ids
                               if (source / name).exists()
                               and datetime.fromtimestamp((source / name).stat().st_mtime, timezone.utc) <= cutoff}
    audit["check"](selected <= set(ids), f"Timing journal uses unenrolled centers in {source}")
    evidence = {}
    for center in ids:
        if center not in selected:
            continue
        job = jobs[center]
        dst = relative / center
        (snap.staging / dst).mkdir()
        published = {row["stage"]: row["checkpoint_sha256"] for row in timings.get(center, ())
                     if row["action"] in ("computed", "reused")}
        stages, prior, present, model = {}, None, 0, {}
        for stage in plan["stages"]:
            if stage not in published:
                break
            path, checkpoint, verified, missing = audit["read_stage"](
                source, plan, pin, center, stage, prior, job, allow_compact=False)
            audit["check"](not missing, f"Origin omitted an artifact at {path}")
            prior = audit["digest"](path)
            audit["check"](prior == published[stage], f"Stage timing and checkpoint changed at {path}")
            target = dst / stage
            snap.copy(target / path.name, expected=prior)
            for item, digest in verified.items():
                into = target / item
                if into.suffix in BINARY:
                    snap.binaries[into.as_posix()] = digest
                else:
                    snap.copy(into, expected=digest)
            model[stage], _ = audit["audit_stage_science"](stage, path.parent, plan, pin, center, job, checkpoint)
            stages[stage] = prior
            present += len(verified)
        audit["check"](stages == published, f"Timing cutoff is not a contiguous stage prefix for {center}")
        original_receipt = source / center / "receipt.json"
        terminal = None
        if len(stages) == len(plan["stages"]) and original_receipt.is_file():
            if datetime.fromtimestamp(original_receipt.stat().st_mtime, timezone.utc) <= cutoff:
                receipt, terminal = snap.copy(dst / "receipt.json")
                audit["verify_payload_manifest"](receipt, original_receipt, plan, pin, center, job)
                audit["require_fields"](receipt, {"stage_checkpoint_sha256": stages,
                    "scientific_payload_sha256": audit["signature"](model),
                    "passed": all(row["passed"] for row in model.values())}, original_receipt)
        evidence[center] = {"completed_stages": list(stages), "receipt_sha256": terminal,
                            "verified_artifacts": present}
    return evidence


def normalize(production, origin_verified):
    normalized = dict(production)
    normalized["rows"] = []
    for row in production["rows"]:
        row = dict(row)
        missing = row.pop("unavailable_compact_artifacts")
        row["verified_artifacts"] += missing
        exact = origin_verified[row["center"]]
        if any(row[key] != value for key, value in exact.items()):
            raise ValueError(f"Compact geometry disagrees with origin receipt at {row['center']}")
        normalized["rows"].append(row)
    if set(origin_verified) != {item["center"] for item in normalized["rows"]}:
        raise ValueError("Compact center inventory differs from the origin snapshot")
    return normalized


def base_identity(args, audit, plan, pin, pilot):
    return {"schema": SCHEMA, "executor_plan_sha256": pin, "bank_manifest_sha256": plan["bank_manifest_sha256"],
            "pilot_receipt_sha256": pilot["receipt_sha256"], "numerical_auditor_sha256": audit["digest"](AUDITOR),
            "packager_sha256": audit["digest"](PACKAGER), "snapshot_helper_sha256": audit["digest"](Path(__file__)),
            "all_included_production_binary_bytes_rehashed_on_origin": True, **audit["HOLDS"]}


def metadata(audit, bundle, report):
    text = report["filename_sha256"]
    binaries = report["binary_sha256_rehashed_on_origin_and_held_outside_bundle"]
    verified, missing = audit["check_hashes"](text, bundle)
    audit["check"](not missing and audit["scan_files"](bundle) == set(verified) | {REPORT},
                   "Compact text package has missing or unregistered files")
    independently_missing = {}
    for checkpoint in bundle.glob("production/worker-*/a-*/*/checkpoint.json"):
        for name, digest in audit["read"](checkpoint)["artifacts_sha256"].items():
            if Path(name).suffix in BINARY:
                independently_missing[(checkpoint.parent / name).relative_to(bundle).as_posix()] = digest
    audit["check"](independently_missing == binaries, "Binary custody map disagrees with compact checkpoint pins")


def recheck(args, bundle, audit, plan, jobs, pin, pilot):
    path = bundle / REPORT
    report = audit["read"](path)
    audit["require_fields"](report, base_identity(args, audit, plan, pin, pilot), path)
    cutoff = utc(report["snapshot_cutoff_utc"])
    audit["check"](isinstance(report["artifact_platform"], str) and bool(report["artifact_platform"]),
                   "Origin platform absent")
    metadata(audit, bundle, report)
    prefix = audit["verify_production"](bundle / "production", plan, pin, jobs, allow_compact=True,
                                       allow_partial=True, pilot_receipt_sha=pilot["receipt_sha256"])
    actual = normalize(prefix, report["origin_verified_artifact_counts"])
    audit["require_fields"](report, {"origin_production": actual}, path)
    for lane in LANES:
        for journal in ("invocations.jsonl", "timings.jsonl"):
            rows = audit["timing_rows"](bundle / "production" / lane / journal)
            audit["check"](all(utc(row["utc"]) <= cutoff for row in rows), "Journal exceeds snapshot cutoff")
    archived = set(report["previously_archived_terminal_ids"])
    final = {row["center"] for row in actual["rows"] if row["passed"] is not None}
    audit["check"](archived <= final and sorted(final - archived) == report["new_terminal_ids"],
                   "Archived or new terminal center classification changed")
    return report


def collect(args, audit, pack, plan, jobs, pin, pilot):
    source = args.production
    check = audit["check"]
    check(source.name == "production" and source.is_dir() and not source.is_symlink(),
          "Pass the original production directory")
    out = args.out
    check(not out.exists() and not out.is_symlink() and out.parent.is_dir()
          and not out.resolve().is_relative_to(source.parent.resolve()), "Choose a fresh directory outside the run")
    cutoff = datetime.now(timezone.utc)
    with TemporaryDirectory(dir=out.parent, prefix=".065a-live-") as tmp:
        bundle = Path(tmp) / "archive"
        bundle.mkdir()
        snap = pack["Snapshot"](source.parent, bundle)
        evidence, activity = {}, {}
        for lane, ids in zip(LANES, plan["production_lanes"], strict=True):
            directory = source / lane
            relative = Path("production") / lane
            reg = audit["verify_run_registration"](directory, plan, pin, "production", ids)
            audit["require_fields"](reg, {"resume_evidence_sha256": pilot["receipt_sha256"]}, directory)
            snap.copy(relative / "run-registration.json")
            timings, invocations = copy_journal_prefixes(directory, relative, cutoff, snap, pack)
            evidence.update(copy_prefix(snap, audit, source, relative, plan, jobs, pin, ids, timings, cutoff))
            activity[lane] = worker_status(directory, invocations)
        production = normalize(audit["verify_production"](bundle / "production", plan, pin, jobs,
                               allow_compact=True, allow_partial=True, pilot_receipt_sha=pilot["receipt_sha256"]),
                               evidence)
        final = {row["center"] for row in production["rows"] if row["passed"] is not None}
        archived = set(args.previously_archived)
        check(archived <= final, "A previously archived center lacks its original terminal receipt")
        report = {**base_identity(args, audit, plan, pin, pilot), "snapshot_cutoff_utc": cutoff.isoformat(),
                  "artifact_platform": f"{platform.system()}-{platform.machine()}",
                  "origin_production": production, "origin_verified_artifact_counts": evidence, "worker_activity": activity,
                  "filename_sha256": snap.text, "binary_sha256_rehashed_on_origin_and_held_outside_bundle": snap.binaries,
                  "previously_archived_terminal_ids": sorted(archived), "new_terminal_ids": sorted(final - archived)}
        save(bundle / REPORT, report)
        recheck(args, bundle, audit, plan, jobs, pin, pilot)
        bundle.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    create = modes.add_parser("collect", help="Inspect live production on A800 and write a compact immutable prefix")
    create.add_argument("--production", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("--previously-archived", action="append", default=[])
    replay = modes.add_parser("replay", help="Rederive the frozen outcome after transfer and compare with A800")
    replay.add_argument("--bundle", type=Path, required=True)
    for cmd in (create, replay):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--pilot", type=Path, required=True)
        cmd.add_argument("--pilot-compact", action="store_true")
    args = parser.parse_args()
    audit, pack, plan, jobs, pin, pilot = enroll(args)
    report = (collect(args, audit, pack, plan, jobs, pin, pilot) if args.action == "collect"
              else recheck(args, args.bundle, audit, plan, jobs, pin, pilot))
    print(json.dumps({"counts": report["origin_production"]["counts"], "new_terminal_ids": report["new_terminal_ids"],
                      "origin_report_sha256": audit["digest"]((args.out if args.action == "collect" else args.bundle) / REPORT)},
                     sort_keys=True))


if __name__ == "__main__":
    main()
