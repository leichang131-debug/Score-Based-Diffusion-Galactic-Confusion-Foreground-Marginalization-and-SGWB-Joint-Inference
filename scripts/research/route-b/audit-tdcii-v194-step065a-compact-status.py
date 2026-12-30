#!/usr/bin/env python3
"""Capture and independently replay committed 06.5a checkpoint metadata."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


ROUTE = Path("scripts/research/route-b")
AUDIT = ROUTE / "audit-tdcii-v193-step065a-formal.py"
LIVE = ROUTE / "audit-tdcii-v193-step065a-live-snapshot.py"
PACKAGE = ROUTE / "package-tdcii-v193-step065a-formal.py"
PLAN = Path("configs/research/route-b/v193-step065a/formal-executor.json")
FORMAL = Path("results/research/route-b/v193-step065a-formal-execution")
PILOT = FORMAL / "control-checkpoint/pilot"
PRIOR = FORMAL / "a800-handoff/20261230-morning-evidence/origin-independent-audit.json"
PRIOR_SHA = "dfd96b412605274f82520fd120f5d5632a4da9afaf597854447f3978aef3ca29"
REPORT = "status-capture.json"
SCHEMA = "tdcii-v194-step065a-compact-status-v1"
PUBLISHED = {"computed", "reused"}
HOLD = {"original_sha256_gate_passed": False, "historical_source_forward_error_certified": False,
        "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def commands():
    audit, live, package = (runpy.run_path(str(path)) for path in (AUDIT, LIVE, PACKAGE))
    plan = audit["read"](PLAN)
    check = audit["check"]
    check(audit["digest"](AUDIT) == plan["independent_auditor_sha256"], "Changed original auditor")
    audit["require_fields"](plan, {**HOLD, "centers": audit["CENTERS"],
        "production_lanes": [audit["CENTERS"][::2], audit["CENTERS"][1::2]], "stages": audit["STAGES"]}, PLAN)
    return audit, live, package, plan


def identity(audit):
    return {
        "schema": SCHEMA, "executor_plan_sha256": audit["digest"](PLAN),
        "compact_snapshot_implementation_sha256": audit["digest"](Path(__file__)),
        "frozen_numerical_auditor_sha256": audit["digest"](AUDIT),
        "frozen_snapshot_helper_sha256": audit["digest"](LIVE),
        "binary_bytes_rehashed_in_this_capture": False,
        **HOLD,
    }


def copy_committed(snap, source, lane, centers, cutoff, stages, timings, audit, live, package):
    evidence = {}
    check = audit["check"]
    check(set(timings) <= set(centers), "Timing journal contains unenrolled centers")
    for center in centers:
        relative = lane / center
        directory = package["frozen_path"](source, relative)
        if not directory.exists():
            check(center not in timings, f"Expected center absent: {center}")
            continue
        if live["utc"](datetime.fromtimestamp(directory.stat().st_mtime, timezone.utc).isoformat()) > cutoff and center not in timings:
            continue
        audit["check"](directory.is_dir(), f"Unexpected center entry: {center}")
        (snap.staging / relative).mkdir()
        prior = None
        published = {row["stage"]: row["checkpoint_sha256"] for row in timings.get(center, ())
                     if row["action"] in PUBLISHED}
        committed = [stage for stage in stages if stage in published]
        check(committed == stages[:len(committed)] and set(committed) == set(published),
              f"Gap in published stage chain: {center}")
        for stage in committed:
            dest = relative / stage
            record, checkpoint_hash = snap.copy(dest / "checkpoint.json", expected=published[stage])
            audit["require_fields"](record, {**HOLD, "center": center, "stage": stage,
                "prior_checkpoint_sha256": prior}, dest)
            for name, digest in record["artifacts_sha256"].items():
                member = dest / name
                file_path = package["frozen_path"](source, member)
                check(file_path.is_file(), f"Missing published artifact: {member}")
                if member.suffix in live["BINARY"]:
                    snap.binaries[member.as_posix()] = audit["valid_sha"](digest)
                else:
                    snap.copy(member, expected=digest)
            prior = checkpoint_hash
        receipt = package["frozen_path"](source, relative / "receipt.json")
        receipt_hash = None
        if len(committed) == len(stages) and receipt.is_file():
            if datetime.fromtimestamp(receipt.stat().st_mtime, timezone.utc) <= cutoff:
                _, receipt_hash = snap.copy(relative / "receipt.json")
        evidence[center] = {"completed_stages": committed, "receipt_sha256": receipt_hash}
    return evidence


def collect(args):
    audit, live, package, plan = commands()
    source, out = args.production, args.out
    check = audit["check"]
    check(source.name == "production" and source.is_dir() and not source.is_symlink(),
          "Point to original production directory")
    check(out.parent.is_dir() and not out.exists() and not out.is_symlink()
          and not out.resolve().is_relative_to(source.resolve()), "Use a fresh output outside production")
    start = datetime.now(timezone.utc)
    with TemporaryDirectory(dir=out.parent, prefix=".065a-compact-") as workspace:
        bundle = Path(workspace) / "archive"
        bundle.mkdir()
        snap = package["Snapshot"](source.parent, bundle)
        evidence, workers = {}, {}
        for lane, centers in zip(live["LANES"], plan["production_lanes"], strict=True):
            relative = Path("production") / lane
            folder = source / lane
            audit["verify_run_registration"](folder, plan, audit["digest"](PLAN), "production", centers)
            snap.copy(relative / "run-registration.json")
            timings, events = live["copy_journal_prefixes"](folder, relative, start, snap, package)
            evidence.update(copy_committed(snap, source.parent, relative, centers, start, plan["stages"],
                                           timings, audit, live, package))
            workers[lane] = live["worker_status"](folder, events)
        report = {**identity(audit), "capture_cutoff_utc": start.isoformat(), "worker_activity": workers,
                  "checkpoint_inventory": evidence, "text_sha256": snap.text,
                  "binary_sha256_from_checkpoint_catalogs": snap.binaries}
        live["save"](bundle / REPORT, report)
        bundle.rename(out)
    return {"capture_cutoff_utc": report["capture_cutoff_utc"], "copy_text_files": len(snap.text),
            "copy_binary_payloads": 0, "binary_checkpoint_pins": len(snap.binaries),
            "capture_sha256": audit["digest"](out / REPORT)}


def recheck(args):
    audit, live, _, plan = commands()
    check = audit["check"]
    bundle = args.bundle
    report = audit["read"](bundle / REPORT)
    audit["require_fields"](report, identity(audit), REPORT)
    files, missing = audit["check_hashes"](report["text_sha256"], bundle)
    check(not missing and audit["scan_files"](bundle) == set(files) | {REPORT},
          "Compact snapshot file set differs from capture manifest")
    expected_bins = {}
    for lane in live["LANES"]:
        for checkpoint in bundle.glob(f"production/{lane}/a-*/*/checkpoint.json"):
            for leaf, pin in audit["read"](checkpoint)["artifacts_sha256"].items():
                if Path(leaf).suffix in live["BINARY"]:
                    name = (checkpoint.parent / leaf).relative_to(bundle).as_posix()
                    expected_bins[name] = pin
        cutoff = live["utc"](report["capture_cutoff_utc"])
        for name in ("timings.jsonl", "invocations.jsonl"):
            rows = audit["timing_rows"](bundle / "production" / lane / name)
            check(all(live["utc"](row["utc"]) <= cutoff for row in rows), "Journal exceeds capture cutoff")
    check(expected_bins == report["binary_sha256_from_checkpoint_catalogs"],
          "Checkpoint binary digest inventory differs from capture")
    plan, jobs, pin = audit["verify_registration"](PLAN)
    pilot = audit["verify_pilot"](args.pilot, plan, pin, jobs, allow_compact=True)
    verified = audit["verify_production"](bundle / "production", plan, pin, jobs, allow_compact=True,
                                         allow_partial=True, pilot_receipt_sha=pilot["receipt_sha256"])
    rows = {row["center"]: row for row in verified["rows"]}
    wanted = {center: {k: row[k] for k in ("completed_stages", "receipt_sha256")} for center, row in rows.items()}
    check(wanted == report["checkpoint_inventory"], "Capture/replay checkpoint inventory differs")
    check(audit["digest"](PRIOR) == PRIOR_SHA, "Previous signed report changed")
    prior = audit["read"](PRIOR)
    check(live["utc"](report["capture_cutoff_utc"]) > live["utc"](prior["snapshot_cutoff_utc"]),
          "Snapshot predates previous audit")
    prior_terminal = {r["center"]: r for r in prior["origin_production"]["rows"] if r["passed"] is not None}
    for center, old in prior_terminal.items():
        check(center in rows and rows[center]["passed"] is old["passed"]
              and rows[center]["receipt_sha256"] == old["receipt_sha256"], f"Original terminal changed: {center}")
        lane = int(center[2:]) % 2
        prefix = f"production/worker-{lane}/{center}/"
        for field in ("filename_sha256", "binary_sha256_rehashed_on_origin_and_held_outside_bundle"):
            current = report["text_sha256"] if field == "filename_sha256" else expected_bins
            check(all(current.get(name) == h for name, h in prior[field].items() if name.startswith(prefix)),
                  f"Original checkpoint witness changed: {center}")
    ledger = [
        rows.get(center, {"center": center, "layer": jobs[center]["layer"], "completed_stages": [],
                          "passed": None, "receipt_sha256": None, "numeric": None})
        for center in plan["centers"]
    ]
    categories = {"passed": [r["center"] for r in ledger if r["passed"] is True],
                  "failed": [r["center"] for r in ledger if r["passed"] is False],
                  "in_progress": [c for c, r in rows.items() if r["passed"] is None],
                  "not_started": sorted(set(plan["centers"]) - set(rows))}
    check({k: len(v) for k, v in categories.items()} == verified["counts"], "52-center denominator differs")
    terminal = len(categories["passed"]) + len(categories["failed"])
    result = {
        **identity(audit), "scope": "Independent replay of original gates from committed text evidence",
        "capture_sha256": audit["digest"](bundle / REPORT), "capture_cutoff_utc": report["capture_cutoff_utc"],
        "old_origin_report_sha256": PRIOR_SHA, "original_terminal_evidence_unchanged": sorted(prior_terminal),
        "new_terminal_centers": sorted((set(categories["passed"]) | set(categories["failed"])) - set(prior_terminal)),
        "counts": verified["counts"], "centers_by_status": categories, "ledger": ledger,
        "worker_activity_at_capture": report["worker_activity"],
        "stages_completed": dict(Counter(s for row in ledger for s in row["completed_stages"])),
        "direction_witnesses_available": 6 * sum("contraction" in row["completed_stages"] for row in ledger),
        "registered_direction_witnesses": 312, "registered_model_witnesses": 1248,
        "original_terminal_model_witnesses": 24 * terminal,
        "binary_pins_without_payloads": len(expected_bins),
        "complete_original_terminal_panel": terminal == len(ledger),
        "formal_supplemental_receipt_issued": False,
        "may_start_model_physical_retest": False,
    }
    live["save"](args.out, result)
    return {"counts": result["counts"], "capture_cutoff_utc": result["capture_cutoff_utc"],
            "new_terminal_centers": result["new_terminal_centers"],
            "complete_original_terminal_panel": result["complete_original_terminal_panel"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    capture = action.add_parser("collect")
    capture.add_argument("--production", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    replay = action.add_parser("replay")
    replay.add_argument("--bundle", type=Path, required=True)
    replay.add_argument("--pilot", type=Path, default=PILOT)
    replay.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps((collect if args.action == "collect" else recheck)(args), sort_keys=True))


if __name__ == "__main__":
    main()
