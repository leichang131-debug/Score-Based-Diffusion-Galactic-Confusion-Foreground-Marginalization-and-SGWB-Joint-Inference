#!/usr/bin/env python3
"""Verify append-only development A evidence against the published 15:07 snapshot."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import tarfile


PRIOR = Path("results/research/route-b/v194-step065a-joint-whitening-followup")
PRIOR_COMMIT = "7661ded4e16eb4d0423174f952abca40555aa730"
PRIOR_MANIFEST_SHA256 = "3648785daf1764d45778ce9df1623be558c717f0240572154ef1aca2bacc6e70"
PLAN = Path("configs/research/route-b/v193-step065a/formal-executor.json")
PLAN_SHA256 = "2c7586a99f361c690f2582f4288707fa0d0b361e5e4cdb608f2775e93bc0d54b"
PROTOCOL = Path("configs/research/route-b/v194-step065a-joint-whitening/protocol.json")
CAPTURE = "status-capture.json"
CATALOGS = ("text_sha256", "binary_sha256_from_checkpoint_catalogs")
JOURNALS = {
    f"production/{lane}/{journal}.jsonl"
    for lane in ("worker-0", "worker-1")
    for journal in ("timings", "invocations")
}
HOLD = {
    "original_sha256_gate_passed": False,
    "historical_source_forward_error_certified": False,
    "held_out_physical_confirmation_opened": False,
    "new_observation_draws": 0,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}
LIMITS = {
    "total_relative": 1e-10, "whitening_relative": 2e-11,
    "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or indirect input {path}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Repeated JSON key {key}")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=unique)


def fields(obj, expected, where):
    for key, value in expected.items():
        require(key in obj and type(obj[key]) is type(value) and obj[key] == value,
                f"Changed field {key}: {where}")


def from_archive(archive, name):
    matches = [m for m in archive.getmembers() if m.name == f"status/{name}"]
    require(len(matches) == 1 and matches[0].isfile(), f"Unexpected archive member {name}")
    with archive.extractfile(matches[0]) as data:
        return data.read()


def stamp(value):
    value = datetime.fromisoformat(value)
    require(value.utcoffset() is not None, "Snapshot time lacks a UTC offset")
    return value


def prefix(root, before, after, prior_archive):
    old_catalog = before["text_sha256"]
    counts = Counter()
    for field in CATALOGS:
        for name, sha in before[field].items():
            require(name in after[field], f"Previous checkpoint file missing: {name}")
            if field == "text_sha256" and name in JOURNALS:
                earlier = from_archive(prior_archive, name)
                latest = (root / name).read_bytes()
                require(sha256(earlier).hexdigest() == sha
                        and sha256(latest).hexdigest() == after[field][name]
                        and latest.startswith(earlier), f"Journal prefix diverged at {name}")
                counts["append_only_journals"] += 1
                continue
            require(after[field][name] == sha, f"Previous checkpoint hash changed: {name}")
            if field == "text_sha256":
                require(digest(root / name) == old_catalog[name], f"Text artifact changed: {name}")
            counts[field] += 1
    require(set(JOURNALS) <= set(old_catalog)
            and counts["append_only_journals"] == len(JOURNALS), "Previous journals were not complete")
    for center, original in before["checkpoint_inventory"].items():
        seen = after["checkpoint_inventory"].get(center)
        require(seen is not None, f"Previously observed center disappeared: {center}")
        stages = original["completed_stages"]
        require(seen["completed_stages"][:len(stages)] == stages,
                f"Committed stage prefix diverged: {center}")
        if original["receipt_sha256"] is not None:
            require(seen["receipt_sha256"] == original["receipt_sha256"],
                    f"Original terminal fingerprint changed: {center}")
            counts["terminal_receipts_unchanged"] += 1
    return dict(counts)


def original_and_current(root, before, after, joint, cap):
    roster = [f"a-{i:03d}" for i in range(52)]
    require([r["center"] for r in before["ledger"]] == roster
            and [r["center"] for r in after["ledger"]] == roster
            and set(joint["centers"]) == set(roster)
            and set(cap["checkpoint_inventory"]) <= set(roster), "The frozen roster has changed")
    statuses = {key: [] for key in ("passed", "failed", "in_progress", "not_started")}
    old_counts = {"passed": 0, "failed": 0}
    new_terminals = []
    for previous, current in zip(before["ledger"], after["ledger"], strict=True):
        center = current["center"]
        result = current["passed"]
        require(result is None or type(result) is bool, f"Malformed original status: {center}")
        inv = cap["checkpoint_inventory"].get(center)
        jrow = joint["centers"][center]
        fields(jrow, {"completed_stages": current["completed_stages"],
                      "original_pass": result, "terminal_sha256": current["receipt_sha256"],
                      "formal_supplemental_receipt_issued": False}, center)
        if inv is not None:
            fields(inv, {"completed_stages": current["completed_stages"],
                         "receipt_sha256": current["receipt_sha256"]}, center)
        else:
            require(not current["completed_stages"] and result is None
                    and current["receipt_sha256"] is None, f"Unstaged center has evidence: {center}")
        if previous["passed"] is not None:
            fields(current, {"passed": previous["passed"],
                             "receipt_sha256": previous["receipt_sha256"]}, center)
        if result is not None:
            path = root / f"production/worker-{int(center[2:]) % 2}" / center / "receipt.json"
            require(digest(path) == current["receipt_sha256"], f"Wrong terminal file: {center}")
            fields(load(path.read_bytes()), {"center": center, "passed": result, **HOLD}, path)
            statuses["passed" if result else "failed"].append(center)
            if previous["passed"] is None:
                new_terminals.append(center)
        else:
            require(current["receipt_sha256"] is None, f"Unresolved center has a receipt: {center}")
            statuses["in_progress" if inv is not None else "not_started"].append(center)
        old = previous["passed"]
        if old is not None:
            old_counts["passed" if old else "failed"] += 1
    fields(after, {"counts": {key: len(ids) for key, ids in statuses.items()}}, "snapshot status")
    fields(joint, {"counts": after["counts"]}, "joint replay")
    require(set(after["centers_by_status"]) == set(statuses)
            and all(sorted(after["centers_by_status"][key]) == ids for key, ids in statuses.items()),
            "Published center categories contradict their roster")
    require({key: before["counts"][key] for key in ("passed", "failed")} == old_counts,
            "Previous terminal counts contradict their roster")
    return new_terminals


def verify_origin(path, root, cap, requested, cap_sha):
    payload = load(path.read_bytes())
    fields(payload, {"schema": "tdcii-v194-step065a-origin-stage-rehash-v1",
                     "snapshot_capture_sha256": cap_sha}, path)
    require(requested <= set(payload["centers"]), "Origin receipt omits a requested center")
    result = {}
    for center, stages in payload["centers"].items():
        require(center in cap["checkpoint_inventory"] and stages, f"Unknown or empty rehash: {center}")
        inv = cap["checkpoint_inventory"][center]
        require(set(stages) == set(inv["completed_stages"]), f"Incomplete origin stages: {center}")
        base = Path(f"production/worker-{int(center[2:]) % 2}") / center
        rows = {}
        for stage, observed in stages.items():
            rel = base / stage / "checkpoint.json"
            checkpoint = root / rel
            h = digest(checkpoint)
            require(h == cap["text_sha256"][rel.as_posix()], f"Checkpoint differs: {rel}")
            recorded = load(checkpoint.read_bytes())
            fields(recorded, {"center": center, "stage": stage, **HOLD}, checkpoint)
            files = recorded["artifacts_sha256"]
            fields(observed, {"checkpoint_sha256": h, "files_sha256": files}, checkpoint)
            kinds = Counter()
            for name, sha in files.items():
                rel = (base / stage / name).as_posix()
                cat = [key for key in CATALOGS if rel in cap[key]]
                require(len(cat) == 1 and cap[cat[0]][rel] == sha
                        and re.fullmatch(r"[a-f0-9]{64}", sha), f"Unbound artifact: {rel}")
                kinds["binary_files" if cat[0] == CATALOGS[1] else "text_files"] += 1
            rows[stage] = {"checkpoint_sha256": h, "artifact_count": len(files),
                           "binary_files": kinds["binary_files"], "text_files": kinds["text_files"]}
        result[center] = rows
    return {"origin_receipt_sha256": digest(path), "centers": result}


def run(args):
    previous_manifest = PRIOR / "verification.json"
    require(digest(previous_manifest) == PRIOR_MANIFEST_SHA256, "Previous publication manifest changed")
    manifest = load(previous_manifest.read_bytes())
    paths = [PRIOR / "status.tar.gz", PRIOR / "latest-status.json",
             PRIOR / "latest-joint.json", PROTOCOL]
    for path in paths:
        require(digest(path) == manifest["files_sha256"][str(path)], f"Changed publication input: {path}")
    require(digest(PLAN) == PLAN_SHA256, "Frozen production plan changed")
    prior_archive, prior_status, prior_joint = paths[:3]
    before = load(prior_status.read_bytes())
    before_joint = load(prior_joint.read_bytes())
    after = load(args.status.read_bytes())
    joint = load(args.joint.read_bytes())
    cap_path = args.bundle / CAPTURE
    cap = load(cap_path.read_bytes())
    cap_sha = digest(cap_path)
    require(stamp(cap["capture_cutoff_utc"]) > stamp(manifest["capture_utc"]),
            "Snapshot did not advance beyond the previous publication")
    capture_common = {"executor_plan_sha256": PLAN_SHA256,
                      "binary_bytes_rehashed_in_this_capture": False, **HOLD}
    fields(cap, capture_common, cap_path)
    fields(after, {**capture_common, "capture_sha256": cap_sha,
                   "capture_cutoff_utc": cap["capture_cutoff_utc"],
                   "formal_supplemental_receipt_issued": False,
                   "may_start_model_physical_retest": False}, args.status)
    fields(joint, {"independent_status_sha256": digest(args.status),
                   "snapshot_capture_sha256": cap_sha,
                   "snapshot_cutoff_utc": cap["capture_cutoff_utc"],
                   "thresholds": LIMITS, "retained_holds": HOLD,
                   "protocol_sha256": digest(PROTOCOL),
                   "expected": {"centers": 52, "directions": 312, "model_intervals": 1248},
                   "formal_handoff_ready": False, "formal_supplemental_receipt_issued": False,
                   "may_start_model_physical_retest": False}, args.joint)
    with tarfile.open(prior_archive) as archive:
        earlier_bytes = from_archive(archive, CAPTURE)
        require(sha256(earlier_bytes).hexdigest() == before["capture_sha256"]
                == before_joint["snapshot_capture_sha256"], "Previous snapshot and receipt disconnect")
        earlier = load(earlier_bytes)
        fields(earlier, {"capture_cutoff_utc": manifest["capture_utc"], **capture_common}, prior_archive)
        proof = prefix(args.bundle, earlier, cap, archive)
    terminals = original_and_current(args.bundle, before, after, joint, cap)
    coverage = joint["coverage"]
    directions, intervals = coverage["directions_available"], coverage["terminal_model_intervals_available"]
    require(directions == after["direction_witnesses_available"]
            == sum(len(c.get("directions", {})) for c in joint["centers"].values())
            and intervals == after["original_terminal_model_witnesses"]
            == 24 * (after["counts"].get("passed", 0) + after["counts"].get("failed", 0))
            and 0 <= coverage["joint_directions_in_budget"] <= directions <= 312
            and 0 <= coverage["terminal_model_intervals_in_budget"] <= intervals <= 1248,
            "Inconsistent registered coverage")
    require(directions >= before["direction_witnesses_available"]
            and intervals >= before["original_terminal_model_witnesses"], "Previously reviewed coverage decreased")
    required_origin = set(args.require_origin)
    require(args.origin_rehash is not None or not required_origin, "Required origin receipt is absent")
    return {
        "schema": "tdcii-v194-step065a-published-prefix-proof-v1",
        "previous_commit": PRIOR_COMMIT, "previous_capture_utc": before["capture_cutoff_utc"],
        "previous_manifest_sha256": PRIOR_MANIFEST_SHA256,
        "capture_cutoff_utc": cap["capture_cutoff_utc"], "capture_sha256": cap_sha,
        "latest_independent_status_sha256": digest(args.status),
        "latest_joint_sha256": digest(args.joint), "unchanged_prefix": proof,
        "new_original_terminal_centers": terminals, "original_counts": after["counts"],
        "original_failed_centers": after["centers_by_status"]["failed"],
        "coverage": coverage, "pending_directions": 312 - directions, "pending_model_intervals": 1248 - intervals,
        "targeted_origin_rehash": verify_origin(args.origin_rehash, args.bundle, cap, required_origin, cap_sha)
            if args.origin_rehash is not None else None,
        "formal_handoff_ready": False, "formal_supplemental_receipt_issued": False,
        "all_registered_endpoint_witnesses_present": directions == 312 and intervals == 1248,
        "retained_holds": HOLD,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "status", "joint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--origin-rehash", type=Path)
    parser.add_argument("--require-origin", action="append", default=[])
    args = parser.parse_args()
    result = run(args)
    with args.out.open("x") as stream:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print(json.dumps({"unchanged_prefix": result["unchanged_prefix"],
                      "counts": result["original_counts"],
                      "pending_directions": result["pending_directions"],
                      "pending_model_intervals": result["pending_model_intervals"]}, sort_keys=True))


if __name__ == "__main__":
    main()
