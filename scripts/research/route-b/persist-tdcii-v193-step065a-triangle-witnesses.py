#!/usr/bin/env python3
"""Verify repeat-run Triangle witnesses and keep exact archive matches locally."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

ARCHIVE = Path("results/research/route-b/v193-step063/source-bank.json")
CONTROL_FILES = tuple(f"batch-{ordinal:04d}.npz" for ordinal in (8, 20, 49, 53, 267, 400))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay_records(path, protocol, archive_sha):
    record = read(path)
    require(record["schema"] == "tdcii-v193-065a-triangle-matched-replay-v1"
            and record["protocol_sha256"] == protocol
            and record["original_source_manifest_sha256"] == archive_sha
            and not record["original_sha256_gate_passed"]
            and not record["held_out_physical_confirmation_opened"]
            and not record["formal_52_started"] and record["new_observation_draws"] == 0
            and record["sealed_streams"] == ["development_b", "confirmation_a", "confirmation_b"]
            and record["legacy_sampling"] == {"LC5.9_formal_paused": True,
                                               "P6.6.6_original_paused": True},
            f"Mismatched registered replay receipt {path}")
    compare = {}
    for band in record["bands"]:
        compare.update({Path(x["file"]).name: x for x in band["batch_rows"]})
    require(len(compare) == 401 and all(k in compare for k in CONTROL_FILES),
            f"Incomplete replay receipt {path}")
    return compare, record


def persist(args):
    protocol, archive_sha = digest(args.registration), digest(ARCHIVE)
    a, old = replay_records(args.first, protocol, archive_sha)
    b, fresh = replay_records(args.second, protocol, archive_sha)
    require(set(a) == set(b), "Restaged coefficient roster changed")
    inventory = dict((Path(q["file"]).name, q["sha256"]) for q in read(ARCHIVE)["coefficient_files"])
    picks = set(CONTROL_FILES)
    for name, row in a.items():
        other = b[name]
        require(inventory[name] == row["archive_original_sha256"] == other["archive_original_sha256"]
                and row["source_count"] == other["source_count"]
                and row["archive_original_available"] == other["archive_original_available"],
                f"Archive provenance changed {name}")
        if not row["archive_original_available"] and (
                row["triangle_sha256_matches_archive"] or other["triangle_sha256_matches_archive"]):
            picks.add(name)
    reports = []
    if args.local_dir is not None:
        args.local_dir.mkdir(parents=True, exist_ok=False)
    for name in sorted(picks):
        one, two = a[name], b[name]
        wanted = inventory[name]
        first, second = args.first_payloads / name, args.second_payloads / name
        if name in CONTROL_FILES:
            require(one["archive_original_available"], "Retained control missing")
        found = []
        for role, row, path in (("first", one, first), ("second", two, second)):
            present = path.is_file()
            match = row["triangle_payload_sha256"] == wanted
            require(row["triangle_sha256_matches_archive"] == match,
                    f"Invalid archive bit match {role}/{name}")
            require(present == (name in CONTROL_FILES or match),
                    f"Triangle payload write scope different for {role}/{name}")
            if present:
                require(digest(path) == row["triangle_payload_sha256"],
                        f"Triangle payload fingerprint failed {role}/{name}")
            persisted = present and match and args.local_dir is not None
            if persisted:
                folder = args.local_dir / role
                folder.mkdir(exist_ok=True)
                dest = folder / name
                require(not dest.exists(), f"Refuse to overwrite local witness {dest}")
                copyfile(path, dest)
                require(digest(dest) == wanted, f"Persistent diagnostic SHA mismatch {dest}")
            found.append({"run": role, "triangle_payload_sha256": row["triangle_payload_sha256"],
                          "archive_sha_matches": match, "rehashed_witness": present,
                          "persisted_matched_archive_witness": persisted,
                          "payload_bytes": path.stat().st_size if present else None})
        reports.append({"file": name, "is_frozen_matched_control": name in CONTROL_FILES,
                        "original_payload_available_before_replay": one["archive_original_available"],
                        "original_archive_payload_sha256": wanted, "source_count": one["source_count"],
                        "matched_archive_both_runs": all(p["archive_sha_matches"] for p in found),
                        "runs": found})
    metadata = {
        "schema": "tdcii-v193-065a-triangle-persistent-witness-v1",
        "execution_registration_sha256": protocol, "archive_manifest_sha256": archive_sha,
        "first_replay_sha256": digest(args.first), "second_replay_sha256": digest(args.second),
        "batches": reports,
        "triangle_payload_sha_exact_repeats": sum(a[k]["triangle_payload_sha256"] == b[k]["triangle_payload_sha256"]
                                                  for k in a),
        "first_replay_seconds": old["runtime_seconds"], "second_replay_seconds": fresh["runtime_seconds"],
        "controls_matching_both_runs": sum(r["is_frozen_matched_control"] and r["matched_archive_both_runs"]
                                            for r in reports),
        "formerly_missing_matching_both_runs": sum(not r["is_frozen_matched_control"]
                                                     and r["matched_archive_both_runs"] for r in reports),
        "ever_matched_missing": sum(not r["original_payload_available_before_replay"] for r in reports),
        "matched_files_durable_writes": sum(x["persisted_matched_archive_witness"]
                                             for r in reports for x in r["runs"]),
        "no_witness_promoted_to_source_bank": True, "original_sha256_gate_passed": False,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "formal_52_started": False, "sealed_streams": fresh["sealed_streams"],
        "legacy_sampling": fresh["legacy_sampling"],
    }
    write(args.out, metadata)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "first", "second", "first-payloads", "second-payloads", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--local-dir", type=Path)
    persist(cli.parse_args())


if __name__ == "__main__":
    main()
