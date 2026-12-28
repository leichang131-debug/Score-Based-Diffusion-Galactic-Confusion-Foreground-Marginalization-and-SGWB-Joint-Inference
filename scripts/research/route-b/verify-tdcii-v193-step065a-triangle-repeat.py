#!/usr/bin/env python3
"""Cross-check two producer runs and all durable historical SHA witnesses."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

ARCHIVE = Path("results/research/route-b/v193-step063/source-bank.json")
ORIGINAL_REJECTION = Path("results/research/route-b/v193-step065a-numerical-repair/input-rejection.json")
FLAGS = {
    "formal_52_started": False,
    "new_observation_draws": 0,
    "original_sha256_gate_passed": False,
    "held_out_physical_confirmation_opened": False,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}
CONTROL = {f"batch-{idx:04d}.npz" for idx in (8, 20, 49, 53, 267, 400)}


def require(flag, message):
    if not flag:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def run(args):
    archive = read(ARCHIVE)
    roster = {Path(item["file"]).name: item for item in archive["coefficient_files"] if item["band_index"] in (0, 1)}
    require(len(roster) == 401, "Changed archive roster")
    receipts = {run: read(path) for run, path in (("first", args.first), ("second", args.second))}
    registry = read(args.durable)
    require(registry["schema"] == "tdcii-v193-065a-triangle-persistent-witness-v1"
            and registry["archive_manifest_sha256"] == sha(ARCHIVE)
            and registry["no_witness_promoted_to_source_bank"]
            and all(registry[key] == value for key, value in FLAGS.items()),
            "Invalid durable witness registry")
    payloads = {}
    matched_missing = {}
    same_bytes = set()
    for role, receipt in receipts.items():
        path = getattr(args, role)
        binding = getattr(args, f"{role}_independent")
        independent = read(binding)
        replay = independent["fresh_triangle_replay"]
        require(sha(path) == registry[f"{role}_replay_sha256"] == replay["triangle_receipt_sha256"]
                and receipt["protocol_sha256"] == registry["execution_registration_sha256"] == replay["triangle_registration_sha256"]
                and receipt["runtime_seconds"] == registry[f"{role}_replay_seconds"]
                and all(receipt[key] == value for key, value in FLAGS.items()),
                "Fresh receipt or prior independent audit changed")
        records = [entry for b in receipt["bands"] for entry in b["batch_rows"]]
        entries = {Path(entry["file"]).name: entry for entry in records}
        require(len(entries) == len(records) == len(roster) and set(entries) == set(roster),
                "Fresh batch roster changed")
        for name, row in entries.items():
            bound = roster[name]
            require(row["source_count"] == bound["count"] and row["archive_original_sha256"] == bound["sha256"]
                    and row["triangle_sha256_matches_archive"] == (row["triangle_payload_sha256"] == bound["sha256"]),
                    f"Fresh archive lineage changed: {name}")
        payloads[role] = entries
        observed = {name for name, row in entries.items()
                    if not row["archive_original_available"] and row["triangle_sha256_matches_archive"]}
        require(observed == {Path(item["file"]).name for item in replay["all_matching_missing_payloads_verified"]},
                "Unexpected match set relative to independent weak-coordinate check")
        matched_missing[role] = observed
    for name in roster:
        first = payloads["first"][name]
        second = payloads["second"][name]
        require(first["archive_original_available"] == second["archive_original_available"],
                "Archive availability differs between replays")
        if first["triangle_payload_sha256"] == second["triangle_payload_sha256"]:
            same_bytes.add(name)
    union = matched_missing["first"] | matched_missing["second"]
    intersection = matched_missing["first"] & matched_missing["second"]
    require(CONTROL <= same_bytes and len(same_bytes) == registry["triangle_payload_sha_exact_repeats"]
            and len(union) == registry["ever_matched_missing"]
            and len(intersection) == registry["formerly_missing_matching_both_runs"], "Changed repeat census")

    registered = {row["file"]: row for row in registry["batches"]}
    require(len(registered) == len(registry["batches"]) and set(registered) == CONTROL | union,
            "Durable witness roster differs")
    witnessed = {}
    for role, entries in payloads.items():
        active = set()
        for name, constraint in registered.items():
            original = entries[name]
            require(constraint["source_count"] == roster[name]["count"]
                    and constraint["original_archive_payload_sha256"] == roster[name]["sha256"]
                    and constraint["is_frozen_matched_control"] == (name in CONTROL)
                    and constraint["original_payload_available_before_replay"] == original["archive_original_available"]
                    and constraint["matched_archive_both_runs"] == (name in CONTROL | intersection),
                    "Durable witness identity was changed")
            write, = [row for row in constraint["runs"] if row["run"] == role]
            matching = name in CONTROL | matched_missing[role]
            stored = args.durable_dir / role / name
            require(write["triangle_payload_sha256"] == original["triangle_payload_sha256"]
                    and write["archive_sha_matches"] == matching
                    and write["persisted_matched_archive_witness"] == matching
                    and stored.is_file() == matching, "Durable witness execution or file state changed")
            if matching:
                require(write["rehashed_witness"] and stored.stat().st_size == write["payload_bytes"]
                        and sha(stored) == roster[name]["sha256"], "Durable duplicate SHA changed")
                active.add(name)
        require({file.name for file in (args.durable_dir / role).glob("*.npz")} == active,
                "Unexpected file in persistent witness directory")
        witnessed[role] = sorted(active)
    count = sum(map(len, witnessed.values()))
    require(count == registry["matched_files_durable_writes"] and registry["controls_matching_both_runs"] == len(CONTROL),
            "Persistent witness census changed")
    return {
        "schema": "tdcii-v193-step065a-triangle-repeat-independent-control-v1",
        "runner_sha256": sha(Path(__file__)),
        "durable_witness_receipt_sha256": sha(args.durable),
        "independent_first_control_receipt_sha256": sha(args.first_independent),
        "independent_second_control_receipt_sha256": sha(args.second_independent),
        "original_rejection_sha256": sha(ORIGINAL_REJECTION),
        "same_bytes_both_triangle_renders": len(same_bytes),
        "matched_control_count_both_runs": len(CONTROL),
        "matched_missing_by_run": {key: sorted(items) for key, items in matched_missing.items()},
        "matched_missing_union": sorted(union),
        "matched_missing_intersection": sorted(intersection),
        "verified_durable_files_by_run": witnessed,
        "verified_durable_file_count": count,
        "whole_historical_coefficient_stream_matches": {
            role: {band["band"]: band["historical_stream_hash_matches"] for band in report["bands"]}
            for role, report in receipts.items()
        },
        "diagnostic_only": True,
        "no_witness_promoted_to_source_bank": True,
        **FLAGS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "first-independent", "second-independent", "durable", "durable-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
