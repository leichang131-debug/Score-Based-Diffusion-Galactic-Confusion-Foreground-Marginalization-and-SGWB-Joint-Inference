#!/usr/bin/env python3
"""Authenticate, materialize and verify backup copies of the frozen development bank."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory

ARCHIVE = Path("results/research/route-b/v193-step063/source-bank.json")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, content):
    with path.open("x") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def path_key(name):
    path = Path(name)
    check(not path.is_absolute() and path.parts and all(x != ".." for x in path.parts),
          f"Unsafe manifest path {name}")
    return path


def verify(origin, target, expected, *, copy):
    check(origin.is_file() and digest(origin) == expected, f"Missing or changed source artifact {origin.name}")
    check(not target.is_symlink(), f"Backup uses a symbolic link {target.name}")
    if target.exists():
        check(target.is_file() and digest(target) == expected, f"Invalid existing backup {target.name}")
        return "verified_existing"
    check(copy, f"Missing backup {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=".copy-", delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            with origin.open("rb") as stream:
                shutil.copyfileobj(stream, temp, length=1024 * 1024)
            temp.flush()
            os.fsync(temp.fileno())
            check(digest(temporary_path) == expected, f"Copy fingerprint differs for {target.name}")
            os.link(temporary_path, target)
        finally:
            temporary_path.unlink()
    return "materialized"


def self_test():
    with TemporaryDirectory() as root:
        place = Path(root)
        source, target = place / "input", place / "output"
        source.write_bytes(b"registered bytes")
        signature = digest(source)
        check(verify(source, target, signature, copy=True) == "materialized", "Initial copy failed")
        check(verify(source, target, signature, copy=True) == "verified_existing", "Resumption failed")
        failures = []
        for kind, argument, action in (
            ("missing", place/"missing", lambda p: verify(p, target, signature, copy=True)),
            ("wrong_sha256", source, lambda p: verify(p, target, "0"*64, copy=True)),
            ("unsafe_path", "../escape", path_key),
            ("modified_checkpoint", source, lambda p: verify(p, target, signature, copy=True)),
        ):
            if kind == "modified_checkpoint":
                target.write_bytes(b"tampered")
            try:
                action(argument)
            except ValueError:
                failures.append(kind)
        check(len(failures) == 4, "Backup accepted a bad input")
    return {"passed": True, "rejected": failures, "identical_resume": True}


def run(plan_path, bank, primary, backup, copy):
    plan = read(plan_path)
    check(plan["schema"] == "tdcii-v193-step065a-development-reference-v1"
          and not plan["formal_52_started"] and plan["new_observation_draws"] == 0
          and not plan["held_out_physical_confirmation_opened"], "Development scope changed")
    check(all(digest(Path(path)) == sha for path, sha in plan["pinned_predecessors"].items()),
          "Pinned historical evidence changed")
    check(len({x.resolve() for x in (bank, primary, backup)}) == 3
          and not primary.is_symlink() and not backup.is_symlink(), "Backup must use separate real paths")
    manifest = read(bank / "source-bank.json")
    fine = read(bank / "fine/receipt.json")
    old = read(ARCHIVE)
    assembly = read(bank / "assembly-receipt.json")
    check(
        assembly["bank_manifest_sha256"] == fine["bank_manifest_sha256"] == plan["bank_manifest_sha256"]
        and manifest["source_count"] == plan["denominators"]["sources"]
        and manifest["matrix_dimension"] == plan["denominators"]["dimensions"]
        and manifest["frequency_bins"] == list(range(87, 482))
        and manifest["source_ids_sha256"] == old["source_ids_sha256"]
        and manifest["phase_epoch_tcb_s"] == 0
        and len(manifest["coefficient_files"]) == 720 and len(manifest["moments"]) == len(fine["bands"]) == 7,
        "Wrong roster, frequencies or matrix dimensions",
    )
    identity = {r["file"]: r["sha256"] for r in [*old["coefficient_files"], *old["moments"]]}
    records = [
        ("bank_manifest", "source-bank.json", plan["bank_manifest_sha256"]),
        ("assembly_receipt", "assembly-receipt.json", plan["assembly_receipt_sha256"]),
        ("fine_gram_receipt", "fine/receipt.json", plan["fine_receipt_sha256"]),
        ("source_ids", manifest["source_ids_file"]["file"], manifest["source_ids_file"]["sha256"]),
    ]
    for key, label in (("coefficient_files", "coefficient"), ("moments", "covariance")):
        records.extend((label, row["file"], row["sha256"]) for row in manifest[key])
    for i, row in enumerate(fine["bands"]):
        check(row["band"] == i, "Invalid fine band order")
        records.append(("fine_gram", f"fine/band-{i:02d}.npy", row["bundle_sha256"]))
    check(len(records) == len({name for _, name, _ in records}), "Duplicate version manifest path")
    accepted = []
    for label, name, sha in records:
        relative = path_key(name)
        for location in (primary, backup):
            check(all(not parent.is_symlink() for parent in (location, (location/relative).parent)),
                  "Unsafe custody directory")
            verify(bank/relative, location/relative, sha, copy=copy)
        accepted.append({"kind": label, "file": name, "sha256": sha,
                         "bytes": (backup/relative).stat().st_size,
                         "matches_historical": sha == identity[name] if name in identity else None})
    check(sum(row["matches_historical"] is True and row["kind"] == "coefficient" for row in accepted) == 613
          and sum(row["matches_historical"] is True and row["kind"] == "covariance" for row in accepted) == 3,
          "Historical retention changed")
    return {
        "schema": "tdcii-v193-step065a-development-reference-custody-v1",
        "protocol_sha256": digest(plan_path),
        "implementation_sha256": digest(Path(__file__)),
        "bank_manifest_sha256": plan["bank_manifest_sha256"],
        "primary_and_backup_verified": True, "files": len(accepted),
        "bytes_per_copy": sum(row["bytes"] for row in accepted),
        "coefficient_batches": 720, "covariance_bands": 7, "fine_gram_bands": 7,
        "artifacts": accepted, "passed": True, "verification_known_answer": self_test(),
        **{key: plan[key] for key in (
            "original_sha256_gate_passed", "historical_source_forward_error_certified", "formal_52_started",
            "held_out_physical_confirmation_opened", "new_observation_draws", "sealed_streams", "legacy_sampling")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "source", "primary", "backup", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    write(args.out, run(args.protocol, args.source, args.primary, args.backup, not args.verify_only))


if __name__ == "__main__":
    main()
