#!/usr/bin/env python3
"""Verify the locally recovered chart files against the enrolled archive."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.registration.read_bytes()
    from hashlib import sha256
    reg_sha256 = sha256(raw).hexdigest()
    if reg_sha256 != "98ed2fe401a1f267a948cc4d8fff0301aae36abd0649f52de73dd893b1c1e9e0":
        raise ValueError("Changed original-host matrix registration")
    registration = json.loads(raw)
    records = {}
    for center, pins in registration["matrix_pins"].items():
        rel = Path("worker-0")/center/"chart"
        for name, expected in pins.items():
            p = args.production/rel/name
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"Missing or indirect recovery file: {rel/name}")
            with p.open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"Recovery SHA-256 mismatch: {rel/name}")
            records[(rel/name).as_posix()] = {"sha256":actual,"bytes":p.stat().st_size}
    with args.out.open("x") as stream:
        json.dump({"schema":"tdcii-v194-step065a-local-recovered-matrices-v1",
                   "registration_sha256":reg_sha256,
                   "matched_raw_matrix_and_receipt_files":len(records),
                   "matched_total_bytes":sum(row["bytes"] for row in records.values()),
                   "files":records},stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
