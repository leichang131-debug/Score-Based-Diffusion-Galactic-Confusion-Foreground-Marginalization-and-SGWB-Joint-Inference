#!/usr/bin/env python3
"""Measure hypothetical weak-power change of the durable matched witnesses."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np

THRESHOLD = Fraction(1, 10**10)
DECODE = Path("scripts/research/route-b/verify-tdcii-v193-step065a-weak-coordinate-exact.py")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dyadic(pair):
    return Fraction(int(pair[0], 16)) * Fraction(2) ** pair[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def payload(path, fingerprint):
    require(digest(path) == fingerprint, f"Payload fingerprint changed {path}")
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("source_ids", "source_rows", "columns", "cosine", "sine")}


def compute_power(co, col, unit_decoder):
    a, b = [np.ascontiguousarray(co[k][:, col]).view(np.uint64) for k in ("cosine", "sine")]
    return Fraction(sum(unit_decoder(x, y) for x, y in zip(a, b, strict=True)), 1 << 2149)


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def characterize(args):
    witness = read(args.witness_receipt)
    first = read(args.first)
    prior = read(args.registration)
    require(witness["first_replay_sha256"] == digest(args.first)
            and witness["execution_registration_sha256"] == first["protocol_sha256"]
            == digest(args.registration)
            and witness["no_witness_promoted_to_source_bank"]
            and not witness["original_sha256_gate_passed"]
            and not witness["held_out_physical_confirmation_opened"],
            "Persistent witness custody mismatch")
    originals = {x["file"]: x for x in witness["batches"] if not x["original_payload_available_before_replay"]}
    require(len(originals) == witness["ever_matched_missing"], "Persistent missing denominator changed")
    decoder = runpy.run_path(str(DECODE))
    decoder["verify_bit_decoder"]()
    band1 = next(b for b in first["bands"] if b["band"] == 1)
    coords = {r["packed_coordinate"]: r for r in band1["weak_rows"]}
    require(len(coords) == 108, "Missing frozen band 01 weak coordinates")
    shifts = {s: dict.fromkeys(coords, Fraction(0)) for s in "ab"}
    for side in "ab":
        base = args.bank / f"path-{side}"
        manifest = base / "source-bank.json"
        require(digest(manifest) == prior["spatial_banks"][side], "Changed spatial bank source")
        by_name = {Path(r["file"]).name: r for r in read(manifest)["coefficient_files"]}
        for name, item in originals.items():
            info = by_name[name]
            require(info["band_index"] == 1 and info["count"] == item["source_count"]
                    and info["sha256"] != item["original_archive_payload_sha256"],
                    "Band, count, or fixed parent changed")
            matched = next(x["run"] for x in item["runs"] if x["persisted_matched_archive_witness"])
            original = payload(args.local_dir / matched / name, item["original_archive_payload_sha256"])
            current = payload(base / info["file"], info["sha256"])
            require(all(np.array_equal(original[k], current[k]) for k in ("source_ids", "source_rows", "columns")),
                    "Changed rows or coordinates in matched witness")
            for i, col in enumerate(current["columns"]):
                if int(col) in coords:
                    a = compute_power(original, i, decoder["variance_units"])
                    b = compute_power(current, i, decoder["variance_units"])
                    shifts[side][int(col)] += a - b
    out = {}
    for side in "ab":
        rows = []
        for i, x in coords.items():
            d = x["decomposition"]
            ref = dyadic(d["historical_forward"])
            old = (dyadic(d["original_retained"]) + dyadic(d[f"spatial_missing_{side}"]) - ref)/ref
            effect = shifts[side][i]/ref
            after = old + effect
            rows.append({"packed_coordinate": i, "original_relative_discrepancy": float(old),
                         "witness_substitution_shift": float(effect),
                         "hypothetical_relative_discrepancy": float(after),
                         "original_failed": abs(old) > THRESHOLD, "hypothetical_failed": abs(after) > THRESHOLD})
        out[side] = {"registered_coordinates": len(rows), "original_failures": sum(r["original_failed"] for r in rows),
                     "hypothetical_failures": sum(r["hypothetical_failed"] for r in rows),
                     "hypothetical_max_absolute_relative": max(abs(r["hypothetical_relative_discrepancy"]) for r in rows),
                     "max_absolute_witness_power_shift": max(abs(r["witness_substitution_shift"]) for r in rows),
                     "maximum_shift_changed_coordinate_count": sum(shifts[side][i] != 0 for i in coords),
                     "rows": rows}
    result = {"schema": "tdcii-v193-065a-triangle-witness-substitution-diagnostic-v1",
              "witness_receipt_sha256": digest(args.witness_receipt), "frozen_registration_sha256": digest(args.registration),
              "first_replay_sha256": digest(args.first), "matched_missing_witness_count": len(originals),
              "matched_missing_witness_source_count": sum(i["source_count"] for i in originals.values()),
              "band01": out, "band00_replacements": 0,
              "total_relative_gate": float(THRESHOLD), "original_sha256_gate_passed": False,
              "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
              "formal_52_started": False, "sealed_streams": witness["sealed_streams"],
              "legacy_sampling": witness["legacy_sampling"]}
    write(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("witness-receipt", "first", "registration", "bank", "local-dir", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    characterize(parser.parse_args())


if __name__ == "__main__":
    main()
