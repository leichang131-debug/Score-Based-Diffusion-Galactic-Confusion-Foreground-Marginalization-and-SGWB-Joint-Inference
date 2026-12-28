#!/usr/bin/env python3
"""Check reconstructed compensated Gram enclosures with independent dyadic dots."""

import argparse
from fractions import Fraction
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

IMPLEMENTATION = Path("scripts/research/route-b/verify-tdcii-v193-step065a-fine-gram-cells.py")
CELLS = runpy.run_path(str(IMPLEMENTATION))
digest, read, write, require, derive_cells = (CELLS[k] for k in
                                             ("digest", "read", "write", "require", "derive_cells"))
bounds = ("diagonal", "strict_upper")


def registration(args):
    source = args.bank / "source-bank.json"
    fine = args.bank / "fine/receipt.json"
    manifest, fine_receipt = read(source), read(fine)
    require(digest(source) == fine_receipt["bank_manifest_sha256"]
            and len(manifest["coefficient_files"]) == 720 and manifest["source_count"] == 218547,
            "Wrong newly assembled bank or fine Gram")
    return {
        "schema": "tdcii-v193-step065a-forward-fine-gram-cells-registration-v1",
        "bank_manifest_sha256": digest(source), "fine_gram_sha256": digest(fine),
        "selector_sha256": digest(IMPLEMENTATION), "runner_sha256": digest(Path(__file__)),
        "protocol_sha256": fine_receipt["protocol_sha256"], "label": fine_receipt["label"],
        "weak_coordinate_roster_sha256": digest(CELLS["WEAK"]),
        "cells": derive_cells(args.bank, manifest),
        **{name: fine_receipt[name] for name in ("sealed_streams", "legacy_sampling",
            "original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
            "held_out_physical_confirmation_opened")},
    }


def check(args, frozen):
    start = perf_counter()
    manifest = read(args.bank / "source-bank.json")
    fine = read(args.bank / "fine/receipt.json")
    roster_spec = manifest["source_ids_file"]
    roster_path = args.bank / roster_spec["file"]
    require(digest(roster_path) == roster_spec["sha256"], "Historical source roster SHA changed")
    roster = np.load(roster_path, allow_pickle=False)
    seen = np.zeros(len(roster), dtype=bool)
    bands = []
    for target, bundle in zip(frozen["cells"], fine["bands"], strict=True):
        band = target["band"]
        bundle_file = args.bank / f"fine/band-{band:02d}.npy"
        require(digest(bundle_file) == bundle["bundle_sha256"], "Compensated Gram bytes changed")
        high, low, rad = np.load(bundle_file, mmap_mode="r", allow_pickle=False)
        sums = dict.fromkeys((tuple(pair) for family in bounds for pair in target[family]), (0, 0))
        counted = 0
        for batch in manifest["coefficient_files"]:
            if batch["band_index"] != band:
                continue
            path = args.bank / batch["file"]
            require(digest(path) == batch["sha256"], "Source coefficient bytes changed")
            with np.load(path, allow_pickle=False) as payload:
                rows, ids = payload["source_rows"], payload["source_ids"]
                require(len(rows) == len(ids) == batch["count"] and len(np.unique(rows)) == len(ids)
                        and not seen[rows].any() and np.array_equal(roster[rows], ids),
                        "Wrong IDs for independent Gram calculation")
                seen[rows] = True
                counted += len(rows)
                address = {int(col): index for index, col in enumerate(payload["columns"])}
                needed = [pair for pair in sums if all(i in address for i in pair)]
                if not needed:
                    continue
                requested = sorted({i for pair in needed for i in pair})
                columns = [address[col] for col in requested]
                values = [payload[name][:, columns] for name in ("cosine", "sine")]
                mantissa, exponent = CELLS["digits"](np.concatenate(values, axis=0))
            address = {col: i for i, col in enumerate(requested)}
            for i, j in needed:
                dot = CELLS["shifted_dot"](mantissa, exponent, address[i], address[j])
                sums[i, j] = CELLS["add"](sums[i, j], dot)
        require(counted == bundle["sources"], "Missing source rows in independent Gram calculation")
        cells = []
        for (i, j), exact in sums.items():
            reference = CELLS["rational"](exact)
            first, second, radius = (Fraction(float(part[i, j])) for part in (high, low, rad))
            error = abs(reference - first - second)
            require(error <= radius, f"Compensated enclosure failed for band {band:02d} cell {(i,j)}")
            cells.append({"row": i, "column": j, "exact": [hex(exact[0]), exact[1]],
                          "absolute_center_error": float(error), "enclosure_radius": float(radius)})
        bands.append({"band": band, "sources": counted, "cells": cells})
        print(f"Band {band:02d}: {len(cells)} exact dyadic cells enclosed", flush=True)
    require(seen.all(), "Unverified roster rows")
    return {
        **frozen, "schema": "tdcii-v193-step065a-forward-fine-gram-cells-v1",
        "registration_sha256": digest(args.registration), "bands": bands,
        "cells_checked": sum(len(row["cells"]) for row in bands), "all_enclosures_passed": True,
        "seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    for name in ("bank", "registration", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    frozen = registration(args)
    if args.mode == "freeze":
        write(args.registration, frozen)
    else:
        require(read(args.registration) == frozen, "Frozen exact cell roster changed")
        write(args.out, check(args, frozen))


if __name__ == "__main__":
    main()
