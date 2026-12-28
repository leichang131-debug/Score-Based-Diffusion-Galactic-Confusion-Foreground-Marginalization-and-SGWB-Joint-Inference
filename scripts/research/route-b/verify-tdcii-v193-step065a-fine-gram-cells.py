#!/usr/bin/env python3
"""Independently verify frozen physical Gram cells by exact integer dyads."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np

PARENT = Path("results/research/route-b/v193-step065a-direct-ray-recovery")
PREVIOUS = PARENT / "recovered-gram-a.json"
WEAK = Path("results/research/route-b/v193-step065a-spatial-whitening-recheck/spatial-matched-weak.json")
CONFIG = Path("configs/research/route-b/v193-step065a/legacy-origin-fine-gram.json")
BANDS = tuple(range(7))
TOTAL_GATE = 1e-10
WHITENING_BUDGET = 2e-11


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, row):
    with path.open("x") as f:
        json.dump(row, f, indent=2, allow_nan=False)
        f.write("\n")


def derive_cells(source, manifest):
    """Use fixed weak list and first, middle and last batch supports."""
    result = {band: {"diagonal": set(), "strict_upper": set()} for band in BANDS}
    weak = read(WEAK)
    for band in weak["weak_bands"]:
        i = band["band_index"]
        result[i]["diagonal"].update((v["packed_coordinate"],)*2 for v in band["rows"])
    for band in BANDS:
        instances = [batch for batch in manifest["coefficient_files"] if batch["band_index"] == band]
        for index in sorted({0, len(instances)//2, len(instances)-1}):
            batch = instances[index]
            path = source / batch["file"]
            require(digest(path) == batch["sha256"], "Frozen support bytes changed")
            with np.load(path, allow_pickle=False) as f:
                cols = sorted(int(x) for x in f["columns"])
            require(len(cols) >= 3 and len(cols) == len(set(cols)), "Unexpected support")
            selected = (cols[0], cols[len(cols)//2], cols[-1])
            result[band]["diagonal"].update((x, x) for x in selected)
            result[band]["strict_upper"].update(((selected[0], selected[1]), (selected[0], selected[2]),
                                                 (selected[1], selected[2])))
    return [{"band": band, **{group: [list(cell) for cell in sorted(values)]
                               for group, values in result[band].items()}} for band in BANDS]


def register(source, old, fine):
    prior = read(PREVIOUS)
    old_receipt, fine_receipt = (read(path/"receipt.json") for path in (old, fine))
    manifest = read(source/"source-bank.json")
    plan = read(CONFIG)
    require(plan["thresholds"] == {"total_relative": TOTAL_GATE, "whitening_relative": WHITENING_BUDGET}
            and plan["pinned_files"][PREVIOUS.as_posix()] == digest(PREVIOUS)
            and plan["pinned_files"][WEAK.as_posix()] == digest(WEAK)
            and prior == old_receipt
            and fine_receipt["shared_protocol_sha256"] == digest(CONFIG)
            and fine_receipt["bank_manifest_sha256"] == prior["bank_manifest_sha256"]
            == digest(source/"source-bank.json"), "Physical Gram provenance changed")
    return {
        "schema": "tdcii-v193-step065a-fine-gram-cells-freeze-v1",
        "algorithm_sha256": digest(Path(__file__)), "protocol_sha256": digest(CONFIG),
        "weak_coordinate_sha256": digest(WEAK), "manifest_sha256": digest(source/"source-bank.json"),
        "baseline_gram_sha256": digest(old/"receipt.json"), "fine_gram_sha256": digest(fine/"receipt.json"),
        "selector": "All 222 frozen weak coordinates and first/middle/last coefficient batch supports per band. "
                    "Use first/middle/last sorted support index, all three diagonal and upper cells, deduplicate.",
        "cells": derive_cells(source, manifest),
        "original_total_relative_gate": TOTAL_GATE, "original_whitening_allocation": WHITENING_BUDGET,
        "original_sha256_gate_passed": False, "formal_52_started": False,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "legacy_sampling": plan["legacy_sampling"], "sealed_streams": plan["sealed_streams"],
    }


def digits(values):
    mantissa, exponent = np.frexp(values)
    return np.ldexp(mantissa, 53).astype(np.int64), exponent.astype(np.int64)-53


def shifted_dot(m, n, ia, ib):
    power = int(np.min(n[:, ia])+np.min(n[:, ib]))
    accum = sum(int(a)*int(b) << int(i+j-power)
                for a, b, i, j in zip(m[:, ia], m[:, ib], n[:, ia], n[:, ib], strict=True))
    return accum, power-1


def add(x, y):
    a, e = x
    b, f = y
    if e <= f:
        return a+(b << (f-e)), e
    return (a << (e-f))+b, f


def rational(x):
    co, exponent = x
    return Fraction(co)*Fraction(2)**exponent


def replay(args):
    start = perf_counter()
    registration = read(args.registration)
    require(register(args.source, args.old, args.fine) == registration, "Registered Gram cell roster changed")
    old_receipt, fine_receipt = (read(path/"receipt.json") for path in (args.old, args.fine))
    manifest = read(args.source/"source-bank.json")
    roster_path = args.source / manifest["source_ids_file"]["file"]
    require(digest(roster_path) == manifest["source_ids_file"]["sha256"], "Source identity changed")
    ids = np.load(roster_path, allow_pickle=False)
    seen = np.zeros(len(ids), dtype=bool)
    output = []
    for target, old_meta, fine_meta in zip(registration["cells"], old_receipt["bands"], fine_receipt["bands"],
                                          strict=True):
        band = target["band"]
        old_file, fine_file = (path/f"band-{band:02}.npy" for path in (args.old, args.fine))
        require(digest(old_file) == old_meta["bundle_sha256"]
                and digest(fine_file) == fine_meta["bundle_sha256"], "Band payload hash mismatch")
        selected = dict.fromkeys(tuple(cell) for family in ("diagonal", "strict_upper") for cell in target[family])
        powers = dict.fromkeys(selected, (0, 0))
        active_batches = dict.fromkeys(selected, 0)
        touched_sources = 0
        for batch in manifest["coefficient_files"]:
            if batch["band_index"] != band:
                continue
            path = args.source / batch["file"]
            require(digest(path) == batch["sha256"], "Source coefficient bytes changed")
            with np.load(path, allow_pickle=False) as f:
                indices, cols, source_ids = (f[k] for k in ("source_rows", "columns", "source_ids"))
                require(len(np.unique(indices)) == len(source_ids) == batch["count"]
                        and not seen[indices].any() and np.array_equal(ids[indices], source_ids),
                        "Invalid source roster")
                seen[indices] = True
                touched_sources += len(indices)
                address = {int(col): j for j, col in enumerate(cols)}
                intersections = [cell for cell in selected if all(x in address for x in cell)]
                if not intersections:
                    continue
                needed = sorted({i for pair in intersections for i in pair})
                new_pos = {i: j for j, i in enumerate(needed)}
                positions = [address[i] for i in needed]
                m, n = digits(np.concatenate((f["cosine"][:, positions], f["sine"][:, positions]), axis=0))
            for cell in intersections:
                powers[cell] = add(powers[cell], shifted_dot(m, n, *(new_pos[i] for i in cell)))
                active_batches[cell] += 1
        old, fine = (np.load(path, mmap_mode="r") for path in (old_file, fine_file))
        cells = []
        for (i, j), dyad in powers.items():
            a, b, c = (Fraction(float(x)) for x in old[:, i, j])
            d, e, f = (Fraction(float(x)) for x in fine[:, i, j])
            p = rational(dyad)
            old_error, fine_error = abs(p-a-b), abs(p-d-e)
            require(old_error <= c and fine_error <= f, f"Gram interval misses exact cell {band}/{i}/{j}")
            cells.append({"row": i, "column": j, "exact": [hex(dyad[0]), dyad[1]],
                          "active_batches": active_batches[i, j],
                          "old_center_absolute_error": float(old_error), "fine_center_absolute_error": float(fine_error),
                          "old_radius": float(c), "fine_radius": float(f), "both_contain": True})
        require(touched_sources == old_meta["sources"] == fine_meta["sources"], "Source denominator changed")
        output.append({"band": band, "source_count": touched_sources, "selected_cells": len(cells),
                       "selected_diagonals": len(target["diagonal"]), "selected_off_diagonals": len(target["strict_upper"]),
                       "cells": cells})
        print("Band", band, len(cells), "exact cells enclosed", flush=True)
    require(seen.all() and len(ids) == 218547, "Global source roster incomplete")
    return {
        "schema": "tdcii-v193-step065a-fine-gram-exact-dyadic-cells-v1",
        "runner_sha256": digest(Path(__file__)), "registration_sha256": digest(args.registration),
        "baseline_gram_sha256": registration["baseline_gram_sha256"],
        "fine_gram_sha256": registration["fine_gram_sha256"], "bands": output,
        "cells_checked": sum(x["selected_cells"] for x in output),
        "all_old_and_fine_cells_contain_exact_value": True,
        "coefficient_source_count": int(seen.sum()), "wall_seconds": perf_counter()-start,
        "original_total_relative_gate": TOTAL_GATE, "original_whitening_allocation": WHITENING_BUDGET,
        "original_sha256_gate_passed": False, "formal_52_started": False,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "legacy_sampling": registration["legacy_sampling"], "sealed_streams": registration["sealed_streams"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "old", "fine", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--registration", type=Path)
    args = p.parse_args()
    require(not args.out.exists(), "Do not overwrite an existing audit")
    value = register(args.source, args.old, args.fine) if args.freeze else replay(args)
    write(args.out, value)


if __name__ == "__main__":
    main()
