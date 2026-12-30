#!/usr/bin/env python3
"""Independently reconcile the selected physical C4 control receipts."""

import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path


PROFILE = Path("docs/research-plan/route-ab/v1.9.4-audit/evidence/batch_profile.csv")
PRIOR = Path("results/research/route-b/v193-step065a-development-reference/canaries")
PIN = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
FIXTURE_CODE_HASH = "447fdf494141ede51e7e514d49643c46896c0a1447804245a0a26225d942fc85"
KERNEL_HASH = "346fcafeccb9fc65cdeb22da08630f2644301932022a1b9dc6821a15ed575217"


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes(), parse_float=Decimal)


def intersects(a_lo, a_hi, b_lo, b_hi):
    return max(a_lo, b_lo) <= min(a_hi, b_hi)


def review_weak(got, spec, limits, prior_coordinates):
    statements = got["backends"]
    baseline = statements["production_platform"]["points"]
    verify(set(statements) == set(spec["backends"]) and got["source_count"] == 218547
           and got["source_batches"] == spec["source_batches"] and got["coordinate_count"] == 32,
           "Incomplete source, batch or kernel denominator")
    verify(got["candidate_source_relative_against_frozen_rebuilt_bank"] == 0
           and not got["historical_source_error_certified"], "Source budget custody changed")
    summaries = {}
    for name, entry in statements.items():
        points = entry["points"]
        verify([item["coordinate"] for item in points] == prior_coordinates and len(points) == 32
               and all(x["passed"] is True for x in points), "Original weak endpoint roster changed")
        observed = {
            "arithmetic": entry["maximum_arithmetic_relative"],
            "white": entry["maximum_whitening_relative"],
            "total": entry["maximum_total_relative"],
            "oracle": entry["maximum_independent_and_archive_relative"],
        }
        verify(all(0 <= v <= limits[key] for key, v in observed.items()), f"Unrounded budget exceeded: {name}")
        with_overlap = 0
        for row, prior in zip(points, baseline, strict=True):
            lo, hi, mid = (row[k] for k in ("lower", "upper", "midpoint"))
            verify(0 < lo <= mid <= hi and 0 <= row["archived_point"] and 0 <= row["harmonic_point"]
                   and max(mid-lo, hi-mid) <= limits["total"]*lo, "Invalid point or relative enclosure")
            for label in ("archived_point", "harmonic_point"):
                independent = row[label]
                verify(max(abs(lo-independent), abs(hi-independent)) <= limits["oracle"]*lo,
                       f"{label} violates the frozen envelope")
            with_overlap += intersects(lo, hi, prior["lower"], prior["upper"])
        verify(with_overlap == 32, f"Frozen production and {name} intervals fail to overlap")
        summaries[name] = {
            "points_checked": 32,
            "production_interval_overlaps": with_overlap,
            "max_relative_arithmetic": str(observed["arithmetic"]),
            "max_relative_whitening": str(observed["white"]),
            "max_relative_total": str(observed["total"]),
            "max_relative_independent_harmonic_and_archive": str(observed["oracle"]),
        }
    return summaries


def review_batches(got, spec, limits, timing_shapes):
    observed = {}
    for row in got:
        file = row["batch"]
        verify(file in timing_shapes and file not in observed, "Unregistered or duplicate real-source batch")
        width, depth = timing_shapes[file]
        cells = width*(width+1)//2
        stats = row["backends"]
        verify(set(stats) == set(spec["backends"]), "Incomplete real batch kernel panel")
        for name, entry in stats.items():
            verify(entry["native_dimensions"] == [width, depth] and entry["four_envelope_accumulators"] == 4
                   and entry["cells"] == entry["with_positive_lower_bound"] ==
                   entry["positive_cells_passing_budgets"] == cells
                   and entry["without_positive_lower_bound"] == entry["unbounded_positive_lower_cells"] == 0,
                   f"Missing or unbounded represented cell in {file}/{name}")
            for metric, limit in (("arithmetic","arithmetic"), ("whitening","white"), ("total","total"), ("harmonic","oracle")):
                value=entry[f"max_{metric}_relative_on_positive_cells"]
                verify(0 <= value <= limits[limit], f"Frozen envelope failed {file}/{name}/{metric}")
        observed[file] = {"width": width, "depth": depth, "checked_per_backend": cells}
    verify(set(observed) == set(timing_shapes), "Incomplete real-source batch panel")
    return observed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "controls", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    verify(sha256(args.protocol) == PIN and not args.out.exists(), "Protocol or output custody changed")
    protocol = load(args.protocol)
    for file, digest in protocol["input_sha256"].items():
        verify(sha256(Path(file)) == digest, f"Frozen input changed: {file}")
    thresholds = protocol["thresholds"]
    limits = {
        "arithmetic": Decimal(thresholds["arithmetic_relative"]),
        "white": Decimal(thresholds["whitening_relative"]),
        "total": Decimal(thresholds["total_relative"]),
        "oracle": Decimal(thresholds["total_relative"]),
    }
    spec = protocol["c"]
    wanted = set(map(tuple, spec["timing_shapes"]))
    shapes = {}
    with PROFILE.open() as handle:
        for row in csv.DictReader(handle):
            shape = int(row["n"]), int(row["k"])
            if shape in wanted:
                shapes[row["batch"]] = shape
                wanted.remove(shape)
    verify(not wanted, "Frozen real shape roster incomplete")
    results, batches, receipts = {}, {}, {}
    for center in spec["geometry_controls"]:
        original_path = PRIOR / center / "coordinates.json"
        original = load(original_path)
        registration_file = PRIOR / center / "coordinates-tight" / "coordinates-registration.json"
        registration = load(registration_file)
        roster = [cell for family in ("diagonal", "strict_mixed")
                  for cell in original["counts"][family]["unresolved_first"]]
        path = args.controls / f"control-{center}.json"
        got = load(path)
        binding = got["lineage"]
        verify(got["protocol_sha256"] == PIN and got["held"] == protocol["held"]
               and not got["whole_center_full_coordinate_replay"] and not got["archived_production_changed"]
               and got["implementation_sha256"] == FIXTURE_CODE_HASH and got["kernel_sha256"] == KERNEL_HASH
               and binding["center"] == center and binding["published_weak_receipt_sha256"] == sha256(original_path)
               and binding["published_tight_registration_sha256"] == sha256(registration_file),
               f"Receipt changed or scope exceeded: {center}")
        for key in ("source_manifest_sha256", "factor_receipt_sha256", "inverse_receipt_sha256",
                    "chart_receipt_sha256", "reference_sheet_receipt_sha256"):
            verify(binding[key] == registration[key], f"Frozen chart or source binding changed: {center}/{key}")
        results[center] = review_weak(got["weak_all_source"], spec, limits, roster)
        receipts[center] = sha256(path)
        if center == "a-012":
            batches = review_batches(got["selected_real_batches"], spec, limits, shapes)
        else:
            verify(not got["selected_real_batches"], f"Unexpected real-source batch scope: {center}")
    report = {
        "scope": "independent reduction of immutable selected physical controls",
        "protocol_sha256": PIN,
        "numeric_receipts_sha256": receipts,
        "audit_implementation_sha256": sha256(Path(__file__)),
        "weak_control_centers": results,
        "weak_coordinates_checked_per_backend": sum(
            v["production_platform"]["points_checked"] for v in results.values()
        ),
        "registered_real_source_batches": batches,
        "real_batch_cells_checked_per_backend": sum(row["checked_per_backend"] for row in batches.values()),
        "all_caps_and_independent_intervals_qualified": True,
        "whole_center_full_coordinate_replay_certified_here": False,
        "candidate_adopted": False,
        "new_physical_observations": 0,
    }
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
