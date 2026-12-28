#!/usr/bin/env python3
"""Verify receipts and summarize factor attribution at new worst coordinates."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import math
from pathlib import Path

CENTERS = ("a-010", "a-012", "a-013", "a-040")
FAMILIES = ("diagonal", "strict_mixed")
COMPONENTS = ("signed_total_legacy_relative_difference", "signed_source_factor_difference_same_chart",
              "signed_covariance_chart_difference_same_cholesky",
              "signed_cholesky_algorithm_difference_same_sources_and_covariance")
HOLD = {"new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "formal_52_started": False, "original_sha256_gate_passed": False,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_center(center, receipt, main_receipt):
    j = read(receipt)
    k = read(main_receipt)
    require(j["protocol_sha256"] == k["forward_missing_only_protocol_sha256"]
            and [k["A_manifest_sha256"], k["B_manifest_sha256"]] == j["source_bank_manifest_sha256"]
            and all(j[name] == value and k[name] == value for name, value in HOLD.items()),
            "Unexpected protocol, source bank, or frozen hold for " + center)
    record, = j["centers"]
    require(record["id"] == k["center"] == center and record["source_count"] == k["source_count"] == 218547
            and record["selection_from_receipts_sha256"]["new_triangle"] == digest(main_receipt),
            "Unexpected center, full source list, or parent canary for " + center)
    result = {}
    for index, family in enumerate(FAMILIES):
        match, = [x for x in record["coordinates"] if f"new_triangle/{family}" in x["original_selection"]]
        source = k["observed_all_coordinate_discrepancy"][family]
        expected_count = 4740 if index == 0 else 11231430
        require(match["packed_coordinate"] == source["worst_coordinate"] and source["entries"] == expected_count,
                "Unexpected coordinate or canary denominator for " + center + "/" + family)
        raw = [match[name] for name in COMPONENTS]
        require(all(math.isfinite(x) for x in raw) and abs(raw[0] - math.fsum(raw[1:])) <= 3e-16,
                "Point decomposition does not telescope at " + center + "/" + family)
        result[family] = {
            "packed_coordinate": match["packed_coordinate"],
            "maximum_relative_original_canary": source["maximum_relative_with_nonzero_reference"],
            **dict(zip(COMPONENTS, raw, strict=True)),
            "absolute_difference_between_native_and_adjoint_point_checks":
                abs(source["maximum_relative_with_nonzero_reference"] - abs(raw[0])),
        }
    return {"parent_canary_sha256": digest(main_receipt), "selected_cell_receipt_sha256": digest(receipt),
            "selected_cells": result, "runtime_s": j["runtime_s"],
            "implementation_sha256": j["implementation_sha256"]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--canaries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = {i: verify_center(i, args.cells / f"chart-{i}-new-cells.json", args.canaries / i / "receipt.json")
               for i in CENTERS}
    require(len({r["implementation_sha256"] for r in records.values()}) == 1, "Different diagnostic runner hashes")
    peaks = {name: max(abs(cell[name]) for r in records.values() for cell in r["selected_cells"].values())
             for name in COMPONENTS}
    report = {"schema": "tdcii-v193-step065a-current-selected-cells-diagnostic-summary-v1",
              "selection": "New Triangle receipt's maximum discrepancy diagonal and mixed cells",
              "selected_cells": 8, "independent_source_count_per_cell": 218547,
              "maximum_absolute_relative_components": peaks, "centers": records,
              "canary_gate_remains_authoritative": True,
              "constitutes_historical_source_or_whitening_forward_error_certificate": False,
              **HOLD}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for center, record in records.items():
        for family, values in record["selected_cells"].items():
            print(center, family, values["packed_coordinate"],
                  *(f"{values[x]:.7e}" for x in COMPONENTS))
    print(peaks)


if __name__ == "__main__":
    main()
