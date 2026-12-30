#!/usr/bin/env python3
"""Recompute D2 screening, conditional confirmation and D3 prerequisites."""

from __future__ import annotations

import argparse
from pathlib import Path

from tdcii_v194_d2_r2_common import (
    PROTOCOL_SHA256, digest, load_protocol, read_json, require, validate_advance, validate_selection, write_json,
)
from tdcii_v194_d2_r2_selection import screen, selection_record, validate_weak


PREFLIGHT = Path("results/research/route-b/v194-step065a-bc-readiness/b-actual-preflight.json")


def run(protocol_file, advance_file, selection_file, confirmation_file):
    protocol = load_protocol(protocol_file)
    advance = validate_advance(advance_file, protocol)
    selection = read_json(selection_file)
    require(selection == selection_record(protocol, advance_file), "Selection failed independent reconstruction")
    require(selection_file.parent.resolve() == advance_file.parent.resolve(), "Selection and receipt bundle differ")
    bundle = selection_file.parent
    adam = read_json(bundle / advance["engineering"]["adam"]["file"])
    gram = read_json(bundle / advance["engineering"]["gram"]["file"])
    require(adam["exact_fresh_process_recovery"] is True and gram["old_historical_gate_passed"] is False,
            "Lost Adam replay or preceding Gram failure disposition")
    confirmation = {"opened": False, "passed": False, "reason": "No qualifying positive synthetic candidate"}
    if selection["confirmation_allowed"]:
        validate_selection(selection_file, protocol, advance_file)
        require(confirmation_file is not None, "Locked positive candidate still requires independent confirmation")
        n = selection["confirmation_episodes_per_family"]
        eta = selection["candidate"]["eta"]
        receipt = validate_weak(protocol, advance_file, confirmation_file, "confirmation", [eta], n)
        require(receipt["selection_sha256"] == digest(selection_file), "Confirmation lock fingerprint changed")
        screens = screen(receipt["families"], protocol["weak"], eta)
        confirmation = {"opened": True, "passed": screens["passed"], "screens": screens,
                        "receipt_sha256": digest(confirmation_file)}
    else:
        require(confirmation_file is None and not (bundle / "weak-confirmation.json").exists(),
                "Unqualified candidate must leave independent confirmation unopened")

    state = read_json(PREFLIGHT)
    require(state["formal_handoff_issued"] is False and state["may_start_model_physical_retest"] is False,
            "A new signed handoff requires independent verification")
    archived = state["coverage"]
    losses = {key: {"available": count, "required": expected, "archive_deficit": expected-count}
              for key, count, expected in (
                  ("centers", archived["terminal_centers_all_components_valid"], 52),
                  ("directions", archived["directions_available"], 312),
                  ("model_endpoints", archived["terminal_model_intervals_available"], 1248))}
    return {
        "schema": "tdcii-v194-d2-round2-closeout-v1",
        "protocol_sha256": PROTOCOL_SHA256,
        "engineering_advance_sha256": digest(advance_file),
        "selection_sha256": digest(selection_file),
        "adam_engineering_passed": True,
        "gram_certified_shared_synthetic_envelope_passed": True,
        "existing_raw_box_gram_failure_preserved": True,
        "weak_development_completed": True,
        "weak_development_positive_candidate_selected": selection["confirmation_allowed"],
        "selection": selection["candidate"],
        "independent_synthetic_confirmation": confirmation,
        "D3": {
            "admitted": False,
            "archive_snapshot_utc": state["snapshot_capture_utc"],
            "bound_archive_preflight_sha256": digest(PREFLIGHT),
            "archive": losses,
            "remaining": ["signed_full_.3/.4_numeric_handoff_and_release_receipt",
                          "same_coordinate_256_axis_physical_labels_with_independent_joint_uncertainty_witness",
                          "registered_paired_fixed_128_axis_fit_selection_retest_design"],
            "positive_synthetic_confirmation_missing": not confirmation["passed"],
            "A800_live_progress_observed": False,
        },
        "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--advance", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, run(args.protocol, args.advance, args.selection, args.confirmation))


if __name__ == "__main__":
    main()
