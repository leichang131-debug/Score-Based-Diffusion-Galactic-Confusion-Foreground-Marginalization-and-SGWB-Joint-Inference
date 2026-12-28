#!/usr/bin/env python3
"""Read-only adjudication of the archived band 00 and 01 historical gates."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

RESULTS = Path("results/research/route-b")
FINE = RESULTS / "v193-step065a-legacy-fine-gram"
DECISION = FINE / "decision.json"
CONTROL_HISTORY = RESULTS / "v193-step065a-direct-ray-recovery/decision.json"
REJECTION = RESULTS / "v193-step065a-numerical-repair/input-rejection.json"
PLAN = Path("configs/research/route-b/v193-step065a/high-precision-direction-controls.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def audit():
    plan, decision, rejection, controls = (read(f) for f in (PLAN, DECISION, REJECTION, CONTROL_HISTORY))
    pins = {str(f): digest(f) for f in (DECISION, REJECTION)}
    require(all(plan["pinned_files"][key] == sha for key, sha in pins.items()),
            "Historical decision or original rejection changed")
    require(decision["original_rejection_sha256"] == pins[str(REJECTION)]
            and decision["original_sha256_gate_passed"] is rejection["accepted"] is False
            and decision["may_start_formal_52"] is False,
            "Historical rejection does not have its original disposition")
    holds = {name: plan[name] for name in ("sealed_streams", "legacy_sampling",
             "held_out_physical_confirmation_opened", "formal_52_started", "new_observation_draws")}
    require(all(decision[name] == value for name, value in holds.items()), "Historical controls changed")
    comparison = decision["historical_replay"]
    rosters = {"0": 112, "1": 108}
    gates = {}
    for attempt, item in comparison["executions"].items():
        require(set(item["bands"]) == set(rosters), "Historical band roster changed")
        gates[attempt] = {}
        for band, count in rosters.items():
            record = item["bands"][band]
            metrics = record["metrics"]
            require(record["weak_coordinates"] == count, "Historical coordinate denominator changed")
            gates[attempt][band] = {
                "historical_whole_stream_sha_match": record["whole_stream_sha_matches"],
                "weak_coordinate_count": count,
                "archive_producer_forward_failures": metrics["triangle_full_vs_forward"]["failures"],
                "spatial_a_forward_failures": metrics["spatial_a_vs_forward"]["failures"],
                "spatial_b_forward_failures": metrics["spatial_b_vs_forward"]["failures"],
                "spatial_a_forward_maximum_relative": metrics["spatial_a_vs_forward"]["maximum_absolute_relative"],
                "spatial_b_forward_maximum_relative": metrics["spatial_b_vs_forward"]["maximum_absolute_relative"],
            }
    full_stream = all(record["historical_whole_stream_sha_match"] for bands in gates.values()
                      for record in bands.values())
    spatial = all(record["spatial_a_forward_failures"] == record["spatial_b_forward_failures"] == 0
                  for bands in gates.values() for record in bands.values())
    require(full_stream == decision["gates"]["historical_coefficient_streams"]
            and spatial == decision["gates"]["historical_current_spatial_weak_powers"],
            "Historical gate recomputation disagrees with receipt")
    canaries = controls["frozen_canaries"]
    require(list(canaries) == ["a-010", "a-012", "a-013", "a-040"]
            and all(x["point_gate_passed"] is False for x in canaries.values())
            and controls["gates"]["all_four_control_points"] is False and all(
                controls[key] == value for key, value in holds.items()),
            "Historical control-point roster changed")
    return {
        "schema": "tdcii-v193-step065a-repaired-whitening-historical-admission-v1",
        "run_mode": "Read-only historical adjudication",
        "historic_input_sha256": pins, "thresholds": plan["thresholds"],
        "archive_producer_replays": gates,
        "historical_control_gate_sha256": digest(CONTROL_HISTORY), "historical_control_point_gates": canaries,
        "original_sha256_gate_passed": False, "historical_whole_stream_gate_passed": full_stream,
        "historical_weak_coordinate_gate_passed": spatial, "may_start_formal_52": False,
        **holds,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = json.dumps(audit(), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            print(result, file=f)
    else:
        print(result)


if __name__ == "__main__":
    main()

