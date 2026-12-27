#!/usr/bin/env python3
"""Reconcile portable likelihood replays, hardware traces and release gates."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path


PROTOCOL = Path("configs/research/route-b/v193-step0608/protocol.json")


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def summarize(evidence, raw_path, replay_path, operator_path, protocol_path):
    protocol = read(protocol_path)
    raw, replay = read(raw_path), read(replay_path)
    canonical = evidence / "decision.json"
    effective = replay["decision"]
    fingerprint = sha256(protocol_path)
    check(raw["protocol_sha256"] == effective["protocol_sha256"] == fingerprint
          and raw["all_available_raw_receipts_verified"], "Audit results differ from the frozen protocol")
    if canonical.is_file():
        check(effective == read(canonical), "Portable replay does not reproduce the on-host canonical decision")
    canonical_matched = canonical.is_file()
    check(bool(raw["host"]["authenticated_machine_verified"]) == effective["a800_auth_and_resource_receipt"],
          "Server custody differs between independent checks")
    settings = protocol["chains"]
    cases = {}
    counters = {"projected_calls_passed": 0, "chains_cases_measured": 0, "chains_cases_passed": 0,
                "exact_continuous_restart_comparisons": 0, "exact_proposal_pcg64_endpoints": 0,
                "registered_projected_unique_calls": 0, "concurrency_lanes_raw_verified": 0}
    comparisons = 0
    for model in settings["target_ids"]:
        for law in settings["laws"]:
            key = f"{model}-{law}"
            physical = raw["physical"][key]
            measured = raw["chains"][key]
            lane_report = effective["projected_chain_resource_checks"][key]
            check(physical["status"] == "not_measured" or
                  physical["remote_budget_passed"] == effective["projected_full_calls"][key]["passed"],
                  f"Complete-call classification changed for {key}")
            physical_pass = physical.get("remote_budget_passed", False)
            counters["registered_projected_unique_calls"] += physical.get("verified_unique_points", 0)
            counters["projected_calls_passed"] += physical_pass
            if measured["status"] == "not_measured":
                check(lane_report["status"] == "unmeasured", f"{key} chain audit missing")
                cases[key] = {"complete_calls": physical, "chain_resources": "not_measured"}
                continue

            file = evidence / "chains" / key / "chains.json"
            stored = read(file)
            records = replay["proposal_replays"][key]
            workers = set((row["workers"], row["worker"]) for row in records)
            check(workers == {(n, i) for n in settings["worker_modes"] for i in range(n)}
                  and len(records) == len(workers), f"{key} is missing exact step-137 or proposal-state replay")
            check(all(row["steps"] == settings["steps"] and row["checkpoint_and_final_proposal_pcg64_exact"]
                      for row in records), f"{key} proposal replay identity changed")
            check(measured["reported_remote_budget_passed"] == lane_report["passed"],
                  f"{key} original resource gate differs between raw and likelihood replay")
            counters["chains_cases_measured"] += 1
            counters["chains_cases_passed"] += measured["remote_budget_passed"] and lane_report["passed"]
            counters["exact_continuous_restart_comparisons"] += len(records)
            counters["exact_proposal_pcg64_endpoints"] += 2 * len(records)
            comparisons += 2 * settings["steps"] * len(records)

            lanes = {}
            for mode, lane in measured["lanes"].items():
                archived = stored["lanes"][mode]
                verified = lane_report["lanes"][mode]
                phases = lane["phases"]
                lanes[mode] = {
                    "steps_per_chain": settings["steps"], "proposals": verified["proposals"],
                    "full_density_calls_including_initialization": verified["full_evaluations"],
                    "proxy_calls_including_initialization": archived["proxy_evaluations_including_initialization"],
                    "exact_restart_workers": int(mode), "restart_step": settings["restart"],
                    "benchmark_wall_seconds": lane["wall_seconds"],
                    "scope": "60-real-dimensional engineering rehearsal",
                    "seconds_per_proposal": verified["seconds_per_proposal"],
                    "first_budget_projection_hours": verified["first_budget_projection_hours"],
                    "reconciled_peak_cpu_bytes": lane["reconciled_cpu_rss_upper_bound_bytes"],
                    "max_attributed_gpu_mib": max(row["gpu_process_peak_mib"] for row in phases.values()),
                    "sampled_cpu_rss_exceeded_original_bound": any(
                        row["external_sample_exceeded_reported_cpu_bound"] for row in phases.values()
                    ),
                    "descriptive_pilot_mixing_passed": archived["risk_and_efficiency"].get("pilot_mixing_passed"),
                    "minimum_pilot_tail_ess_per_wall_hour": lane["min_tail_ess_per_hour"],
                    "resource_gate_passed": lane["remote_budget_passed"]
                }
            counters["concurrency_lanes_raw_verified"] += len(lanes)
            cases[key] = {"complete_calls": physical, "chain_resources": "verified", "lanes": lanes}

    check(comparisons == replay["acceptance_log_values_compared"]
          and replay["acceptance_pcg64_endpoints_exact"] == 4 * counters["exact_continuous_restart_comparisons"],
          "Portable replay coverage disagrees with the checked proposal/archive denominators")
    synthetic_passes = sum(row["stationary_matvec"].get("a800_host_cpu", {}).get("passed", False)
                           for row in effective["tier_decisions"].values())
    if operator_path:
        operator = read(operator_path)
        operator_names = {f'{row["id"]}-cpu.json' for row in protocol["tiers"]}
        check(operator["protocol_sha256"] == fingerprint and operator["scope"] == "a800"
              and operator["host_receipt_sha256"] == sha256(evidence / "host.json")
              and operator["inputs_sha256"].keys() == operator_names
              and all(value == sha256(evidence / "synthetic" / key)
                      for key, value in operator["inputs_sha256"].items())
              and operator["all_seven_registered_tiers_present"]
              and sum(row["module_resource_gates_passed"] for row in operator["rows"]) == synthetic_passes
              and not operator["full_target_qualification"],
              "Dedicated synthetic operator replay does not match the authentic receipt hashes")
    n = len(settings["target_ids"]) * len(settings["laws"])
    independently_ready = (counters["projected_calls_passed"] == counters["chains_cases_passed"] == n
                           and synthetic_passes == len(protocol["tiers"])
                           and raw["host"]["authenticated_machine_verified"])
    check(not independently_ready or effective["eligible_for_06_1_engineering"], "Independent scope exceeded release")
    counter = counters["exact_continuous_restart_comparisons"]
    expected_replays = n * sum(settings["worker_modes"])
    check(counter <= expected_replays, "Duplicated chain audits")
    optional = raw["physical"].get("D4740-frozen-window", {"status": "not_measured"})
    check(not effective["full_band_b_accepted"] and not effective["production_90_day_accepted"]
          and effective["legacy_sampling"] == protocol["legacy_sampling"], "Production scope guard changed")
    return {
        "protocol_sha256": fingerprint,
        "evidence_input_sha256": {"independent_raw": sha256(raw_path), "portable_replay": sha256(replay_path),
                                  "independent_operator": sha256(operator_path) if operator_path else None,
                                  "canonical_if_available": sha256(canonical) if canonical_matched else None},
        "on_host_canonical_decision_reproduced": canonical_matched,
        "a800_auth_and_resource_receipt": raw["host"]["authenticated_machine_verified"],
        "cpu_stationary_operator_tiers_passed": synthetic_passes,
        "cpu_stationary_operator_tiers_expected": len(protocol["tiers"]),
        "registered_projected_cases_expected": n, "exact_restarts_expected": expected_replays,
        "acceptance_logs_replayed": comparisons, "acceptance_pcg64_endpoints_exact": replay["acceptance_pcg64_endpoints_exact"],
        "portable_acceptance_libm_ulp_max": max(replay["max_acceptance_ulp_by_role"].values()),
        "independent_counts": counters, "projected_cases": cases,
        "D4740_original_separate_result": raw["physical"]["D4740"]["status"],
        "D4740_frozen_window_separate_result": optional,
        "eligible_for_06_1_short_window_engineering_only": bool(canonical_matched and independently_ready),
        "full_band_b_accepted": False, "production_90_day_accepted": False,
        "held_out_physical_confirmation_opened": False, "legacy_sampling": protocol["legacy_sampling"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--portable", type=Path, required=True)
    parser.add_argument("--operators", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.evidence, args.resources, args.portable, args.operators, args.protocol)
    with args.out.open("x") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
