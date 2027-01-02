#!/usr/bin/env python3
"""Recompute the E1 count and CPU sensitivity without opening a physical stream."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

from scipy.stats import binom


PROTOCOL = Path("configs/research/route-b/v1961-jan04-07/e/protocol.json")
PROTOCOL_SHA256 = "059e8e78df3858c2113232eedbaa6416a4e30770f237a48c08d8c5f18d0a0b73"
REFERENCE = Path("results/research/route-b/v196-first-parallel/tail")
E1 = Path("results/research/route-b/v1961-first-parallel/tail")
DESIGN = Path("configs/research/route-b/v194-step065a-tail-engineering/protocol.json")
SENSITIVITY = Path("docs/research-plan/route-ab/v1.9.6.1-audit/reanalysis/sensitivity.json")
COUNT_HELPER = Path("scripts/research/route-b/audit-tdcii-v194-step065a-tail-feasibility.py")
LIMITS = {
    "cpu_core_hours": 48, "layers": 13, "draws_per_layer": 4194304,
    "probability_endpoints": 3822, "amplitude_endpoints": 3744, "family_alpha": 0.05,
    "min_events": 40, "min_event_centers": 12,
    "prob_halfwidth_99": 0.005, "prob_halfwidth_999_and_joint": 0.0005,
    "minimum_expected_draws_per_adjusted_tail": 24, "max_false_approval_upper": 0.05,
    "min_joint_power_lower": 0.8,
}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_projection(current, rules):
    archived = read(REFERENCE / "projection-repeat.json")
    require(current["protocol_sha256"] == digest(DESIGN), "Changed projection benchmark protocol")
    require(current["implementation_sha256"] == archived["implementation_sha256"]
            and current["fixture"] == archived["fixture"], "Changed synthetic fixture or benchmark")
    require(current["held"] == archived["held"] and not current["physical_sample_size_certified"],
            "Changed synthetic benchmark scope")
    for key in ("forced_complete_observation_fallback", "threshold_controls", "joint_threshold_control"):
        require(current[key] == archived[key], f"Changed {key}")
    for key in ("pairs", "marginal_indicators", "marginal_mismatches", "joint_indicators",
                "joint_mismatches", "marginal_events_observed", "joint_events_observed"):
        require(current["same_key_oracle"][key] == archived["same_key_oracle"][key], f"Changed {key}")
    require(current["checkpoint"]["rejected"] == archived["checkpoint"]["rejected"]
            and all(current["checkpoint"]["rejected"].values()), "Changed checkpoint rejections")
    require(current["checkpoint"]["bitwise_resumed_sha256"] ==
            archived["checkpoint"]["bitwise_resumed_sha256"], "Changed resumed state")
    require(current["same_key_oracle"]["maximum_absolute_difference"] <=
            rules["synthetic_absolute_oracle_limit"], "Full/direct mismatch")
    for repetition in map(str, rules["benchmark_repeats"]):
        new = current["timings"]["draws"][repetition]
        old = archived["timings"]["draws"][repetition]
        require(new["last_trial_output_sha256"] == old["last_trial_output_sha256"]
                and new["last_trial_fallback_draws"] == old["last_trial_fallback_draws"],
                f"Changed keyed output at {repetition} repeats")


def independent_count(n, r, p, rho, min_events, min_centers):
    """Use adjacent PMF ratios and an absorbing event bin."""
    mass = [1.]
    for j in range(r):
        if rho == 0:
            ratio = p / (1 - p)
        else:
            concentration = 1 / rho - 1
            a = p * concentration
            b = (1 - p) * concentration
            ratio = (a + j) / (b + r - j - 1)
        mass.append(mass[-1] * ((r - j) / (j + 1)) * ratio)
    positive = math.fsum(mass[1:]) / math.fsum(mass)
    positive_mass = math.fsum(mass[1:])
    one_center = [v / positive_mass for v in mass[:min_events]]
    one_center[0] = 0.
    one_center.append(math.fsum(mass[min_events:]) / positive_mass)
    convolved = [1.] + [0.] * min_events
    terms = [binom.sf(min_events - 1, n, positive)]
    for k in range(1, min(n, min_events - 1) + 1):
        updated = [0.] * (min_events + 1)
        for i, first in enumerate(convolved):
            if first == 0:
                continue
            for j, second in enumerate(one_center):
                updated[min(i + j, min_events)] += first * second
        convolved = updated
        if k >= min_centers:
            terms.append(convolved[-1] * binom.pmf(k, n, positive))
    return min(1., math.fsum(terms))


def first_crossing(count, r, rho, p, gates, target):
    event_min, center_min = gates["min_events"], gates["min_event_centers"]
    layers = gates["layers"]

    def joint(n):
        return count(n, r, p, rho, event_min, center_min)["probability_of_both_count_gates"] ** layers

    low, high = 1, 1024
    while joint(high) < target:
        low, high = high, high * 2
        require(high <= 1048576, "No conditional count crossing in search envelope")
    while high - low > 1:
        mid = (low + high) // 2
        if joint(mid) < target:
            low = mid
        else:
            high = mid
    values = [joint(low), joint(high)]
    independently = [independent_count(n, r, p, rho, event_min, center_min) ** layers
                     for n in (low, high)]
    require(all(math.isclose(a, b, abs_tol=5e-10, rel_tol=0)
                for a, b in zip(values, independently, strict=True))
            and values[0] < target <= values[1]
            and independently[0] < target <= independently[1],
            f"Independent count gate mismatch at {r} repeats and ICC {rho}")
    return high, values, independently


def cpu_envelope(n, r, fallback_p, layers, budget_s, timings):
    centers = n * layers
    pairs = centers * r
    last_measured = max(map(int, timings["draws"]))
    batch = min(r, last_measured)
    hot = timings["draws"][str(batch)]["combined_fast_path"]["cpu_seconds"]
    factor = timings["factor_or_chart_setup"]["cpu_seconds"]
    cache = timings["source_projection_cache"]["cpu_seconds"]
    fallback = timings["full_reference_or_fallback"]["forced_single_draw"]["cpu_seconds"]
    rows = {}
    for field in ("minimum", "median", "maximum"):
        cpu_s = (centers * (factor[field] + cache[field]) + pairs * hot[field] / batch
                 + pairs * fallback_p * fallback[field])
        rows[field] = {
            "subtotal_cpu_hours": cpu_s / 3600,
            "remaining_seconds_per_center": (budget_s - cpu_s) / centers,
            "exceeds_48_cpu_hours": cpu_s > budget_s,
        }
    rows["hot_benchmark_pairs"] = batch
    rows["extrapolated"] = r > batch
    return rows


def audit(projection_path):
    require(digest(PROTOCOL) == PROTOCOL_SHA256, "Changed frozen E1 cost protocol")
    plan = read(PROTOCOL)
    for path, expected in plan["pinned_sha256"].items():
        require(digest(Path(path)) == expected, f"Changed frozen input {path}")
    gates = plan["gates"]
    require(gates == LIMITS, "Original E1 gates changed")
    current = read(projection_path)
    read_only = read(REFERENCE / "archive-repeat.json")
    require(read_only["passed"] and read_only["paired_g_p_observations_checked"] == 64
            and not read_only["same_chart_raw_vs_projected_recomputed"], "Changed archive scope")
    verify_projection(current, read(DESIGN)["projection"])

    e1 = read(E1 / "decision.json")
    require(e1["passed"] and e1["layers"] == gates["layers"]
            and e1["draws_per_layer"] == gates["draws_per_layer"]
            and e1["probability_intervals"] == gates["probability_endpoints"]
            and e1["amplitude_intervals"] == gates["amplitude_endpoints"]
            and e1["bracket_checks"] == 2 * (gates["probability_endpoints"] + gates["amplitude_endpoints"])
            and e1["disagreements"] == 0 and e1["restart_exact_first_layer"]
            and min(e1["expected_tail_counts"]) >= gates["minimum_expected_draws_per_adjusted_tail"]
            and not e1["all_cost_upper_certified"], "E1 full-depth evidence mismatch")
    repeat = read(E1 / "repeat.json")
    numerical_names = ("endpoints.json.gz", "inverse-cdf.json.gz")
    expected_numerics = {name: e1["outputs"][name] for name in numerical_names}
    require(repeat["output_sha256"] == expected_numerics
            and all(digest(E1 / name) == expected for name, expected in expected_numerics.items()),
            "E1 repeat or archived numerical outputs changed")
    p = plan["planning"]["count_rate"]
    require(p == read(REFERENCE / "cost-review.json")["gaussian_joint_rate_used_in_sensitivity"],
            "Changed reference rate")
    count = runpy.run_path(str(COUNT_HELPER))["clustered_count_sensitivity"]
    prior = {row["repeats"]: row for row in read(SENSITIVITY)}
    budget_s = gates["cpu_core_hours"] * 3600
    found = []
    for rho in plan["icc"]:
        for r in plan["repeats_per_center"]:
            n, both, independently = first_crossing(
                count, r, rho, p, gates, plan["planning"]["conditional_count_target"])
            if rho == 0.01:
                require(n == prior[r]["min_centres"]
                        and abs(both[0] - prior[r]["joint_n_minus_one"]) <= 5e-10
                        and abs(both[1] - prior[r]["joint_n"]) <= 5e-10,
                        f"Archived crossing differs at {r} repeats")
            found.append({
                "icc": rho, "repeats": r, "conditional_min_centers_per_layer": n,
                "conditional_counts_joint_probability_at_n_minus_one_and_n": both,
                "separately_implemented_probability_at_n_minus_one_and_n": independently,
                "synthetic_subtotals_at_assumed_fallback_rates": {
                    str(f): cpu_envelope(n, r, f, gates["layers"], budget_s, current["timings"])
                    for f in plan["assumed_fallback_rates"]
                },
            })

    timings = current["timings"]
    archived_cost = read(REFERENCE / "cost-review.json")
    return {
        "schema": plan["schema"], "scope": plan["scope"], "protocol_sha256": PROTOCOL_SHA256,
        "synthetic_projection_sha256": digest(projection_path),
        "original_gates": gates, "budget_cpu_seconds": budget_s,
        "archive_controls": {
            "indicator_matches": current["same_key_oracle"], "same_key_archive_pairs": 64,
            "archive_recreates_white_chart": read_only["same_chart_raw_vs_projected_recomputed"],
            "checkpoint": current["checkpoint"], "fallback": current["forced_complete_observation_fallback"],
            "E1_full_family_intervals": e1["probability_intervals"] + e1["amplitude_intervals"],
            "E1_full_family_endpoints": e1["bracket_checks"],
            "E1_original_and_repeat_output_sha256": repeat["output_sha256"],
        },
        "separate_synthetic_timers": {
            "cold_fixture_cpu_seconds": timings["one_time_fixture_generation_including_seven_half_grams"]["cpu_seconds"],
            "checkpoint_roundtrip_cpu_seconds": timings["checkpoint_io_or_archive_read"]["cpu_seconds"],
            "cache_fingerprint_cpu_seconds": current["checkpoint"]["cache_fingerprint_cpu_and_wall"]["cpu_seconds"],
            "full_depth_16_center_e1_worker_cpu_seconds": e1["worker_cpu_seconds"],
            "full_depth_16_center_e1_audit_cpu_seconds": e1["audit_cpu_seconds"],
            "full_depth_16_center_e1_total_cpu_seconds": e1["total_cpu_seconds"],
        },
        "count_sensitivity": found, "count_sensitivity_is_physical_power": False,
        "historic_wall_timer_hashes_checked": archived_cost["historical_wall_reconciliation"]["timer_hashes_checked"],
        "historic_wall_added_to_cpu_budget": False,
        "missing_physical_component_cpu_seconds": {
            item: None for item in archived_cost["missing_physical_components"]
        },
        "physical_E2_opened": False, "physical_joint_power": None, "physical_false_approval_upper": None,
        "physical_total_cpu_hours_lower": None, "physical_total_cpu_hours_upper": None,
        "signed_confirmation_size": None, "all_cost_upper_certified": False,
        "may_open_development_b": False, "held": plan["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.projection), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
