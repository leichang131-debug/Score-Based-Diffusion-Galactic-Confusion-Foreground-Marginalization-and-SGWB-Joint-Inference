#!/usr/bin/env python3
"""Recompute E6 sample-size and cost sensitivities without opening any stream."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import betabinom, binom, norm


PROTOCOL_SHA256 = "4677823e1a13cc5d9f336cf35ed054aadd1b93752798e2a65384d12b9e3170fc"
PREDECESSOR = Path("configs/research/route-b/v193-step065a/protocol.json")
PREDECESSOR_SHA256 = "8d86c462f20210c3194d44058ff517dcdfb9554ce41b116c47559ed56f331976"
ARCHIVED_AUDIT = Path("results/research/route-b/v193-step065a/independent-verification.json")
ARCHIVED_AUDIT_SHA256 = "1c4640d8ebd92f57ec5d8037625e360010064ab3d42ddd44ae54a12c7ab10de8"
PLANNING = {
    "rates": [0.01, 0.001, 0.0001],
    "icc_scenarios": [0, 0.01, 0.05, 0.1],
    "count_power_target": 0.8,
    "family_alpha": 0.05,
    "grid_centers_per_layer": [32, 64, 128, 256, 512],
    "grid_pairs_per_center": [16, 32, 64],
    "full_band_cpu_core_hours": 48,
    "development_proxy_pairs_per_center": 16,
}


def read_json(path, expected_digest=None):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"Pinned input digest mismatch for {path}")
    return json.loads(content), digest


def minimum_iid_observations(rate, threshold, required_power):
    lower = threshold - 1
    upper = threshold
    while binom.sf(threshold - 1, upper, rate) < required_power:
        upper *= 2
    while upper - lower > 1:
        midpoint = (lower + upper) // 2
        if binom.sf(threshold - 1, midpoint, rate) >= required_power:
            upper = midpoint
        else:
            lower = midpoint
    return upper


def clustered_count_sensitivity(centers, repeats, rate, icc, event_minimum, center_minimum):
    """Compute the exact marginal probabilities under the selected cluster model.

    Positive-center count is binomial. Conditional on that count, positive
    within-center event counts are independent draws from a truncated count PMF.
    Convolution accumulates overflow in the last bin to preserve small tail masses.
    """
    per_center_count = np.arange(repeats + 1)
    if icc == 0:
        mass = binom.pmf(per_center_count, repeats, rate)
    else:
        concentration = 1 / icc - 1
        mass = betabinom.pmf(per_center_count, repeats, rate * concentration, (1 - rate) * concentration)
    mass /= math.fsum(mass)
    positive_probability = math.fsum(mass[1:])
    conditional_positive_mass = mass / positive_probability
    conditional_positive_mass[0] = 0

    accumulated = np.zeros(event_minimum + 1)
    accumulated[0] = 1
    positive_centers_for_guarantee = max(event_minimum, center_minimum)
    raw_count_probability = binom.sf(event_minimum - 1, centers, positive_probability)
    both_probability = binom.sf(positive_centers_for_guarantee - 1, centers, positive_probability)
    for positive_centers in range(1, min(centers, positive_centers_for_guarantee - 1) + 1):
        convolution = np.convolve(accumulated, conditional_positive_mass)
        accumulated = convolution[:event_minimum + 1].copy()
        accumulated[event_minimum] = math.fsum(convolution[event_minimum:])
        weighted_tail = accumulated[event_minimum] * binom.pmf(positive_centers, centers, positive_probability)
        if positive_centers < event_minimum:
            raw_count_probability += weighted_tail
        if positive_centers >= center_minimum:
            both_probability += weighted_tail

    if not 0 <= both_probability <= raw_count_probability + 2e-12 or raw_count_probability > 1 + 2e-12:
        raise ArithmeticError("Invalid clustered event probability")
    if icc == 0 and not math.isclose(
        raw_count_probability, binom.sf(event_minimum - 1, centers * repeats, rate), rel_tol=2e-11, abs_tol=2e-15
    ):
        raise ArithmeticError("Cluster convolution fails independent Bernoulli count identity")
    return {
        "probability_of_any_event_per_center": positive_probability,
        "expected_occupied_centers": centers * positive_probability,
        "probability_of_event_count_gate": float(min(raw_count_probability, 1)),
        "probability_of_occupied_center_gate": float(binom.sf(center_minimum - 1, centers, positive_probability)),
        "probability_of_both_count_gates": float(min(both_probability, 1)),
    }


def cost_frontier(centers_per_layer, r, layers, fixed_y_min, endpoints_min, budget):
    centers = centers_per_layer * layers
    pairs = centers * r
    one_core_wall_proxy = layers * (fixed_y_min + (centers_per_layer - 1) * endpoints_min)
    center_limit = budget / centers
    return {
        "center_count_all_layers": centers,
        "pair_count_all_layers": pairs,
        "required_budget_inequality": "centers * (CPU_s_per_center + pairs_per_center * CPU_s_per_pair) + reducer_CPU_s + audit_CPU_s <= budget_CPU_s",
        "overhead_free_cpu_s_per_center_for_setup_and_all_pairs": center_limit,
        "overhead_free_cpu_s_per_pair_if_center_setup_is_free": budget / pairs,
        "frontier_before_reducer_and_audit_cpu_costs": [
            {
                "fraction_allocated_to_center_setup": fraction,
                "maximum_setup_cpu_s_per_center": fraction * center_limit,
                "remaining_cpu_s_per_pair": (1 - fraction) * budget / pairs,
            }
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)
        ],
        "archived_one_core_wall_proxy_hours_with_zero_extra_pair_cost": one_core_wall_proxy / 3600,
        "archived_proxy_exceeds_budget_even_without_added_pair_cost": one_core_wall_proxy > budget,
        "measured_new_workflow_core_cpu_cost": None,
    }


def run(protocol_path, repo):
    protocol, protocol_digest = read_json(protocol_path, PROTOCOL_SHA256)
    predecessor, _ = read_json(repo / PREDECESSOR, PREDECESSOR_SHA256)
    previous_audit, _ = read_json(repo / ARCHIVED_AUDIT, ARCHIVED_AUDIT_SHA256)
    if previous_audit["protocol_sha256"] != PREDECESSOR_SHA256:
        raise ValueError("Archived timing evidence is bound to a different protocol")
    planning = protocol["planning"]
    if any(planning.get(name) != value for name, value in PLANNING.items()):
        raise ValueError("E6 planning assumptions differ from the frozen design")
    design = predecessor["design"]
    tail = predecessor["physical_runner"]
    grid_centers = design["design_candidates_centers_per_layer"]
    grid_repeats = design["design_candidates_pairs_per_center"]
    budget_hours = design["maximum_projected_full_band_cpu_hours"]
    layers = [row["id"] for row in predecessor["center_layers"]]
    windows = [row["id"] for row in predecessor["windows"]]
    probes = tail["tail_projection_count"]
    laws = ["G", "P"]
    comparison = protocol["comparison"]
    expected_family = len(layers) * len(windows) * len(laws) * (probes * len(tail["tail_probs"]) + 1)
    if (
        expected_family != comparison["tail_family_endpoints"]
        or planning["family_alpha"] != comparison["alpha"]
        or design["development_a"]["draws_per_center"] != planning["development_proxy_pairs_per_center"]
        or grid_centers != planning["grid_centers_per_layer"]
        or grid_repeats != planning["grid_pairs_per_center"]
        or budget_hours != planning["full_band_cpu_core_hours"]
        or layers != protocol["layers"]
        or windows != list(protocol["windows"])
        or laws != protocol["laws"]
        or tail["tail_precision"] != protocol["thresholds"]
        or protocol["authorization"] != "synthetic_and_read_only_design"
        or protocol["inputs_sha256"][str(PREDECESSOR)] != PREDECESSOR_SHA256
        or protocol["inputs_sha256"][str(ARCHIVED_AUDIT)] != ARCHIVED_AUDIT_SHA256
    ):
        raise ValueError("E6 scope, family, grid, or historical evidence differs from the frozen design")

    precision = tail["tail_precision"]
    event_minimum = precision["minimum_events_for_certification"]
    center_minimum = precision["minimum_centers_with_event"]
    count_power_target = planning["count_power_target"]
    budget_cpu_seconds = budget_hours * 3600
    alpha = planning["family_alpha"]
    multiplier = float(norm.isf(alpha / (2 * expected_family)))
    evidence = previous_audit["sample_size_development_only"]["in_domain_observed_cost"]
    mode_times = evidence["wall_seconds_by_mode"]
    fixed_y_min = mode_times["fixed_y_and_scores"]["observed_minimum_wall_seconds"]
    endpoints_min = mode_times["endpoints"]["observed_minimum_wall_seconds"]
    rows = []
    scenarios = [
        ("0.99", planning["rates"][0], precision["max_probability_halfwidth"]["0.99"]),
        ("0.999", planning["rates"][1], precision["max_probability_halfwidth"]["0.999"]),
        ("joint", planning["rates"][2], comparison["joint_probability_halfwidth"]),
    ]
    for n in grid_centers:
        for r in grid_repeats:
            scenario_rows = []
            for endpoint_name, rate, max_halfwidth in scenarios:
                for icc in planning["icc_scenarios"]:
                    design_effect = 1 + (r - 1) * icc
                    halfwidth = multiplier * math.sqrt(rate * (1 - rate) * design_effect / (n * r))
                    count = clustered_count_sensitivity(n, r, rate, icc, event_minimum, center_minimum)
                    scenario_rows.append({
                        "endpoint": endpoint_name,
                        "hypothetical_marginal_event_rate": rate,
                        "within_center_icc": icc,
                        "expected_event_count": n * r * rate,
                        "design_effect": design_effect,
                        "variance_effective_n_for_mean_only": n * r / design_effect,
                        "illustrative_probability_halfwidth": halfwidth,
                        "maximum_probability_halfwidth": max_halfwidth,
                        "passes_illustrative_count_and_width_screen": (
                            count["probability_of_both_count_gates"] >= count_power_target and halfwidth <= max_halfwidth
                        ),
                        **count,
                    })
            cost = cost_frontier(n, r, len(layers), fixed_y_min, endpoints_min, budget_cpu_seconds)
            archived = evidence["optimistic_observed_wall_core_hour_proxy_from_endpoint_and_fixed_y_mins"][str(n)]
            if not math.isclose(archived, cost["archived_one_core_wall_proxy_hours_with_zero_extra_pair_cost"], rel_tol=1e-12):
                raise ArithmeticError("Archived timing proxy replay disagrees")
            rows.append({
                "centers_per_layer": n,
                "pairs_per_center": r,
                "pair_count_per_layer": n * r,
                "all_iid_endpoint_scenarios_pass_illustrative_screen": all(
                    row["passes_illustrative_count_and_width_screen"]
                    for row in scenario_rows if row["within_center_icc"] == 0
                ),
                "all_cluster_scenarios_pass_illustrative_screen": all(
                    row["passes_illustrative_count_and_width_screen"] for row in scenario_rows
                ),
                "cost": cost,
                "endpoint_sensitivities": scenario_rows,
            })
    iid_minima = []
    max_pairs = max(row["pair_count_per_layer"] for row in rows)
    for endpoint_name, rate, _ in scenarios:
        observations = minimum_iid_observations(rate, event_minimum, count_power_target)
        planning_centers = math.ceil(observations / max(grid_repeats))
        iid_minima.append({
            "endpoint": endpoint_name,
            "hypothetical_marginal_event_rate": rate,
            "minimum_independent_observations_for_raw_count_power": observations,
            "probability_at_preceding_count": float(binom.sf(event_minimum - 1, observations - 1, rate)),
            "probability_at_minimum_count": float(binom.sf(event_minimum - 1, observations, rate)),
            "max_grid_observations_per_layer": max_pairs,
            "raw_count_power_at_max_grid": float(binom.sf(event_minimum - 1, max_pairs, rate)),
            "centers_per_layer_at_maximum_grid_repeats": planning_centers,
            "outside_center_grid": planning_centers > max(grid_centers),
            "archived_one_core_wall_proxy_hours_at_these_centers": cost_frontier(
                planning_centers, max(grid_repeats), len(layers), fixed_y_min, endpoints_min, budget_cpu_seconds
            )["archived_one_core_wall_proxy_hours_with_zero_extra_pair_cost"],
        })
    return {
        "stage": "v1.9.4 06.5a E6",
        "protocol_sha256": protocol_digest,
        "predecessor_protocol": {"path": str(PREDECESSOR), "sha256": PREDECESSOR_SHA256},
        "archived_timing_evidence": {"path": str(ARCHIVED_AUDIT), "sha256": ARCHIVED_AUDIT_SHA256},
        "physical_or_sealed_streams_read": False,
        "new_simulated_draws": 0,
        "planning_assumptions": planning,
        "probability_interval_family_size": expected_family,
        "joint_probability_halfwidth_design_guard": comparison["joint_probability_halfwidth"],
        "layers": layers,
        "windows": windows,
        "laws": laws,
        "probes_per_window_and_law": probes,
        "family_construction": "One probability interval per layer × window × law × (24 projections × 2 levels + 1 joint event)",
        "nominal_grid": {"centers_per_layer": grid_centers, "pairs_per_center": grid_repeats},
        "minimum_count_per_endpoint": {"events": event_minimum, "independent_centers": center_minimum},
        "absolute_gaussian_thresholds": protocol["thresholds_gaussian_absolute"],
        "iid_raw_count_minima": iid_minima,
        "cluster_count_method": "Independent centers with beta-binomial counts within each center, iid Bernoulli at ICC zero. Analytic convolution evaluates both raw count and contributing-center floors marginally.",
        "joint_rate_interpretation": "0.0001 is illustrative for independent 1% directions, not a measured rate or an assumption about the physical directions.",
        "halfwidth_method": "Illustrative Bonferroni-normal probability halfwidth with beta-binomial variance inflation. It does not certify tails or estimate the parent-family false-pass rate.",
        "halfwidth_multiplier": multiplier,
        "independent_center_paired_mean_variance": {
            "formula": "Var(mean paired difference) = (between_center_variance + within_center_variance / repeats) / centers",
            "between_center_variance_estimated": False,
            "within_center_variance_estimated": False,
            "variance_ratio_interpretation": "For fixed total marginal variance and ICC rho, the fraction is (rho + (1-rho)/repeats)/centers. The event ICC grid is illustrative and does not estimate the ICC of the paired endpoint differences.",
        },
        "cost_budget_cpu_core_hours": budget_hours,
        "cost_budget_cpu_core_seconds": budget_cpu_seconds,
        "archived_measurand": "Measured wall seconds in the previous developer A physical runner for 16 G/P pairs per center across windows",
        "archived_measured_wall_seconds_by_mode": mode_times,
        "archived_measured_center_median_wall_seconds": evidence["median_wall_seconds_per_center_all_windows"],
        "wall_proxy_assumptions": "Endpoint-mode minimum for n-1 centers and fixed-y-and-scores mode minimum for one center in each layer, conversion to one-core hours as an engineering proxy only. No marginal cost charged above 16 pairs per center, no reducer or audit cost charged. Neither a lower bound on the optimized workflow nor measured CPU time.",
        "required_cost_measurement": "Measure summed process and worker CPU time separately for deterministic center setup, pair generation and projection, reducer and independent replay. Keep full-coordinate tensor and projected-tail costs distinct.",
        "grid": rows,
        "grid_rows_with_all_iid_scenarios_planning_pass": sum(row["all_iid_endpoint_scenarios_pass_illustrative_screen"] for row in rows),
        "grid_rows_with_all_cluster_scenarios_planning_pass": sum(row["all_cluster_scenarios_pass_illustrative_screen"] for row in rows),
        "sample_size_nominated": False,
        "authorizes_development_b": False,
        "authorizes_confirmation": False,
        "decision": "No feasible design can be signed on current evidence. Physical rates and center heterogeneity are unknown, so this does not prove that every conceivable physical design is infeasible. Calibrate whole-center interval false approval and joint power using a separately authorized independent development protocol, then revisit sample size and measured CPU costs prospectively.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    report = run(args.protocol, args.repo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
