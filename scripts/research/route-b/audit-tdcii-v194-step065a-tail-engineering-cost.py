#!/usr/bin/env python3
"""Combine engineering timings and frozen tail requirements without opening data streams."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom, norm


PROTOCOL_SHA256 = "cb53bc59bfaa49fa53a13756bc59c9ead34317b617658cee1504341120b138a0"
PARENT_CONFIG = Path("configs/research/route-b/v194-step065a-tail-design/protocol.json")
GAUSSIAN_CONFIGURATION = Path("configs/research/route-b/v193-step065a/protocol.json")
BUDGET_AUDIT = Path("scripts/research/route-b/audit-tdcii-v194-step065a-tail-feasibility.py")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def load_protocol(path):
    protocol, protocol_hash = read_json(path)
    check(protocol_hash == PROTOCOL_SHA256, "Changed engineering protocol")
    check(protocol["scope"] == "full_shape_synthetic_and_read_only_archive", "Unrecognized scope")
    for name, expected in protocol["pinned_inputs_sha256"].items():
        check(hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, f"Changed input: {name}")
    parent, _ = read_json(PARENT_CONFIG)
    old, old_hash = read_json(GAUSSIAN_CONFIGURATION)
    check(old_hash == parent["inputs_sha256"][str(GAUSSIAN_CONFIGURATION)], "Changed Gaussian registration")
    return protocol, parent, old


def load_budget_model():
    spec = importlib.util.spec_from_file_location("tail_budget_model", BUDGET_AUDIT)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def gaussian_tail_reference(configuration, parent):
    runner = configuration["physical_runner"]
    layout = configuration["layout"]
    low, high = layout["full_fft_bin_inclusive"]
    d = layout["full_real_dimension"]
    seed = np.random.SeedSequence([
        runner["tail_projection_root"], runner["root_roles"]["diagnostic_projection"],
    ])
    probes = np.random.Generator(np.random.PCG64(seed)).standard_normal((runner["tail_projection_count"], d))
    t = parent["thresholds_gaussian_absolute"]["0.99"]
    cells = np.arange(d).reshape(2, high - low + 1, 6)
    summary = {}
    for target in configuration["windows"]:
        selected = cells[:, np.asarray(target["fft_bins"]) - low].ravel()
        pair = probes[:2, selected]
        correlation = float(np.dot(*pair) / np.prod(np.linalg.norm(pair, axis=1)))
        width = math.sqrt(1 - correlation**2)

        def integrand(x):
            lo, hi = (t - correlation * x) / width, (t + correlation * x) / width
            return 2 * norm.pdf(x) * (norm.sf(lo) + norm.sf(hi))

        p, numerical_estimate = quad(integrand, t, np.inf, epsabs=1e-15, epsrel=1e-11)
        summary[target["id"]] = {
            "dimension": len(selected),
            "probe_correlation": correlation,
            "joint_probability": p,
            "reported_quadrature_absolute_error_estimate": numerical_estimate,
        }
    return summary


def positive_number(value, label):
    check(type(value) in (float, int) and math.isfinite(value) and value > 0,
          f"Non-positive or non-finite CPU timing: {label}")
    return float(value)


def read_projection(path, protocol):
    report, digest = read_json(path)
    check(report["protocol_sha256"] == PROTOCOL_SHA256, "Projection timing is for a different protocol")
    timings = report["timings"]
    plan = protocol["projection"]
    fixture = report["fixture"]
    check(report["held"] == protocol["held"] and report["physical_sample_size_certified"] is False,
          "Projection receipt scope changed")
    check(all(fixture[key] == plan[key] for key in ("source_count", "source_batches", "covariance_bands", "window_dimensions")),
          "Projection fixture shape changed")
    oracle, fallback = report["same_key_oracle"], report["forced_complete_observation_fallback"]
    check(oracle["marginal_mismatches"] == 0 and oracle["joint_mismatches"] == 0 and fallback["mismatches"] == 0
          and all(report["checkpoint"]["rejected"].values()), "Projection or checkpoint acceptance failed")
    repeat_counts = plan["benchmark_repeats"]
    setup = {}
    hot = {}
    for statistic in ("minimum", "median", "maximum"):
        setup[statistic] = sum(
            positive_number(timings[part]["cpu_seconds"][statistic], part)
            for part in ("factor_or_chart_setup", "source_projection_cache")
        )
        hot[statistic] = {
            r: positive_number(
                timings["draws"][str(r)]["combined_fast_path"]["cpu_seconds"][statistic], f"hot {r}"
            ) / r
            for r in repeat_counts
        }
    for part in ("factor_or_chart_setup", "source_projection_cache"):
        check(len(timings[part]["trials"]) >= plan["minimum_timing_trials"], f"Too few setup trials: {part}")
    for r in repeat_counts:
        draws = timings["draws"][str(r)]
        for part in ("keyed_draws_and_projection", "threshold_classification", "combined_fast_path"):
            check(len(draws[part]["trials"]) >= plan["minimum_timing_trials"], f"Too few trials at r={r}")
    forced_fallback_cpu = positive_number(
        timings["full_reference_or_fallback"]["forced_single_draw"]["cpu_seconds"]["median"], "forced fallback"
    )
    return setup, hot, forced_fallback_cpu, digest


def cost_interval(pairs, centers, measured_setup, measured_pair, limit, held_cost):
    spent = pairs * measured_pair + centers * measured_setup + held_cost
    available = limit - held_cost - pairs * measured_pair
    return {
        "measured_synthetic_component_projection_cpu_core_hours": spent / 3600,
        "maximum_cpu_seconds_per_center_at_measured_hot_rate": available / centers,
        "maximum_cpu_milliseconds_per_pair_at_measured_setup_rate":
            1000 * (limit - held_cost - centers * measured_setup) / pairs,
        "residual_cpu_core_hours_for_other_work": (limit - spent) / 3600,
        "paired_draws_remaining_after_measured_setup_if_no_other_cost":
            max(0, math.floor((limit - held_cost - centers * measured_setup) / measured_pair)),
        "fits_measured_components": spent <= limit,
    }


def build_report(args):
    protocol, parent, predecessor = load_protocol(args.protocol)
    setup, hot, fallback_cpu, projection_digest = read_projection(args.projection, protocol)
    boot, boot_digest = read_json(args.resampling)
    check(boot["protocol_sha256"] == PROTOCOL_SHA256, "Resampling timing is for a different protocol")
    check(boot["held"] == protocol["held"] and boot["physical_coverage_or_budget_certified"] is False,
          "Resampling receipt scope changed")
    check(boot["parent_agreement"]["interval_mismatches"] == 0 and boot["archive_agreement"]["interval_mismatches"] == 0
          and all(boot["parent_agreement"]["checkpoint_negative_checks"].values()), "Resampling acceptance failed")
    measured_boot = {}
    for row in boot["scale_runs"]:
        n = row["centers"]
        check(n not in measured_boot and n in protocol["resampling"]["scale_centers"],
              "Unexpected bootstrap timing center count")
        check(row["bootstrap_draws"] == protocol["resampling"]["scale_bootstrap_draws"],
              "Unexpected bootstrap scale")
        measured_boot[n] = positive_number(row["cpu_seconds"], "bootstrap subset")
    check(set(measured_boot) == set(protocol["resampling"]["scale_centers"]),
          "Incomplete bootstrap timings")
    model = load_budget_model()
    design = protocol["cost"]
    layers = design["layers"]
    check(layers == len(parent["layers"]), "Changed layer count")
    budget = 3600 * design["budget_cpu_core_hours"]
    analytical = gaussian_tail_reference(predecessor, parent)
    rate = analytical["f395-0"]["joint_probability"]
    check(math.isclose(rate, design["full_g_joint_scenario_probability"], rel_tol=1e-9),
          "Recomputed frozen Gaussian scenario disagrees")
    events = parent["thresholds"]["minimum_events_for_certification"]
    minimum_centers = parent["thresholds"]["minimum_centers_with_event"]
    power = design["target_joint_g_count_power"]
    layer_floor = model.minimum_iid_observations(rate, events, power)
    joint_floor = model.minimum_iid_observations(rate, events, power**(1 / layers))
    max_r = max(protocol["projection"]["benchmark_repeats"])
    z_bonferroni = float(norm.isf(parent["comparison"]["alpha"] / (2 * parent["comparison"]["tail_family_endpoints"])))
    rows = []
    for n, r in design["candidate_allocations_per_layer"]:
        centers, pairs = layers * n, layers * n * r
        subset_cpu = measured_boot.get(n)
        # Only subtract measured subset costs where the center count was timed.
        reserve = 0 if subset_cpu is None else subset_cpu * layers
        hot_size = min(r, max_r)
        rates = {key: hot[key][hot_size] for key in hot}
        g = model.clustered_count_sensitivity(n, r, rate, 0, events, minimum_centers)
        median_cost = cost_interval(pairs, centers, setup["median"], rates["median"], budget, reserve)
        residual = median_cost["residual_cpu_core_hours_for_other_work"]
        rows.append({
            "centers_per_layer": n,
            "pairs_per_center": r,
            "total_centers": centers,
            "total_paired_observations": pairs,
            "gaussian_per_layer_count_probability": g["probability_of_both_count_gates"],
            "gaussian_13_layer_count_probability_if_independent":
                g["probability_of_both_count_gates"]**layers,
            "pressure_scenarios_not_physical_P_estimates": [
                {
                    "icc": icc,
                    "g_rate_used_as_hypothetical_clustered_joint_rate": rate,
                    "per_layer_joint_count_probability": model.clustered_count_sensitivity(
                        n, r, rate, icc, events, minimum_centers
                    )["probability_of_both_count_gates"],
                    "marginal_p_0_001_bonferroni_normal_halfwidth":
                        z_bonferroni * math.sqrt(.001 * .999 * (1 + (r - 1) * icc) / (n * r)),
                }
                for icc in parent["planning"]["icc_scenarios"]
            ],
            "hot_batch_size_measured": hot_size,
            "reuse_measured_hot_blocks_at_larger_r": r > hot_size,
            "measured_bootstrap_subset_cpu_seconds_per_layer": subset_cpu,
            "included_measured_bootstrap_subset_cpu_core_hours": reserve / 3600,
            "theoretical_pair_only_cpu_milliseconds": 1000 * budget / pairs,
            "theoretical_center_only_cpu_seconds": budget / centers,
            "at_measured_synthetic_minima": cost_interval(
                pairs, centers, setup["minimum"], rates["minimum"], budget, reserve
            ),
            "at_measured_synthetic_medians": median_cost,
            "fallback_fraction_ceiling_if_all_positive_remaining_budget_paid_for_forced_fixture_fallback":
                min(1.0, max(0.0, residual * 3600 / (pairs * fallback_cpu))),
            "at_measured_synthetic_maxima": cost_interval(
                pairs, centers, setup["maximum"], rates["maximum"], budget, reserve
            ),
        })
    return {
        "protocol_sha256": PROTOCOL_SHA256,
        "projection_receipt_sha256": projection_digest,
        "resampling_receipt_sha256": boot_digest,
        "budget_cpu_core_hours": design["budget_cpu_core_hours"],
        "physical_feasibility_certified": False,
        "formal_sample_size_nominated": False,
        "measured_synthetic_setup_cpu_seconds_per_center": setup,
        "measured_synthetic_hot_cpu_seconds_per_pair_by_repeats": hot,
        "measured_bootstrap_subset_cpu_seconds_per_layer_by_centers": measured_boot,
        "measured_single_forced_full_reference_fallback_cpu_seconds": fallback_cpu,
        "analytic_matched_gaussian_reference": analytical,
        "analytic_reference_scope": (
            "Matched Gaussian, certified whitened chart and frozen original unit probes. "
            "Analytic rates and count power do not certify physical replay or replace empirical gates."
        ),
        "full_band_minimum_pairs_per_layer_for_single_count_power_0_80": layer_floor,
        "full_band_minimum_pairs_per_layer_for_equal_independent_13_layer_count_power_0_80": joint_floor,
        "full_band_original_grid_max_single_count_power": float(binom.sf(events - 1, 512 * 64, rate)),
        "projections": rows,
        "accounting": (
            "Charges synthetic chart plus projection cache once per center and measured hot path "
            "once per paired realization. Subtracts one measured resampling subset per stratum "
            "only at matched center counts. Summed stage extrema describe observed trial ranges, "
            "not confidence bounds. r beyond the timing grid reuses 128-pair timing. "
            "Fallback ceilings are optimistic CPU accounting, without estimating its physical rate."
        ),
        "unmeasured": [
            "Rebuilt physical chart, coefficients and per-stratum fallback distribution",
            "Full-family resampling including all windows and both laws",
            "Full fourth tensor, fixed-observation scores and independent physical review",
            "Production cold input custody and contention",
        ],
        "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--projection", required=True, type=Path)
    parser.add_argument("--resampling", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = build_report(args)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
