"""Development-only variance and tail precision planning for v1.9.3 item 06.5."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import beta

from tdcii_065_moment_audit import FIELDS, require, verified_endpoint_row, validate_registration


def percentile_order_statistics(draws, alpha, confidence=0.95):
    """Binomial order-statistic rank range for a simulated bootstrap tail."""
    from scipy.stats import binom

    lower, upper = binom.ppf([(1 - confidence) / 2, (1 + confidence) / 2], draws, alpha)
    return {
        "bootstrap_draws": draws, "tail_probability": alpha,
        "expected_order_from_upper": float(draws * alpha),
        "order_from_upper_95pct": [int(lower), int(upper)],
    }


def estimated_sample_size(means, std, design_effect, minimum_improvement, alpha, power, minimum):
    """Nomination only. A disjoint B cohort must test the actual interval."""
    standard = NormalDist()
    z = standard.inv_cdf(1 - alpha) + standard.inv_cdf(power)
    maximum_effect = np.minimum(-means - minimum_improvement, design_effect - minimum_improvement)
    outputs = []
    for effect, deviation in zip(maximum_effect.flat, std.flat):
        if effect <= 0:
            outputs.append(None)
        else:
            needed = (z * deviation / effect) ** 2
            outputs.append(max(minimum, int(math.ceil(needed))) if math.isfinite(needed) else None)
    return np.asarray(outputs, dtype=object).reshape(means.shape).tolist()


def propose(protocol, panel, options):
    names = validate_registration(protocol, panel)
    require(protocol["phase"] == "development_A", "Nomination consumes development A only")
    require(options["decision_policy"] == "independent_B_required", "Design policy changed")
    require(options["minimum_centers_by_layer"] >= 16, "Too few minimum independent centers")
    windows = protocol["windows"]
    strata = protocol["strata"]
    alpha = .05 / (8 * len(windows) * len(strata))
    minimum = options["minimum_centers_by_layer"]
    power = options["joint_power_lower"]
    require(.80 <= power < 1.0, "Invalid joint-power target")
    # Worst marginal allocation gives a starting design; actual joint-power
    # evaluation under the shared bootstrap remains a separate prerequisite.
    marginal_power = 1.0 - (1.0 - power) / (8 * len(windows) * len(strata))

    groups, blockers = {}, []
    planned_max = 0
    resource_nominee = None
    for group in strata:
        layer = group["id"]
        groups[layer] = {}
        needed_this_layer = []
        for window in windows:
            window_id = window["id"]
            rows = [c for c in panel["centers"] if c["layer"] == layer and window_id in c["windows"]]
            if len(rows) < 3 or len(rows) != group["centers"]:
                blockers.append([layer, window_id, "missing_development_centers"])
                groups[layer][window_id] = {"observed_development_centers": len(rows)}
                continue
            output = [verified_endpoint_row(c["windows"][window_id], window, names, c["theta"]) for c in rows]
            central = np.stack([r["estimate"] for r in output])
            bounded = np.stack([r["upper"] for r in output])
            mean = bounded.mean(axis=0)
            std = bounded.std(axis=0, ddof=1)
            effects = np.asarray(options["scientific_improvement"][window_id], dtype=float)
            require(effects.shape == (4,) and np.isfinite(effects).all() and np.all(effects > 0),
                    "Predeclared scientific effect must be positive for every endpoint")
            minimum_effect = np.asarray(options["minimum_scientific_improvement"][window_id], dtype=float)
            require(minimum_effect.shape == (4,) and np.all(np.isfinite(minimum_effect))
                    and np.all(minimum_effect > 0) and np.all(effects > minimum_effect),
                    "Planning effect must exceed the frozen scientific improvement")
            n = estimated_sample_size(mean, std, effects, minimum_effect, alpha, marginal_power, minimum)
            needed_this_layer.extend(x for row in n for x in row)
            all_endpoints = bounded.reshape(len(rows), -1)
            sd_flat = std.ravel()
            correlations = np.full((8, 8), np.nan)
            good = sd_flat > 0
            if good.any():
                correlations[np.ix_(good, good)] = np.corrcoef(all_endpoints[:, good], rowvar=False)
            centered = all_endpoints - all_endpoints.mean(axis=0)
            # A max fraction near 1 indicates an isolated high-leverage center.
            square_sum = (centered**2).sum(axis=0)
            max_leverage = np.divide((centered**2).max(axis=0), square_sum,
                                     out=np.zeros(8), where=square_sum > 0)
            worst = np.argmax(np.abs(centered), axis=0)
            if any(value is None for row in n for value in row):
                blockers.append([layer, window_id, "observed_margin_not_above_frozen_minimum_improvement"])
            groups[layer][window_id] = {
                "observed_development_centers": len(rows),
                "center_estimate_mean_by_seed": central.mean(axis=0).tolist(),
                "conservative_center_mean_by_seed": mean.tolist(),
                "center_std_by_seed": std.tolist(),
                "maximum_center_leverage_fraction": max_leverage.reshape(2, 4).tolist(),
                "worst_influence_id_by_seed": np.asarray(
                    [rows[int(k)]["id"] for k in worst]
                ).reshape(2, 4).tolist(),
                "center_endpoint_correlation": [[float(x) if math.isfinite(x) else None for x in row]
                                                for row in correlations],
                "heuristic_required_centers_by_seed": n,
            }
        if needed_this_layer and all(value is not None for value in needed_this_layer):
            planned_max = max(planned_max, max(needed_this_layer))
    allowed = options["candidate_centers_per_layer"]
    require(len(allowed) and sorted(set(allowed)) == allowed and allowed[0] == minimum and
            allowed[-1] == options["maximum_centers_by_layer"], "Sample-size candidate grid is invalid")
    if planned_max > allowed[-1]:
        blockers.append(["all", "all", "resource_ceiling_below_nominal_sample_size"])
    elif planned_max:
        resource_nominee = next(x for x in allowed if x >= planned_max)
    if options.get("estimated_seconds_per_center_window") and resource_nominee is not None:
        est = resource_nominee * len(strata) * sum(
            options["estimated_seconds_per_center_window"][window["id"]] for window in windows
        )
    else:
        est = None
    if est is not None and est > options["resource_budget_core_seconds"]:
        blockers.append(["all", "all", "estimated_core_time_above_budget"])
    return {
        "status": "development_A",
        "groups": groups, "family_fields": FIELDS, "blockers": blockers,
        "heuristic_balanced_centers_per_layer": planned_max or None,
        "nominal_grid_centers_per_layer": resource_nominee,
        "would_authorize_sample_size": False,
        "estimated_candidate_core_seconds": est,
        "per_endpoint_design_power_assumption": marginal_power,
        "bootstrap_tail_resolution": percentile_order_statistics(protocol["bootstrap_draws"], alpha),
        "eligible_to_nominate_development_b": not blockers,
        "authorizes_formal_confirm": False,
        "analytical_moments_realizations_per_center": 1,
        "bootstrap_indices_and_implementation_shared_across_seeds_and_windows": True,
        "next_required": "Independent null/strong-skew/leverage error and joint alternative power replay in development B",
    }


def quantile_tail_precision(event_probability, confidence, required_tail_count, error_rate_upper,
                            effective_event_counts=None, independent_units=None):
    """Binomial planning with optional registered independent trial count.

    Treat this result as planning when per-center observations are clustered.
    The actual simultaneous interval must use registered analytical or
    whole-center paired tail statistics, including the declared joint events.
    """
    require(0 < event_probability < 1 and 0 < confidence < 1, "Invalid event probability")
    require(required_tail_count > 0 and error_rate_upper > 0, "Invalid precision targets")
    result = {
        "event_probability": event_probability,
        "independent_observations_for_expected_event_count": math.ceil(required_tail_count / event_probability),
        "required_effective_event_count": required_tail_count,
    }
    if independent_units is not None:
        k, n = effective_event_counts, independent_units
        require(isinstance(k, int) and isinstance(n, int) and 0 <= k <= n and n > 0,
                "Invalid count of independent units")
        tail = (1 - confidence) / 2
        lo = float(beta.ppf(tail, k, n - k + 1)) if k else 0.
        hi = float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.
        result.update(exact_interval=[lo, hi], effective_events=k, independent_units=n,
                      precision_pass=bool(k >= required_tail_count and (hi - lo) / 2 <= error_rate_upper))
    return result


def evaluate_design_trials(null_case_results, alternative_case_results, family_error=.05):
    """Independent B trial summaries. Validation simulation must supply complete IDs."""
    cases = null_case_results + alternative_case_results
    names = [record["id"] for record in cases]
    require(null_case_results and alternative_case_results and len(names) == len(set(names)),
            "Missing or duplicate calibration scenarios")
    alpha = family_error / len(cases)
    null_outputs, alt_outputs = [], []
    for cases, positive, output in ((null_case_results, False, null_outputs),
                                    (alternative_case_results, True, alt_outputs)):
        for row in cases:
            n, passed = row["trial_count"], row["pass_count"]
            require(isinstance(n, int) and isinstance(passed, int) and 0 <= passed <= n and n > 0,
                    "Impossible calibration trial counts")
            bound = (float(beta.ppf(alpha, passed, n - passed + 1)) if passed else 0.) if positive else (
                float(beta.ppf(1 - alpha, passed + 1, n - passed)) if passed < n else 1.)
            output.append({**row, "one_sided_simultaneous_alpha": alpha,
                           "power_lower" if positive else "false_pass_upper": bound})
    return {
        "null": null_outputs,
        "alternative": alt_outputs,
        "maximum_null_false_pass_upper": max(x["false_pass_upper"] for x in null_outputs),
        "minimum_alternative_power_lower": min(x["power_lower"] for x in alt_outputs),
        "design_statistical_pass": all(x["false_pass_upper"] <= .05 for x in null_outputs)
                                   and all(x["power_lower"] >= .80 for x in alt_outputs),
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--plan", required=True, type=Path)
    args.add_argument("--panel", required=True, type=Path)
    args.add_argument("--design", required=True, type=Path)
    args.add_argument("--output", required=True, type=Path)
    cfg = args.parse_args()
    raw = [p.read_bytes() for p in (cfg.plan, cfg.panel, cfg.design)]
    result = propose(*map(json.loads, raw))
    result["input_sha256"] = [hashlib.sha256(x).hexdigest() for x in raw]
    cfg.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
