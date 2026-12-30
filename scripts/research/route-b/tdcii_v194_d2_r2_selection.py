"""Prespecified paired episode screen and sample-size lock for D2 round 2."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm, t

from tdcii_v194_d2_r2_common import (
    PROTOCOL_SHA256, SELECTION_SCHEMA, STAGE_SCRIPTS, digest, engineering_record,
    load_protocol, read_json, require, stream_key, validate_advance, write_json,
)


def arm_key(kind, eta):
    return f"{kind}_{eta:.2f}"


def validate_weak(protocol, advance_path, path, phase, expected_etas, n):
    receipt = read_json(path)
    role = f"weak_{phase}"
    check = (
        receipt["protocol_sha256"] == PROTOCOL_SHA256,
        receipt["advance_sha256"] == digest(advance_path),
        receipt["implementation_sha256"] == digest(Path(__file__).parent / STAGE_SCRIPTS["weak"]),
        receipt["phase"] == phase,
        receipt["stream_key"] == stream_key(protocol, role),
        receipt["held"] == protocol["held"],
    )
    require(all(check), f"Changed or foreign weak {phase} receipt")
    families = receipt["families"]
    spec = protocol["weak"]
    require(families.keys() == set(spec["families"]), "Incomplete family denominator")
    coverage = {"baseline"} | {arm_key(kind, eta) for kind in ("relative", "uniform") for eta in expected_etas}
    for family, rows in families.items():
        require(len(rows) == n, f"Incomplete denominator for {family}")
        require(len({row["episode_id"] for row in rows}) == n, f"Duplicate episode ID for {family}")
        for row in rows:
            require(row["arms"].keys() == coverage, f"Incomplete paired arm denominator for {family}")
            for values in row["arms"].values():
                require(isinstance(values["guards_passed"], bool), f"Invalid optimizer gate in {family}")
                for name in ("excess", "undershoot", "tensor", "probe", "zero_tensor", "zero_trace", "zero_probe"):
                    value = values[name]
                    require(math.isfinite(value) and value >= 0., f"Invalid {name} in {family}")
    return receipt


def paired_limits(samples, alpha):
    """One-sided t lower bound for equal-weight independent strata of episode contrasts."""
    sizes = np.asarray([len(row) for row in samples])
    means = np.asarray([np.mean(row) for row in samples])
    variances = np.asarray([np.var(row, ddof=1) for row in samples])
    components = variances / sizes / len(samples)**2
    variance = float(components.sum())
    center = float(means.mean())
    if variance == 0:
        return center, center, 0., None
    degrees = variance**2 / float((components**2 / (sizes-1)).sum())
    lower = center - t.ppf(1-alpha, degrees) * math.sqrt(variance)
    return center, float(lower), variance, degrees


def screen(families, spec, eta):
    relative_key = arm_key("relative", eta)
    uniform_key = arm_key("uniform", eta)
    primary = spec["primary_families"]
    baselines, adjusted, variance = [], [], []
    details = {}
    risk_gates = []
    optimizer_gates = []
    for name, rows in families.items():
        original, candidate, uniform = ([row["arms"][key] for row in rows]
                                        for key in ("baseline", relative_key, uniform_key))
        optimizer_gates.extend(row["guards_passed"] for group in (original, candidate, uniform) for row in group)
        if name == "exact_zero":
            null = {}
            for metric, cap in spec["zero_absolute_caps"].items():
                vals, refs = ([x[f"zero_{metric}"] for x in group] for group in (candidate, original))
                absolute = spec["zero_absolute_margins"][metric]
                worst_gap = max(v - r - max(absolute, r*spec["zero_relative_margin"])
                                for v,r in zip(vals, refs, strict=True))
                passed = max(*vals,*refs) <= cap and worst_gap <= 0.
                null[metric] = {"candidate_max": max(vals), "baseline_max": max(refs), "abs_cap": cap,
                                "worst_noninferiority_slack": worst_gap, "passed": passed}
                risk_gates.append(passed)
            details[name] = {"zero_guard": null}
            continue
        tests = ("tensor", "probe", "undershoot") if name in primary else ("tensor", "probe")
        row_detail = {"noninferiority": {}}
        for metric in tests:
            v, r = (float(np.mean([x[metric] for x in group])) for group in (candidate, original))
            upper = r + max(spec["strong_absolute_margin"], r*spec["strong_relative_margin"])
            row_detail["noninferiority"][metric] = {"value": v, "baseline": r, "limit": upper, "passed": v <= upper}
            risk_gates.append(v <= upper)
        if name in primary:
            base, value, uni = (np.asarray([x["excess"] for x in group])
                                for group in (original, candidate, uniform))
            differences = (1-spec["weak_improvement_min"])*base - value
            adjusted.append(differences)
            variance.append(float(np.var(differences, ddof=1)))
            base_mean, value_mean, uniform_mean = (float(np.mean(x)) for x in (base, value, uni))
            baselines.append(base_mean)
            row_detail.update({"baseline_excess": base_mean, "relative_excess": value_mean,
                               "matched_uniform_excess": uniform_mean,
                               "relative_improvement": (base_mean-value_mean)/base_mean if base_mean else None,
                               "adjusted_difference_sample_variance": variance[-1]})
        details[name] = row_detail
    center, lower, var_mean, df = paired_limits(adjusted, spec["alpha"])
    improvement = all(details[name]["relative_improvement"] is not None
                      and details[name]["relative_improvement"] >= spec["weak_improvement_min"] for name in primary)
    advantage = float(np.mean([details[name]["matched_uniform_excess"]-details[name]["relative_excess"] for name in primary]))
    passed = bool(lower >= 0 and improvement and advantage > 0 and all(risk_gates) and all(optimizer_gates))
    return {
        "eta": eta, "passed": passed, "family": details,
        "primary_adjusted_difference": center, "one_sided_lower": lower, "variance_of_mean": var_mean,
        "welch_degrees_of_freedom": df, "both_primary_strata_point_pass": improvement,
        "pooled_advantage_vs_matched_uniform": advantage,
        "optimizer_guards_passed": all(optimizer_gates), "noninferiority_and_null_guard_passed": all(risk_gates),
        "baseline_primary_mean": float(np.mean(baselines)), "primary_stratum_variances": variance,
    }


def prospective_n(spec, screen_result):
    """Planning calculation at frozen alternative, based only on development episode variance."""
    delta = (spec["planned_effect_fraction"] - spec["weak_improvement_min"]) * screen_result["baseline_primary_mean"]
    if delta <= 0:
        return None
    variance_sum = sum(screen_result["primary_stratum_variances"]) / len(spec["primary_families"])**2
    if not variance_sum:
        return spec["confirmation_episode_grid"][0]
    for n in spec["confirmation_episode_grid"]:
        noncentrality = delta / math.sqrt(variance_sum/n)
        # Conservative degrees of freedom lower bound for independent equal-n strata.
        critical = t.ppf(1-spec["alpha"], n-1)
        if norm.cdf(noncentrality-critical) >= spec["power_target"]:
            return n
    return None


def selection_record(protocol, advance_path):
    advance_path = Path(advance_path)
    validate_advance(advance_path, protocol)
    spec = protocol["weak"]
    path = advance_path.parent / "weak-development.json"
    etas = spec["eta_grid"][1:]
    receipt = validate_weak(protocol, advance_path, path, "development", etas, spec["episodes_per_family"])
    results = [screen(receipt["families"], spec, eta) for eta in etas]
    eligible = []
    for row in results:
        n = prospective_n(spec, row) if row["passed"] else None
        row["confirm_episodes_per_family_if_eligible"] = n
        if n is not None:
            eligible.append((row["eta"], n))
    status = "candidate_locked" if eligible else "baseline_only"
    candidate, n = eligible[0] if eligible else (0., None)
    return {"schema": SELECTION_SCHEMA, "protocol_sha256": PROTOCOL_SHA256, "status": status,
            "engineering_advance_sha256": digest(advance_path), "development_sha256": digest(path),
            "candidate": {"eta": candidate, "ridge": 0.}, "confirmation_episodes_per_family": n,
            "confirmation_allowed": bool(eligible), "development_screen": results, "held": protocol["held"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--advance", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    result = (selection_record(protocol, args.advance) if args.advance
              else engineering_record(protocol, args.out.parent, Path(__file__).parent))
    write_json(args.out, result)


if __name__ == "__main__":
    main()
