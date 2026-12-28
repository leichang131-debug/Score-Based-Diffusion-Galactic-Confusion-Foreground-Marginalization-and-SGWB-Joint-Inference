#!/usr/bin/env python3
"""Adjudicate six weighted directional intervals using exact rational reduction."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path

TOTAL, WHITE = 1e-10, 2e-11
TARGETS = ("factor_only", "combined")
FLAGS = {
    "formal_52_started": False, "original_sha256_gate_passed": False,
    "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
    "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
    "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
}
PROTOCOL = Path("configs/research/route-b/v193-step065a/high-precision-direction-controls.json")
PRIOR = Path("results/research/route-b/v193-step065a-legacy-fine-gram/decision.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def frac(x):
    require(type(x) in (float, int) and math.isfinite(x), "Nonfinite numerical receipt")
    return Fraction(x)


def rounded(x, upper):
    y = float(x)
    relation = (lambda v: frac(v) >= x) if upper else (lambda v: frac(v) <= x)
    if not relation(y):
        y = math.nextafter(y, math.inf if upper else -math.inf)
    require(relation(y), "Directed conversion failed")
    return y


def sqrt_upper(x):
    require(x >= 0, "Negative squared bound")
    result = math.sqrt(rounded(x, True))
    if frac(result)**2 < x:
        result = math.nextafter(result, math.inf)
    require(frac(result)**2 >= x, "Outward root failed")
    return frac(result)


def vector(stage, index):
    row = stage["per_projection"]
    return tuple(frac(row[k][index]) for k in ("midpoint", "arithmetic_radius", "input_map_radius"))


def quartic_radii(baseline, change, norm_bounds, eps, kappa):
    """Use ||delta source projections||_4 <= ||delta source projections||_2."""
    output = []
    for p, norm in enumerate(norm_bounds):
        reference = (*vector(baseline, p), *vector(change, p))
        # The exact represented reference quartic sum is Q_baseline + (Q_ref - Q_baseline).
        require(all(x >= 0 for x in (reference[1], reference[2], reference[4], reference[5])),
                "Negative contraction radius")
        fourth_upper = sum(reference)
        h = sqrt_upper(sqrt_upper(Fraction(8, 3) * fourth_upper))
        delta = sqrt_upper(2 * kappa) * eps * frac(norm)
        # The positive expansion is an upper bound for either direction of the quartic change.
        output.append(Fraction(3, 8) * delta * (4 * h**3 + delta * (
            6 * h**2 + delta * (4 * h + delta))))
    return output


def compute(args):
    files = {
        "protocol": PROTOCOL, "prior": PRIOR,
        "chart": args.chart, "refined_factor": args.factor,
        "coordinate_box": args.box, "box_registration": args.box_registration,
        "represented": args.represented, "represented_registration": args.represented_registration,
        "stationary": args.stationary, "stationary_registration": args.stationary_registration,
        "denominator": args.denominator,
    }
    pins = {key: digest(path) for key, path in files.items()}
    p = {key: read(path) for key, path in files.items()}
    frozen = {"total_relative": TOTAL, "whitening_relative": WHITE}
    chart, factor, box, raw, stationary = (p[key] for key in
                                          ("chart", "refined_factor", "coordinate_box",
                                           "represented", "stationary"))
    stat_freeze = p["stationary_registration"]
    denominator = p["denominator"]
    require(p["protocol"]["thresholds"] == box["thresholds"] == frozen
            and all(p["protocol"][key] == value for key, value in FLAGS.items())
            and chart["protocol_sha256"] == factor["protocol_sha256"] == pins["protocol"]
            and factor["chart_receipt_sha256"] == pins["chart"]
            and box["registration_sha256"] == pins["box_registration"]
            and raw["registration_sha256"] == pins["represented_registration"]
            and p["represented_registration"]["box_direction_sha256"] == pins["coordinate_box"]
            and p["represented_registration"]["box_registration_sha256"] == pins["box_registration"]
            and p["box_registration"]["input_receipt_sha256"]["factor"] == pins["refined_factor"]
            and p["box_registration"]["input_receipt_sha256"]["chart"] == pins["chart"]
            and stationary["registration_sha256"] == pins["stationary_registration"]
            and stat_freeze["inputs_sha256"]["chart.json"] == pins["chart"]
            and stat_freeze["inputs_sha256"]["source-bank.json"] == chart["bank_manifest_sha256"]
            and denominator["chart_sha256"] == pins["chart"]
            and denominator["endpoint_registration_sha256"] == pins["box_registration"]
            and denominator["projections_per_model"] == 24
            and all(chart["array_sha256"][key] == value
                    for key, value in denominator["input_array_sha256"].items())
            and stationary["stationary_array_sha256"] == chart["stationary_sha256"]
            == stat_freeze["stationary_array_sha256"], "Changed frozen target or lineage")
    stat_check = stationary["audit"]
    require(stat_check["dimension"] == 4740 and stat_check["positive_definite"] is True
            and 0 < stat_check["preconditioned_min_eigen_lower"]
            and stationary["known_answer"]["positive_definite"] is True,
            "Symmetrized decoded stationary covariance is not certified positive definite")
    for record in (raw, box, factor, p["protocol"]):
        require(all(record[key] == value for key, value in FLAGS.items()), "Protected stream changed")
    require(all(raw[key] == box[key] == expected for key, expected in
                (("source_count", 218547), ("coefficient_batches", 720),
                 ("phase_rays_each_source", 4), ("independent_probe_count", 24),
                 ("directional_endpoint_count", 6))), "Frozen direction denominator changed")
    names = chart["model_names"]
    require(len(names) == 6 and len(raw["probe_norm_upper"]) == 24
            and all(0 < x < 2 for x in raw["probe_norm_upper"])
            and set(raw["model_weight_upper"]) == set(names), "Wrong model or probe extent")
    eta = {}
    eps = {}
    for mode in TARGETS:
        stats = factor["targets"][mode]["factor_refinement"]
        eta[mode] = frac(stats["inverse_congruence_original_factor_residual_frobenius_upper"])
        eps[mode] = frac(stats["reference_left_relative_to_exact_factor_error_frobenius_upper"])
        require(0 <= eta[mode] < 1 and 0 <= eps[mode] < 1, "Uncertified relative factor")
    ratio = {"factor_only": (1 + eta["combined"]) / (1 - eta["factor_only"]),
             "combined": Fraction(1)}
    reference_radius = {
        mode: quartic_radii(raw["stages"]["baseline"], raw["stages"][mode],
                            raw["probe_norm_upper"], eps[mode], ratio[mode])
        for mode in TARGETS
    }
    stages = {}
    for mode in TARGETS:
        rows = {}
        for name in names:
            a = raw["stages"][mode]["endpoints"][name]
            q = frac(a["q_lower"])
            denominator_row = denominator["endpoints"][name]
            q_check, q_high = (frac(denominator_row[k]) for k in ("independent_q_lower",
                                                                  "independent_q_upper"))
            require(0 < q == frac(denominator_row["frozen_q_lower"]) <= q_check <= q_high,
                    "Independent denominator enclosure changed")
            require(q > 0 and q == frac(box["stages"][mode]["endpoints"][name]["q_lower"]),
                    "Frozen endpoint scale changed")
            center, arithmetic, solve = (frac(a[k]) for k in
                                          ("signed_center", "arithmetic_radius", "input_map_radius"))
            model_upper = [frac(v) for v in raw["model_weight_upper"][name]]
            require(len(model_upper) == 24 and min(model_upper) >= 0 and min(solve, arithmetic) >= 0,
                    "Invalid separated solve, model or arithmetic interval")
            geometry = 2 * sum(x * y for x, y in zip(model_upper, reference_radius[mode], strict=True))
            radius = geometry + arithmetic + solve
            lo, hi = rounded(center - radius, False), rounded(center + radius, True)
            lower = min(abs(frac(lo)), abs(frac(hi))) if lo > 0 or hi < 0 else Fraction(0)
            upper = max(abs(frac(lo)), abs(frac(hi)))
            rows[name] = {
                "q_lower": float(q), "signed_center_over_q_lower": float(center / q),
                "signed_raw_interval": [lo, hi],
                "signed_over_q_lower_interval": [rounded(frac(lo) / q, False),
                                                 rounded(frac(hi) / q, True)],
                "factor_reference_transport_upper_over_q_lower": rounded(geometry / q, True),
                "reference_and_original_solve_enclosure_upper_over_q_lower": rounded(solve / q, True),
                "contraction_arithmetic_upper_over_q_lower": rounded(arithmetic / q, True),
                "lower_abs_over_q_lower": rounded(lower / q, False),
                "independent_exact_q_upper": float(q_high),
                "lower_abs_over_exact_q_certified_using_q_upper": rounded(lower / q_high, False),
                "upper_abs_over_q_lower": rounded(upper / q, True),
                "certified_sign": "negative" if hi < 0 else ("positive" if lo > 0 else "unresolved"),
                "passes_whitening_budget": upper / q <= frac(WHITE),
                "above_whitening_budget_certified_against_frozen_scale": lower / q > frac(WHITE),
                "above_total_gate_certified_against_frozen_scale": lower / q > frac(TOTAL),
            }
        stages[mode] = rows
    historical_gate = (p["prior"]["original_sha256_gate_passed"],
                       p["prior"]["formal_52_started"])
    require(historical_gate == (False, False), "The retained historical rejection changed")
    return {
        "schema": "tdcii-v193-step065a-a012-weighted-direction-adjudication-v1",
        "inputs_sha256": pins, "implementation_sha256": digest(Path(__file__)), "thresholds": frozen,
        "normalization": "All reported bounds use the originally frozen positive q lower.",
        "foreground_covariance_multiplier_upper": {key: rounded(2 * value, True)
                                                    for key, value in ratio.items()},
        "bounds": {"original_binary64_solve_max": max(
            a["upper_abs_over_q_lower"] for a in box["stages"]["triangular_solve"]["endpoints"].values()),
            "baseline_contraction_arithmetic_max": max(a["contraction_arithmetic_upper_over_q_lower"]
                for a in box["stages"]["baseline"]["endpoints"].values())},
        "weighted_endpoints": stages,
        "above_whitening_budget_counts": {key: sum(
            row["above_whitening_budget_certified_against_frozen_scale"] for row in rows.values())
            for key, rows in stages.items()},
        "above_total_gate_counts": {key: sum(
            row["above_total_gate_certified_against_frozen_scale"] for row in rows.values())
            for key, rows in stages.items()},
        "negative_counts": {key: sum(row["certified_sign"] == "negative" for row in rows.values())
                            for key, rows in stages.items()},
        "formal_52_admitted": False, "scope": "a-012/A directional control only", **FLAGS,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "factor", "box", "box-registration", "represented", "represented-registration",
                 "stationary", "stationary-registration", "denominator", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = compute(args)
    if args.verify:
        require(read(args.out) == result, "Independent rational replay differs from archived adjudication")
    else:
        write(args.out, result)


if __name__ == "__main__":
    main()

