#!/usr/bin/env python3
"""Recompute the endpoint-budget decision using only archived JSON receipts."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path

MODEL_NAMES = (
    "E_group-2612930742", "E_group-2612930743",
    "B-2612930742", "B-2612930743",
    "B_noDSM-2612930742", "B_noDSM-2612930743",
)
Q_LOWER = dict(zip(MODEL_NAMES, map(float.fromhex, (
    "0x1.ff6fbc8e9793dp-39", "0x1.3c983d7b8416cp-38",
    "0x1.ff29e40080a95p-39", "0x1.3c4fc909b4bafp-38",
    "0x1.ff6b424ed9ed8p-39", "0x1.3c9c669003343p-38",
)), strict=True))
STAGES = ("baseline", "factor_only", "combined", "triangular_solve")
TOTAL = 1e-10
BUDGET = 2e-11


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"Duplicate JSON key {key}")
        obj[key] = value
    return obj


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def fraction(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"Invalid number for {label}")
    return Fraction(value)


def endpoint_certificates(endpoint, name, stage):
    label = f"{stage}/{name}"
    q = fraction(endpoint["q_lower"], label)
    require(q == Fraction(Q_LOWER[name]), f"{label} changed the archived q lower")
    center, arithmetic, input_radius = (
        fraction(endpoint[field], label)
        for field in ("signed_center", "arithmetic_radius", "input_map_radius")
    )
    require(arithmetic >= 0 and input_radius >= 0, f"{label} has a negative radius")
    lower, upper = (fraction(value, label) for value in endpoint["absolute_endpoint_interval"])
    require(lower <= center - arithmetic - input_radius
            and upper >= center + arithmetic + input_radius,
            f"{label} enclosure does not cover its complete signed interval")
    normalized = fraction(endpoint["upper_abs_over_q_lower"], label)
    arithmetic_normalized = fraction(endpoint["contraction_arithmetic_upper_over_q_lower"], label)
    lower_diagnostic = fraction(endpoint["lower_abs_over_same_q_lower_diagnostic"], label)
    require(normalized >= max(abs(lower), abs(upper)) / q,
            f"{label} normalized upper understates interval")
    require(arithmetic_normalized >= arithmetic / q,
            f"{label} understates contraction arithmetic upper")
    positive_lower = min(abs(lower), abs(upper)) / q if lower > 0 or upper < 0 else 0
    require(0 <= lower_diagnostic <= positive_lower,
            f"{label} overstates interval distance from zero")
    require(endpoint["interval_contains_zero"] is (lower <= 0 <= upper),
            f"{label} zero-inclusion flag changed")
    if stage == "baseline":
        require("passes_whitening_budget" not in endpoint,
                "Baseline functional value cannot be treated as a whitening error")
    else:
        require(endpoint["passes_whitening_budget"] is (normalized <= Fraction(BUDGET)),
                f"{label} allocation flag disagrees with archived upper")
    return {
        "normalized_upper": float(normalized),
        "normalized_arithmetic_upper": float(arithmetic_normalized),
        "normalized_lower_diagnostic": float(lower_diagnostic),
        "within_whitening_budget": (
            arithmetic_normalized if stage == "baseline" else normalized
        ) <= Fraction(BUDGET),
    }


def scan_controls(obj, checks):
    """Demand exact boolean flags and accumulate every protected claim found."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("formal_52_started", "original_sha256_gate_passed",
                       "held_out_physical_confirmation_opened", "new_observation_draws",
                       "LC5.9_formal_paused", "P6.6.6_original_paused", "sealed_streams"):
                if key in ("LC5.9_formal_paused", "P6.6.6_original_paused"):
                    require(value is True, f"Legacy job resumed in {key}")
                elif key == "new_observation_draws":
                    require(type(value) is int and value == 0, "Unexpected new observation draws")
                elif key == "sealed_streams":
                    require(value == ["development_b", "confirmation_a", "confirmation_b"],
                            "Sealed streams changed")
                else:
                    require(value is False, f"Protected control changed in {key}")
                checks.add(key)
            scan_controls(value, checks)
    elif isinstance(obj, list):
        for value in obj:
            scan_controls(value, checks)


def recompute(root):
    paths = [root / name for name in ("direction.json", "endpoint-registration.json", "known-answer.json")]
    direction, registration, known_answer = (read(path) for path in paths)
    require(direction["schema"] == "tdcii-v193-step065a-a012-signed-direction-endpoints-v1"
            and registration["schema"] == "tdcii-v193-step065a-a012-direction-endpoints-freeze-v1"
            and direction["registration_sha256"] == digest(paths[1]),
            "Signed replay is not linked to the registered input")
    require(registration["center"] == "a-012" and registration["bank"] == "A"
            and tuple(registration["endpoint_names"]) == MODEL_NAMES
            and tuple(registration["stages"]) == STAGES
            and registration["q_lower_file_sha256"]
            == "31db9e2fa1b8405f39fbaa640d106b545b60e9a15d60ac254f87bb3131aa157d",
            "Registered centre, bank, estimands or q lower file changed")
    require(direction["thresholds"] == registration["thresholds"]
            == {"total_relative": TOTAL, "whitening_relative": BUDGET},
            "Original threshold changed")
    require(digest(paths[2]) == registration["input_receipt_sha256"]["known_answer"]
            and known_answer["passed"] is True
            and known_answer["small_amplitude_and_near_cancellation_fixture"] is True
            and known_answer["native"]["c_source_sha256"]
            == registration["source_sha256"]["tdcii_direction_eft.c"]
            and tuple(known_answer[name] for name in (
                "exact_scale_and_input_radius_checks", "exact_rational_four_ray_and_dot_checks",
                "signed_model_checks", "exact_double_limb_difference_checks"
            )) == (18, 48, 2, 6), "Directional exact known answer changed")
    result = direction
    checks = set()
    for payload in (direction, registration):
        scan_controls(payload, checks)
    require(checks >= {"formal_52_started", "original_sha256_gate_passed",
                       "held_out_physical_confirmation_opened", "new_observation_draws",
                       "LC5.9_formal_paused", "P6.6.6_original_paused", "sealed_streams"},
            "A protected control was not attested")
    require(tuple(result[key] for key in ("source_count", "coefficient_batches", "phase_rays_each_source",
                                          "independent_probe_count", "directional_endpoint_count"))
            == (218547, 720, 4, 24, 6), "Frozen roster count mismatch")
    require(set(result["stages"]) == set(STAGES), "Unexpected set of directional stages")
    stages = {}
    for stage in STAGES:
        points = result["stages"][stage]["endpoints"]
        require(set(points) == set(MODEL_NAMES), f"Unexpected set of {stage} endpoints")
        vectors = result["stages"][stage]["per_projection"]
        require(set(vectors) == {"midpoint", "arithmetic_radius", "input_map_radius"},
                f"Incomplete projection witness for {stage}")
        for key, values in vectors.items():
            require(len(values) == 24 and all(
                math.isfinite(value) and (key == "midpoint" or value >= 0) for value in values
            ), f"Bad projection witness for {stage}/{key}")
        stages[stage] = {name: endpoint_certificates(points[name], name, stage) for name in MODEL_NAMES}
    stage_maxima = {
        stage: max(value["normalized_upper"] for value in points.values())
        for stage, points in stages.items() if stage != "baseline"
    }
    max_arithmetic = max(value["normalized_arithmetic_upper"] for value in stages["baseline"].values())
    return {
        "schema": "tdcii-v193-step065a-direction-independent-json-recompute-v1",
        "input_sha256": {path.name: digest(path) for path in paths},
        "protected_controls_verified": sorted(checks),
        "frozen_q_lower_verified": True,
        "exact_known_answer_verified": True,
        "normalized_interval_checks": len(STAGES) * len(MODEL_NAMES),
        "whitening_relative_allocation": BUDGET,
        "total_relative_gate": TOTAL,
        "maximum_normalized_contraction_arithmetic_bound": max_arithmetic,
        "maximum_relative_endpoint_bounds": stage_maxima,
        "six_endpoints_within_all_reported_whitening_budgets": max(
            max_arithmetic, *stage_maxima.values()
        ) <= BUDGET,
        "per_stage": stages,
    }


def decision_from(witness):
    stage_maxima = witness["maximum_relative_endpoint_bounds"]
    contraction = witness["maximum_normalized_contraction_arithmetic_bound"]
    return {
        "schema": "tdcii-v193-step065a-a012-direction-coordinate-box-decision-v1",
        "center": "a-012",
        "bank": "A",
        "input_sha256": witness["input_sha256"],
        "thresholds": {"total_relative": TOTAL, "whitening_relative": BUDGET},
        "maximum_relative_endpoint_bounds": stage_maxima,
        "maximum_normalized_contraction_arithmetic_bound": contraction,
        "whitening_allocation_passed": {
            "contraction_arithmetic": contraction <= BUDGET,
            **{stage: bound <= BUDGET for stage, bound in stage_maxima.items()},
        },
        "coordinate_box_whitening_admitted": witness["six_endpoints_within_all_reported_whitening_budgets"],
        "decision_scope": "Coordinatewise transport of reference-factor uncertainty only. "
                          "An interval covering zero and exceeding the budget does not establish "
                          "that the exact correction is too large.",
        "original_sha256_gate_passed": False,
        "formal_52_started": False,
        "formal_52_admitted": False,
        "held_out_physical_confirmation_opened": False,
        "new_observation_draws": 0,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
    }


def verify(root):
    witness = recompute(root)
    path = root / "decision.json"
    decision = read(path)
    require(decision == decision_from(witness),
            "Archived coordinate-box decision disagrees with the independent interval audit")
    scan_controls(decision, set())
    witness["input_sha256"][path.name] = digest(path)
    witness["formal_52_admitted"] = decision["formal_52_admitted"]
    return witness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--write-coordinate-box-decision", action="store_true")
    args = parser.parse_args()
    if args.write_coordinate_box_decision:
        decision = decision_from(recompute(args.results))
        with (args.results / "decision.json").open("x") as stream:
            json.dump(decision, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(verify(args.results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
