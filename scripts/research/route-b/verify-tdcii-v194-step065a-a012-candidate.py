#!/usr/bin/env python3
"""Recalculate the a-012 all-coordinate candidate decision from raw science."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path


PIN = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
REFERENCE = Path("results/research/route-b/v193-step065a-formal-execution/first-two-centers/pilot/continuous/a-012")


def require(test, description):
    if not test:
        raise ValueError(description)


def load(path, pin=None, precise=False):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    require(pin is None or digest == pin, f"Unexpected SHA-256 for {path.name}")
    kwargs = {"parse_float": Decimal} if precise else {}
    return json.loads(raw, **kwargs), digest


def compare(candidate, original, protocol):
    cap = {key: Decimal(value) for key, value in protocol["thresholds"].items()}
    b = protocol["b"]
    denominator = {"diagonal": b["diagonal_coordinates"], "strict_mixed": b["strict_upper_coordinates"]}
    limits = {"arithmetic_max": "arithmetic_relative", "white_max": "whitening_relative",
              "total_max": "total_relative", "independent_point_max": "total_relative"}
    families = {}
    for label, expected in denominator.items():
        raw = candidate["counts"][label]
        alternate = original["counts"][label]
        require(raw["checked"] == alternate["checked"] == expected, "Invalid stage denominator")
        count_fields = ("arithmetic_qualified", "white_qualified", "total_qualified",
                        "independent_point_qualified", "joint_passed")
        preconditions = [raw[key] == expected for key in count_fields]
        measured = [raw[key] is not None and 0 <= raw[key] <= cap[limit] for key, limit in limits.items()]
        families[label] = {"numerically_qualified": all(preconditions + measured),
                           "elements": raw["checked"], "elements_passed": raw["joint_passed"]}

    for name in ("all_source_double_trace",):
        trace = candidate[name]
        a = trace["positive_minus_fourth_double_trace_coordinates_interval"]
        h = trace["positive_minus_fourth_double_trace_direct_interval"]
        trace_ok = trace["passed"] is True and max(a[0], h[0]) <= min(a[1], h[1])
    endpoint_tests = {}
    for model, model_values in original["model_rows"].items():
        require(set(model_values) == set(candidate["model_rows"][model]), "Changed endpoint families")
        for family, before in model_values.items():
            after = candidate["model_rows"][model][family]
            left, right = after["signed_loss"]["interval"]
            a, z = before["signed_loss"]["interval"]
            good_sign = (left > 0 and a > 0) or (right < 0 and z < 0)
            safe = (after["q_lower"] > 0 and after["passed"] is True
                    and 0 <= after["white_relative_upper"] <= cap["whitening_relative"]
                    and 0 <= after["arithmetic_relative_upper"] <= cap["arithmetic_relative"]
                    and 0 <= after["total_relative_upper"] <= cap["total_relative"])
            endpoint_tests[f"{model}/{family}"] = bool(max(left, a) <= min(right, z) and good_sign and safe)
    require(len(endpoint_tests) == 24 and len(candidate["model_rows"]) == 6, "Endpoint denominator changed")
    require(candidate["combined_covariance_sha256"] == original["combined_covariance_sha256"]
            and candidate["reference_sheet_sha256"] == original["reference_sheet_sha256"],
            "Candidate and original have different coordinates")
    require(candidate["coefficient_batches"] == original["coefficient_batches"] == 720
            and candidate["source_count"] == original["source_count"] == 218547
            and candidate["phase_rays"] == 4 and candidate["distinct_directions"] == 24,
            "Incomplete frozen physical inputs")
    passed = bool(all(row["numerically_qualified"] for row in families.values())
                  and trace_ok and all(endpoint_tests.values()))
    return families, trace_ok, endpoint_tests, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--science", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    protocol, _ = load(args.protocol, PIN)
    r, receipt_digest = load(args.receipt)
    require(r["protocol_sha256"] == PIN and r["held"] == protocol["held"], "Changed engineering scope")
    science, sdigest = load(args.science, r["candidate_science_sha256"], precise=True)
    original, odigest = load(REFERENCE / "coordinates/science.json", r["original_science_sha256"], precise=True)
    checkpoint, _ = load(REFERENCE / "coordinates/checkpoint.json", r["original_stage_sha256"]["coordinates"])
    require(odigest == checkpoint["artifacts_sha256"]["science.json"], "Changed original certificate")
    families, trace_ok, models, passed = compare(science, original, protocol)
    require(r["passed"] is passed and science["passed"] is passed, "Independent verdict disagrees")
    data = {
        "scope": "independent_original_gate_reduction_of_immutable_a012_control",
        "protocol_sha256": PIN, "candidate_receipt_sha256": receipt_digest, "candidate_science_sha256": sdigest,
        "backend": r["backend"], "counts": families, "trace_enclosures_intersect": trace_ok,
        "model_checks": models, "numerically_passed": passed,
        "production_backend_adopted": False,
    }
    with args.out.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
