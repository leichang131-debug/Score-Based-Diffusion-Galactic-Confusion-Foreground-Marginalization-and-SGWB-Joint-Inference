#!/usr/bin/env python3
"""Independently reduce the repaired priority replay against its frozen gates."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path

RESULTS = Path("results/research/route-b")
PRIOR = RESULTS / "v193-step065a-high-precision-direction/weighted-adjudication.json"
THRESHOLDS = {
    "total_relative": 1e-10, "whitening_relative": 2e-11,
    "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def exact(value):
    require(type(value) in (float, int) and math.isfinite(value), "Invalid numerical receipt")
    return Fraction(value)


def sqrt_up(x):
    """Round square roots up using an exact fraction witness."""
    require(x >= 0, "Negative squared bound")
    y = math.sqrt(float(x))
    while exact(y)**2 < x:
        y = math.nextafter(y, math.inf)
    return exact(y)


def verify(registration_path, receipt_path, protocol_path):
    reg, receipt, protocol, prior = (read(f) for f in (registration_path, receipt_path, protocol_path, PRIOR))
    protocol_sha = digest(protocol_path)
    flags = ("original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
             "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")
    require(receipt["registration_sha256"] == digest(registration_path)
            and receipt["protocol_sha256"] == reg["protocol_sha256"] == protocol_sha
            and reg["mode"] == receipt["mode"] == "priority"
            and reg["center"] == receipt["center"] == "a-012"
            and reg["bank"] == receipt["bank"] == "A"
            and all(protocol[k] == reg[k] == receipt[k] == prior[k] for k in flags)
            and protocol["pinned_files"][str(PRIOR)] == digest(PRIOR)
            and THRESHOLDS == protocol["thresholds"] == receipt["thresholds"] == reg["thresholds"],
            "Changed frozen priority record")
    witnesses = {"sources": "source_count", "batches": "coefficient_batches",
                 "phase_rays": "phase_rays", "direction_probes": "probes"}
    for key, field in witnesses.items():
        require(protocol[key] == receipt[field], f"Wrong priority denominator {field}")
    require(all(e["passed"] is True for e in receipt["known_answers"].values())
            and set(receipt["known_answers"]) == {"triangular", "projection"}, "Missing known answer")
    expected = prior["weighted_endpoints"]
    summaries = {}
    for target in protocol["controls"]["targets"]:
        t = receipt["targets"][target]
        eps, kappa = (exact(t[k]) for k in ("factor_relative", "foreground_ratio"))
        d = t["direction"]
        model = t["model_projection_upper"]
        require(0 <= eps < 1 and 1 <= kappa <= 2 and len(model) == len(d) == 6
                and list(d) == protocol["controls"]["hypotheses"]
                and t["solve"]["dimension"] == protocol["dimension"]
                and t["solve"]["directions"] == protocol["direction_probes"]
                and 0 <= t["solve"]["two_limb_solve_radius_max"] < 1e-20,
                "Priority geometry or solve changed")
        inputs = t["per_projection"]
        independent_white, independent_total = [], []
        for idx, (name, endpoint) in enumerate(d.items()):
            q = exact(endpoint["q_lower"])
            require(q == exact(expected[target][name]["q_lower"]), "Frozen q changed")
            f, s, a, w, n = (exact(endpoint[k]) for k in (
                "factor_reference_upper_over_q", "two_limb_solve_upper_over_q",
                "arithmetic_upper_over_q", "whitening_upper_over_q", "conditional_numerical_upper_over_q"))
            # Each stored contribution was rounded independently to its nearest upper float.
            # Compare against the outward predecessor of each, which is strictly below the exact contribution.
            flo, slo, alo = (exact(math.nextafter(float(v), -math.inf)) for v in (f, s, a))
            require(min(f, s, a, w, n) >= 0 and w >= flo+slo and n >= flo+slo+alo
                    and n >= exact(math.nextafter(float(w), -math.inf))+alo,
                    "Component arithmetic did not close")
            demand = (w <= exact(THRESHOLDS["whitening_relative"]),
                      a <= exact(THRESHOLDS["arithmetic_relative_allocation"]),
                      n <= exact(THRESHOLDS["total_relative"]),
                      endpoint["zero_increment_verified"] is True)
            require(demand == (endpoint["whitening_pass"], endpoint["arithmetic_pass"],
                               endpoint["conditional_numerical_total_pass"], True),
                    "Priority threshold evaluation differs from receipt")
            # Unit-norm probes are rounded binary64. Recompute a conservative
            # geometry cross-check with norm 1+1e-11 over the receipt's exact
            # represented projection upper witnesses and outward model weights.
            norm = exact(1.00000000001)
            delta = sqrt_up(2*kappa)*eps*norm
            bounds = []
            for mid, rad, maprad in zip(inputs["midpoint"], inputs["arithmetic_radius"],
                                         inputs["input_map_radius"], strict=True):
                require(min(rad, maprad) >= 0, "Negative priority witness radius")
                h = sqrt_up(sqrt_up(Fraction(8, 3)*(exact(mid)+exact(rad)+exact(maprad))))
                bounds.append(Fraction(3, 8)*delta*(4*h**3+delta*(6*h*h+delta*(4*h+delta))))
            weights = tuple(exact(x) for x in model[idx])
            require(len(bounds) == len(weights) == protocol["direction_probes"] and min(weights) >= 0,
                    "Insufficient probe witnesses")
            wide_factor = 2*sum(x*y for x,y in zip(bounds, weights, strict=True))/q
            require(f <= wide_factor, "Published correction exceeds independent wide witness")
            independent_white.append(wide_factor+s)
            independent_total.append(wide_factor+s+a)
            require(wide_factor+s <= exact(THRESHOLDS["whitening_relative"])
                    and wide_factor+s+a <= exact(THRESHOLDS["total_relative"]),
                    "Independent wider check did not pass")
        summaries[target] = {
            "tested": len(d),
            "independently_widened_maximum_whitening_upper_over_q":
                math.nextafter(float(max(independent_white)), math.inf),
            "independently_widened_maximum_total_upper_over_q":
                math.nextafter(float(max(independent_total)), math.inf),
            "passed": sum(row["whitening_pass"] and row["arithmetic_pass"]
                          and row["conditional_numerical_total_pass"] and row["zero_increment_verified"]
                          for row in d.values()),
            "maximum_whitening_upper_over_q": max(row["whitening_upper_over_q"] for row in d.values()),
            "maximum_conditional_numerical_upper_over_q": max(
                row["conditional_numerical_upper_over_q"] for row in d.values()),
        }
    passed = all(s["tested"] == s["passed"] == 6 for s in summaries.values())
    require(receipt["priority_passed"] is receipt["all_directional_numerical_passed"] is passed,
            "Priority outcome contradicted verified endpoints")
    return {
        "schema": "tdcii-v193-step065a-repaired-priority-independent-verification-v1",
        "scope": "Twelve target-family rows from the same six frozen directional endpoints",
        "parent_protocol_sha256": protocol_sha, "input_receipt_sha256": digest(receipt_path),
        "registration_sha256": digest(registration_path), "thresholds": THRESHOLDS,
        "targets": summaries, "priority_passed": passed,
        **{k: receipt[k] for k in flags},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "registration", "receipt"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    value = json.dumps(verify(args.registration, args.receipt, args.protocol), indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            print(value, file=f)
    else:
        print(value)


if __name__ == "__main__":
    main()

