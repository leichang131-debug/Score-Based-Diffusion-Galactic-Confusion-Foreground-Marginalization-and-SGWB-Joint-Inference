#!/usr/bin/env python3
"""Independently verify archived repaired chart, factor, and dominance receipts."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path

CENTERS = ("a-010", "a-012", "a-013", "a-040")
TARGETS = ("factor_only", "combined")
PLAN = Path("configs/research/route-b/v193-step065a/repaired-whitening.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def frac(value):
    require(isinstance(value, (int, float)) and math.isfinite(value),
            "Nonfinite numeric certificate")
    return Fraction(value)


def check(paths, frozen_sha, before, bank_a):
    p_chart, p_factor, p_cov, p_reg = paths
    chart, factor, cov = map(read, paths[:3])
    identity = (chart["center"], chart["bank"])
    require(identity == (factor["center"], factor["bank"]) == (cov["center"], cov["bank"])
            and identity[0] in CENTERS and identity[1] in "AB", "Unregistered center/bank")
    retained_priority = identity == ("a-012","A") and factor["protocol_sha256"] != frozen_sha
    require(retained_priority or chart["protocol_sha256"] == factor["protocol_sha256"]
            == cov["protocol_sha256"] == frozen_sha, "Protocol digest mismatch")
    checks = ("original_sha256_gate_passed", "formal_52_started", "held_out_physical_confirmation_opened",
              "new_observation_draws", "sealed_streams", "legacy_sampling")
    require(all(row[k] == before[k] for row in (chart, factor, cov) for k in checks),
            "A paused operation changed in archived covariance receipts")
    require(chart["bank_manifest_sha256"] == cov["bank_manifest_sha256"] == before[
        "bank_manifest_sha256"][identity[1]]
            and set(factor["targets"]) == set(TARGETS)
            and factor["chart_receipt_sha256"] == cov["chart_receipt_sha256"] == digest(p_chart)
            and cov["factor_receipt_sha256"] == digest(p_factor)
            and len(chart["fine_gram_bundle_sha256"]) == 7,
            "Frozen chart, factor, Gram or bank digest mismatch")
    if identity[1] == "A":
        require(chart["fine_gram_bundle_sha256"] == bank_a, "Frozen Gram A was replaced")
    if p_reg is not None:
        reg = read(p_reg)
        same_chart = (reg.get("chart_sha256") == digest(p_chart) if "chart_sha256" in reg
                      else chart["registration_sha256"] == digest(p_reg))
        require(factor["registration_sha256"] == digest(p_reg) and same_chart
                and reg["center"] == identity[0] and reg["bank"] == identity[1]
                and all(reg[k] == before[k] for k in checks),
                "Factor registration does not match")
    eps, anchored_radius = {}, {}
    for target in TARGETS:
        r = factor["targets"][target]
        stats = r["factor_refinement"]
        rho = frac(stats["reference_inverse_preconditioner_residual_frobenius_upper"])
        factor_eps = frac(stats["reference_left_relative_to_exact_factor_error_frobenius_upper"])
        anchor_eps = frac(stats["inverse_congruence_original_factor_residual_frobenius_upper"])
        require(0 <= rho < 1 and 0 <= factor_eps < 1 and 0 <= anchor_eps < 1
                and len(r["outputs"]) >= 2 and factor["known_answer"]["passed"] is True,
                "Factor inverse or construction was not certified")
        eps[target] = float(factor_eps)
        anchored_radius[target] = anchor_eps
    ratio = frac(cov["certified_foreground_upper_ratio_rounded"])
    ratio_fine = frac(cov["certified_foreground_upper_ratio_fine"])
    require(ratio >= 1 and ratio_fine >= 1, "Invalid normalized covariance dominance")
    if not retained_priority:
        stat = cov["stationary_positive_definite"]
        require(stat["positive_definite"] is True
                and stat["preconditioned_min_eigen_lower"] > 0
                and (1 + anchored_radius["combined"]) /
                (1 - anchored_radius["factor_only"]) <= ratio
                and ratio_fine == 1
                and cov["stationary_sha256"] == chart["stationary_sha256"],
                "Independent exact-rational dominance transfer failed")
    return identity, {
        "factor_relative_upper": eps,
        "rounded_foreground_ratio_upper": cov["certified_foreground_upper_ratio_rounded"],
        "fine_foreground_ratio_upper": cov["certified_foreground_upper_ratio_fine"],
        "chart_sha256": digest(p_chart), "factor_sha256": digest(p_factor),
        "dominance_sha256": digest(p_cov), "enrollment_sha256": digest(p_reg) if p_reg else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, default=PLAN)
    p.add_argument("--full-set", action="store_true")
    p.add_argument("--control", nargs=4, action="append", required=True, type=Path,
                   metavar=("CHART", "FACTOR", "DOMINANCE", "ENROLLMENT"))
    args = p.parse_args()
    plan = read(args.protocol)
    sha = digest(args.protocol)
    result = {}
    identities = set()
    for control in args.control:
        raw = control[:3] + [None if str(control[3]) == "-" else control[3]]
        identity, payload = check(raw, sha, plan, plan["priority_gram_bundle_sha256"])
        require(identity not in identities, "Duplicate chart")
        identities.add(identity)
        result["/".join(identity)] = payload
    if args.full_set:
        require(identities == {(center, bank) for center in CENTERS for bank in ("A","B")},
                "A frozen pair is absent")
    print(json.dumps({"protocol_sha256": sha, "pairs": result,
                      "pairs_complete": len(identities) == 8, "passed": True}, indent=2))


if __name__ == "__main__":
    main()
