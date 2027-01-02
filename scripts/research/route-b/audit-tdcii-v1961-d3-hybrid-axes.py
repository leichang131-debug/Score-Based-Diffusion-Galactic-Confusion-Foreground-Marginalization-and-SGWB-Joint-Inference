#!/usr/bin/env python3
"""Certify projected D3 axes with an exact-leading anchor inverse product."""
from pathlib import Path
import argparse
import math
import runpy

import numpy as np

PROJECTED = Path("scripts/research/route-b/audit-tdcii-v1961-d3-projected-axes.py")
FROZEN = runpy.run_path(str(PROJECTED))
BASE = FROZEN["BASE"]
PROTOCOL = FROZEN["PROJECTED_PROTOCOL"].with_name("hybrid-axes-protocol.json")
require, read, sha = (FROZEN[key] for key in ("require", "read", "sha"))
upper = FROZEN["upper"]


def exact_limb_inverse_certificate(inverse, lower):
    """Bound BL−I row by row with exact leading dyadic dot products."""
    high, tail, uncertainty = FROZEN["one_limb_product"](np.ascontiguousarray(inverse.T), lower)
    diag = np.arange(len(lower))
    twosum = FROZEN["twosum"]
    high[diag, diag], lost = twosum(high[diag, diag], -1.)
    uncertainty[diag, diag] = upper(uncertainty[diag, diag] + abs(lost), 8)
    point, lost = twosum(high, tail)
    radius = upper(uncertainty + abs(lost) + 16*BASE["TINY"], 10)
    rows = FROZEN["safe_norms"](upper(abs(point) + radius, 10))
    rho = float(upper(math.hypot(*rows), 24))
    require(0 <= rho < 1, "Exact-leading inverse is not contractive")
    frob = FROZEN["frob"]
    return rows, rho, float(frob(point)), float(frob(radius))


def input_policy(args):
    policy, prior = read(args.proof), read(FROZEN["PROJECTED_PROTOCOL"])
    require(policy["schema"] == "tdcii-v1961-d3-hybrid-axis-proof-v1" and
            policy["prior_projected_protocol_sha256"] == sha(FROZEN["PROJECTED_PROTOCOL"]) and
            policy["projected_implementation_sha256"] == sha(__file__) and
            policy["registry_sha256"] == prior["registry_sha256"] == sha(args.cohort) and
            policy["limits"] == prior["limits"] == BASE["LIMITS"] and policy["source_relative_error"] == 0 and
            policy["dense_pilots"] == prior["dense_pilots"] and not policy["one_limb_anchor"] and
            policy["fast_anchor_inverse"], "Changed hybrid proof scope or bound")
    a, b = set(policy["prior_projected_roster"]), set(policy["projected_roster"])
    require(a | b == set(prior["projected_roster"]) and not (a & b), "Missing or repeated projected center")
    require(sha(PROJECTED) == prior["projected_implementation_sha256"] and
            all(sha(p) == h for p, h in prior["new_inputs_sha256"].items()) and
            all(sha(p) == h for p, h in policy["new_inputs_sha256"].items()), "Frozen hybrid dependency changed")
    return policy


def bind_runner(policy):
    original = FROZEN["evaluate"]
    operations = original.__globals__
    station, baseline_inverse = operations["certify_stationary"], operations["triangular_residual"]

    def certify_stationary(lib, covariance):
        operations["triangular_residual"] = baseline_inverse
        try:
            return station(lib, covariance)
        finally:
            operations["triangular_residual"] = exact_limb_inverse_certificate

    operations.update(triangular_residual=exact_limb_inverse_certificate,
                      certify_stationary=certify_stationary)

    def evaluate(*parameters):
        values, numerical, sentinels = original(*parameters)
        if numerical["anchor_method"] == "absolute_companion":
            numerical["anchor_method"] = "exact_leading_20_bit_inverse_product"
        numerical["anchor_selection"] = "registered hybrid route, with compensated failure fallback"
        return values, numerical, sentinels

    FROZEN["run_center"].__globals__.update(evaluate=evaluate, __file__=str(__file__))
    original_method = FROZEN["accepted_method"]
    prior = read(FROZEN["PROJECTED_PROTOCOL"])
    prior_args = argparse.Namespace(proof=FROZEN["PROJECTED_PROTOCOL"])

    def identify(path, receipt, new_policy, passed_args):
        name = receipt["center"]["id"]
        if name in policy["dense_pilots"] or name in policy["prior_projected_roster"]:
            return original_method(path, receipt, prior, prior_args)
        require(name in policy["projected_roster"], "No registered hybrid method for this center")
        method = original_method(path, receipt, new_policy, passed_args)
        if method == "projected":
            numeric = receipt["numerical"]
            require(numeric["anchor_method"] in ("exact_leading_20_bit_inverse_product", "compensated_fallback")
                    and numeric["anchor_product_method"] == "compensated", "Hybrid anchor methods changed")
            method = "hybrid"
        return method

    original_write = FROZEN["write"]

    def write(path, value):
        if value.get("schema") == "tdcii-v1961-d3-formal-axis-audit-v1":
            value["method_denominators"]["hybrid"] = sum(row["method"] == "hybrid" for row in value["centers"].values())
            value["prior_projected_axis_protocol_sha256"] = policy["prior_projected_protocol_sha256"]
        original_write(path, value)

    FROZEN["aggregate"].__globals__.update(accepted_method=identify, write=write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run-center", "aggregate"))
    parser.add_argument("--proof", type=Path, default=PROTOCOL)
    parser.add_argument("--protocol", type=Path, default=BASE["D3_CONFIG"])
    parser.add_argument("--cohort", type=Path, default=BASE["D3_RESULT"] / "registry.json")
    parser.add_argument("--cohort-work", type=Path, default=BASE["D3_RESULT"])
    parser.add_argument("--out", type=Path, default=BASE["D3_RESULT"] / "axes")
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--center")
    args = parser.parse_args()
    axes = BASE["load_axes"]()
    intake = BASE["bind_protocol"](args.protocol, axes)
    registry = BASE["fixed_centers"](args.cohort, intake)
    policy = input_policy(args)
    bind_runner(policy)
    if args.mode == "run-center":
        require(args.center in policy["projected_roster"] and args.bank is not None,
                "Center not assigned to hybrid proof or missing bank")
        FROZEN["run_center"](args, axes, registry[args.center], intake, policy)
    else:
        union = dict(policy, projected_roster=policy["prior_projected_roster"] + policy["projected_roster"])
        FROZEN["aggregate"](args, axes, registry, union)


if __name__ == "__main__":
    main()
