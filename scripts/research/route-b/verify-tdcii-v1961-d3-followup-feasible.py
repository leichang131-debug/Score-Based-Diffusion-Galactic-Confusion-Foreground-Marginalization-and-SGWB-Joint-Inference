#!/usr/bin/env python3
"""Independently verify every serialized D3 joint witness without optimization."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import runpy
from statistics import median

import numpy as np

from tdcii_v1961_d3_followup_feasible import digest, input_rows, read, write


AXIS_COUNT = 256
RISK_LIMIT = Fraction(1, 10000)
ORIGINAL_AUDITOR = Path(__file__).with_name("audit-tdcii-v1961-d3-physical-fit.py")


def axis_mask(rows, auditor):
    fit_labels = []
    for row in rows:
        if row["role"] == "fit":
            with np.load(row["axis_path"], allow_pickle=False) as pack:
                points, _ = auditor["label_parts"](pack)
            fit_labels.append(points)
    # Use exact medians rather than NumPy's rounded floats, including historical
    # float rounding only at the ranking boundary specified by the protocol.
    rank = [(float(median(values)), index) for index, values in enumerate(zip(*fit_labels, strict=True))]
    return [index for _, index in sorted(rank)[:64]]


def verify(manifest_path, result_path):
    # Reuse the older, separate independent implementation that signs direct
    # tensor and weak-risk contractions. Never invoke the witness solver here.
    auditor = runpy.run_path(str(ORIGINAL_AUDITOR))
    require, exact, enclosure = (auditor[x] for x in ("require", "exact", "enclosure"))
    rows = input_rows(manifest_path)
    weak = axis_mask(rows, auditor)
    result = read(result_path)
    require(result["schema"] == "tdcii-v1961-d3-followup-feasible-v1"
            and result["input_sha256"] == digest(manifest_path)
            and result["total_centers"] == len(rows) and result["weak_axes"] == weak
            and set(result["centers"]) == {row["id"] for row in rows},
            "Joint witness role coverage or fit-only weak ranking differs")
    audited = {}
    for row in rows:
        center = row["id"]
        record = result["centers"][center]
        require(record["role"] == row["role"] and record["axis_sha256"] == row["axis_sha256"],
                f"Joint witness attached to the wrong input: {center}")
        with np.load(row["axis_path"], allow_pickle=False) as pack:
            g, gr, b, br = auditor["arrays"](pack)
        bounds = []
        for name in ("pure", "witness"):
            proof = record[name]
            distribution = auditor["checked_vector"](proof["m"], AXIS_COUNT, "serialized joint masses")
            masses = auditor["exact_vector"](distribution)
            auditor["verify_caps"](masses, proof["pi_group0"])
            p = exact(proof["pi_group0"])
            cap = auditor["CAP"]
            require(all(x == 0 or x < (p if i < 128 else 1 - p) * cap
                        for i, x in enumerate(masses)), f"Open displacement cap attained: {center}")
            values, _ = auditor["physical_metrics"](g, gr, b, br, masses, weak)
            gm, grm, delta, _ = auditor["projected"](g, gr, masses, b, br)
            tangent = [2 * (x - y) for x, y in zip(gm, b, strict=True)]
            radius = [2 * (x + y) for x, y in zip(grm, br, strict=True)]
            support = cap * min(sum(min(0, q) for q in tangent[:128]),
                                sum(min(0, q) for q in tangent[128:]))
            lower = (delta[0] - auditor["dot"](tangent, masses) + support
                     - auditor["dot"](radius, [max(x, cap - x) for x in masses]))
            risks = {"positive": values["excess"], "negative": values["undershoot"]}
            risk_report = proof["signed_weak_risk"]
            target_values = [b[i] for i in weak]
            target_radii = [br[i] for i in weak]
            denominator = tuple(max(auditor["FLOOR"], sum((v + sign * r)**2 for v, r in
                                zip(target_values, target_radii, strict=True))) for sign in (-1, 1))
            for label, (lo, hi) in {**risks, "denominator": denominator}.items():
                lo_report, hi_report = map(exact, risk_report[label])
                require(0 <= lo_report <= lo <= hi <= hi_report,
                        f"{center} {name} {label} escapes its signed risk interval")
            margins = {k: RISK_LIMIT - exact(risk_report[k][1]) for k in risks}
            zero_axes = sum(x == 0 for x in masses)
            group_boundary = p in (0, 1)
            finite_logits = zero_axes == 0 and not group_boundary
            continuous_approach = min(margins.values()) > 0
            if name == "witness":
                opening = proof["open_density"]
                require(opening["zero_axes"] == zero_axes
                        and opening["group_probability_on_boundary"] == group_boundary
                        and opening["finite_logits_witness"] == finite_logits
                        and opening["strict_risks_allow_interior_approach"] == continuous_approach
                        and opening["strict_negative_tensor_margin"] == -proof["tensor_upper"]
                        and all(opening["strict_risk_margins"][k] == enclosure(q, q)[0]
                                for k, q in margins.items()),
                        f"Uncertified open-density approach: {center}")
            admitted = min(margins.values()) >= 0 and (finite_logits or continuous_approach)
            bounds.append((lower, delta, risks, admitted))
        pure, witness = bounds
        witness_upper = exact(record["witness"]["tensor_upper"])
        require(witness_upper >= witness[1][1], f"False tensor upper bound: {center}")
        lower = max(pure[0], witness[0])
        report_lower = exact(record["lower"])
        require(report_lower <= lower, f"False relaxed lower bound: {center}")
        upper = record["upper"]
        expected_method = "pure_tensor_qp" if pure[3] else "joint_signed_slsqp"
        require(record["method"] == expected_method, f"Wrong joint search branch: {center}")
        if pure[3]:
            require(record["pure"]["m"] == record["witness"]["m"]
                    and record["pure"]["pi_group0"] == record["witness"]["pi_group0"],
                    f"Pure feasible witness changed: {center}")
        checked_upper = exact(upper) if upper is not None else None
        if witness[3]:
            require(checked_upper is not None and checked_upper >= witness[1][1]
                    and checked_upper >= report_lower,
                    f"Joint bracket is incomplete: {center}")
            width = checked_upper - report_lower
            require(record["width"] == enclosure(width, width)[1], f"Incorrect joint bracket width: {center}")
        else:
            require(upper is None and record["width"] is None, f"Uncertified joint upper: {center}")
        status = ("pass" if checked_upper is not None and checked_upper < 0
                  else "hold_no_certified_joint_improvement")
        require(record["status"] == status, f"Wrong joint disposition: {center}")
        audited[center] = {
            "role": row["role"], "axis_sha256": row["axis_sha256"],
            "status": status, "method": expected_method, "verified_relaxed_lower": enclosure(lower, lower)[0],
            "verified_joint_upper": None if checked_upper is None else enclosure(*witness[1])[1],
            "reported_joint_width": record["width"],
            "verified_weak_risk": {sign: enclosure(*risk) for sign, risk in witness[2].items()},
        }
    held = [center for center, rec in audited.items() if rec["status"] != "pass"]
    require(result["held_centers"] == held and result["fully_passed"] == (not held),
            "Runner has a different cohort disposition")
    # This audit contains only aggregate-compatible evidence and diagnostics.
    # The fit process may bind its fingerprint and global result, but must not
    # consume selection or retest witnesses.
    return {"schema": "tdcii-v1961-d3-followup-feasible-independent-v1",
            "input_sha256": digest(manifest_path), "result_sha256": digest(result_path),
            "original_independent_auditor_sha256": digest(ORIGINAL_AUDITOR),
            "verified_centers": len(audited), "passed_centers": len(audited) - len(held),
            "weak_axes": weak, "fully_passed": not held, "held_centers": held, "centers": audited}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "result", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--token", type=Path)
    args = parser.parse_args()
    result = verify(args.manifest, args.result)
    write(args.out, result)
    if args.token is not None:
        fields = ("input_sha256", "result_sha256", "verified_centers", "passed_centers",
                  "weak_axes", "fully_passed")
        write(args.token, {"schema": "tdcii-v1961-d3-followup-feasible-token-v1",
                           "independent_sha256": digest(args.out), **{key: result[key] for key in fields}})
    print(json.dumps({key: result[key] for key in ("verified_centers", "passed_centers", "fully_passed")}))


if __name__ == "__main__":
    main()
