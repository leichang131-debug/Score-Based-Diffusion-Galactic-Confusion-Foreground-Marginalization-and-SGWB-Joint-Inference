#!/usr/bin/env python3
"""Independently replay a physical teacher role and release signed fit-only labels."""

import argparse
import json
from pathlib import Path
import runpy
from statistics import median

import numpy as np

from tdcii_v1961_d3_followup_feasible import digest, read, require, write
from tdcii_v1961_d3_teacher_feasible import (
    AXES, COUNT, INDEPENDENT, LABELS, RESULT, RISK_LIMIT, TOKEN, WEAK_COUNT,
    frozen_fit_mask, role_dir, role_inputs,
)


AUDITOR = Path(__file__).with_name("audit-tdcii-v1961-d3-physical-fit.py")


def fit_mask(rows, auditor):
    labels = []
    for row in rows:
        with np.load(row["axis_path"], allow_pickle=False) as pack:
            b, _ = auditor["label_parts"](pack)
        labels.append(b)
    order = sorted((float(median(values)), i) for i, values in enumerate(zip(*labels, strict=True)))
    return [i for _, i in order[:WEAK_COUNT]]


def exact_witness(auditor, g, gr, b, br, weak, witness, center):
    exact, dot = auditor["exact"], auditor["dot"]
    masses = auditor["exact_vector"](auditor["checked_vector"](witness["m"], AXES, "teacher masses"))
    p = exact(witness["pi_group0"])
    auditor["verify_caps"](masses, p)
    cap = auditor["CAP"]
    slack = [(p if i < 128 else 1-p) * cap-x for i, x in enumerate(masses)]
    require(all(x == 0 or h > 0 for x, h in zip(masses, slack, strict=True)),
            f"Teacher mass attains an open displacement cap: {center}")
    gm, grm, delta, _ = auditor["projected"](g, gr, masses, b, br)
    values, _ = auditor["physical_metrics"](g, gr, b, br, masses, weak)
    gradient = [2*(x-y) for x, y in zip(gm, b, strict=True)]
    radius = [2*(x+y) for x, y in zip(grm, br, strict=True)]
    support = cap * min(sum(min(0, x) for x in gradient[:128]), sum(min(0, x) for x in gradient[128:]))
    lower = (delta[0]-dot(gradient, masses)+support
             -dot(radius, [max(x, cap-x) for x in masses]))
    risk = {"positive": values["excess"], "negative": values["undershoot"]}
    denom = {"denominator": tuple(max(auditor["FLOOR"], sum((b[i]+s*br[i])**2 for i in weak)) for s in (-1, 1))}
    reported = witness["signed_weak_risk"]
    for sign, (lo, hi) in {**risk, **denom}.items():
        report_lo, report_hi = map(exact, reported[sign])
        require(0 <= report_lo <= lo <= hi <= report_hi, f"Wrong {sign} teacher bounds: {center}")
    risk_margin = {sign: RISK_LIMIT-exact(reported[sign][1]) for sign in risk}
    finite = all(masses) and p not in (0, 1)
    admitted = min(risk_margin.values()) >= 0 and (finite or min(risk_margin.values()) > 0)
    return {"lower": lower, "objective": delta, "risk": risk, "admitted": admitted,
            "slack": slack, "risk_margin": risk_margin, "finite": finite, "masses": masses, "p": p}


def check_center(row, proof, weak, auditor):
    center = row["id"]
    exact, enclosed = auditor["exact"], auditor["enclosure"]
    require(proof["role"] == row["role"] and proof["axis_sha256"] == row["axis_sha256"],
            f"Teacher witness has a different role or chart: {center}")
    with np.load(row["axis_path"], allow_pickle=False) as pack:
        g, gr, b, br = auditor["arrays"](pack)
    pure, joint = [exact_witness(auditor, g, gr, b, br, weak, proof[key], center)
                   for key in ("pure", "witness")]
    lower = max(pure["lower"], joint["lower"])
    upper = proof["upper"]
    witness = proof["witness"]
    openness = witness["open_density"]
    margins = joint["risk_margin"]
    require(exact(witness["tensor_upper"]) >= joint["objective"][1]
            and openness["zero_axes"] == sum(x == 0 for x in joint["masses"])
            and openness["finite_logits_witness"] == joint["finite"]
            and openness["group_probability_on_boundary"] == (joint["p"] in (0, 1))
            and openness["strict_risks_allow_interior_approach"] == (min(margins.values()) > 0)
            and openness["strict_negative_tensor_margin"] == -witness["tensor_upper"]
            and all(openness["strict_risk_margins"][k] == enclosed(x, x)[0] for k, x in margins.items()),
            f"Incorrect teacher slack, margin or objective interval: {center}")
    require(exact(proof["lower"]) <= lower, f"Invalid teacher lower bound: {center}")
    expected_route = "pure_tensor_qp" if pure["admitted"] else "joint_signed_slsqp"
    require(proof["method"] == expected_route, f"Changed teacher solver branch: {center}")
    if pure["admitted"]:
        require((joint["masses"], joint["p"]) == (pure["masses"], pure["p"]),
                f"Feasible pure teacher mass changed: {center}")
    if joint["admitted"]:
        require(upper is not None and exact(upper) >= joint["objective"][1] and exact(upper) >= exact(proof["lower"]),
                f"Invalid teacher upper bound: {center}")
        width = exact(upper)-exact(proof["lower"])
        require(proof["width"] == enclosed(width, width)[1], f"Invalid teacher bracket width: {center}")
    else:
        require(upper is None and proof["width"] is None, f"An uncertified teacher reports an upper: {center}")
    status = "pass" if upper is not None and upper < 0 else "hold_no_certified_joint_improvement"
    require(proof["status"] == status, f"Wrong independently certified teacher disposition: {center}")
    slack_min = min(joint["slack"])
    return {
        "role": row["role"], "axis_sha256": row["axis_sha256"], "method": expected_route, "status": status,
        "verified_relaxed_lower": enclosed(lower, lower)[0],
        "verified_joint_upper": None if upper is None else enclosed(*joint["objective"])[1],
        "reported_joint_width": proof["width"],
        "verified_weak_risk": {k: enclosed(*interval) for k, interval in joint["risk"].items()},
        "minimum_group_cap_slack": enclosed(slack_min, slack_min)[0],
        "zero_mass_axes": openness["zero_axes"],
    }


def verify(manifest_path, result_path):
    role, rows = role_inputs(manifest_path)
    auditor = runpy.run_path(str(AUDITOR))
    weak = fit_mask(rows, auditor) if role == "fit" else frozen_fit_mask()
    result = read(result_path)
    manifest_sha = digest(manifest_path)
    require(result["schema"] == RESULT and result["role"] == role and result["input_sha256"] == manifest_sha
            and result["weak_axes"] == weak and result["total_centers"] == COUNT
            and set(result["centers"]) == {row["id"] for row in rows},
            "Teacher result does not cover the independently signed roles and weak mask")
    audited = {x["id"]: check_center(x, result["centers"][x["id"]], weak, auditor) for x in rows}
    held = [center for center, proof in audited.items() if proof["status"] != "pass"]
    require(result["held_centers"] == held and result["fully_passed"] == (not held),
            "Joint runner and independent teacher dispositions differ")
    return {
        "schema": INDEPENDENT, "input_sha256": manifest_sha, "result_sha256": digest(result_path),
        "role": role, "original_independent_auditor_sha256": digest(AUDITOR),
        "verified_centers": COUNT, "passed_centers": COUNT-len(held), "weak_axes": weak,
        "fully_passed": not held, "held_centers": held, "centers": audited,
    }


def make_fit_labels(summary, result_path, independent_path):
    result = read(result_path)
    require(summary["role"] == result["role"] == "fit" and summary["fully_passed"]
            and digest(result_path) == summary["result_sha256"], "Only signed fit masses may supervise")
    certified = {}
    for name, row in result["centers"].items():
        witness = row["witness"]
        certified[name] = {key: row[key] for key in ("lower", "upper", "axis_sha256")}
        certified[name].update({key: witness[key] for key in ("m", "pi_group0", "signed_weak_risk")})
    return {"schema": LABELS, "role": "fit", "input_sha256": summary["input_sha256"],
            "result_sha256": summary["result_sha256"], "independent_sha256": digest(independent_path),
            "weak_axes": summary["weak_axes"], "centers": certified,
            "note": "Group probability is custody metadata. Only m is a training target."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    role = read(args.manifest)["role"]
    directory = role_dir(role)
    result_path = directory / "joint-feasible.json"
    independent_path = directory / "joint-feasible-independent.json"
    summary = verify(args.manifest, result_path)
    write(independent_path, summary)
    fields = ("role", "input_sha256", "result_sha256", "verified_centers", "passed_centers",
              "weak_axes", "fully_passed")
    token = {"schema": TOKEN, "independent_sha256": digest(independent_path),
             **{key: summary[key] for key in fields}}
    if role == "fit" and summary["fully_passed"]:
        fit_labels = directory / "teacher-labels.json"
        write(fit_labels, make_fit_labels(summary, result_path, independent_path))
        token["fit_labels_sha256"] = digest(fit_labels)
    write(directory / "joint-feasible-token.json", token)
    print(json.dumps({key: summary[key] for key in ("role", "verified_centers", "passed_centers", "fully_passed")}))


if __name__ == "__main__":
    main()
