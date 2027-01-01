#!/usr/bin/env python3
"""Offline consistency and exact original-template audit with no physical reads."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np


RESULTS = Path("results/research/route-b")


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_templates(limit):
    with np.load(RESULTS / "v193-step062/solver-witness.npz", allow_pickle=False) as a:
        baseline = a["f395-0__dense__relative_cholesky"]
        lu = a["f395-0__dense__relative_lu"]
        near = a["near"]
        steps = a["steps"]
    with np.load(RESULTS / "p66-tdcii-lc54/curvature.npz", allow_pickle=False) as a:
        legacy = a["full_stable_reference"]
    archive = RESULTS / "v196-first-parallel/cache/raw/nodes.jsonl"
    old_current = np.array([
        json.loads(x)["value"]["D"] for x in archive.read_text().splitlines()
    ])
    rows = []
    for direction, targets in enumerate(near):
        for step, (left, right) in enumerate(targets):
            inv_h2 = 1 / Fraction(float(steps[step]))**2
            for column in range(64):
                def curve(panel):
                    return (Fraction(float(panel[left, column])) +
                            Fraction(float(panel[right, column])) -
                            2 * Fraction(float(panel[0, column]))) * inv_h2
                base = curve(baseline)
                error = sum(abs(curve(v) - base) for v in (lu, legacy, old_current))
                error /= max(1, abs(base))
                rows.append((error, direction, step, column))
    largest = max(rows)
    return {
        "n": len(rows),
        "exceeds": sum(row[0] > Fraction(str(limit)) for row in rows),
        "max_original_budget": float(largest[0]),
        "max_row": list(largest[1:]),
    }


def current_subset(receipt, policy):
    panel = receipt["open_engineering_panel"]
    contract = policy["engineering"]
    limits = policy["original_thresholds"]
    rows = panel["rows"]
    expect(panel["nodes"] == contract["nodes"] and panel["anchors"] == contract["anchors"]
           and panel["observation_columns"] == contract["observations"]
           and panel["head_seeds"] == contract["head_seeds"]
           and panel["absolute_density_measure"] == "original XYZ", "Changed subset")
    expect([(row["anchor"], row["node"]) for row in rows] ==
           [(anchor, node) for anchor in panel["anchors"] for node in panel["nodes"]], "Rows missing")
    expect(all(row["column_count"] == panel["observation_columns"] for row in rows),
           "Incorrect column count")
    for key in ("B_direct_abs_nat", "B_chol_LU_nat", "B_ratio_abs_nat"):
        expect(all(len(row[key]) == 2 for row in rows), "Missing B head")
    checks = dict(
        density_absolute=all(max(row["D_direct_abs_nat"], row["D_LU_direct_abs_nat"],
                                 *row["B_direct_abs_nat"]) <= limits["density_absolute_nat"]
                             for row in rows),
        original_algebra=all(max(row["algebra"].values()) <= limits["original_algebra_relative"]
                             for row in rows),
        white=all(row["maximum_white_relative"] <= limits["per_rhs_white_relative"] for row in rows),
        projected=all(row["max_projection_abs"] <= limits["projection_absolute"] for row in rows),
        ratio=all(max(row["B_ratio_abs_nat"]) <= limits["logratio_absolute_nat"] for row in rows),
        dual_reference=all(max(row["D_chol_LU_nat"], *row["B_chol_LU_nat"]) <= limits["dual_reference_nat"]
                           for row in rows),
        zero_difference=all(row["zero_relative_nat"] == 0.0 for row in rows
                            if row["anchor"] == row["node"]),
        shift_closed=max(panel["closure"].values()) <= limits["dual_reference_nat"],
    )
    expect(checks == panel["checks"] and all(checks.values()) == panel["panel_subset_passes"],
           "Inconsistent subset verdict")
    expected = panel["curvature"]
    history = read(RESULTS / "v1961-first-parallel/cache/decision.json")["history"]
    left, middle, right = history["nodes"]
    h = Fraction(history["h"])
    with np.load(RESULTS / "v193-step062/solver-witness.npz", allow_pickle=False) as bank:
        ref_chol = bank["f395-0__dense__relative_cholesky"]
        ref_lu = bank["f395-0__dense__relative_lu"]
    with np.load(RESULTS / "p66-tdcii-lc54/curvature.npz", allow_pickle=False) as bank:
        old_lc54 = bank["full_stable_reference"]
    for method in ("delta_cholesky", "delta_lu"):
        summary = expected[method]
        expect([x["column"] for x in summary["columns"]] == list(range(64)), "Reduced G denominator")
        for row in summary["columns"]:
            column = row["column"]

            def curve(matrix):
                return (Fraction(float(matrix[left, column])) +
                        Fraction(float(matrix[right, column])) -
                        2 * Fraction(float(matrix[middle, column]))) / h**2

            base = curve(ref_chol)
            scale = max(1, abs(base))
            old_term = float(abs(curve(old_lc54) - base) / scale)
            cross_term = float(abs(Fraction(float(row["value"])) - base) / scale)
            lu_term = float(abs(curve(ref_lu) - base) / scale)
            expect(row["old_reference"] == old_term and row["reference_lu"] == lu_term
                   and abs(row["cross_bank"] - cross_term) <= 8e-17,
                   "Candidate curvature components do not reproduce")
            errors = tuple(row[k] for k in ("old_reference", "cross_bank", "reference_lu"))
            expect(all(math.isfinite(e) and e >= 0 for e in errors), "Invalid budget component")
            expect(abs(row["total"] - math.fsum(errors)) <= 4e-17
                   and row["within_original_numerical_limit"] ==
                   (row["total"] <= limits["curvature"]), "Curvature budget integrity")
        expect(summary["max"] == max(row["total"] for row in summary["columns"])
               and summary["exceeds"] == sum(not row["within_original_numerical_limit"]
                                             for row in summary["columns"]), "Curvature summary")
    return checks


def verify(args):
    report = read(args.report)
    policy = read(args.protocol)
    expect(sha(args.protocol) == report["protocol_sha256"]
           and sha(args.parent) == policy["parent_protocol_sha256"] == report["parent_protocol_sha256"]
           and sha(args.implementation) == report["implementation_sha256"], "Changed artifacts")
    for path, fingerprint in policy["governing_protocols"].items():
        expect(sha(Path(path)) == fingerprint, f"Changed input {path}")
    expect(report["held"] == read(args.parent)["restrictions"], "Changed restriction record")
    expect(not any(report[k] for k in ("formal_c6_2a_issued", "original_full_panel_run", "history_waived")),
           "Historical gate bypass")
    previous = read(RESULTS / "v1961-first-parallel/cache/history-identity.json")["nodes"]
    history = report["history_identity"]
    expect(len(history["rows"]) == 6 and history["reconstructed_matrices_rehashed"] == 6,
           "Incomplete reconstruction rehash")
    expect(history["original_hash_matches"] == 0 and not history["historical_gate"],
           "Original SHA claim changed")
    for row in history["rows"]:
        record = previous[row["family"]][str(row["node"])]
        expect(row["original_manifest_sha256"] == record["expected"]
               and row["prior_reconstruction_rehashed"]
               and row["reconstruction_sha256"] == record["actual"] and not row["matches_original"],
               "Reconstruction must retain mismatch")
    controls = report["known_answer_controls"]
    expect(controls["one_dimensional_S0"] == 6.8, "Degenerate known answer")
    for name, value in controls.items():
        if name == "one_dimensional_S0":
            continue
        expect(math.isfinite(value), "Nonfinite control")
        if name.endswith("_integral"):
            expect(abs(value - 1) <= policy["engineering"]["numerical_integral_tolerance"],
                   "Unnormalized quadrature")
        else:
            expect(0 <= value <= policy["engineering"]["control_tolerance"], "Known answer mismatch")
    # At x=0 the analytic normal ratio depends only on the log variance ratio.
    # In the known-answer prewhite chart S0=6.8, substituting I would even
    # make the target normalized variance negative: 1 + (0.8 - 1.7)/0.5².
    invalid_identity_variance = 1 + (0.8 - 1.7) / (0.5**2)
    expect(invalid_identity_variance < 0, "S0 negative control is ineffective")
    old = original_templates(policy["original_thresholds"]["curvature"])
    expect(old["max_row"] == [2, 2, 37] and old["n"] == history["historical_templates"]
           and old["exceeds"] == history["prior_historical_excess_count"]
           and old["max_original_budget"] == history["prior_historical_max"],
           "Reconstructed original history differs")
    return {
        "original_historical_templates": old,
        "engineering_subset_checks": current_subset(report, policy),
        "omit_S0_negative_control_variance": invalid_identity_variance,
        "independent_verifier_sha256": sha(Path(__file__)),
        "report_sha256": sha(args.report),
        "formal_c6_2a_issued": False,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "parent", "report", "implementation"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(verify(ap.parse_args()), indent=2, allow_nan=False))
