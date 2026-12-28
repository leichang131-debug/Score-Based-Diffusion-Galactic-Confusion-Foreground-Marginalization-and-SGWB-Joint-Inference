#!/usr/bin/env python3
"""Review the frozen numerical endpoint denominator without imputing missing bounds."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

CENTERS = ("a-010", "a-012", "a-013", "a-040")
BANKS = ("A", "B")
TARGETS = ("factor_only", "combined")
FAMILIES = ("full", "direction", "diagonal", "mixed")
WHITE = Fraction.from_float(2e-11)
ARITHMETIC = Fraction.from_float(4e-11)
OLD = Path("results/research/route-b/v193-step065a-repaired-whitening/controls")
TOTAL = Fraction.from_float(1e-10)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def loaded(directory, name, registration):
    result = directory / name
    if not result.is_file():
        return None
    row = read(result)
    require(row["registration_sha256"] == digest(directory / registration), f"Unbound {result}")
    return row


def consider(base, charts, plan_sha, protocol, center, side, target):
    ledger = base / center / side
    chart = ledger / "direction"
    initial = loaded(chart, "receipt.json", "registration.json")
    phase = ledger / target
    inverse = loaded(phase / "inverse", "receipt.json", "registration.json")
    proof = loaded(phase, "proof.json", "proof-registration.json")
    ar = loaded(phase, "arithmetic.json", "arithmetic-registration.json")
    actual = loaded(phase, "actual.json", "actual-registration.json")
    models = protocol["controls"]["hypotheses"]
    available = {"direction": bool(initial), "coordinate_whitening": bool(proof),
                 "coordinate_arithmetic_design": bool(ar), "shared_inverse": bool(inverse),
                 "coordinate_physical_evaluation": bool(actual)}
    source_sha = protocol["source_pins"][side]["bank_manifest_sha256"]
    if initial:
        fresh_path = charts / center / side / "chart/chart.json"
        fresh = read(fresh_path)
        fixed = read(OLD / f"{center}-{side}" / "chart.json")
        check = ("axes", "probes", "masses", "q", "weights")
        require(read(chart / "registration.json")["input_sha256"]["chart"] == digest(fresh_path)
                and all(fresh["array_sha256"][x] == fixed["array_sha256"][x] for x in check)
                and all(fresh[x] == fixed[x] for x in ("theta", "stationary_sha256", "model_names")),
                "Frozen parameter, model geometry, probe, q or weights mismatch")
        require(initial["protocol_sha256"] == plan_sha and initial["center"] == center
                and initial["bank"] == side and initial["source_count"] == 218547
                and initial["coefficient_batches"] == 720 and initial["probes"] == 24
                and initial["phase_rays"] == 4
                and read(chart / "registration.json")["input_sha256"]["bank"] == source_sha,
                "Direction receipt uses a different bank or center")
    if proof:
        require(proof["inputs_sha256"]["protocol"] == plan_sha and inverse
                and proof["inputs_sha256"]["inverse"] == digest(phase / "inverse/receipt.json")
                and proof["inputs_sha256"]["priority"] == digest(chart / "receipt.json")
                and proof["inputs_sha256"]["source"] == source_sha
                and (proof["center"], proof["bank"], proof["target"]) == (center, side, target),
                "Incorrect coordinate proof lineage")
    if ar:
        require(ar["proof_sha256"] == digest(phase / "proof.json")
                and ar["charts_and_source_runner"]["inputs_sha256"]["source"] == source_sha,
                "Arithmetic certificate uses different source or coordinate proof")
    if actual:
        require(actual["inputs_sha256"]["protocol"] == plan_sha and inverse
                and actual["inputs_sha256"]["inverse"] == digest(phase / "inverse/receipt.json")
                and actual["inputs_sha256"]["source"] == source_sha
                and (actual["replay"]["sources"], actual["replay"]["batches"],
                     actual["replay"]["four_phase_rays"]) == (218547, 720, 4)
                and (actual["center"], actual["bank"], actual["target"]) == (center, side, target),
                "Actual coordinate replay uses different source or factor")
    endpoints = []
    for model in models:
        for fam in FAMILIES:
            if fam == "direction":
                row = None if not initial else initial["targets"][target]["direction"][model]
                wb = None if row is None else row["whitening_upper_over_q"]
                ab = None if row is None else row["arithmetic_upper_over_q"]
                q = None if row is None else row["q_lower"]
            else:
                row = None if not proof else proof["endpoints"][model][fam]
                wb = None if row is None else row["whitening_relative_upper"]
                ab = None if not ar else ar["endpoints"][model][fam]["arithmetic_relative_upper"]
                measured = None if not actual else actual["endpoints"][model][fam]
                if measured:
                    wb = measured["shared_factor_solver_whitening_relative_upper"] if wb is None else min(
                        wb, measured["shared_factor_solver_whitening_relative_upper"])
                    ab = measured["contraction_arithmetic_relative_upper"]
                    require(row is None or row["q_lower"] == measured["q_lower"],
                            "Actual and analytic contraction used different endpoints")
                q = measured["q_lower"] if measured else None if row is None else row["q_lower"]
            white = None if wb is None else Fraction.from_float(wb)
            ari = None if ab is None else Fraction.from_float(ab)
            require(white is None or white >= 0, "Negative whitening bound")
            require(ari is None or ari >= 0, "Negative arithmetic bound")
            combined = white + ari if white is not None and ari is not None else None
            endpoints.append({"center": center, "bank": side, "target": target, "model": model, "family": fam,
                              "q_lower": q, "whitening_upper_over_q": wb, "arithmetic_upper_over_q": ab,
                              "arithmetic_role": "measured" if fam == "direction" or actual else "design_certificate",
                              "whitening_pass": None if white is None else white <= WHITE,
                              "arithmetic_pass": None if ari is None else ari <= ARITHMETIC,
                              "conditional_numerical_pass": None if combined is None else
                                  combined <= TOTAL and white <= WHITE and ari <= ARITHMETIC,
                              "historical_source_upper_over_q": None})
    return available, endpoints


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--charts", required=True, type=Path)
    args = cli.parse_args()
    p = read(args.protocol)
    work, results = {}, []
    for center in CENTERS:
        for side in BANKS:
            for target in TARGETS:
                key = f"{center}-{side}-{target}"
                work[key], endpoints = consider(args.protocol.parent, args.charts, digest(args.protocol), p, center, side, target)
                results.extend(endpoints)
    require(len(results) == p["controls"]["expected_endpoint_count"] == 384, "Wrong endpoint denominator")
    statuses = {}
    for flag in ("whitening_pass", "arithmetic_pass", "conditional_numerical_pass"):
        statuses[flag] = {label: sum(x[flag] is value for x in results)
                          for label, value in (("passed", True), ("failed", False), ("missing", None))}
    with args.out.open("x") as file:
        json.dump({"schema": "tdcii-v193-step065a-forward-whitening-independent-numerics-v1",
                   "frozen_protocol_sha256": digest(args.protocol), "groups": work, "denominator": len(results),
                   "statuses": statuses, "endpoints": results,
                   "conditional_numerical_certificate_complete":
                       statuses["conditional_numerical_pass"]["passed"] == len(results),
                   "may_start_formal_52": False, "historical_source_forward_error_certified": False,
                   "historical_source_note": "The numerical certificate covers the reconstructed bank. "
                       "The unavailable historical coefficient files require a separate endpoint enclosure.",
                   "original_sha256_gate_passed": False, "formal_52_started": False,
                   "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
                   "sealed_streams": p["sealed_streams"], "legacy_sampling": p["legacy_sampling"]},
                  file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
