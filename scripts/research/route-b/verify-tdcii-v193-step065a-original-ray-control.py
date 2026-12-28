#!/usr/bin/env python3
"""Compare the original unsplit a-012 ray algorithm with the complete recovery target."""

import argparse
import json
import math
from hashlib import file_digest
from pathlib import Path

BUDGET = 2e-11
FAMILIES = ("full", "direction", "diagonal", "mixed")
TARGETS = ("factor_only", "combined")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(test, message):
    if not test:
        raise ValueError(message)


def compare(original, fast, registration, known, runner):
    a, b, reg, control = map(load, (original, fast, registration, known))
    topology_keys = ("center", "protocol_sha256", "pair", "stationary_sha256", "represented_weights",
                     "sources_each", "coefficient_batches_each", "phase_rays_each_source", "endpoint_hypotheses",
                     "endpoint_families", "original_whitening_allocation", "original_total_relative_gate",
                     "original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
                     "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")
    require(a["center"] == b["center"] == "a-012"
            and all(a[key] == b[key] for key in topology_keys)
            and a["schema"] == b["schema"] == "tdcii-v193-step065a-local-construction-whitening-v1"
            and a["registration_sha256"] == digest(registration)
            and a["runner_sha256"] == reg["runner_sha256"] == control["runner_sha256"] == digest(runner)
            and b["direct_source_sha256"] == digest(runner)
            and a["native"]["c_source_sha256"] == reg["native_sha256"] == control["native"]["c_source_sha256"]
            and a["known_answer"] == control["known_answer"] == b["known_answer"]["original"]
            and control["known_answer"]["passed"]
            and reg["known_answer_sha256"] == digest(known)
            and a["original_whitening_allocation"] == BUDGET and a["original_total_relative_gate"] == 1e-10
            and a["full_absolute_forward_budget_certified"] is False
            and b["full_absolute_forward_budget_certified"] is False,
            "Original and accelerated scopes or known answers differ")
    keys = ("bank_manifest_sha256", "gram_receipt_sha256", "factor_representation_sha256",
            "scale_sha256", "represented_inverse_residual_frobenius", "matrix_enclosures")
    results = {}
    for side in ("A", "B"):
        exact, accelerated = a["banks"][side], b["banks"][side]
        require(all(exact[key] == accelerated[key] for key in keys)
                and exact["bank_manifest_sha256"] == reg["bank_manifest_sha256"][side]
                and exact["gram_receipt_sha256"] == reg["gram_receipt_sha256"][side],
                f"Conditional whitening inputs differ for bank {side}")
        results[side] = {}
        for target in TARGETS:
            original_rows = exact["local_endpoint_enclosures"][target]["endpoints"]
            fast_rows = accelerated["local_endpoint_enclosures"][target]["endpoints"]
            require(set(original_rows) == set(fast_rows) and len(original_rows) == 6, "Model roster changed")
            for model in original_rows:
                require(set(original_rows[model]) == set(fast_rows[model]) == set(FAMILIES),
                        "Endpoint family roster changed")
            comparison = {}
            for model in original_rows:
                for family in FAMILIES:
                    left, right = original_rows[model][family], fast_rows[model][family]
                    p = left["conditional_whitening_upper_over_q_lower"]
                    q = right["conditional_whitening_upper_over_q_lower"]
                    require(left["positive_q_lower"] == right["positive_q_lower"] > 0
                            and all(math.isfinite(x) and x >= 0 for x in (p, q))
                            and left["whitening_allocation_passed"] == (p <= BUDGET)
                            and right["whitening_allocation_passed"] == (q <= BUDGET),
                            "Numerical bound or original flag differs")
                    comparison[f"{model}/{family}"] = {
                        "q_lower": left["positive_q_lower"], "original_upper": p,
                        "accelerated_upper": q, "original_pass": p <= BUDGET,
                        "accelerated_pass": q <= BUDGET,
                    }
            results[side][target] = comparison
    record = {
        "schema": "tdcii-v193-step065a-original-ray-a012-control-v1",
        "center": a["center"], "endpoints": results, "tested_each_implementation": 96,
        "original_receipt_sha256": digest(original), "accelerated_receipt_sha256": digest(fast),
        "registration_sha256": digest(registration), "original_seconds": a["wall_seconds"],
        "accelerated_seconds": b["wall_seconds"], "original_whitening_allocation": BUDGET,
        "original_total_relative_gate": 1e-10, "original_sha256_gate_passed": False,
        "may_start_formal_52": False, "formal_52_started": False,
        "legacy_sampling": a["legacy_sampling"], "sealed_streams": a["sealed_streams"],
    }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "fast", "registration", "known", "runner", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    checked = compare(args.original, args.fast, args.registration, args.known, args.runner)
    with args.out.open("x") as stream:
        json.dump(checked, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
