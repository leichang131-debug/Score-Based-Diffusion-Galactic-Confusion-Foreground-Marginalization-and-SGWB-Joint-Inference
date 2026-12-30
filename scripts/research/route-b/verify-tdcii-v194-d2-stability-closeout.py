#!/usr/bin/env python3
"""Verify all D2 synthetic receipts and report the repository's D3 admission evidence."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from tdcii_v194_d2_stability_common import digest, load_protocol, read_json, require, write_json
from tdcii_v194_d2_stability_selection import candidate_rows, optimizer_screen, validate_lock


NAMES = {
    "optimizer": "verify-tdcii-v194-d2-stability-optimizer.py",
    "gram": "verify-tdcii-v194-d2-stability-gram.py",
    "density": "verify-tdcii-v194-d2-stability-confirmation.py",
}
PREFLIGHT = "results/research/route-b/v194-step065a-bc-readiness/b-actual-preflight.json"


def checked_receipt(path, script, protocol_pin, held):
    record = read_json(path)
    require(record["implementation_sha256"] == digest(script), f"Implementation pin differs: {path.name}")
    require(record["protocol_sha256"] == protocol_pin, f"Protocol pin differs: {path.name}")
    require(record["held"] == held, f"Preservation markers differ: {path.name}")
    return record


def adam_analytic_upper_bound(settings):
    """Bound the bias-corrected first moment divided by the RMS by Cauchy–Schwarz."""
    rate = settings["learning_rate"]
    beta1, beta2 = settings["betas"]
    bounds = []
    for step in range(1, settings["updates"] + 1):
        first = [(1 - beta1) * beta1**lag / (1 - beta1**step) for lag in range(step)]
        second = [(1 - beta2) * beta2**lag / (1 - beta2**step) for lag in range(step)]
        bounds.append(rate * math.sqrt(math.fsum(a*a/b for a, b in zip(first, second, strict=True))))
    return max(bounds)


def run(protocol_path, selection_path, script_dir):
    protocol = load_protocol(protocol_path)
    selection = validate_lock(selection_path, protocol)
    hold = protocol["held"]
    pin = digest(protocol_path)
    lock_pin = digest(selection_path)
    receipt_dir = selection_path.parent
    receipts = {}
    pins = {}
    for role in ("optimizer", "gram"):
        dev_path = receipt_dir / selection["development_receipts"][role]["file"]
        confirm_path = receipt_dir / f"{role}-confirmation.json"
        script = script_dir / NAMES[role]
        dev = checked_receipt(dev_path, script, pin, hold)
        confirm = checked_receipt(confirm_path, script, pin, hold)
        require(confirm["phase"] == "confirmation", f"Invalid confirmation phase for {role}")
        key = "optimizer_stream_key" if role == "optimizer" else "stream_key"
        rules = protocol["followup"]
        for stage, receipt in (("development", dev), ("confirmation", confirm)):
            expected = [rules["synthetic_root"], rules["phase_keys"][stage], rules["roles"][role]]
            require(receipt[key] == expected, f"Invalid key for {role}/{stage}")
        confirmed_lock = confirm.get("selection_sha256", confirm.get("locked_selection_sha256"))
        require(confirmed_lock == lock_pin, f"Lock pin differs for {role}")
        receipts[role] = confirm
        pins[confirm_path.name] = digest(confirm_path)
    path = receipt_dir / "density-confirmation.json"
    density = checked_receipt(path, script_dir / NAMES["density"], pin, hold)
    require(density["selection_sha256"] == lock_pin and density["candidate"] == selection["candidate"]
            and density["selection_status"] == selection["status"]
            and density["confirmation_role"] == protocol["followup"]["roles"]["density"]
            and density["stream_key"] == [protocol["followup"]["synthetic_root"],
                                           protocol["followup"]["phase_keys"]["confirmation"],
                                           protocol["followup"]["roles"]["density"]],
            "Invalid density confirmation binding")
    pins[path.name] = digest(path)
    selected = selection["candidate"]
    pair = (selected["eta"], selected["ridge"])
    expected = {(0, 0), pair}
    tables = {role: candidate_rows(receipt) for role, receipt in receipts.items()}
    require(all(table.keys() == expected for table in tables.values()),
            "Confirmation may evaluate only the locked D2 pair and the zero control")

    optimizer = receipts["optimizer"]
    recovery_passed = (optimizer["recovery_restarts_fresh_process"] is True
                       and bool(optimizer["recovery_refusals"]) and all(optimizer["recovery_refusals"].values())
                       and all(row["exact_recovery"] for row in tables["optimizer"].values()))
    optimizer_passed = all(row["adam_screen_passed"] for row in tables["optimizer"].values())
    optimizer_gradient_passed = all(row["gradient_checks_passed"] for row in tables["optimizer"].values())
    gram_passed = all(row["checks_passed"] for row in tables["gram"].values())
    density_passed = (density["passed"] is True and len(density["cases"]) == 3
                      and all(r["passed"] for r in density["cases"].values())
                      and density["full_band_signed_frame"]["passed"] is True)
    screen = optimizer_screen(tables["optimizer"], tables["optimizer"][pair], protocol["followup"]["acceptance"])
    engineering_pass = recovery_passed and optimizer_passed and optimizer_gradient_passed and gram_passed and density_passed
    scientific_screen = pair != (0, 0) and screen["weak_passed"] and all(v["passed"] for v in screen["strong"].values())
    checkpoint = read_json(PREFLIGHT)
    require(checkpoint["formal_handoff_issued"] is False and checkpoint["may_start_model_physical_retest"] is False,
            "D3 needs a new check of formally signed physical inputs")
    state = checkpoint["coverage"]
    current = {
        "centers": state["terminal_centers_all_components_valid"],
        "directions": state["directions_available"],
        "model_endpoints": state["terminal_model_intervals_available"],
    }
    required = {"centers": 52, "directions": 312, "model_endpoints": 1248}
    return {
        "schema": "tdcii-v194-d2-synthetic-stability-closeout-v1",
        "protocol_sha256": pin,
        "selection_sha256": lock_pin,
        "confirmation_receipts_sha256": pins,
        "selection_status": selection["status"],
        "candidate": selected,
        "fresh_process_recovery_passed": recovery_passed,
        "frozen_optimizer_update_gates_passed": optimizer_passed,
        "optimizer_gradient_checks_passed": optimizer_gradient_passed,
        "pathological_gram_controls_passed": gram_passed,
        "independent_normalization_moments_and_gradients_passed": density_passed,
        "synthetic_engineering_passed": engineering_pass,
        "locked_candidate_confirmation_screen": screen if pair != (0, 0) else None,
        "positive_synthetic_candidate_confirmed": engineering_pass and scientific_screen,
        "adam_theoretical_diagnostic_not_an_acceptance_rule": {
            "frozen_actual_step_limit": protocol["followup"]["acceptance"]["adam_step_linf_max"],
            "bias_corrected_24_step_coordinate_upper_bound": adam_analytic_upper_bound(protocol["followup"]["adam"]),
        },
        "D3": {
            "formal_admission": False,
            "bound_preflight": PREFLIGHT,
            "preflight_time_utc": checkpoint["snapshot_capture_utc"],
            "observed_compact_coverage": current,
            "missing_from_compact_coverage": {key: required[key] - current[key] for key in current},
            "original_count_by_status": checkpoint["counts"],
            "missing_formal_artifacts": [
                "independent_original_and_numerical_full_.3/.4_handoff",
                "resolved_fallbacks_and_separate_release_receipt",
                "same_chart_d3_physical_labels_and_certified_target_precision",
                "independent_d3_fit_selection_and_retest_stream_registration",
                "frozen_physical_scales_and_paired_same_budget_d3_design",
                "new_prespecified_synthetic_followup_after_adam_weak_risk_and_weak_gram_failures",
            ],
        },
        "held": hold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--script-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    write_json(args.out, run(args.protocol, args.selection, args.script_dir))


if __name__ == "__main__":
    main()
