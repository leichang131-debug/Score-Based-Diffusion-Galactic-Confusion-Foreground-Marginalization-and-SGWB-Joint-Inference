#!/usr/bin/env python3
"""Cross-check published receipts for the missing-only Triangle forward replay."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path("results/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/triangle-forward-missing-only.json")
REJECTION = ROOT / "v193-step065a-numerical-repair/input-rejection.json"
OLD = ROOT / "v193-step065a-repaired-whitening"
ORIGINAL_CANARY_NAME = "verify-tdcii-v193-step065a-rebuild-canary.py"
CENTERS = ("a-010", "a-012", "a-013", "a-040")
HOLD = {"original_sha256_gate_passed": False, "formal_52_started": False,
        "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
        "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_hold(record):
    require(all(record[k] == value for k, value in HOLD.items()),
            "Original SHA-256 status or frozen execution scope changed")


def check_wave(directory, plan_sha):
    paths = [directory / f"wave-{lane}.json" for lane in ("first", "second")]
    first, second = map(read, paths)
    keep = (26, 271)
    target = (24, 80)
    plan = read(PLAN)
    registration = directory / "wave-registration.json"
    for lane, row in zip(("first", "second"), (first, second), strict=True):
        check_hold(row)
        require(row["run"] == lane and row["protocol_sha256"] == plan_sha
                and row["registration_sha256"] == digest(registration)
                and row["phase_epoch_tcb_s"] == 0 and row["cross_day_same_tcb_epoch"]
                and row["source_ids_verified"] and row["phase_verified"]
                and row["original_batches_preserved"] == sum(keep)
                and row["missing_batches_replayed"] == row["triangle_waveform_calls_per_day"] == sum(target)
                and row["replayed_source_count"] == 53248,
                "Original replay roster or phase custody changed")
        expected = {item["file"] for band in plan["bands"].values()
                    for item in band["fresh_triangle_forward"]}
        actual = {item["file"] for item in row["batches"] if item["provenance"] == "fresh_triangle_forward"}
        require(expected == actual, "Replay batch ID roster mismatch")
    require(all(first[k] == second[k] for k in ("catalogue_zero_phase_sha256",
                                                "frozen_observation_times_tcb_sha256")),
            "The two replays used different source phases or times")
    return {p.name: digest(p) for p in (*paths, registration)}


def check_centers(directory, plan_sha):
    controls = {}
    for center in CENTERS:
        paths = directory / center
        freeze_path = paths / "registration.json"
        receipt_path = paths / "receipt.json"
        registered, row = read(freeze_path), read(receipt_path)
        check_hold(registered)
        check_hold(row)
        for lane, source, side in (("first", "1", "A"), ("second", "2", "B")):
            entry = registered["inputs"]["banks"][source]
            assembly = directory / f"bank-{lane}-assembly.json"
            waves = directory / f"wave-{lane}.json"
            require(entry["manifest_sha256"] == row[f"{side}_manifest_sha256"] == read(assembly)["bank_manifest_sha256"]
                    and entry["independent_wave_receipt_sha256"] == digest(waves)
                    and entry["hybrid_bank_receipt_sha256"] == digest(assembly)
                    and entry["retained_original_in_scope"] == 297
                    and entry["original_sha_matched_coefficients"] == 613
                    and entry["all_archived_rows_checked_by_replay"] == 727,
                    f"Source bank receipt changed at {center}")
        history = ROOT / "v193-step065a/development-a" / f"center-{center[-3:]}"
        inputs = registered["inputs"]
        require(inputs["raw_observation_sha256"] == digest(history.with_suffix(".npz"))
                and inputs["historical_receipt_sha256"] == digest(history.with_suffix(".json")),
                f"Original observation or historical approval changed for {center}")
        require(registered["implementation_sha256"][ORIGINAL_CANARY_NAME] == row["runner_sha256"]
                and row["maximum_required_relative_error"] == 1e-10
                and row["frozen_additive_forward_budget"] == {
                    "source_coefficients_at_endpoint": 4e-11,
                    "covariance_and_whitening_at_endpoint": 2e-11,
                    "arithmetic_and_summation_at_endpoint": 4e-11,
                }, f"Original control calculation or budget changed for {center}")
        require(registered["center"] == row["center"] == center
                and row["forward_missing_only_protocol_sha256"] == registered["protocol_sha256"] == plan_sha
                and row["forward_missing_only_registration_sha256"] == digest(freeze_path)
                and row["source_count"] == 218547
                and not row["same_A_and_B_input_diagnostic_only"],
                f"Unbound or incomplete control {center}")
        coord = row["observed_all_coordinate_discrepancy"]
        require(coord["diagonal"]["entries"] == 4740 and coord["strict_mixed"]["entries"] == 11231430,
                f"Coordinate denominator changed for {center}")
        endpoints = [entry for arm in row["candidate_endpoints"].values() for entry in arm.values()]
        require(len(row["candidate_endpoints"]) == 6 and len(endpoints) == 24,
                f"Endpoint denominator changed for {center}")
        anchors = row["historical_fourth_anchors"]
        passed_anchors = sum(entry["passed"] for entry in anchors.values())
        passed_endpoints = sum(entry["point_gate_passed"] for entry in endpoints)
        dense = row["gaussian_history"]
        point_gate = (passed_anchors == len(anchors) and passed_endpoints == len(endpoints)
                      and all(coord[k]["point_gate_passed"] for k in ("diagonal", "strict_mixed"))
                      and dense["fixed_likelihood_gate_passed"])
        require(point_gate == row["point_gate_passed"] and passed_endpoints == row["model_endpoint_point_passes"]
                and not row["formal_canary_passed"] and not row["may_start_formal_52"],
                f"Control receipt verdict is inconsistent for {center}")
        controls[center] = {
            "registration_sha256": digest(freeze_path), "receipt_sha256": digest(receipt_path),
            "historical_fourth_passed": [passed_anchors, len(anchors)],
            "model_point_endpoints_passed": [passed_endpoints, len(endpoints)],
            "historical_intervals_compatible": [sum(x["old_interval_compatible"] for x in endpoints), len(endpoints)],
            "dense_logpdf_budget_nat": dense["historical_logpdf_nat_gate"],
            "dense_logpdf_maximum_error_nat": max(dense[f"max_{left}_vs_{right}_logpdf_error_nat"]
                                                   for left, right in (("A", "archive"), ("B", "archive"), ("A", "B"))),
            "diagonal_maximum_relative": coord["diagonal"]["maximum_relative_with_nonzero_reference"],
            "mixed_maximum_relative": coord["strict_mixed"]["maximum_relative_with_nonzero_reference"],
            "white_covariance_frobenius": dense["whitened_covariance_difference_Frobenius"],
            "point_gate_passed": point_gate, "formal_canary_passed": row["formal_canary_passed"],
            "wall_seconds": row["wall_seconds"],
        }
    return controls



def as_dyad(value):
    coefficient, exponent = value
    return Fraction(int(coefficient, 16)) * Fraction(2) ** exponent


def check_bands(directory, plan_sha):
    bands = directory / "bands"
    registered = read(bands / "registration.json")
    weak_path = bands / "sources-and-exact-weak.json"
    pair_path = bands / "covariance-pair.json"
    receipt_path = bands / "band-handoff.json"
    weak, pair, receipt = map(read, (weak_path, pair_path, receipt_path))
    check_hold(registered)
    check_hold(weak)
    check_hold(receipt)
    require(receipt["global_protocol_sha256"] == registered["global_protocol_sha256"] == plan_sha
            and receipt["registration_sha256"] == digest(bands / "registration.json")
            and receipt["source_phase_and_weak_receipt_sha256"] == digest(weak_path)
            and receipt["covariance_receipt_sha256"] == digest(pair_path)
            and not receipt["endpoint_forward_error_budget_certified"],
            "Historical band evidence is not cryptographically bound to its inputs")
    threshold = Fraction(1, 10**10)
    weak_summary = {}
    for band, expected, row in zip((0, 1), (112, 108), weak["weak_bands"], strict=True):
        require(row["band_index"] == band and row["coordinate_count"] == expected
                and len({item["packed_coordinate"] for item in row["coordinates"]}) == expected,
                "Weak-coordinate denominator changed")
        metrics = {}
        for coordinate in row["coordinates"]:
            values = {k: as_dyad(v) for k, v in coordinate["power_dyads"].items()}
            require(values["forward"] > 0 and values["retarded"] > 0, "Invalid historical denominator")
            ratios = {
                "first_vs_forward": (values["first"] - values["forward"]) / values["forward"],
                "second_vs_forward": (values["second"] - values["forward"]) / values["forward"],
                "repeat_vs_forward": (values["first"] - values["second"]) / values["forward"],
                "first_vs_retarded": (values["first"] - values["retarded"]) / values["retarded"],
                "second_vs_retarded": (values["second"] - values["retarded"]) / values["retarded"],
            }
            for key, value in ratios.items():
                require(float(value) == coordinate["signed_relative_errors"][key],
                        "Stored weak-coordinate ratio disagrees with exact dyad")
                metrics.setdefault(key, []).append(abs(value))
        maximums = {key: float(max(values)) for key, values in metrics.items()}
        failures = {key: sum(value > threshold for value in values) for key, values in metrics.items()}
        passed = not any(failures[key] for key in ("first_vs_forward", "second_vs_forward", "repeat_vs_forward"))
        require(passed == row["passed"] and all(
            failures[k] == row["metrics"][k]["failures"] and
            maximums[k] == row["metrics"][k]["maximum_absolute_relative"] for k in metrics),
            "Stored weak-coordinate verdict disagrees with exact dyads")
        weak_summary[str(band)] = {"denominator": expected, "passed": passed,
                                  "maximum_relative": maximums, "failures": failures}
    archive = read(ROOT / "v193-step063/source-bank.json")
    checks = {}
    for lane, pair_position, archive_kept in (("first", "left", 613), ("second", "right", 613)):
        assembly_path = directory / f"bank-{lane}-assembly.json"
        assembly = read(assembly_path)
        assembly_reg = directory / f"bank-{lane}-registration.json"
        wave_path = directory / f"wave-{lane}.json"
        archived = {row["file"]: row["sha256"] for row in archive["coefficient_files"]}
        coefficients = assembly["coefficient_custody"]
        check_hold(assembly)
        require(assembly["registration_sha256"] == digest(assembly_reg)
                and assembly["triangle_receipt_sha256"] == digest(wave_path)
                and assembly["bank_manifest_sha256"] == registered["candidate_manifest_sha256"][lane]
                and assembly["source_geometry_verified"]
                and len(coefficients) == 720 and {c["file"] for c in coefficients} == set(archived)
                and sum(c["sha256"] == archived[c["file"]] for c in coefficients) == archive_kept,
                "Source assembly lineage, counts or archived matches changed")
        for key, value in assembly["scope_counts"].items():
            require(sum(row["role"] == key for row in coefficients) == value, "Assembly counts disagree with the roster")
        verification = bands / f"{lane}-band-verification.json"
        result = read(verification)
        require(pair[f"{pair_position}_receipt_sha256"] == digest(verification)
                and result["input_coefficient_manifest_sha256"] == digest(bands / f"{lane}-coefficient-binding.json")
                and result["verified_source_count"] == 218547 and result["verified_coefficient_count"] == 720
                and [row["band_index"] for row in result["bands"]] == list(range(7)),
                "Independent band denominator or verification lineage changed")
        checks[lane] = {"assembly_sha256": digest(assembly_path), "manifest_sha256": assembly["bank_manifest_sha256"],
                        "historic_byte_exact_batches": archive_kept,
                        "bands_passed": sum(r["passed"] for r in result["bands"])}
    band_pairs = pair["bands"]
    require([row["band_index"] for row in band_pairs] == list(range(7)),
            "Independent covariance pair denominator changed")
    whole_covariance = all(r["comparison_passed"] for r in band_pairs) and all(
        row["passed"] for members in pair["producer_to_independent_covariance_comparison"].values() for row in members)
    whole_covariance &= all(row["bands_passed"] == 7 for row in checks.values())
    full_stream_identity = all(all(row["historical_identity"].values()) for row in weak["full_bank_fingerprints"][:2])
    passed = all(x["passed"] for x in weak_summary.values())
    require(len(weak["replacements"]) == 114 and len({r["file"] for r in weak["replacements"]}) == 114
            and sum(r["provenance"] == "Triangle forward" for r in weak["replacements"]) == 104
            and receipt["all_114_raw_source_repetition_pass"] == all(x["passed"] for x in weak["replacements"])
            and receipt["all_independent_covariance_metrics_pass"] == whole_covariance
            and receipt["historical_complete_stream_bytes_both_00_01_matched"] == full_stream_identity
            and receipt["both_historical_forward_weak_bands_pass"] == passed,
            "Historical band verdict is inconsistent with component receipts")
    repeat_path = directory / "independent-repeat.json"
    repeat = read(repeat_path)
    check_hold(repeat)
    require(repeat["protocol_sha256"] == plan_sha
            and repeat["registration_sha256"] == digest(directory / "wave-registration.json")
            and repeat["phase_and_window_identity_verified"]
            and repeat["replay_sha256"] == registered["triangle_replay_sha256"]
            and repeat["source_rows_and_phase_coefficient_repeat_passed"]
            and len(repeat["batches"]) == 104 and all(row["sources_over_original_relative"] == 0 for row in repeat["batches"]),
            "Independent raw-repeat evidence is inconsistent")
    return {
        "band_handoff_sha256": digest(receipt_path), "repeat_verifier_sha256": digest(repeat_path),
        "original_corpus_source_count": 218547,
        "missing_batch_audit": {"replayed": 104, "byte_recovered": 7, "inherited_prior_paths": 3},
        "weak_coordinate_summary": weak_summary,
        "pair_covariance_frobenius": [row["left_to_right_relative_frobenius"] for row in band_pairs],
        "complete_covariance_passed": whole_covariance,
        "historical_weak_forward_passed": passed,
        "historical_stream_identity_00_01": full_stream_identity,
        "both_source_rosters_and_phase_match": True,
        "bank_checks": checks,
    }


def check_selected_cells(directory, plan_sha, bands):
    base = directory / "selected-cells"
    summary_path = base / "selected-cell-summary.json"
    summary = read(summary_path)
    manifest = [bands["bank_checks"][lane]["manifest_sha256"] for lane in ("first", "second")]
    rows = []
    for center in CENTERS:
        path = base / f"chart-{center}-prior-cells.json"
        result = read(path)
        check_hold(result)
        require(summary["receipts_sha256"][path.name] == digest(path)
                and result["protocol_sha256"] == plan_sha
                and result["source_bank_manifest_sha256"] == manifest
                and result["implementation_sha256"] == summary["implementation_sha256"]
                and len(result["centers"]) == 1,
                "Selected-cell diagnosis uses a different bank or frozen protocol")
        entry = result["centers"][0]
        require(entry["id"] == center and entry["source_count"] == 218547
                and len(entry["coordinates"]) == 2, "Wrong selected-cell denominator")
        rows.extend(entry["coordinates"])
    names = {"total": "signed_total_legacy_relative_difference",
             "source": "signed_source_factor_difference_same_chart",
             "covariance_whitening": "signed_covariance_chart_difference_same_cholesky",
             "algorithm": "signed_cholesky_algorithm_difference_same_sources_and_covariance"}
    maxima = {k: max(abs(row[name]) for row in rows) for k, name in names.items()}
    require(len(rows) == summary["selected_cells_evaluated"] == 8
            and maxima == summary["maxima_absolute_signed_components"]
            and summary["certifies_no_forward_endpoint_budget"],
            "Selected-cell diagnosis does not match its receipts")
    current_path = base / "current-selected-cell-summary.json"
    current = read(current_path)
    check_hold(current)
    require(current["selected_cells"] == 8
            and current["independent_source_count_per_cell"] == 218547
            and current["canary_gate_remains_authoritative"]
            and not current["constitutes_historical_source_or_whitening_forward_error_certificate"],
            "Incorrect current worst-coordinate scope")
    for center, entry in current["centers"].items():
        require(entry["parent_canary_sha256"] == digest(directory / center / "receipt.json")
                and entry["selected_cell_receipt_sha256"] == digest(base / f"chart-{center}-new-cells.json"),
                f"Incorrect new worst-coordinate lineage at {center}")
    return {"summary_sha256": digest(summary_path), "evaluated_cells": len(rows),
            "maxima_absolute_signed_components": maxima,
            "current_worst_summary_sha256": digest(current_path),
            "current_worst_maxima": current["maximum_absolute_relative_components"]}


def check_whitening(directory, plan_sha, bands):
    evidence = directory / "whitening"
    protocol_path = evidence / "protocol.json"
    receipt = evidence / "independent-audit.json"
    if not receipt.exists():
        return {"state": "No independent whitening adjudication available"}
    protocol, audit = map(read, (protocol_path, receipt))
    check_hold(protocol)
    check_hold(audit)
    require(protocol["parent_protocol_sha256"] == plan_sha
            and audit["frozen_protocol_sha256"] == digest(protocol_path)
            and audit["denominator"] == 384 and len(audit["endpoints"]) == 384,
            "Unbound or incomplete numerical endpoint roster")
    require(protocol["thresholds"] == {"total_relative": 1e-10, "whitening_relative": 2e-11,
                                        "source_relative_allocation": 4e-11,
                                        "arithmetic_relative_allocation": 4e-11},
            "Numerical proof widened the frozen budget")
    for side, lane in (("A", "first"), ("B", "second")):
        gram = directory / f"bank-{lane}-fine.json"
        pins = protocol["source_pins"][side]
        require(pins["bank_manifest_sha256"] == bands["bank_checks"][lane]["manifest_sha256"]
                and pins["assembly_receipt_sha256"] == bands["bank_checks"][lane]["assembly_sha256"]
                and pins["gram_receipt_sha256"] == digest(gram)
                and pins["fine_gram_bundle_sha256"] == [row["bundle_sha256"] for row in read(gram)["bands"]],
                "Numerical proof uses a different reconstructed source bank")
    formula = audit["statuses"]
    for flag, counts in formula.items():
        recomputed = {name: sum(row[flag] is state for row in audit["endpoints"])
                      for name, state in (("passed", True), ("failed", False), ("missing", None))}
        require(recomputed == counts, f"Invalid numerical count for {flag}")
    require(not audit["historical_source_forward_error_certified"]
            and all(r["historical_source_upper_over_q"] is None for r in audit["endpoints"]),
            "Unestablished historical source bounds were credited")
    return {"protocol_sha256": digest(protocol_path), "receipt_sha256": digest(receipt),
            "statuses": formula, "denominator": audit["denominator"],
            "conditional_numerical_certificate_complete": audit["conditional_numerical_certificate_complete"]}


def build(directory, *, bands_only=False):
    plan = read(PLAN)
    check_hold(plan)
    plan_sha = digest(PLAN)
    require(read(REJECTION)["accepted"] is False
            and plan["pinned_files"][str(REJECTION)] == digest(REJECTION),
            "Original rejection changed")
    waves = check_wave(directory, plan_sha)
    bands = check_bands(directory, plan_sha)
    controls = {} if bands_only else check_centers(directory, plan_sha)
    whitening = check_whitening(directory, plan_sha, bands) if not bands_only else {
        "state": "no independent bound registered for the rebuilt bank endpoints"
    }
    return {
        "schema": "tdcii-v193-step065a-forward-missing-only-adjudication-v1",
        "scope": "band-only historical replay" if bands_only else "historical replay and four original controls",
        "protocol_sha256": plan_sha, "wave_pins": waves, "band_audit": bands, "controls": controls,
        "new_whitening": whitening,
        **({} if bands_only else {"selected_cell_attribution": check_selected_cells(directory, plan_sha, bands)}),
        "old_spatial_whitening_handoff_sha256": digest(OLD / "handoff.json"),
        "original_rejection_sha256": digest(REJECTION),
        "all_four_historical_control_point_gates_pass": bool(controls) and all(
            row["point_gate_passed"] for row in controls.values()),
        "absolute_source_error_at_missing_original_fourth_endpoints_certified": False,
        "complete_forward_error_budget_certified": False,
        "may_start_formal_52": False, **HOLD,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bands-only", action="store_true")
    args = parser.parse_args()
    report = build(args.evidence, bands_only=args.bands_only)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
