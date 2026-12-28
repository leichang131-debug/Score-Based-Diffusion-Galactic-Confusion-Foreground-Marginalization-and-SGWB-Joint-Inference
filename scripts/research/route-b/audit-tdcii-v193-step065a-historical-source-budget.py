#!/usr/bin/env python3
"""Audit original archive provenance and normalized source-budget compatibility."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path

from numpy import load


RESULTS = Path("results/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a")
ORIGINAL = RESULTS / "v193-step065a"
REBUILT = RESULTS / "v193-step065a-forward-missing-only"
COEFFICIENT_ARCHIVE = RESULTS / "v193-step063/source-bank.json"
RECOVERY = RESULTS / "v193-step065a-numerical-repair/source-recovery/recovery-inventory.json"
REJECTION = RESULTS / "v193-step065a-numerical-repair/input-rejection.json"
CENTERS = "a-010", "a-012", "a-013", "a-040"
TARGETS = "factor_only", "combined"
FAMILIES = "full", "direction", "diagonal", "mixed"
BUDGET = Fraction(4, 10**11)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(value):
    return Fraction(value)


def history(center, original_manifest_hash):
    stem = ORIGINAL / "development-a" / f"center-{center[-3:]}"
    json_path, arrays_path = (stem.with_suffix(ext) for ext in (".json", ".npz"))
    sha = dict(reversed(line.split(maxsplit=1)) for line in (ORIGINAL / "SHA256SUMS").read_text().splitlines())
    for file in (json_path, arrays_path):
        require(digest(file) == sha[file.relative_to(ORIGINAL).as_posix()], f"Archive hash changed {file}")
    data = read(json_path)
    require(data["witness_sha256"] == digest(arrays_path) and data["center"]["id"] == center
            and data["custody"]["stream"] == "development_a"
            and data["custody"]["source_and_model_custody"]["source_bank_sha256"] == original_manifest_hash,
            "Original center or source provenance changed")
    tensor = data["windows"]["f395-0"]["tensor"]
    with load(arrays_path, allow_pickle=False) as body:
        names = sorted(body.files)
        require(body["raw_GP"].shape == (2, 16, 4740)
                and body["f395-0__fixed_projections"].shape == (2, 16, 24), "Historical observation denominator changed")
    physical = tensor["physical"]
    cov = {
        "observation_rows_per_law": 16,
        "aggregate_physical_direction_fourth_count": len(physical["projection_k4"]),
        "aggregate_physical_direction_sixth_count": len(physical["projection_k6"]),
        "aggregate_physical_axis_fourth_count": len(physical["axis_k4"]),
        "aggregate_total_atom_mass": physical["total_atom_mass"],
        "retained_atom_summary_count": physical["retained_atom_count"],
        "full_phase_atom_count": physical["phase_atom_count"],
        "retained_atom_basis_vectors_persisted_in_witness": False,
        "exact_historical_coordinate_slices": physical["exact_coordinate_slices"],
        "historical_numeric_slack_as_reported_not_certified_forward_radius": physical["rounding_slack"],
        "archive_json_sha256": digest(json_path), "archive_arrays_sha256": digest(arrays_path),
        "array_keys": names,
    }
    require(cov["full_phase_atom_count"] == 874188 and cov["retained_atom_summary_count"] == 1024
            and len(tensor["candidates"]) == 6, "Historical tensor denominator changed")
    return data, tensor, cov


def original_inventory(plan):
    archive = read(COEFFICIENT_ARCHIVE)
    recovery = read(RECOVERY)
    rejected = read(REJECTION)
    first_and_second = [read(REBUILT / f"bank-{side}-assembly.json") for side in ("first", "second")]
    only_missing = {r["file"] for rows in plan["bands"].values() for r in rows["fresh_triangle_forward"]}
    other_missing = {r["file"] for r in plan["original_missing_outside_00_01_prior_paths_retained"]}
    missing = set(recovery["missing_files"])
    data = {r["file"]: r for r in archive["coefficient_files"]}
    all_missing = set(data) & missing
    require(not rejected["accepted"] and len(data) == 720 and len(all_missing) == 114 and
            len(only_missing) == 104 and len(other_missing) == 3 and
            set(data) >= all_missing >= only_missing | other_missing, "Original recovery status changed")
    witnesses = all_missing - only_missing - other_missing
    matches = [record["scope_counts"] for record in first_and_second]
    return {
        "historical_bank_manifest_sha256": digest(COEFFICIENT_ARCHIVE),
        "historical_rejection_sha256": digest(REJECTION), "historical_recovery_sha256": digest(RECOVERY),
        "historical_source_count": archive["source_count"],
        "source_files_total": len(data), "historical_missing_original_files_initial": len(all_missing),
        "historical_original_files_recovered_since_initial_rejection": len(witnesses),
        "historical_original_files_unavailable_in_current_record": len(only_missing | other_missing),
        "absent_original_rows_by_band_00_01": dict(sorted(Counter(data[x]["band_index"] for x in only_missing).items())),
        "absent_original_producer_replay_source_count": sum(data[x]["count"] for x in only_missing),
        "absent_original_outside_00_01_preserved_candidate_spatial": sorted(other_missing),
        "exact_source_file_matches_each_candidate": matches,
        "historical_full_covariance_planes_unavailable":
            sorted(row["file"] for row in archive["moments"] if row["file"] in missing),
        "historical_aggregate_operator_receipt_sha256":
            digest(RESULTS / "v193-step0602/population-forward/streamed-actions.npz"),
        "historical_source_bound_from_aggregate_operator_only": None,
    }


def endpoint_comparison(history_end, rebuilt_end, family):
    q = exact(rebuilt_end["q_lower"])
    points = history_end["physical_contraction"]
    lower, upper = -2 * exact(points[1]), -2 * exact(points[0])
    rounded_history_q = exact(history_end["model_norm_squared"])
    require(q > 0 and rounded_history_q >= q and lower <= upper <= 0, "Invalid positive endpoint denominator")
    if family == "direction":
        midpoint = exact(rebuilt_end["repaired_minus2cross_midpoint"])
        radius_over_q = exact(rebuilt_end["conditional_numerical_upper_over_q"])
        white_roundoff = exact(rebuilt_end["whitening_upper_over_q"])
        arithmetic = exact(rebuilt_end["arithmetic_upper_over_q"])
    else:
        midpoint = exact(rebuilt_end["signed_minus_2c"])
        radius_over_q = exact(rebuilt_end["combined_white_arithmetic_relative_upper"])
        white_roundoff = exact(rebuilt_end["shared_factor_solver_whitening_relative_upper"])
        arithmetic = exact(rebuilt_end["contraction_arithmetic_relative_upper"])
    distance = max(lower - midpoint, midpoint - upper, Fraction(0)) / q
    farthest = max(abs(midpoint - lower), abs(midpoint - upper)) / q
    necessary_extra_radius = max(Fraction(0), distance - radius_over_q - BUDGET)
    upper_margin_left_for_historical = BUDGET - farthest - radius_over_q
    return {
        "q_lower": float(q), "historical_rounded_q": float(rounded_history_q),
        "archived_minus2c_interval": [float(lower), float(upper)],
        "rebuilt_minus2c_midpoint": float(midpoint),
        "historical_archive_report_type": "point" if lower == upper else "retained_atom_interval",
        "historical_interval_full_width_over_q": float((upper - lower) / q),
        "point_to_historical_interval_minimum_relative": float(distance),
        "point_to_historical_interval_maximum_relative": float(farthest),
        "certified_current_conditional_numeric_radius_over_q": float(radius_over_q),
        "certified_current_whitening_radius_over_q": float(white_roundoff),
        "certified_current_arithmetic_radius_over_q": float(arithmetic),
        "positive_correction_to_historical_interval_needed_for_compatibility_over_q": float(necessary_extra_radius),
        "max_remaining_old_error_allowance_for_proof_by_triangle_inequality_over_q": float(upper_margin_left_for_historical),
        "current_results_alone_would_exclude_if_exact_common_chart_archive": necessary_extra_radius > 0,
        "historical_reference_roundoff_or_chart_transfer_upper_over_q": None,
        "source_term_absolute_forward_upper_over_q": None,
        "certified_historical_source_gate": False,
        "certified_source_budget_violation": False,
    }


def projection_records(center, historical, protocol, numeric_audit):
    rows = []
    archive_refs = []
    parent = REBUILT / "whitening" / center
    for side in "AB":
        direction = parent / side / "direction"
        receipt = direction / "receipt.json"
        registered = direction / "registration.json"
        r = read(receipt)
        require(r["registration_sha256"] == digest(registered) and r["protocol_sha256"] == digest(protocol)
                and r["source_count"] == 218547 and r["coefficient_batches"] == 720 and r["probes"] == 24
                and r["all_directional_numerical_passed"], "Current direction receipts inconsistent")
        archive_refs.append({"receipt": receipt.as_posix(), "sha256": digest(receipt),
                             "registration": registered.as_posix(), "registration_sha256": digest(registered)})
        for target, candidate in r["targets"].items():
            require(target in TARGETS and candidate["direction"].keys() == historical.keys(),
                    "Current direction/model roster differs from history")
            for model, row in candidate["direction"].items():
                audited = numeric_audit[(center, side, target, model, "direction")]
                require(audited["conditional_numerical_pass"]
                        and row["q_lower"] == audited["q_lower"]
                        and audited["historical_source_upper_over_q"] is None, "Unbound numerical audit row")
                rows.append({"bank": side, "target": target, "model": model, "family": "direction",
                             **endpoint_comparison(historical[model]["direction"], row, "direction")})
        for target in TARGETS:
            actual_p = parent / side / target / "actual.json"
            if not actual_p.is_file():
                continue
            a = read(actual_p)
            require(a["center"] == center and a["bank"] == side and a["target"] == target
                    and a["inputs_sha256"]["protocol"] == digest(protocol)
                    and a["replay"]["sources"] == 218547 and a["replay"]["batches"] == 720,
                    "Fresh measured complete endpoint receipt incompatible")
            archive_refs.append({"actual_receipt": actual_p.as_posix(), "actual_receipt_sha256": digest(actual_p)})
            for model, families in a["endpoints"].items():
                for family, row in families.items():
                    require(family in FAMILIES and family != "direction" and row["whitening_pass"]
                            and row["arithmetic_pass"], "Unexpected full-family numeric status")
                    rows.append({"bank": side, "target": target, "model": model, "family": family,
                                 **endpoint_comparison(historical[model][family], row, family)})
    return rows, archive_refs


def summarize(all_rows, historical_widths):
    bands = {}
    for family in FAMILIES:
        old = [r["normalized_minus2c_archive_interval_width"] for r in historical_widths if r["family"] == family]
        subset = [r for r in all_rows if r["family"] == family]
        bands[family] = {
            "archive_rows": len(old), "archive_width_over_rounded_q_range": [min(old), max(old)],
            "fresh_point_rows": len(subset),
            "fresh_rows_that_need_unknown_old_reference_correction_for_source_budget_compatibility":
                sum(r["current_results_alone_would_exclude_if_exact_common_chart_archive"] for r in subset),
            "required_correction_min_over_q": min((r["positive_correction_to_historical_interval_needed_for_compatibility_over_q"]
                                                  for r in subset), default=None),
            "required_correction_max_over_q": max((r["positive_correction_to_historical_interval_needed_for_compatibility_over_q"]
                                                  for r in subset), default=None),
            "observed_tightest_relative_point_to_interval": min((r["point_to_historical_interval_minimum_relative"]
                                                               for r in subset), default=None),
            "observed_largest_relative_point_to_interval": max((r["point_to_historical_interval_minimum_relative"]
                                                               for r in subset), default=None),
            "certified_historical_source_rows": 0,
        }
    return bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = CONFIG / "triangle-forward-missing-only.json"
    ctrl = read(plan)
    protocol = REBUILT / "whitening/protocol.json"
    frozen = read(protocol)
    numeric = REBUILT / "whitening/independent-audit.json"
    audit = read(numeric)
    require(frozen["parent_protocol_sha256"] == digest(plan) and audit["frozen_protocol_sha256"] == digest(protocol)
            and Fraction(str(ctrl["gates"]["source_at_endpoint"])) == BUDGET
            and Fraction(str(frozen["thresholds"]["source_relative_allocation"])) == BUDGET
            and audit["historical_source_forward_error_certified"] is False
            and not ctrl["new_observation_draws"], "Frozen historical scope or propagation budget changed")
    supports = {(x["center"], x["bank"], x["target"], x["model"], x["family"]): x
                for x in audit["endpoints"]}
    inventory = original_inventory(ctrl)
    by_center, all_rows, historical_widths = {}, [], []
    for center in CENTERS:
        data, tensor, coverage = history(center, inventory["historical_bank_manifest_sha256"])
        models = tensor["candidates"]
        rows, references = projection_records(center, models, protocol, supports)
        all_rows.extend(rows)
        widths = []
        for model, families in models.items():
            for family in FAMILIES:
                x = families[family]
                lo, hi = map(exact, x["physical_contraction"])
                widths.append({"model": model, "family": family,
                               "normalized_minus2c_archive_interval_width":
                                   float(2 * (hi - lo) / exact(x["model_norm_squared"]))})
        historical_widths.extend(widths)
        by_center[center] = {"archived_coverage": coverage, "historical_interval_widths": widths,
                             "point_rows": rows, "current_receipts": references,
                             "frozen_model_and_axis_sha256": data["custody"]["source_and_model_custody"]["frames_sha256"]}
    require(len(historical_widths) == 96 and sum(r["family"] == "direction" for r in all_rows) == 96,
            "Original directional/archive denominator changed")
    report = {
        "schema": "tdcii-v193-step065a-historical-missing-source-budget-audit-v1",
        "implementation_sha256": digest(Path(__file__)),
        "triangle_protocol_sha256": digest(plan), "whitening_protocol_sha256": digest(protocol),
        "conditional_numeric_audit_sha256": digest(numeric),
        "historical_source_relative_allocation": float(BUDGET),
        "original_total_relative_gate": ctrl["gates"]["total_relative"],
        "historical_archive_inventory": inventory,
        "historical_and_rebuilt_endpoint_family_summary": summarize(all_rows, historical_widths),
        "center_details": by_center,
        "interpretation": [
            "Positive required correction means current numerical radius plus the source allowance is insufficient to touch the archived point/interval under an exact same-chart historical reference premise.",
            "Old points are not known to be exact and in the same chart. Their numeric/transport radius is absent. No reported correction is a lower bound on true missing-source error.",
            "Retained intervals of coordinate contractions contain historical truncation and archive rounding, and do not provide an endpoint radius at the allocated tolerance.",
            "The raw factors and weighted contractions would identify the historical target on a common fixed chart. Two variants of one renderer and second-moment anchors do not supply a validated radius for the missing original factors.",
        ],
        "historical_source_forward_error_certified": False,
        "historical_source_budget_violation_proved": False,
        "may_start_formal_52": False,
        **{k: ctrl[k] for k in ("original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
                                "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")},
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
