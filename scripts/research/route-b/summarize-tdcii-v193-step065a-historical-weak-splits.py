#!/usr/bin/env python3
"""Summarize dyadic weak-variance audit without consuming new source inputs."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path


PANEL = {0: (8, 2378), 1: (71, 2441), 2: (3008, 3011)}
ARCHIVE_FORWARD = "archive_forward"
ARCHIVE_RETARDED = "archive_retarded"
PRECISE_A = "precise_A"
PRECISE_B = "precise_B"
RECONSTRUCTION = "legacy_forward_reproduction"
STRATA = ("at_most_one_bin", "over_one_at_most_four_bins", "over_four_bins")


def maximum(rows, metric):
    selected = max(rows, key=lambda row: abs(metric(row)))
    return {"packed_coordinate": selected["packed_coordinate"], "signed_relative":metric(selected)}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def decode(dyad):
    mantissa, exponent = dyad
    return Fraction(int(mantissa,16))*Fraction(2)**exponent


def summarize(band):
    b = band["band_index"]
    rows = band["rows"]
    decomposition = "precise_A_minus_forward_exact_decomposition"
    by_distance = "replacement_step_by_carrier_distance_over_archive"
    for row in rows:
        whole,step,residue = map(decode,row[decomposition]["exact_signed_absolute_decomposition"])
        if whole!=step+residue:
            raise ValueError("The exact reconciliation identity does not close")
    source_fractions = [sum(row["known_source_power_by_custody_and_carrier_distance_over_archive_forward"][PRECISE_A][0])
                        for row in rows]
    shift_counts = Counter(STRATA[max(range(3),key=lambda i:abs(row[decomposition][by_distance][i]))] for row in rows)
    spatial_panel = []
    for coord in PANEL[b]:
        row = next(x for x in rows if x["packed_coordinate"]==coord)
        shift = row[decomposition]
        spatial_panel.append({
            "packed_coordinate":coord, "day_zero_based":row["day_zero_based"],
            "fft_bin":row["fft_bin"], "component":row["component"],
            "precise_A_vs_archive_forward_relative":row["signed_relative_comparison"][PRECISE_A][ARCHIVE_FORWARD],
            "legacy_forward_replay_residual_relative":shift["old_forward_reconstruction_residual_over_archive"],
            "replacement_coefficients_step_relative":shift["replacement_step_over_archive"],
            by_distance:shift[by_distance],
            "max_power_source_by_custody":row["largest_precise_A_contributors_by_custody"],
            "max_A_vs_legacy_replay_perturbation_by_custody":row["largest_precise_A_minus_legacy_forward_changes_by_custody"],
        })
    return {
        "band_index":b, "coordinate_count":len(rows), "source_counts":band["audit_band_sources"],
        "coordinate_components":dict(Counter(x["component"] for x in rows)),
        "failure_counts":band["failure_counts"],
        "max_archive_traversal_forward":maximum(rows,lambda r:r["original_forward_reverse_order_signed_relative_to_forward"]),
        "max_archive_traversal_retarded":maximum(rows,lambda r:r["original_retarded_reverse_order_signed_relative_to_retarded"]),
        "max_archive_retarded_minus_forward":maximum(rows,lambda r:r["historical_retarded_vs_forward_signed_relative"]),
        "max_forward_reproduction_against_archive":maximum(rows,lambda r:r["signed_relative_comparison"][RECONSTRUCTION][ARCHIVE_FORWARD]),
        "max_precise_A_against_archive_forward":maximum(rows,lambda r:r["signed_relative_comparison"][PRECISE_A][ARCHIVE_FORWARD]),
        "max_precise_A_against_archive_retarded":maximum(rows,lambda r:r["signed_relative_comparison"][PRECISE_A][ARCHIVE_RETARDED]),
        "max_precise_B_against_archive_forward":maximum(rows,lambda r:r["signed_relative_comparison"][PRECISE_B][ARCHIVE_FORWARD]),
        "max_precise_A_B_full_relative_using_B":band["maximum_precise_A_B_full_relative_using_B"],
        "retained_source_power_fraction_range_over_archived_forward":[min(source_fractions),max(source_fractions)],
        "max_magnitude_replacement_step_distance_stratum_counts":dict(shift_counts),
        "panel":spatial_panel,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    data = json.loads(a.input.read_text())
    if data["schema"]!="tdcii-v193-step065a-historical-weak-dyadic-splits-v1":
        raise ValueError("Wrong receipt")
    summary = {
        "schema":"tdcii-v193-step065a-historical-weak-dyadic-summary-v1",
        "runner_sha256":digest(Path(__file__)), "source_receipt_sha256":digest(a.input),
        "protocol_sha256":data["protocol_sha256"],"frozen_relative_gate":data["frozen_relative_gate"],
        "original_sha256_gate_passed":data["original_sha256_gate_passed"],
        "new_observation_draws":data["new_observation_draws"],
        "held_out_physical_confirmation_opened":data["held_out_physical_confirmation_opened"],
        "legacy_sampling":data["legacy_sampling"],"sealed_streams":data["sealed_streams"],
        "bands":[summarize(b) for b in data["bands"]],
    }
    with a.out.open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
