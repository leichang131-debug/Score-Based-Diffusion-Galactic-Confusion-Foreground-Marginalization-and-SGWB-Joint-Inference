#!/usr/bin/env python3
"""Independently close pre-whitening historical weak powers and SHA controls."""

import argparse
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np


RESULTS = Path("results/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/spatial-whitening-recheck.json")
ARCHIVE = RESULTS / "v193-step063/source-bank.json"
SPATIAL = RESULTS / "v193-step065a-spatial-whitening-recheck/spatial-matched-weak.json"
HISTORY = RESULTS / "v193-step065a-historical-common-bias/historical-weak-splits.json"
RETAINED = RESULTS / "v193-step065a-precise-delay/custody-a.json"
REJECTION = RESULTS / "v193-step065a-numerical-repair/input-rejection.json"
BANKS = Path("/Users/leichang/Documents/Codex/tdcii-spatial-065a")
OLD_BANK = Path("data/processed/tdcii/v193-065a-original-source-recovery")
KEYS = {
    "forward": "archive_forward",
    "reverse": "archive_forward_reverse_order",
    "retarded": "archive_retarded",
    "retarded-reverse": "archive_retarded_reverse_order",
}
ARCHIVES = {
    tag: RESULTS / f"v193-step0602/population-{tag}/streamed-actions.npz" for tag in KEYS
}
TOTAL = Fraction(1, 10**10)
ALLOC = Fraction(2, 10**11)
DIMENSION = 4740
DENOMINATORS = (112, 108, 2)
SIDES = ("a", "b")
CUSTODY_KEYS = ("columns", "source_rows", "source_ids")
COEFFICIENTS = ("cosine", "sine")
FLAGS = {
    "original_sha256_gate_passed": False,
    "held_out_physical_confirmation_opened": False,
    "new_observation_draws": 0,
}


def need(flag, text):
    if not flag:
        raise ValueError(text)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signed_dyad(fraction):
    numerator, denominator = fraction.as_integer_ratio()
    need(denominator.bit_count() == 1, "Power must remain dyadic")
    if not numerator:
        return ["0x0", 0]
    abs_numerator = abs(numerator)
    trailing = (abs_numerator & -abs_numerator).bit_length() - 1
    return [hex(numerator >> trailing), trailing - (denominator.bit_length() - 1)]


def value(exact):
    integer, exponent = exact
    return int(integer, 16) * Fraction(2) ** exponent


def within(value, reference):
    need(reference > 0, "Invalid positive weak-coordinate scale")
    return abs(value - reference) <= TOTAL * reference


def compare_float(value, stored, label):
    need(float(value) == stored or math.isclose(float(value), stored, rel_tol=1e-15, abs_tol=0), label)


def scope(receipt, plan):
    for key, expected in FLAGS.items():
        need(receipt[key] == expected, f"Scope changed: {key}")
    need(receipt["sealed_streams"] == plan["sealed_streams"]
         and receipt["legacy_sampling"] == plan["legacy_sampling"], "Changed sealed streams or chains")


def powers(bundle):
    result = []
    for key in COEFFICIENTS:
        decoded = np.ascontiguousarray(bundle[key].T, dtype="<f8").view("<u8")
        active = []
        for row in decoded.tolist():
            total = 0
            for bits in row:
                exponent = (bits >> 52) & 2047
                mantissa = bits & ((1 << 52) - 1)
                need(exponent != 2047, "Nonfinite coefficient")
                if exponent:
                    mantissa |= 1 << 52
                    total += mantissa * mantissa << (2 * (exponent - 1))
                else:
                    total += mantissa * mantissa
            active.append(total)
        result.append(active)
    return {
        int(column): Fraction(left + right, 1 << 2149)
        for column, left, right in zip(bundle["columns"], *result, strict=True)
    }


def load_bank_file(path, expected_sha):
    need(digest(path) == expected_sha, f"SHA-256 mismatch at {path.name}")
    with np.load(path, allow_pickle=False) as pack:
        entries = {name: pack[name] for name in CUSTODY_KEYS + COEFFICIENTS}
    columns, row, ids = (entries[key] for key in CUSTODY_KEYS)
    need(columns.ndim == row.ndim == ids.ndim == 1 and len(row) == len(ids)
         and len(columns) == len(set(columns)) and len(set(ids)) == len(ids)
         and np.all((0 <= columns) & (columns < DIMENSION))
         and all(entries[key].dtype == np.float64
                 and entries[key].shape == (len(row), len(columns)) for key in COEFFICIENTS),
         "Packed source geometry changed")
    return entries


def controls_from_arrays(spatial, bank, old, plan):
    results = []
    deltas = {side: Counter() for side in SIDES}
    original = read(ARCHIVE)["coefficient_files"]
    frozen_ids = plan["spatial_render"]["matched_control_ordinals"]
    need(len(frozen_ids) == len(spatial["benchmark_batches"]) == 6, "Control denominator changed")
    for index, (ordinal, registered) in enumerate(zip(frozen_ids, spatial["benchmark_batches"], strict=True)):
        old_raw = original[ordinal]
        name, band = old_raw["file"], old_raw["band_index"]
        need(all(registered[key] == old_raw[key] for key in old_raw), "Invalid control identity")
        original_payload = load_bank_file(old / name, old_raw["sha256"])
        for side in SIDES:
            need(digest(bank / f"path-{side}" / name) == old_raw["sha256"], "Modern retained bytes changed")
        original_power = powers(original_payload)
        checked = {
            "ordinal": ordinal, "file": name, "band": band, "count": len(original_payload["source_ids"]),
            "original_sha256": old_raw["sha256"],
            "modern_retained_copies_match_original_bytes": True,
            "paths": {},
        }
        for side in SIDES:
            saved = registered["paths"][side]
            payload = bank / "replay-provenance" / f"job-{index}" / f"producer-{side}" / name
            newer = load_bank_file(payload, saved["rendered_sha256"])
            need(all(np.array_equal(newer[key], original_payload[key]) for key in CUSTODY_KEYS),
                 "Modern renderer changed inputs or indices")
            modern_power = powers(newer)
            all_active = {column: modern_power[column] - reference
                          for column, reference in original_power.items()}
            # The full check is evaluated at the batch's positive variance.
            relative = {col: abs(all_active[col]) / old_variance
                        for col, old_variance in original_power.items() if old_variance > 0}
            structural_new = [col for col, p in original_power.items() if p == 0 and modern_power[col] != 0]
            failures = sum(r > TOTAL for r in relative.values())
            need(failures == saved["positive_active_coordinate_failures"]
                 and len(relative) == saved["legacy_positive_active_coordinates"]
                 and structural_new == saved["new_nonzero_on_archive_zero_coordinates"],
                 "Archived modern-control decision disagrees")
            compare_float(max(relative.values(), default=0), saved["maximum_positive_active_coordinate_relative"],
                          "Archived modern-control maximum disagrees")
            active = set(saved["registered_weak_coordinates_covered"])
            per_weak = {coord: all_active[coord] for coord in sorted(active)}
            need(per_weak == {int(key): value(power)
                              for key, power in saved["registered_weak_dyadic_power_change"].items()},
                 "Archived exact per-control dyads disagree")
            deltas[side].update({(band, coord): d for coord, d in per_weak.items()})
            checked["paths"][side] = {
                "rendered_sha256": saved["rendered_sha256"],
                "positive_active_coordinates": len(relative),
                "positive_active_coordinate_failures": failures,
                "maximum_positive_active_coordinate_relative": float(max(relative.values(), default=0)),
                "registered_weak_coordinates": len(per_weak),
                "registered_weak_dyadic_power_change": {coord: signed_dyad(d) for coord, d in per_weak.items()},
            }
        results.append(checked)
    need(sum(row["count"] for row in results) == 2456, "Control source denominator changed")
    return results, deltas


def old_archive_diagonals(spatial):
    result = {}
    for label, path in ARCHIVES.items():
        need(digest(path) == spatial["archive_diagonal_sha256"][label], "Historical diagonal changed")
        with np.load(path, allow_pickle=False) as stored:
            result[label] = stored["diagonal_by_band"]
        need(result[label].shape == (7, DIMENSION), "Archived diagonal coordinate system differs")
    return result


def historic_reductions(spatial, history, archived, control_shift):
    checks = []
    detail = {}
    for layer, old_layer, count in zip(spatial["weak_bands"], history["bands"], DENOMINATORS, strict=True):
        band = layer["band_index"]
        need(band == old_layer["band_index"] and layer["weak_coordinate_count"] == len(layer["rows"])
             == old_layer["denominator"] == len(old_layer["rows"]) == count, "Weak coordinate count changed")
        legacy_by_coordinate = {row["packed_coordinate"]: row for row in old_layer["rows"]}
        maxima = Counter()
        failures = Counter()
        agreement = Counter()
        coordinate_detail = {}
        for row in layer["rows"]:
            coordinate = row["packed_coordinate"]
            prior = legacy_by_coordinate.pop(coordinate)
            f, r, reverse, retarded_reverse = (
                Fraction.from_float(float(archived[label][band, coordinate]))
                for label in ("forward", "retarded", "reverse", "retarded-reverse")
            )
            need(f == Fraction.from_float(row["historical_forward_absolute_variance"]), "Historical forward scalar changed")
            refs = dict(forward=f, retarded=r, reverse=reverse, **{"retarded-reverse": retarded_reverse})
            for label, endpoint in refs.items():
                need(endpoint == Fraction.from_float(prior["reference_variance"][KEYS[label]]),
                     "Historical exact reference disagrees with archive")
            sub = {key: value(v) for key, v in row["exact_phase_subgroup_dyads"].items()}
            old_sub = prior["exact_total_and_subgroup_power_dyads"]
            retained = sub["retained"]
            legacy_replacement = value(old_sub["legacy_forward_reproduction"]["replacement"])
            legacy_full = legacy_replacement + retained
            for family, power in old_sub.items():
                need(value(power["total"]) == retained + value(power["replacement"])
                     and retained == value(power["retained"]), f"Retained dyads disagree in {family}")
            compare_float((legacy_full - f) / f,
                          prior["signed_relative_comparison"]["legacy_forward_reproduction"]["archive_forward"],
                          "Legacy historical reproduction scalar changed")
            coordinate_detail[coordinate] = {
                "historical_forward": f, "original_retained": retained,
                "spatial_missing_a": sub["spatial_replacement_a"], "spatial_missing_b": sub["spatial_replacement_b"],
            }
            side_totals = {side: retained + sub[f"spatial_replacement_{side}"] for side in SIDES}
            compare_float(abs(side_totals["a"] - side_totals["b"]) / side_totals["b"],
                          row["new_A_B_relative_to_B"], "Modern A/B relative changed")
            need(within(side_totals["a"], side_totals["b"]) == row["new_A_B_pass"],
                 "Modern A/B gate changed")
            agreement["A_B_pass"] += within(side_totals["a"], side_totals["b"])
            agreement["forward_residual_same_sign"] += (
                (side_totals["a"] > f) == (side_totals["b"] > f)
                and (side_totals["a"] < f) == (side_totals["b"] < f)
            )
            ratios = {}
            for side, precise in zip(SIDES, ("precise_A", "precise_B"), strict=True):
                modern_missing = sub[f"spatial_replacement_{side}"]
                need(sub[f"delay_only_replacement_{side}"] == value(old_sub[precise]["replacement"])
                     and modern_missing - sub[f"delay_only_replacement_{side}"]
                     == value(row["exact_new_minus_delay_only_due_solely_to_replacement"][side]),
                     "Modern and prior replacement dyads disagree")
                delta = control_shift[side][band, coordinate]
                need(delta == sub[f"matched_probe_possible_change_{side}"],
                     "Independently replayed SHA-control power shift disagrees")
                for label, anchor in refs.items():
                    residual = (side_totals[side] - anchor) / anchor
                    compare_float(residual, row["new_signed_relative_to_history"][label][side],
                                  "Modern exact historical residual changed")
                    fail = not within(side_totals[side], anchor)
                    need(fail == row["new_fail_gate_by_history"][label][side], "Historical gate changed")
                    failures[f"{side}_{label}"] += fail
                    ratios[f"{side}_{label}"] = residual
                ratios[f"{side}_hypothetical_controls_forward"] = (side_totals[side] + delta - f) / f
                ratios[f"{side}_replacement_shift_from_old_triangle"] = (modern_missing - legacy_replacement) / f
                failures[f"{side}_hypothetical_controls_forward"] += not within(side_totals[side] + delta, f)
                compare_float(ratios[f"{side}_hypothetical_controls_forward"],
                              row["matched_probe_only_hypothetical_relative_to_forward"][side],
                              "Hypothetical matched-only shift changed")
            ratios["forward_reverse_order"] = (reverse - f) / f
            ratios["retarded_reverse_order"] = (retarded_reverse - r) / r
            ratios["retarded_minus_forward"] = (r - f) / f
            ratios["older_replay_with_original_retained_forward"] = (legacy_full - f) / f
            failures["older_replay_with_original_retained_forward"] += not within(legacy_full, f)
            for label, ratio in ratios.items():
                if label not in maxima or abs(ratio) > abs(maxima[label][0]):
                    maxima[label] = (ratio, coordinate)
        need(not legacy_by_coordinate, "Historical weak indices incomplete")
        for label in refs:
            for side in SIDES:
                need(failures[f"{side}_{label}"] == layer["new_historical_failure_counts"][label][side],
                     "Archived layer failure summary disagrees")
        checks.append({
            "band": band, "weak_count": count, "agreement_counts": dict(agreement),
            "failure_counts": dict(failures),
            "maxima": {label: {"coordinate": coord, "signed": float(ratio)}
                       for label, (ratio, coord) in maxima.items()},
        })
        detail[band] = coordinate_detail
    return checks, detail


def fresh_triangle(replay, registration, runner, payloads, controls, detail, archive, plan):
    current, frozen = map(read, (replay, registration))
    scope(current, plan)
    scope(frozen, plan)
    need(current["schema"] == "tdcii-v193-065a-triangle-matched-replay-v1"
         and frozen["schema"] == "tdcii-v193-065a-triangle-matched-replay-freeze-v1"
         and current["protocol_sha256"] == digest(registration)
         and current["runner_sha256"] == frozen["runner_sha256"] == digest(runner)
         and current["original_source_manifest_sha256"] == digest(ARCHIVE)
         and current["total_relative_gate"] == frozen["total_relative_gate"] == float(TOTAL)
         and frozen["unchanged_cholesky_budget"] == float(ALLOC)
         and current["formal_52_started"] is frozen["formal_52_started"] is False
         and current["known_answer_binary64_decoder_verified"], "Changed fresh replay identity, guards or scope")
    for name, expected in frozen["inputs"].items():
        need(digest(Path(name)) == expected, f"Fresh producer input changed: {name}")
    registered_controls = {row["file"]: row for row in controls}
    need(set(frozen["control_batches"]) == set(registered_controls), "Matched-controls roster changed")
    manifest = read(ARCHIVE)["coefficient_files"]
    verified_names = set()
    matched_missing = []
    verification = []
    for report, band in zip(current["bands"], range(2), strict=True):
        need(report["band"] == band, "Fresh band order changed")
        expected = [row for row in manifest if row["band_index"] == band]
        missing = set(plan["frozen_replacement_files"])
        records = report["batch_rows"]
        need(len(records) == len(expected) == report["batch_count"]
             and sum(row["count"] for row in expected) == report["source_count"],
             "Fresh band coverage changed")
        for row, prior in zip(records, expected, strict=True):
            need(row["file"] == prior["file"] and row["source_count"] == prior["count"]
                 and row["archive_original_sha256"] == prior["sha256"]
                 and row["archive_original_available"] == (row["file"] not in missing)
                 and row["triangle_sha256_matches_archive"] ==
                     (row["triangle_payload_sha256"] == prior["sha256"]), "Fresh batch identity mismatch")
        observed_missing = [row for row in records if not row["archive_original_available"]
                            and row["triangle_sha256_matches_archive"]]
        need([row["file"] for row in observed_missing] == report["replay_archive_matches_missing"]
             and sum(row["archive_original_available"] for row in records) == report["original_payloads_available"]
             and sum(row["archive_original_available"] and row["triangle_sha256_matches_archive"] for row in records)
                 == report["replay_archive_matches_available"]
             and report["historical_stream_hash_matches"] ==
                 (report["historical_coefficient_stream_sha256"] == report["diagnostic_triangle_coefficient_stream_sha256"]),
             "Fresh batch custody or stream mismatches")
        for match in observed_missing:
            witness = payloads / Path(match["file"]).name
            need(digest(witness) == match["archive_original_sha256"], "Fresh missing-batch witness SHA changed")
            matched_missing.append({
                "file": match["file"], "sha256": match["archive_original_sha256"],
                "source_count": match["source_count"], "promoted_into_bank": False,
            })
        for control in report["control_batches"]:
            name = control["file"]
            need(name in registered_controls and name not in verified_names, "Unknown or repeated SHA control")
            verified_names.add(name)
            registered = registered_controls[name]
            need(registered["band"] == band and control["analysis_only"]
                 and registered["original_sha256"] == control["archive_original_sha256"]
                 and registered["count"] == control["source_count"], "Fresh SHA control custody changed")
            path = payloads / Path(name).name
            replayed = load_bank_file(path, control["triangle_payload_sha256"])
            actual = load_bank_file(OLD_BANK / name, control["archive_original_sha256"])
            need(all(np.array_equal(replayed[key], actual[key]) for key in CUSTODY_KEYS),
                 "Fresh Triangle control phase metadata changed")
            rp, ap = powers(replayed), powers(actual)
            coordinates = detail[band].keys() & rp.keys()
            reported = {item["packed_coordinate"]: item for item in control["weak_rows"]}
            need(set(reported) == coordinates, "Fresh Triangle control weak coordinates changed")
            for coordinate, checked in reported.items():
                need(value(checked["triangle"]) == rp[coordinate]
                     and value(checked["archive_original"]) == ap[coordinate], "Fresh Triangle per-control dyad mismatch")
            for side in SIDES:
                ref = registered["paths"][side]
                stats = control["spatial_controls"][side]
                packed = stats["spatial_to_original_packed_power"]
                need(stats["spatial_payload_sha256"] == ref["rendered_sha256"]
                     and packed["failures"] == ref["positive_active_coordinate_failures"]
                     and packed["positive_coordinate_count"] == ref["positive_active_coordinates"]
                     and packed["max_relative"] == ref["maximum_positive_active_coordinate_relative"],
                     "Fresh producer and independent packed power disagree")
        maxima, failures, seen = {}, Counter(), set()
        rows = report["weak_rows"]
        for row in rows:
            index = row["packed_coordinate"]
            need(index not in seen and index in detail[band], "Fresh weak coordinate roster changed")
            seen.add(index)
            raw = {name: value(x) for name, x in row["decomposition"].items()}
            need(all(raw[key] == expected for key, expected in detail[band][index].items()),
                 "Independent archival or spatial weak-coordinate dyad mismatch")
            f = raw["historical_forward"]
            r = raw["historical_retarded"]
            need(r == Fraction.from_float(float(archive["retarded"][band, index])),
                 "Fresh historical retarded reference changed")
            triangle = raw["triangle_retained"] + raw["triangle_missing"]
            hybrid = raw["original_retained"] + raw["triangle_missing"]
            spatial = {side: raw["original_retained"] + raw[f"spatial_missing_{side}"] for side in SIDES}
            candidates = {
                "triangle_full_vs_forward": (triangle - f) / f,
                "triangle_full_vs_retarded": (triangle - r) / r,
                "original_retained_plus_triangle_missing_vs_forward": (hybrid - f) / f,
                "original_retained_plus_triangle_missing_vs_retarded": (hybrid - r) / r,
                "triangle_retained_to_original_retained_vs_forward": (hybrid - triangle) / f,
            }
            for side, modern in spatial.items():
                candidates[f"spatial_{side}_vs_forward"] = (modern - f) / f
                candidates[f"spatial_{side}_vs_retarded"] = (modern - r) / r
                candidates[f"triangle_missing_to_spatial_{side}_vs_forward"] = (modern - hybrid) / f
                need(candidates[f"spatial_{side}_vs_forward"] ==
                     candidates["original_retained_plus_triangle_missing_vs_forward"]
                     + candidates[f"triangle_missing_to_spatial_{side}_vs_forward"],
                     "Exact Triangle/spatial replacement attribution did not close")
            for label, error in candidates.items():
                compare_float(error, row["signed_relative_discrepancies"][label], "Fresh quotient differs")
                failures[label] += abs(error) > TOTAL
                if label not in maxima or abs(error) > abs(maxima[label][0]):
                    maxima[label] = (error, index)
        need(len(seen) == len(detail[band]) == report["registered_weak_coordinates"], "Fresh weak counts differ")
        checks = {}
        for label, (err, idx) in maxima.items():
            reported = report["summary"][label]
            compare_float(abs(err), reported["maximum_absolute_relative"], "Fresh max relative changed")
            need(failures[label] == reported["failures"] and idx == reported["maximum_at_packed_coordinate"],
                 "Fresh summary counts or maxima coordinates changed")
            checks[label] = {"failures": failures[label], "coordinate_of_maximum": idx, "signed_at_maximum": float(err)}
        verification.append({
            "band": band, "weak_coordinates": len(seen), "sources": report["source_count"],
            "batches": report["batch_count"], "metrics": checks,
            "whole_coefficient_stream_matches_archive": report["historical_stream_hash_matches"],
        })
    need(verified_names == set(registered_controls), "Fresh producer skipped SHA controls")
    return {
        "triangle_receipt_sha256": digest(replay), "triangle_registration_sha256": digest(registration),
        "triangle_runner_sha256": digest(runner), "matched_control_count": len(verified_names),
        "all_matching_missing_payloads_verified": matched_missing,
        "bands": verification,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spatial-bank-root", type=Path, default=BANKS)
    p.add_argument("--original-recovered", type=Path, default=OLD_BANK)
    p.add_argument("--triangle-replay", type=Path)
    p.add_argument("--triangle-registration", type=Path)
    p.add_argument("--triangle-runner", type=Path)
    p.add_argument("--triangle-payloads", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plan, spatial, history = map(read, (PLAN, SPATIAL, HISTORY))
    need(spatial["protocol_sha256"] == digest(PLAN)
         and spatial["historical_exact_weak_receipt_sha256"] == digest(HISTORY), "Protocol or previous receipt changed")
    need(plan["validation"]["positive_scale_and_fallback"]["relative_gate"] == float(TOTAL)
         and plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"] == float(ALLOC),
         "Changed thresholds")
    for receipt in (spatial, history):
        scope(receipt, plan)
    controls, deltas = controls_from_arrays(spatial, args.spatial_bank_root, args.original_recovered, plan)
    archive = old_archive_diagonals(spatial)
    checks, detail = historic_reductions(spatial, history, archive, deltas)
    result = {
        "schema": "tdcii-v193-step065a-legacy-origin-independent-controls-v1",
        "runner_sha256": digest(Path(__file__)), "spatial_plan_sha256": digest(PLAN),
        "source_manifest_sha256": digest(ARCHIVE), "spatial_matched_weak_sha256": digest(SPATIAL),
        "historical_weak_splits_sha256": digest(HISTORY), "retained_snapshot_sha256": digest(RETAINED),
        "original_rejection_sha256": digest(REJECTION), "thresholds": {"total_relative": float(TOTAL), "whitening": float(ALLOC)},
        "control_batches": controls, "archived_weak_coordinates_reproduced": sum(DENOMINATORS),
        "archived_weak_bands": checks,
        "scope": "All historical and present weak powers are compared before whitening; matched-control changes are hypothetical perturbations only.",
        **FLAGS, "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"],
    }
    fresh = (args.triangle_replay, args.triangle_registration, args.triangle_runner, args.triangle_payloads)
    if any(fresh):
        need(all(fresh), "Four fresh Triangle inputs required")
        result["fresh_triangle_replay"] = fresh_triangle(*fresh, controls, detail, archive, plan)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
