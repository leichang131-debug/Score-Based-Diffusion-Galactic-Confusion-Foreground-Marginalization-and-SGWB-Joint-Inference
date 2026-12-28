#!/usr/bin/env python3
"""Check the recovered ray audit, historical controls, and original admission gates."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import struct

CONFIG = Path("configs/research/route-b/v193-step065a")
PREVIOUS = Path("results/research/route-b/v193-step065a-spatial-whitening-recheck")
REJECTION = PREVIOUS.with_name("v193-step065a-numerical-repair") / "input-rejection.json"
OLD_MANIFEST_SHA = "ea6a608467f7cfe62beb20052b1b8a164c46dbb68182548cca416cd837f848bc"
CENTERS = ("a-010", "a-012", "a-013", "a-040")
SIDES = ("A", "B")
TARGETS = ("factor_only", "combined")
FAMILIES = ("full", "direction", "diagonal", "mixed")
TOTAL, ALLOCATION = 1e-10, 2e-11
SEALED = ["development_b", "confirmation_a", "confirmation_b"]
PAUSES = {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}
PRIORITY = ("a-012", "A")
SCOPE = {
    "whitening": "Conditional error bound for a fixed decoded spatial bank and fixed represented stationary covariance. Factor-only and same-bank covariance-accumulation estimands share the unchanged positive q lower normalization.",
    "historical": "Pre-whitening variance discrepancy from exact dyadic sums of source coefficients relative to the archived forward variances. Cholesky whitening is out of this calculation.",
    "coordinate": "Frozen canary ratios use the two spatial banks as comparators. They are point checks, separate from both the band-coordinate history and conditional enclosure.",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def frozen_scope(row):
    require(row["original_sha256_gate_passed"] is False
            and row["held_out_physical_confirmation_opened"] is False
            and row["new_observation_draws"] == 0
            and row["legacy_sampling"] == PAUSES and row["sealed_streams"] == SEALED,
            "An observation, rejected historical input, or reserved stream changed scope")


def old_evidence(root):
    require(digest(root / "SHA256SUMS") == OLD_MANIFEST_SHA,
            "Prior e29db5a evidence manifest changed")
    pins = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        pin, file = line.split("  ", 1)
        key = Path(file).as_posix()
        require(key not in pins and is_sha(pin), "Invalid evidence manifest")
        pins[key] = pin

    def archived(file):
        path = root / file
        require(digest(path) == pins[file], f"Prior evidence changed: {file}")
        return read(path)

    return archived


def binary64_pin(values):
    return sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def positive_finite(value):
    return math.isfinite(value) and value > 0


def dyad(pair):
    mantissa, exponent = pair
    return Fraction(int(mantissa, 16)) * Fraction(2) ** exponent


def historical_controls(archived, plan):
    old = archived("decision.json")
    weak = archived("spatial-matched-weak.json")
    band_pair = archived("spatial-seven-band-pair.json")
    frozen_scope(weak)
    require(old["original_total_gate"] == TOTAL
            and old["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"] == ALLOCATION
            and digest(REJECTION) == old["original_rejection_sha256"]
            and weak["protocol_sha256"] == old["frozen_protocol_sha256"]
            and old["frozen_protocol_sha256"] == digest(CONFIG / "spatial-whitening-recheck.json"),
            "Prior protocol, budget, or SHA failure changed")
    require([b["band_index"] for b in band_pair["bands"]] == list(range(7)),
            "Seven-band archive comparator changed")
    bands = {"a": [], "b": []}
    gram_info = {}
    for side in ("a", "b"):
        covariance = archived(f"spatial-covariance-{side}.json")
        gram_info[side] = archived(f"gram-{side}.json")["bands"]
        for band in covariance["bands"]:
            if band["passed"]:
                bands[side].append(band["band_index"])
    require(bands == old["historical_covariance_passing_bands"],
            "Seven-band counts differ from pinned evidence")

    threshold = Fraction(1, 10**10)
    weak_checks = []
    for band, size in zip(weak["weak_bands"], (112, 108, 2), strict=True):
        failures = {"a": 0, "b": 0}
        maxima = {"a": Fraction(0), "b": Fraction(0)}
        maximum_gap = Fraction(0)
        num_agree = 0
        require(len(band["rows"]) == band["weak_coordinate_count"] == size
                and len({row["packed_coordinate"] for row in band["rows"]}) == size,
                "Incomplete or duplicated historical weak coordinates")
        for row in band["rows"]:
            terms = row["exact_phase_subgroup_dyads"]
            reference = Fraction(row["historical_forward_absolute_variance"])
            require(reference > 0, "Expected a positive historical forward variance")
            squared = {s: dyad(terms["retained"]) + dyad(terms[f"spatial_replacement_{s}"])
                       for s in ("a", "b")}
            require(squared["a"] > 0 and squared["b"] > 0, "Expected positive replay variances")
            residual = {s: (v - reference) / reference for s, v in squared.items()}
            gap = abs(squared["a"] - squared["b"]) / squared["b"]
            maximum_gap = max(maximum_gap, gap)
            num_agree += ((residual["a"] > 0) == (residual["b"] > 0)
                          and (residual["a"] < 0) == (residual["b"] < 0))
            for s, diff in residual.items():
                exceeds = abs(diff) > threshold
                require(exceeds == row["new_fail_gate_by_history"]["forward"][s],
                        "Archived weak-power gate flag changed")
                maxima[s] = max(maxima[s], abs(diff))
                failures[s] += exceeds
        require(failures == band["new_historical_failure_counts"]["forward"]
                and float(maximum_gap) == band["new_A_B_maximum_relative"]
                and {s: float(x) for s, x in maxima.items()} == band["new_maximum_absolute_relative_to_forward"],
                "Exact dyadic recheck disagrees with frozen weak-power summary")
        weak_checks.append({"band": band["band_index"], "coordinates": size,
                            "forward_failed": failures, "forward_maximum_relative": {
                                s: float(x) for s, x in maxima.items()},
                            "A_B_maximum_relative": float(maximum_gap),
                            "same_forward_residual_sign": num_agree,
                            "compensated_to_stored_maximum_positive_diagonal_relative": {
                                side: gram_info[side][band["band_index"]][
                                    "compensated_vs_stored_maximum_positive_diagonal_relative"]
                                for side in ("a", "b")
                            }})
    require([r["band"] for r in weak_checks] == [0, 1, 2], "Incorrect historical bands")

    canaries = {}
    for center in plan["centers"]:
        row = archived(f"canary-{center}.json")
        frozen_scope(row)
        require(row["center"] == center and row["source_count"] == 218547
                and row["spatial_protocol_sha256"] == old["frozen_protocol_sha256"]
                and row["maximum_required_relative_error"] == TOTAL
                and {s: row[f"{s}_manifest_sha256"] for s in SIDES} == old["bank_manifest_sha256"],
                "Frozen coordinate/endpoint canary changed target")
        coordinate = row["observed_all_coordinate_discrepancy"]
        require([coordinate[name]["entries"] for name in ("diagonal", "strict_mixed")]
                == [4740, 11231430], "Canary coordinate counts changed")
        entries = [item for rows in row["candidate_endpoints"].values() for item in rows.values()]
        require(len(entries) == 24 and all(item["all_sources_exact"] for item in entries),
                "Canary does not cover all original aggregate endpoints")
        coordinate_maxima = {}
        for key, c in coordinate.items():
            ratio = c["maximum_relative_with_nonzero_reference"]
            require(math.isfinite(ratio) and ratio >= 0
                    and c["point_gate_passed"] == (
                        ratio <= TOTAL and c["reference_zero_changed_entries"] == 0),
                    f"Inconsistent {center} coordinate decision")
            coordinate_maxima[key] = ratio
        point_ok = (
            all(item["passed"] for item in row["historical_fourth_anchors"].values())
            and all(item["point_gate_passed"] for item in entries + list(coordinate.values()))
            and row["gaussian_history"]["fixed_likelihood_gate_passed"]
        )
        require(point_ok == row["point_gate_passed"], "Canary point decision changed")
        canaries[center] = {"point_gate_passed": point_ok, "coordinate_maxima": coordinate_maxima,
                            "aggregate_endpoint_point_passes": sum(
                                item["point_gate_passed"] for item in entries)}
    return old, bands, weak_checks, canaries


def check_registration(registration, known_path, runner, grams, archived, old, mode):
    reg = read(registration)
    known = read(known_path)
    original = archived("endpoint-registration.json")
    require(reg["pair"] == "spatial-replacement"
            and reg["protocol_sha256"] == old["frozen_protocol_sha256"]
            and reg["bank_manifest_sha256"] == original["bank_manifest_sha256"] == old["bank_manifest_sha256"]
            and reg["native_sha256"] == original["native_sha256"]
            and reg["gram_registration_sha256"] == original["gram_registration_sha256"]
            and reg["runner_sha256"] == digest(runner) == known["runner_sha256"]
            and reg["known_answer_sha256"] == digest(known_path)
            and reg["native_sha256"] == known["native"]["c_source_sha256"],
            "Inconsistent run registration")
    control = known["known_answer"]
    require(reg["original_gram_receipt_sha256"] == original["gram_receipt_sha256"]
            and reg["verified_original_gram_bundles"] == 14,
            "Original Gram recovery comparison missing")
    direct_control = archived("endpoint-known-answer.json")["known_answer"]
    module_names = {"projected"} if mode == "priority" else {"projected", "coordinate"}
    require(reg["mode"] == mode
            and reg["original_total_relative_gate"] == TOTAL
            and reg["original_whitening_allocation"] == ALLOCATION
            and reg["direct_source_sha256"] == original["runner_sha256"]
            and reg["modules"] == known["modules"] and set(reg["modules"]) == module_names
            and all(is_sha(value) for value in reg["modules"].values())
            and set(reg["previous_moment_receipt_sha256"]) == set(CENTERS)
            and control["original"] == direct_control
            and set(control) == module_names | {"original"}
            and all(v["passed"] is True for v in control.values()),
            "Known-answer, module, or regression scope changed or failed")
    for name in module_names:
        path = runner.with_name(f"tdcii_v193_step065a_{name}_rays.py")
        require(digest(path) == reg["modules"][name], f"{name} ray implementation changed")
    for side, path in zip(SIDES, grams, strict=True):
        gram = read(path)
        previous = archived(f"gram-{side.lower()}.json")
        frozen_scope(gram)
        require(digest(path) == reg["gram_receipt_sha256"][side]
                and set(previous) == set(gram)
                and all(gram[key] == previous[key] for key in gram if key not in ("native", "elapsed_seconds"))
                and all(gram["native"][key] == previous["native"][key]
                        for key in ("c_source_sha256", "compiler_flags"))
                and [b["band"] for b in gram["bands"]] == list(range(7)),
                f"Fresh {side} Gram lineage or one of its seven bundle/stored-plane hashes changed")
    return reg, control


def validate_bank(side, bank, old_bank, reg, hypotheses, families=FAMILIES):
    require(bank["bank_manifest_sha256"] == reg["bank_manifest_sha256"][side]
            and bank["gram_receipt_sha256"] == reg["gram_receipt_sha256"][side]
            and 0 <= bank["represented_inverse_residual_frobenius"] < 1
            and all(is_sha(bank[k]) for k in ("factor_representation_sha256", "scale_sha256")),
            f"{side} bank or inverse enclosure mismatch")
    identical_chart = all(bank[k] == old_bank[k] for k in (
        "factor_representation_sha256", "scale_sha256"))
    require(identical_chart
            and bank["represented_inverse_residual_frobenius"]
            == old_bank["represented_inverse_residual_frobenius"],
            "Factor, equilibration, or inverse residual differs from prior conditional chart")
    require(set(bank["matrix_enclosures"]) == set(TARGETS)
            and set(bank["local_endpoint_enclosures"]) == set(TARGETS), "Wrong target roster")
    rows = {}
    for target in TARGETS:
        mat = bank["matrix_enclosures"][target]
        require(0 <= mat["certified_congruence_frobenius"] < 1
                and all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0
                        for x in mat.values()), "Invalid whitening residual")
        group = bank["local_endpoint_enclosures"][target]
        require(group["source_count"] == 218547 and group["coefficient_batch_count"] == 720
                and group["phase_rays_each_source"] == 4
                and group["signed_ray_projection_count"] == (24 if families == ("direction",) else 280),
                "All-source projected sweep was incomplete")
        if families == FAMILIES:
            maximum = group["maximum_per_source_whitening_coordinate_absolute_upper"]
            require(math.isfinite(maximum) and maximum >= 0, "Invalid coordinate maximum enclosure")
        endpoints = group["endpoints"]
        previous = old_bank["local_endpoint_enclosures"][target]["endpoints"]
        require(set(endpoints) == hypotheses, "Wrong model/seed roster")
        for hypothesis, candidate in endpoints.items():
            require(set(candidate) == set(families), "Wrong endpoint family roster")
            for family, entry in candidate.items():
                prior = previous[hypothesis][family]
                bound = entry["conditional_whitening_upper_over_q_lower"]
                old_bound = prior["conditional_whitening_upper_over_q_lower"]
                q = entry["positive_q_lower"]
                require(positive_finite(q) and q == prior["positive_q_lower"]
                        and math.isfinite(bound) and bound >= 0
                        and positive_finite(old_bound)
                        and prior["whitening_allocation_passed"] == (old_bound <= ALLOCATION)
                        and entry["whitening_allocation_passed"] == (bound <= ALLOCATION),
                        f"Bound, scale, or gate changed for {side}/{target}/{hypothesis}/{family}")
                auxiliary = {}
                if family in ("direction", "full"):
                    triangle = entry["positive_triangle_only_upper_over_q_lower"]
                    nominal = entry["nominal_signed_q_minus_2c_change_over_q_lower"]
                    require(math.isfinite(triangle) and triangle >= bound and math.isfinite(nominal),
                            "Projected signed/triangle output is inconsistent")
                    auxiliary.update({"ray_triangle_only_upper_over_q_lower": triangle,
                                      "ray_nominal_signed_change_over_q_lower": nominal})
                rows[target, hypothesis, family] = {
                    "ray_upper_over_q_lower": bound,
                    "moment_upper_over_q_lower": old_bound,
                    "ray_to_moment_ratio": (bound / old_bound) if identical_chart else None,
                    "positive_q_lower": q,
                    "ray_passed": bound <= ALLOCATION,
                    "moment_passed": old_bound <= ALLOCATION,
                    "chart_congruence_midpoint_frobenius": mat["midpoint_frobenius"],
                    "chart_propagated_covariance_input_radius_frobenius":
                        mat["input_radius_after_congruence_frobenius"],
                    "chart_map_interval_frobenius": mat["map_interval_frobenius"],
                    "identical_factor_and_scale_bytes_to_moments": identical_chart,
                    **auxiliary,
                }
    return rows


def summarize(rows):
    tagged = [(key, data) for key, data in rows.items()]
    worst_key, worst = max(tagged, key=lambda v: v[1]["ray_upper_over_q_lower"])
    moment_key, moment = max(tagged, key=lambda v: v[1]["moment_upper_over_q_lower"])
    return {"tested": len(tagged),
            "passes": sum(r["ray_passed"] for _, r in tagged),
            "prior_moment_passes": sum(r["moment_passed"] for _, r in tagged),
            "matching_charts": sum(r["identical_factor_and_scale_bytes_to_moments"] for _, r in tagged),
            "tighter_on_matching_charts": sum(
                r["ray_to_moment_ratio"] is not None and r["ray_to_moment_ratio"] < 1 for _, r in tagged),
            "worst_ray": {"endpoint": "/".join(worst_key), **worst},
            "worst_moments": {"endpoint": "/".join(moment_key), **moment}}


def read_center(path, prior, archived, plan, reg, registration, known, hypotheses, mode):
    rec = read(path)
    center = rec["center"]
    prior_file = f"endpoint-moments-chol-{center}.json"
    old_path = prior / prior_file
    old = archived(prior_file)
    frozen_scope(old)
    original = archived("endpoint-registration.json")
    require(old["center"] == center and old["stationary_sha256"] == rec["stationary_sha256"]
            and old["protocol_sha256"] == reg["protocol_sha256"]
            and old["original_whitening_allocation"] == ALLOCATION
            and old["original_total_relative_gate"] == TOTAL
            and old["endpoint_hypotheses"] == 6 and tuple(old["endpoint_families"]) == FAMILIES
            and all(old["banks"][side]["gram_receipt_sha256"] == original["gram_receipt_sha256"][side]
                    and old["banks"][side]["bank_manifest_sha256"] == reg["bank_manifest_sha256"][side]
                    for side in SIDES),
            "Moment comparison has a different physical or arithmetic target")
    families = ("direction",) if mode == "priority" else FAMILIES
    sides = tuple(rec["banks"])
    scope = (center == PRIORITY[0] and sides == (PRIORITY[1],)
             if mode == "priority" else len(sides) in (1, 2) and set(sides) <= set(SIDES))
    frozen_scope(rec)
    require(rec["schema"] == "tdcii-v193-step065a-local-construction-whitening-v1"
            and rec["runner_sha256"] == reg["runner_sha256"]
            and rec["registration_sha256"] == digest(registration)
            and rec["protocol_sha256"] == reg["protocol_sha256"]
            and rec["mode"] == mode and rec["modules"] == reg["modules"]
            and rec["direct_source_sha256"] == reg["direct_source_sha256"]
            and rec["previous_moment_receipt_sha256"]
            == reg["previous_moment_receipt_sha256"][center] == digest(old_path)
            and rec["native"]["c_source_sha256"] == reg["native_sha256"]
            and rec["known_answer"] == known and rec["pair"] == "spatial-replacement"
            and rec["original_whitening_allocation"] == ALLOCATION
            and rec["original_total_relative_gate"] == TOTAL
            and rec["full_absolute_forward_budget_certified"] is False
            and rec["eligible_to_start_52"] is False and rec["formal_52_started"] is False
            and center in plan["centers"] and positive_finite(rec["wall_seconds"])
            and scope
            and rec["sources_each"] == 218547 and rec["coefficient_batches_each"] == 720
            and rec["phase_rays_each_source"] == 4 and rec["endpoint_hypotheses"] == 6
            and tuple(rec["endpoint_families"]) == families,
            f"Incomplete direct receipt at {path}")
    weights = rec["represented_weights"]
    require(len(weights) == 7 and all(positive_finite(w) for w in weights)
            and binary64_pin(weights) == binary64_pin(old["represented_weights"])
            and rec["stationary_sha256"] == old["stationary_sha256"],
            f"{center} weights or stationary target differs from moments")
    rows = {}
    for side in sides:
        for key, entry in validate_bank(side, rec["banks"][side], old["banks"][side],
                                        reg, hypotheses, families).items():
            rows[center, side, *key] = entry
    return center, binary64_pin(weights), rec["wall_seconds"], rows


def apply_coordinate_supplement(path, rows, receipts):
    receipt = read(path)
    padding = receipt["strict_padded_guard_relative"]
    require(receipt["schema"] == "tdcii-v193-step065a-ray-frozen-coordinate-underflow-v1"
            and receipt["checked_coordinate_endpoints"] == 192
            and receipt["total_relative_gate"] == TOTAL
            and receipt["whitening_allocation"] == ALLOCATION
            and padding == 1e-80
            and receipt["all_acceptance_flags_agree_after_additional_guard"] is True
            and set(receipt["centers"]) == set(CENTERS),
            "Unexpected coordinate numerical supplement")
    smallest = 1.
    count = 0
    for center, proof in receipt["centers"].items():
        covered = {key: v for key, v in rows.items()
                   if key[0] == center and key[4] in ("diagonal", "mixed")}
        smallest_q = min(v["positive_q_lower"] for v in covered.values())
        require(len(receipts[center]) == 1
                and proof["receipt_sha256"] == receipts[center][0]["receipt_sha256"]
                and proof["coordinate_minimum_q_lower"] == smallest_q
                and 0. < proof["model_maximum_mass_sum_upper"] < 32.,
                "Supplement does not bind the complete center receipt and denominator")
        smallest = min(smallest, smallest_q)
        actual = proof["rounded_up_padded_bounds"]
        require(set(actual) == set(SIDES)
                and all(set(methods) == set(TARGETS) for methods in actual.values())
                and all(len(terms) == 12 for methods in actual.values() for terms in methods.values()),
                "Incomplete supplementary coordinate roster")
        for (_, side, target, model, family), v in covered.items():
            raw = v["ray_upper_over_q_lower"]
            padded = math.nextafter(raw + padding, math.inf)
            require(actual[side][target][f"{model}/{family}"] == padded
                    and (padded <= ALLOCATION) == v["ray_passed"],
                    "Additional underflow padding or endpoint decision changed")
            v["raw_ray_upper_over_q_lower"] = raw
            v["ray_upper_over_q_lower"] = padded
            v["ray_to_moment_ratio"] = padded / v["moment_upper_over_q_lower"]
            count += 1
    with localcontext() as ctx:
        ctx.prec = 250
        ctx.rounding = "ROUND_CEILING"
        recomputed = (Decimal(2) ** 24 * (Decimal(2) ** -1074) * Decimal("1e208")
                      * 218547 * 4740 * 256 * 32 * 16 * 2 / Decimal.from_float(smallest))
        require(recomputed == Decimal(receipt["conservative_extra_underflow_upper"])
                and recomputed <= Decimal.from_float(padding)
                and receipt["lowest_coordinate_q_lower"] == smallest
                and count == 192,
                "Coordinate underflow bound or normalization differs from proof")
    return {"receipt_sha256": digest(path), "coordinate_rows_padded": count,
            "padding_relative": padding, "additional_underflow_upper": str(recomputed),
            "all_acceptance_flags_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=PREVIOUS)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--known-answer", type=Path, required=True)
    parser.add_argument("--gram-a", type=Path, required=True)
    parser.add_argument("--gram-b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coordinate-underflow", type=Path)
    parser.add_argument("--priority-receipt", type=Path)
    parser.add_argument("--priority-registration", type=Path)
    parser.add_argument("--priority-known-answer", type=Path)
    parser.add_argument("receipts", nargs="+", type=Path)
    args = parser.parse_args()

    plan = read(CONFIG / "spatial-whitening-recheck.json")
    require(tuple(plan["centers"]) == CENTERS and plan["validation"]["positive_scale_and_fallback"]["relative_gate"]
            == TOTAL, "Original center roster or total gate changed")
    archived = old_evidence(args.prior)
    old, bands, weak, canaries = historical_controls(archived, plan)
    gram_paths = (args.gram_a, args.gram_b)
    reg, known = check_registration(args.registration, args.known_answer, args.runner,
                                    gram_paths, archived, old, "complete")
    roster = read(CONFIG / "protocol.json")
    hypotheses = {f"{arm}-{seed}" for arm in roster["method_arms"] for seed in roster["seeds"]}
    require(len(hypotheses) == 6, "Original six models required")
    rows, center_receipts = {}, {}
    for path in args.receipts:
        center, weights, elapsed, local = read_center(
            path, args.prior, archived, plan, reg, args.registration, known, hypotheses, "complete")
        require(not rows.keys() & local.keys(), "Duplicate control center/bank")
        center_receipts.setdefault(center, []).append({
            "receipt_sha256": digest(path), "weights_binary64_sha256": weights,
            "wall_seconds": elapsed, "banks": sorted({key[1] for key in local}),
        })
        rows.update(local)
    require(set(center_receipts) == set(CENTERS) and len(rows) == 384, "Incomplete ray control roster")

    supplement = (apply_coordinate_supplement(args.coordinate_underflow, rows, center_receipts)
                  if args.coordinate_underflow else None)
    by_target = {target: summarize({key: v for key, v in rows.items() if key[2] == target})
                 for target in TARGETS}
    require(all(v["tested"] == 192 for v in by_target.values()), "192 records required per target")
    by_family = {family: {t: summarize({key: v for key, v in rows.items()
                                         if key[2] == t and key[4] == family}) for t in TARGETS}
                 for family in FAMILIES}
    by_center = {center: {t: summarize({key: v for key, v in rows.items()
                                         if key[0] == center and key[2] == t}) for t in TARGETS}
                 for center in CENTERS}
    priority = {"/".join(key): v for key, v in rows.items()
                if key[:2] == PRIORITY and key[4] == "direction"}
    require(len(priority) == 12, "Priority a-012/A direction roster missing")
    priority_execution = None
    priority_args = (args.priority_receipt, args.priority_registration, args.priority_known_answer)
    require(not any(priority_args) or all(priority_args), "Incomplete priority-only receipt arguments")
    if all(priority_args):
        priority_reg, priority_known = check_registration(
            args.priority_registration, args.priority_known_answer, args.runner,
            gram_paths, archived, old, "priority")
        _, weights, elapsed, only_direction = read_center(
            args.priority_receipt, args.prior, archived, plan, priority_reg,
            args.priority_registration, priority_known, hypotheses, "priority")
        require(len(only_direction) == 12 and all(
            v["positive_q_lower"] == rows[key]["positive_q_lower"] for key, v in only_direction.items()),
            "Incomplete, mismatched priority direction endpoint denominator")
        priority_execution = {
            "receipt_sha256": digest(args.priority_receipt),
            "registration_sha256": digest(args.priority_registration),
            "weights_binary64_sha256": weights, "wall_seconds": elapsed,
            "endpoints": {"/".join(key): entry for key, entry in only_direction.items()},
        }
    gates = {"historical_covariance_all_seven": all(x == list(range(7)) for x in bands.values()),
             "all_historical_weak_coordinates": not any(
                 sum(row["forward_failed"].values()) for row in weak),
             "all_four_control_points": all(c["point_gate_passed"] for c in canaries.values()),
             "conditional_whitening_both_targets": all(
                 s["passes"] == s["tested"] for s in by_target.values()),
             "coordinate_underflow_supplement_checked": supplement is not None,
             "full_absolute_forward_budget": False}
    payload = {
        "schema": "tdcii-v193-step065a-ray-recovery-independent-verification-v1",
        "protocol_sha256": reg["protocol_sha256"], "registration_sha256": digest(args.registration),
        "runner_sha256": reg["runner_sha256"], "previous_evidence_manifest_sha256": OLD_MANIFEST_SHA,
        "bank_manifest_sha256": reg["bank_manifest_sha256"],
        "gram_receipt_sha256": reg["gram_receipt_sha256"], "center_receipts": center_receipts,
        "total_relative_gate": TOTAL, "whitening_allocation": ALLOCATION,
        "historical_band_passes": bands, "historical_forward_weak_coordinates": weak,
        "frozen_canaries": canaries, "conditional_scope": SCOPE,
        "a012_A_direction": priority, "priority_dedicated_execution": priority_execution,
        "coordinate_underflow_supplement": supplement,
        "conditional_by_target": by_target,
        "conditional_by_family": by_family, "conditional_by_center": by_center,
        "gates": gates, "may_start_formal_52": all(gates.values()), "formal_52_started": False,
        "original_sha256_gate_passed": False, "original_rejection_sha256": old["original_rejection_sha256"],
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "sealed_streams": SEALED, "legacy_sampling": PAUSES,
    }
    with args.out.open("x") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
