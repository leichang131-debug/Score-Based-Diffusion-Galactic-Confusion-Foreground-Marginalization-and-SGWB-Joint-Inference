#!/usr/bin/env python3
"""Independently reconcile the numerical control roster and historical 52-center gates."""

import argparse
from fractions import Fraction
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path

RESULTS = Path("results/research/route-b")
OLD = RESULTS / "v193-step065a-direct-ray-recovery"
FAMILIES = ("full", "direction", "diagonal", "mixed")
KEYS = ("formal_52_started", "original_sha256_gate_passed", "held_out_physical_confirmation_opened",
        "new_observation_draws", "legacy_sampling", "sealed_streams")
THRESHOLDS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
              "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(items):
    result = {}
    for key, value in items:
        require(key not in result, f"Duplicate JSON key {key}")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def frac(value):
    require(type(value) in (int, float) and math.isfinite(value), "Nonfinite numerical receipt")
    return Fraction(value)


def predecessor(x):
    return frac(math.nextafter(float(x), -math.inf))


def freeze_flags(protocol):
    return {k: protocol[k] for k in KEYS}


def verify_flags(record, flags, label):
    require(all(record[key] == value for key, value in flags.items()), f"Closed scope flag changed in {label}")


def rows_for_directions(receipt, protocol, older, bank):
    tested = {}
    for target in protocol["controls"]["targets"]:
        data = receipt["targets"][target]["direction"]
        require(list(data) == protocol["controls"]["hypotheses"], "Directional models changed")
        require(receipt["targets"][target]["solve"]["dimension"] == protocol["dimension"]
                and receipt["targets"][target]["solve"]["directions"] == protocol["direction_probes"],
                "Directional triangular solve shape changed")
        for name, v in data.items():
            key = target, name, "direction"
            q = frac(v["q_lower"])
            white, arithmetic, total, fac, solve = (frac(v[k]) for k in (
                "whitening_upper_over_q", "arithmetic_upper_over_q", "conditional_numerical_upper_over_q",
                "factor_reference_upper_over_q", "two_limb_solve_upper_over_q"))
            legacy = older["banks"][bank]["local_endpoint_enclosures"][target]["endpoints"][name]["direction"]
            require(q == frac(legacy["positive_q_lower"]) > 0
                    and min(white, arithmetic, total, fac, solve) >= 0
                    and white >= predecessor(fac)+predecessor(solve)
                    and total >= predecessor(white)+predecessor(arithmetic),
                    f"Changed directional scale or incomplete error accounting {key}")
            passed = (white <= frac(THRESHOLDS["whitening_relative"]),
                      arithmetic <= frac(THRESHOLDS["arithmetic_relative_allocation"]),
                      total <= frac(THRESHOLDS["total_relative"]))
            require(passed == (v["whitening_pass"], v["arithmetic_pass"],
                               v["conditional_numerical_total_pass"])
                    and v["zero_increment_verified"] is True, f"Contradictory directional disposition {key}")
            tested[key] = (float(white), float(arithmetic), float(total), passed)
    require(receipt["all_directional_numerical_passed"] is all(all(v[3]) for v in tested.values()),
            "Directional summary contradicts individual rows")
    return tested


def rows_for_other(receipt, registration, inverse, protocol, older, center, bank, target,
                   protocol_sha, priority_sha, registration_sha, inverse_sha, direction_sha,
                   alternate_case_hashes):
    """Reduce the physical full-family replay numerics without importing its kernel."""
    families = tuple(f for f in FAMILIES if f != "direction")
    for row in (receipt, registration, inverse):
        verify_flags(row, freeze_flags(protocol), f"{center}/{bank}/{target} full-family")
        require(row["center"] == center and row["bank"] == bank
                and row["target"] == target and row["thresholds"] == THRESHOLDS,
                "Missing qualified full-family receipt lineage")
    require(receipt["schema"] == "tdcii-v193-step065a-repaired-full-contraction-v1"
            and registration["schema"] == "tdcii-v193-step065a-repaired-full-contraction-freeze-v1"
            and inverse["schema"] == "tdcii-v193-step065a-shared-two-limb-whitener-v1"
            and inverse["verified_against_two_limb_triangular_factor"] is True
            and inverse["protocol_sha256"] == protocol_sha and inverse["priority_sha256"] == priority_sha
            and registration["inputs_sha256"]["protocol"] == protocol_sha
            and receipt["registration_sha256"] == registration_sha
            and registration["inputs_sha256"]["inverse"] == inverse_sha
            and registration["inputs_sha256"]["chart"] == inverse["chart_sha256"] == direction_sha["chart"]
            and registration["inputs_sha256"]["factor"] == inverse["factor_sha256"]
            and registration["inputs_sha256"]["source"] == direction_sha["bank"]
            and registration["solve_error_frobenius_upper"] == inverse["left_defect_frobenius_upper"]
            and all(receipt[key] == value for key, value in registration.items() if key != "schema"),
            "Full family custody or high-precision inverse changed")
    expected = (registration["inputs_sha256"]["factor"], registration["inputs_sha256"]["dominance"])
    require(expected == (direction_sha["factor"], direction_sha["dominance"])
            or expected == alternate_case_hashes,
            "Different full-family factor requires a separately verified same-chart proof")
    replay = receipt["replay"]
    require(receipt["family_order"] == list(families)
            and receipt["model_order"] == protocol["controls"]["hypotheses"]
            and replay["sources"] == protocol["sources"] and replay["batches"] == protocol["batches"]
            and replay["four_phase_rays"] == protocol["phase_rays"],
            "Full endpoint family or source denominator changed")
    data = receipt["endpoints"]
    require(list(data) == protocol["controls"]["hypotheses"], "Full endpoint models changed")
    tested = {}
    for idx, (name, model) in enumerate(data.items()):
        require(list(model) == list(families), "Full endpoint order changed")
        for j, (family, v) in enumerate(model.items()):
            q = frac(v["q_lower"])
            expected = older["banks"][bank]["local_endpoint_enclosures"][target]["endpoints"][name][family]
            white, arithmetic, total, fac, solve, raw_rad = (frac(v[k]) for k in (
                "shared_factor_solver_whitening_relative_upper", "contraction_arithmetic_relative_upper",
                "combined_white_arithmetic_relative_upper", "factor_only_relative_upper_diagnostic",
                "solve_only_relative_upper_diagnostic", "contraction_arithmetic_radius"))
            require(q == frac(expected["positive_q_lower"]) > 0
                    and v["signed_minus_2c"] == replay["represented_negative_twice_contraction"][idx][j]
                    and v["contraction_arithmetic_radius"] == replay["contraction_arithmetic_radius"][idx][j]
                    and min(white, arithmetic, total, fac, solve, raw_rad) >= 0
                    and white >= max(fac, solve) and arithmetic >= raw_rad/q
                    and total >= white+arithmetic,
                    "Changed model normalization or incomplete full-family error accounting")
            passed = (white <= frac(THRESHOLDS["whitening_relative"]),
                      arithmetic <= frac(THRESHOLDS["arithmetic_relative_allocation"]),
                      total <= frac(THRESHOLDS["total_relative"]))
            require(passed[:2] == (v["whitening_pass"], v["arithmetic_pass"]),
                    "Contradictory full-family disposition")
            tested[(target, name, family)] = (float(white), float(arithmetic), float(total), passed)
    return tested


def rows_for_compact(receipt, registration, inverse, older, center, bank, target, protocol, pins,
                     chart_pins, alt):
    """Count directed-rounding certificates separately from physical endpoint evaluations."""
    for row in (receipt, registration):
        verify_flags(row, freeze_flags(protocol), f"{center}/{bank}/{target} compact proof")
        require((row["center"], row["bank"], row["target"], row["thresholds"])
                == (center, bank, target, THRESHOLDS), "Wrong compact proof chart")
    ps = registration["inputs_sha256"]
    require(receipt["schema"] == "tdcii-v193-step065a-repaired-coordinate-proof-v1"
            and registration["schema"] == "tdcii-v193-step065a-repaired-coordinate-proof-freeze-v1"
            and receipt["registration_sha256"] == pins["registration"]
            and ps["protocol"] == pins["protocol"] and ps["inverse"] == pins["inverse"]
            and ps["priority"] == pins["direction"]
            and ps["chart"] == chart_pins["chart"] and ps["source"] == chart_pins["bank"]
            and ps["factor"] == inverse["factor_sha256"] and (
                (ps["factor"], ps["dominance"]) == (chart_pins["factor"], chart_pins["dominance"])
                or (ps["factor"], ps["dominance"]) == alt)
            and inverse["priority_sha256"] == pins["priority"]
            and registration["solve_error_frobenius_upper"] == inverse["left_defect_frobenius_upper"]
            and all(receipt[key] == value for key, value in registration.items() if key != "schema"),
            "Compact proof input or priority lineage changed")
    models, family = protocol["controls"]["hypotheses"], [f for f in FAMILIES if f != "direction"]
    require(receipt["contraction_midpoints_evaluated"] is False
            and receipt["models"] == list(receipt["endpoints"]) == models
            and receipt["family_order"] == family
            and receipt["real_dimensions"] == protocol["dimension"]
            and receipt["sources_covered_by_gram"] == protocol["sources"]
            and receipt["coefficient_batches_covered_by_gram"] == protocol["batches"]
            and receipt["phase_rays"] == protocol["phase_rays"],
            "Compact proof covers a different endpoint roster")
    eps, rho, kappa = (frac(registration[key]) for key in (
        "factor_error_frobenius_upper", "solve_error_frobenius_upper", "source_covariance_ratio_upper"))
    caps = receipt["caps"]
    require(0 <= eps < 1 and 0 <= rho < 1 and 0 < kappa <= 2
            and frac(caps["shared_factor_solver_frobenius_upper"]) >= eps+rho+eps*rho,
            "Incomplete compact error transport")
    keys = {"whitening_relative_upper": "whitening_upper",
            "ideal_final_conversion_relative_upper": "correctly_rounded_endpoint_arithmetic_upper",
            "conditional_exact_contraction_relative_upper": "correctly_rounded_endpoint_white_arithmetic_upper",
            "factor_only_relative_upper_diagnostic": "factor_only_upper",
            "solve_only_relative_upper_diagnostic": "solve_only_upper"}
    require(all(len(caps[key]) == 6 and all(len(v) == 3 for v in caps[key]) for key in keys.values())
            and len(caps["repaired_abs_endpoint_upper"]) == 6
            and all(len(v) == 3 for v in caps["repaired_abs_endpoint_upper"]),
            "Compact certificate array sizes changed")
    ledger = {}
    for i, (name, points) in enumerate(receipt["endpoints"].items()):
        require(list(points) == family, "Compact model family order changed")
        for j, (f, point) in enumerate(points.items()):
            q = frac(point["q_lower"])
            old = older["banks"][bank]["local_endpoint_enclosures"][target]["endpoints"][name][f]
            white, ideal_arithmetic, total, fac, solve = (frac(point[k]) for k in keys)
            absolute_max = frac(caps["repaired_abs_endpoint_upper"][i][j])
            k = "point_contraction_evaluated"
            require(point[k] is False and q == frac(old["positive_q_lower"]) > 0
                    and all(point[key] == caps[field][i][j] for key, field in keys.items())
                    and min(white, ideal_arithmetic, total, fac, solve, absolute_max) >= 0
                    and white >= max(fac, solve) and total >= white+ideal_arithmetic
                    and ideal_arithmetic >= Fraction(1, 2**49)*absolute_max/q,
                    "Compact bound or exact endpoint ideal conversion changed")
            passed = (white <= frac(THRESHOLDS["whitening_relative"]),
                      ideal_arithmetic <= frac(THRESHOLDS["arithmetic_relative_allocation"]),
                      total <= frac(THRESHOLDS["total_relative"]))
            require(passed[0] is point["whitening_pass"], "Compact whitening disposition changed")
            ledger[(target, name, f)] = (float(white), float(ideal_arithmetic), float(total), passed)
    return ledger


def alternate_case(directory, target, slug, flags, chart, receipt):
    paths = tuple(directory / f"other-{target}-{name}.json" for name in ("factor", "dominance"))
    if not any(path.is_file() for path in paths):
        return None
    factor, dominance = (read(path) for path in paths)
    hashes = tuple(digest(path) for path in paths)
    for row in (factor, dominance):
        verify_flags(row, flags, f"{slug}/{target} alternate numerical factor")
        require(f"{row['center']}-{row['bank']}" == slug and row["chart_receipt_sha256"] == chart,
                "Alternate factor or dominance changes the frozen covariance chart")
    target_state = factor["targets"][target]["factor_refinement"]
    require(dominance["factor_receipt_sha256"] == hashes[0]
            and receipt["factor_error_frobenius_upper"] ==
                target_state["reference_left_relative_to_exact_factor_error_frobenius_upper"]
            and receipt["source_covariance_ratio_upper"] == dominance["certified_foreground_upper_ratio_" +
                ("rounded" if target == "factor_only" else "fine")],
            "Alternate factor or dominance bound differs from analyzed certificate")
    return hashes


def rows_for_documented_arithmetic(path, registration_path, proof_path, compact_rows, protocol,
                                   center, bank, target, source_custody_path):
    """Independently add the documented evaluator bound while holding the chart fixed."""
    proof, r, reg, custody = (read(p) for p in (proof_path, path, registration_path, source_custody_path))
    phase = reg["charts_and_source_runner"]
    verify_flags(phase, freeze_flags(protocol), f"{center}/{bank}/{target} arithmetic proof")
    require(r["schema"] == "tdcii-v193-step065a-document-arithmetic-v1"
            and reg["schema"] == "tdcii-v193-step065a-document-arithmetic-freeze-v1"
            and custody["schema"] == "tdcii-v193-step065a-arithmetic-source-custody-v1"
            and r["registration_sha256"] == digest(registration_path)
            and reg["proof_sha256"] == digest(proof_path)
            and reg["source_audit_sha256"] == digest(source_custody_path)
            and custody["bank_manifest_sha256"] == phase["inputs_sha256"]["source"]
            and reg["implementation_sha256"] == custody["arithmetic_runner_sha256"]
            and custody["sources"] == protocol["sources"] and custody["batches"] == protocol["batches"]
            and 0 < custody["max_active_coefficients"] <= 684
            and (phase["center"], phase["bank"], phase["target"], phase["thresholds"])
                == (center, bank, target, THRESHOLDS)
            and all(phase["inputs_sha256"][k] == proof["inputs_sha256"][k] for k in
                    ("chart", "source", "factor", "dominance", "inverse", "priority", "protocol"))
            and all(r[key] == value for key, value in reg.items() if key != "schema")
            and r["point_contraction_evaluated"] is False, "Arithmetic algorithm or source proof changed")
    cap = r["standalone_caps"]
    fams = [f for f in FAMILIES if f != "direction"]
    require(list(r["endpoints"]) == protocol["controls"]["hypotheses"] and cap["family_order"] == fams
            and cap["exact_leading_bits_per_limb"] == 20 and cap["exact_leading_limbs"] == 3
            and protocol["dimension"] * 2**(2*cap["exact_leading_bits_per_limb"]) < 2**53,
            "Different documented compensated evaluation")
    result = {}
    for i, (model, values) in enumerate(r["endpoints"].items()):
        require(list(values) == fams, "Different arithmetic endpoint order")
        for j, (family, endpoint) in enumerate(values.items()):
            k = target, model, family
            white = frac(compact_rows[k][0])
            arith, tail, final = (frac(cap[field][i][j]) for field in (
                "documented_evaluator_arithmetic_relative_upper",
                "compensated_projection_tail_relative_upper",
                "final_coordinate_polynomial_and_sum_relative_upper"))
            require(white >= 0 and min(arith, tail, final) >= 0 and arith >= tail+final
                    and frac(endpoint["arithmetic_relative_upper"]) == arith,
                    "Documented arithmetic components do not close")
            total = white+arith
            flags = (white <= frac(THRESHOLDS["whitening_relative"]),
                     arith <= frac(THRESHOLDS["arithmetic_relative_allocation"]),
                     total <= frac(THRESHOLDS["total_relative"]))
            require(flags[1] is endpoint["within_original_arithmetic_budget"],
                    "Documented arithmetic disposition disagrees with frozen budget")
            out = float(total)
            if frac(out) < total:
                out = math.nextafter(out, math.inf)
            result[k] = (float(white), float(arith), out, flags)
    return result


def summary(rows, expected):
    values = tuple(rows)
    return {
        "expected": expected, "tested": len(values),
        "whitening_passes": sum(row[3][0] for row in values),
        "arithmetic_passes": sum(row[3][1] for row in values),
        "conditional_numerical_total_passes": sum(row[3][2] for row in values),
        "all_passes": sum(all(row[3]) for row in values),
        "maximum_whitening_upper_over_q": max((row[0] for row in values), default=None),
        "maximum_arithmetic_upper_over_q": max((row[1] for row in values), default=None),
        "maximum_conditional_numerical_upper_over_q": max((row[2] for row in values), default=None),
    }


def verify(args):
    protocol, history, priority, independent = (
        read(x) for x in (args.protocol, args.historical, args.priority, args.priority_independent))
    protocol_sha, priority_sha = (digest(x) for x in (args.protocol, args.priority))
    flags = freeze_flags(protocol)
    require(flags == {"formal_52_started": False, "original_sha256_gate_passed": False,
                      "held_out_physical_confirmation_opened": False, "new_observation_draws": 0,
                      "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True},
                      "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"]},
            "Frozen control scope changed")
    require(protocol["thresholds"] == THRESHOLDS
            and priority["priority_passed"] is independent["priority_passed"] is True
            and independent["input_receipt_sha256"] == priority_sha
            and priority["protocol_sha256"] == independent["parent_protocol_sha256"] == protocol_sha,
            "No independently qualified priority gate")
    for name, row in (("historical", history), ("priority", priority), ("independent priority", independent)):
        verify_flags(row, flags, name)
    historical_decision_path = OLD / "decision.json"
    require(digest(historical_decision_path) == protocol["pinned_files"][str(historical_decision_path)]
            and history["thresholds"] == {"total_relative": THRESHOLDS["total_relative"],
                                          "whitening_relative": THRESHOLDS["whitening_relative"]},
            "Historical panel reference changed")
    legacy = read(historical_decision_path)
    verify_flags(legacy, flags, "legacy decision")
    require(set(history["historic_input_sha256"]) <= set(protocol["pinned_files"])
            and all(protocol["pinned_files"][key] == sha == digest(Path(key))
                    for key, sha in history["historic_input_sha256"].items())
            and history["historical_whole_stream_gate_passed"] is False
            and history["historical_weak_coordinate_gate_passed"] is False
            and history["historical_control_gate_sha256"] == digest(historical_decision_path)
            and history["historical_control_point_gates"] == legacy["frozen_canaries"],
            "Archived historical admission evidence changed")
    centers = protocol["controls"]["centers"]
    banks = protocol["controls"]["banks"]
    targets = protocol["controls"]["targets"]
    models = protocol["controls"]["hypotheses"]
    require(centers == ["a-010", "a-012", "a-013", "a-040"] and banks == ["A", "B"]
            and tuple(protocol["controls"]["families"]) == FAMILIES
            and len(models) == len(set(models)) == 6 and targets == ["factor_only", "combined"],
            "Requested control roster changed")
    seen = set()
    spot_historical = {}
    summaries, receipts, ledger, compact, documented, documented_weighted = ({}, {}, {}, {}, {}, {})
    missing_artifacts = []
    for center, bank in product(centers, banks):
        slug = f"{center}-{bank}"
        directory = args.controls / slug
        dpath = directory / "direction.json"
        rpath = directory / "direction-registration.json"
        receipts[slug] = {}
        old_path = OLD / f"ray-{center}.json"
        old_pins = [x["receipt_sha256"] for x in legacy["center_receipts"][center] if bank in x["banks"]]
        require(old_pins == [digest(old_path)], f"Changed old frozen q source for {slug}")
        older = read(old_path)
        registration = read(rpath) if rpath.is_file() else None
        if registration is not None:
            receipts[slug]["direction_registration"] = digest(rpath)
            verify_flags(registration, flags, slug)
            require(registration["protocol_sha256"] == protocol_sha and registration["mode"] == "control"
                    and registration["center"] == center and registration["bank"] == bank
                    and registration["thresholds"] == THRESHOLDS
                    and registration["priority_receipt_sha256"] == priority_sha,
                    "Wrong chart direction custody")
        direction = read(dpath) if dpath.is_file() else None
        if direction is not None:
            require(registration is not None, f"Missing registration for available {slug} direction")
            receipts[slug]["direction"] = digest(dpath)
            verify_flags(direction, flags, slug)
            require(direction["protocol_sha256"] == protocol_sha and direction["mode"] == "control"
                    and direction["center"] == center and direction["bank"] == bank
                    and direction["thresholds"] == THRESHOLDS
                    and direction["registration_sha256"] == receipts[slug]["direction_registration"]
                    and all(direction[field] == protocol[key] for key, field in (
                        ("sources", "source_count"), ("batches", "coefficient_batches"),
                        ("phase_rays", "phase_rays"), ("direction_probes", "probes")))
                    and all(v["passed"] is True for v in direction["known_answers"].values()),
                    "Directional physical roster changed")
            rows = rows_for_directions(direction, protocol, older, bank)
        else:
            missing_artifacts.append(f"{slug}/direction.json")
            rows = {}
        for target in targets:
            fpath = directory / f"other-{target}.json"
            regpath = directory / f"other-{target}-registration.json"
            invpath = directory / f"inverse-{target}.json"
            compact_path = directory / f"compact-{target}.json"
            compact_regpath = directory / f"compact-{target}-registration.json"
            if not fpath.is_file():
                missing_artifacts.append(f"{slug}/other-{target}.json")
            if (not fpath.is_file()) and (not compact_path.is_file()):
                continue
            require(registration is not None and invpath.is_file(),
                    f"Missing support for available {slug}/{target}")
            inverse, inv_sha = read(invpath), digest(invpath)
            receipts[slug][f"inverse-{target}"] = inv_sha
            if fpath.is_file():
                require(regpath.is_file(), f"Missing full-family registration {slug}/{target}")
                evidence, other_registration = read(fpath), read(regpath)
                other_reg_sha = digest(regpath)
                receipts[slug].update({f"other-{target}": digest(fpath),
                                       f"other-{target}-registration": other_reg_sha})
                alt = alternate_case(directory, target, slug, flags,
                                     registration["input_sha256"]["chart"], other_registration)
                if alt is not None:
                    receipts[slug].update({f"other-{target}-factor": alt[0],
                                           f"other-{target}-dominance": alt[1]})
                rows.update(rows_for_other(evidence, other_registration, inverse, protocol, older,
                                           center, bank, target, protocol_sha, priority_sha,
                                           other_reg_sha, inv_sha, registration["input_sha256"], alt))
            if compact_path.is_file():
                require(direction is not None and compact_regpath.is_file(),
                        f"Missing compact registration or direction {slug}/{target}")
                evidence, other_registration = read(compact_path), read(compact_regpath)
                other_reg_sha = digest(compact_regpath)
                receipts[slug].update({f"compact-{target}": digest(compact_path),
                                       f"compact-{target}-registration": other_reg_sha})
                alt = alternate_case(directory, target, slug, flags,
                                     registration["input_sha256"]["chart"], other_registration)
                if alt is not None:
                    receipts[slug].update({f"other-{target}-factor": alt[0],
                                           f"other-{target}-dominance": alt[1]})
                pins = {"protocol": protocol_sha, "inverse": inv_sha, "priority": priority_sha,
                        "direction": receipts[slug]["direction"], "registration": other_reg_sha}
                entries = rows_for_compact(evidence, other_registration, inverse, older, center,
                                           bank, target, protocol, pins, registration["input_sha256"], alt)
                compact.update({(center, bank, *key): row for key, row in entries.items()})
                for prefix, dest, custody_key in (
                    ("arithmetic", documented, f"source-custody-{bank}"),
                    ("arithmetic-weighted", documented_weighted, f"source-custody-weighted-{bank}"),
                ):
                    arithmetic_path = directory / f"{prefix}-{target}.json"
                    if not arithmetic_path.is_file():
                        continue
                    arithmetic_regpath = directory / f"{prefix}-{target}-registration.json"
                    source_custody_path = args.controls / f"{custody_key}.json"
                    docs = rows_for_documented_arithmetic(arithmetic_path, arithmetic_regpath, compact_path,
                                                         entries, protocol, center, bank, target,
                                                         source_custody_path)
                    dest.update({(center, bank, *key): row for key, row in docs.items()})
                    receipts[slug].update({f"{prefix}-{target}": digest(arithmetic_path),
                                           f"{prefix}-{target}-registration": digest(arithmetic_regpath),
                                           custody_key: digest(source_custody_path)})
        local_expected = set(product(targets, models, FAMILIES))
        require(set(rows) <= local_expected, f"Unexpected local endpoints for {slug}")
        for (target, name, family), row in rows.items():
            key = center, bank, target, name, family
            require(key not in seen, f"Endpoint duplicated {key}")
            seen.add(key)
            ledger[key] = row
        summaries[slug] = summary(rows.values(), len(local_expected))
        summaries[slug]["direction_wall_seconds"] = None if direction is None else direction["wall_seconds"]
        summaries[slug]["other_wall_seconds"] = {
            v: read(directory / f"other-{v}.json")["wall_seconds"] for v in targets
            if (directory / f"other-{v}.json").is_file()}
        spot_historical[center] = legacy["frozen_canaries"][center]
        require(spot_historical[center]["point_gate_passed"] is False,
                "Old historical control point gate changed")
    expected = set(product(centers, banks, targets, models, FAMILIES))
    require(seen <= expected and len(expected) == protocol["controls"]["expected_endpoint_count"] == 384,
            "Unexpected independent panel roster")
    complete = seen == expected
    require(complete or args.allow_partial, f"Incomplete independent panel: {len(seen)}/384")
    require(complete == (not missing_artifacts), "Unexpected number of missing receipts")
    summary_all = summary(ledger.values(), len(expected))
    conditional_ok = complete and summary_all["all_passes"] == len(expected)
    direction_only = summary((row for key, row in ledger.items() if key[-1] == "direction"), 96)
    cap_plus_actual = {**compact, **ledger}
    require(compact.keys() <= {key for key in expected if key[-1] != "direction"}
            and cap_plus_actual.keys() <= expected, "Compact proof hits an unregistered endpoint")
    clean_caps = summary(compact.values(), 288)
    combined_coverage = summary(cap_plus_actual.values(), 384)
    documented_coverage = {**documented, **documented_weighted}
    evaluated_or_documented = {**documented_coverage, **ledger}
    def failing_or_missing(criterion_index):
        return ["/".join(key) for key in sorted(expected) if key not in cap_plus_actual
                or not cap_plus_actual[key][3][criterion_index]]
    white_union = {
        "expected": len(expected), "certified": len(cap_plus_actual),
        "passing_original_whitening_budget": sum(row[3][0] for row in cap_plus_actual.values()),
        "maximum_whitening_upper_over_q": combined_coverage["maximum_whitening_upper_over_q"],
        "observed_or_analytical_whitening_failures": ["/".join(key) for key in sorted(cap_plus_actual)
                                                    if not cap_plus_actual[key][3][0]],
        "missing_or_exceeding_whitening": failing_or_missing(0),
    }
    return {
        "schema": "tdcii-v193-step065a-repaired-whitening-final-independent-adjudication-v1",
        "protocol_sha256": protocol_sha, "thresholds": THRESHOLDS,
        "priority_receipt_sha256": priority_sha,
        "priority_independent_sha256": digest(args.priority_independent),
        "historical_admission_sha256": digest(args.historical),
        "old_historical_control_gate_sha256": digest(historical_decision_path),
        "controls_receipt_sha256": receipts,
        "counting_rule": "Eight distinct center-bank controls, two targets, six models, four endpoints. "
                         "The priority replay is a separate entrance check and contributes no panel denominator.",
        "total": summary_all, "direction_only": direction_only, "per_control": summaries,
        "missing_artifacts": missing_artifacts,
        "compact_proofs": clean_caps,
        "documented_arithmetic_proofs": summary(documented_coverage.values(), 288),
        "documented_arithmetic_unweighted_run": summary(documented.values(), 288),
        "documented_arithmetic_band_weighted_run": summary(documented_weighted.values(), 288),
        "original_budget_failures_in_measured_evaluator": {
            "whitening": ["/".join(key) for key, row in sorted(ledger.items()) if not row[3][0]],
            "arithmetic": ["/".join(key) for key, row in sorted(ledger.items()) if not row[3][1]],
            "numerical_total": ["/".join(key) for key, row in sorted(ledger.items()) if not row[3][2]],
        },
        "implemented_or_documented_total_bound": summary(evaluated_or_documented.values(), 384),
        "whitening_budget_certificate_union": white_union,
        "conditional_implemented_contraction_and_proof_union": combined_coverage,
        "proof_point_semantics": "Compact rows certify mathematical whitening and ideal final conversion. "
                                 "Documented weighted arithmetic adds an evaluator design proof. "
                                 "Neither counts as physical point contraction or measured arithmetic. "
                                 "Observed endpoints retain precedence in the combined ledger.",
        "compact_by_target": {target: summary((row for k, row in compact.items() if k[2] == target), 144)
                              for target in targets},
        "compact_by_family": {family: summary((row for k, row in compact.items() if k[-1] == family), 96)
                              for family in FAMILIES if family != "direction"},
        "per_family": {family: summary((row for k, row in ledger.items() if k[-1] == family), 96)
                       for family in FAMILIES},
        "per_target": {target: summary((row for k, row in ledger.items() if k[2] == target), 192)
                       for target in targets},
        "old_historical_control_point_gates": spot_historical,
        "gates": {"priority_passed": True, "full_roster": complete,
                  "conditional_whitening_arithmetic": conditional_ok,
                  "all_whitening_budget_certificates": white_union["passing_original_whitening_budget"] == len(expected),
                  "original_source_custody": False, "historical_whole_streams": False,
                  "historical_weak_coordinates": False, "historical_four_control_points": False,
                  "full_absolute_forward_budget": False},
        "may_start_formal_52": False, **flags,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "controls", "historical", "priority", "priority-independent"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-partial", action="store_true",
                   help="Record available final receipts without admitting missing endpoints.")
    p.add_argument("--verify-report", type=Path,
                   help="Require an existing archived report to match independent recomputation.")
    args = p.parse_args()
    value = verify(args)
    if args.verify_report is not None:
        require(read(args.verify_report) == value, "Archived handoff decision differs from independent replay")
    result = json.dumps(value, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            print(result, file=f)
    else:
        print(result)


if __name__ == "__main__":
    main()

