#!/usr/bin/env python3
"""Verify the frozen spatial and Cholesky receipts, then apply the 52-center gate."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path

CONFIG = Path("configs/research/route-b/v193-step065a/spatial-whitening-recheck.json")
SCRIPTS = Path("scripts/research/route-b")
PREVIOUS = Path("results/research/route-b/v193-step065a-historical-common-bias")
REJECTION = Path("results/research/route-b/v193-step065a-numerical-repair/input-rejection.json")
FAMILIES = {"full", "direction", "diagonal", "mixed"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sealed(row, *, original_gate=True):
    require(row.get("new_observation_draws") == 0
            and row.get("held_out_physical_confirmation_opened") is False
            and (not original_gate or row.get("original_sha256_gate_passed") is False),
            "An audit receipt violated the frozen custody flags")


def script(name):
    return digest(SCRIPTS / (name + ".py"))


def source_checks(root, plan_sha):
    registration = read(root / "spatial-bank-registration.json")
    require(registration["protocol_sha256"] == plan_sha
            and registration["builder_sha256"] == script(
                "build-tdcii-v193-step065a-spatial-controlled-banks")
            and registration["renderer_sha256"] == script(
                "rebuild-tdcii-v193-step065a-precise-spatial")
            and registration["immutable_original_batch_count"] == 606
            and registration["replacement_batch_count"] == 111,
            "Incorrect source bank registration")
    replacement, controls = {}, {}
    for pin in registration["partition_pins"]:
        folder = root / "partitions" / pin["folder"]
        path = folder / "partition-result.json"
        row = read(path)
        sealed(row)
        require(digest(path) == pin["result"]
                and digest(folder / "partition-registration.json") == pin["registration"]
                and row["registration_sha256"] == pin["registration"]
                and row["spatial_node_sha256"] == registration["common_spatial_node_sha256"]
                and row["protocol_sha256"] == plan_sha
                and row["runner_sha256"] == registration["renderer_sha256"],
                "Frozen partition hash mismatch")
        for record, group in [(r, replacement) for r in row["rows"]] + [
                (r, controls) for r in row["control_rows"]]:
            ordinal = record["ordinal"]
            require(ordinal not in group and record["geometry_source_failures"] == 0
                    and record["max_geometry_difference_joint_relative"] <= 1e-10,
                    "Duplicate partition or inter-path failure")
            group[ordinal] = record
    require(len(registration["partition_pins"]) == 6
            and len(replacement) == 111
            and set(controls) == {8, 20, 49, 53, 267, 400}
            and not replacement.keys() & controls.keys(),
            "Incomplete or overlapping replacement and control groups")
    require(sum(row["source_count"] for row in replacement.values()) == 56_832
            and sum(row["source_count"] for row in controls.values()) == 2_456
            and all(row["band_index"] in (0, 1) for row in replacement.values()),
            "Replayed source denominator changed")
    if (root / "physical-spatial-nodes.json").is_file():
        node = read(root / "physical-spatial-nodes.json")
        require(node["protocol_sha256"] == plan_sha
                and node["spatial_node_sha256"] == registration["common_spatial_node_sha256"],
                "Physical spline node preflight changed")
    return {
        label: {"batches": len(rows),
                "sources": sum(r["source_count"] for r in rows.values()),
                "maximum_AB_relative": max(r["max_geometry_difference_joint_relative"]
                                           for r in rows.values())}
        for label, rows in (("replacement", replacement), ("original_sha_controls", controls))
    }


def dyad(encoded):
    return Fraction(int(encoded[0], 16)) * Fraction(2) ** encoded[1]


def exact_weak_checks(weak):
    threshold = Fraction(1, 10**10)
    output = []
    for band in weak:
        signs = Counter()
        path_values = {"a": [], "b": []}
        pairs = []
        for row in band["rows"]:
            values = row["exact_phase_subgroup_dyads"]
            retained = dyad(values["retained"])
            forward = Fraction(row["historical_forward_absolute_variance"])
            actual = {s: retained + dyad(values[f"spatial_replacement_{s}"]) for s in "ab"}
            signed = {s: (actual[s] - forward) / forward for s in "ab"}
            require(forward > 0 and actual["b"] > 0, "Positive weak coordinate expected")
            pair = abs(actual["a"] - actual["b"]) / actual["b"]
            require(isclose(pair, row["new_A_B_relative_to_B"], rel_tol=1e-15)
                    and row["new_A_B_pass"] == (pair <= threshold), "Inter-bank exact power mismatch")
            pairs.append(pair)
            for s in "ab":
                require(isclose(signed[s], row["new_signed_relative_to_history"]["forward"][s],
                                rel_tol=1e-15)
                        and row["new_fail_gate_by_history"]["forward"][s] == (abs(signed[s]) > threshold),
                        "Forward archive power mismatch")
                path_values[s].append(abs(signed[s]))
            signs["same_sign"] += ((signed["a"] > 0) == (signed["b"] > 0)
                                   and (signed["a"] < 0) == (signed["b"] < 0))
        require(len(pairs) == band["weak_coordinate_count"]
                and float(max(pairs)) == band["new_A_B_maximum_relative"]
                and sum(v > threshold for v in pairs) == band["new_A_B_failures"]
                and {s: sum(v > threshold for v in d) for s, d in path_values.items()}
                == band["new_historical_failure_counts"]["forward"]
                and {s: float(max(d)) for s, d in path_values.items()}
                == band["new_maximum_absolute_relative_to_forward"], "Weak-coordinate summary changed")
        output.append(signs["same_sign"])
    return output


def bank_checks(root, plan_sha):
    gram_reg_path = root / "spatial-gram-registration.json"
    gram_reg = read(gram_reg_path)
    legacy_reg = read(root / "spatial-seven-band-pair.json")
    exact = read(root / "spatial-matched-weak.json")
    registration = read(root / "endpoint-registration.json")
    stored_pin = {}
    band_results = {}
    for side in ("a", "b"):
        bank_path = root / f"spatial-source-bank-{side}.json"
        bank = read(bank_path)
        sealed(bank)
        stored_pin[side.upper()] = digest(bank_path)
        require(bank["source_count"] == 218_547 and bank["matrix_dimension"] == 4740
                and bank["retained_original_coefficients"] == 606
                and bank["spatially_replayed_batches"] == 111
                and bank["previous_delay_only_batches"] == 3
                and len(bank["coefficient_files"]) == 720 and len(bank["moments"]) == 7
                and bank["spatial_response_protocol_sha256"] == plan_sha
                and not bank["matched_control_substitution_into_bank"],
                "A source bank changed roster, dimension or custody")
        cov_path = root / f"spatial-covariance-{side}.json"
        covariance = read(cov_path)
        require(digest(cov_path) == bank["covariance_receipt_sha256"]
                and covariance["spatial_response_protocol_sha256"] == plan_sha
                and [b["output_sha256"] for b in covariance["bands"]]
                == [b["sha256"] for b in bank["moments"]]
                and covariance["verified_source_count"] == 218_547
                and covariance["verified_coefficient_count"] == 720
                and [r["sha256"] for r in covariance["sealed_coefficient_bindings"]]
                == [r["sha256"] for r in bank["coefficient_files"]]
                and sum(b["archive_sha_matches"] for b in covariance["sealed_coefficient_bindings"]) == 606,
                "The covariance receipt does not bind the decoded assets")
        gram_path = root / f"gram-{side}.json"
        gram = read(gram_path)
        sealed(gram)
        require(gram["batches"] == 720 and gram["sources"] == 218_547
                and gram["historical_sha_matches"] == {"moments": 3, "coefficient_files": 606}
                and gram["bank_manifest_sha256"] == stored_pin[side.upper()]
                and gram["protocol_sha256"] == plan_sha
                and gram["registration_sha256"] == digest(gram_reg_path)
                and gram["runner_sha256"] == script("audit-tdcii-v193-step065a-spatial-gram")
                and digest(gram_path) == registration["gram_receipt_sha256"][side.upper()]
                and [x["stored_plane_sha256"] for x in gram["bands"]]
                == [b["sha256"] for b in bank["moments"]],
                "Compensated Gram input or branch changed")
        band_results[side] = [x["band_index"] for x in covariance["bands"] if x["passed"]]
    require(registration["bank_manifest_sha256"] == gram_reg["bank_manifests"] == stored_pin
            and registration["gram_registration_sha256"] == digest(gram_reg_path)
            and gram_reg["known_answer_sha256"] == digest(root / "spatial-gram-known-answer.json")
            and legacy_reg["all_seven_rebuilt_band_pairs_pass"] == all(
                n == list(range(7)) for n in band_results.values())
            and all(r["comparison_passed"] for r in legacy_reg["bands"])
            and exact["protocol_sha256"] == plan_sha
            and exact["merged_diagnostic_bank_manifest_sha256"]
            == {key.lower(): value for key, value in stored_pin.items()},
            "A/B covariance or weak-coordinate receipt has changed")
    sealed(exact)
    weak = exact["weak_bands"]
    require([x["weak_coordinate_count"] for x in weak] == [112, 108, 2]
            and all(x["new_A_B_failures"] == 0
                    and x["new_A_B_maximum_relative"] <= 1e-10 for x in weak),
            "Weak-coordinate denominator or inter-path threshold failed")
    exact_sign_agreement = exact_weak_checks(weak)
    return stored_pin, band_results, [
        {"exact_forward_residual_sign_agreement_count": sign_count,
         **{k: row[k] for k in ("band_index", "weak_coordinate_count", "new_historical_failure_counts",
                             "new_A_B_maximum_relative", "new_maximum_absolute_relative_to_forward")}}
        for row, sign_count in zip(weak, exact_sign_agreement, strict=True)]


def collect_bounds(row, key, relative_key, pass_key, threshold):
    require(len(row) == 6 and all(set(model) == FAMILIES for model in row.values()),
            "Four endpoint families and six frozen model fits required")
    values = []
    for model, families in row.items():
        for family, data in families.items():
            value = data[relative_key]
            require(isfinite(value) and value >= 0 and data[pass_key] == (value <= threshold),
                    f"Invalid {key} bound or flag for {model}/{family}")
            values.append(value)
    return values


def control_checks(root, plan, plan_sha, bank_sha, variant):
    suffix = "-moments" if variant == "moments" else ""
    base = "endpoint" + suffix
    revised = base + ("-v2" if variant == "moments" else "")
    registration_path = root / f"{revised}-registration.json"
    registration = read(registration_path)
    registration_sha = digest(registration_path)
    require(registration["bank_manifest_sha256"] == bank_sha
            and registration["gram_registration_sha256"] == digest(root / "spatial-gram-registration.json")
            and {s: digest(root / f"gram-{s.lower()}.json") for s in "AB"}
            == registration["gram_receipt_sha256"], "Changed compensated Gram custody")
    runner_sha = script("audit-tdcii-v193-step065a-endpoint-cholesky" + suffix)
    check_path = root / f"{revised}-known-answer.json"
    known = read(check_path)["known_answer"]
    known_passed = (
        known["direct_checks"]["passed"] and known["second_moment_checks"]["passed"]
        if variant == "moments" else known["passed"]
    )
    require(registration["runner_sha256"] == runner_sha
            and registration["pair"] == "spatial-replacement"
            and registration["protocol_sha256"] == plan_sha
            and registration["known_answer_sha256"] == digest(check_path)
            and known_passed, "Missing pre-run local Cholesky verification")
    controls = {}
    aggregate = Counter()
    threshold = plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"]
    for center in plan["centers"]:
        canary = read(root / f"canary-{center}.json")
        sealed(canary)
        require(canary["center"] == center and canary["spatial_protocol_sha256"] == plan_sha
                and canary["spatial_wrapper_sha256"] == script("run-tdcii-v193-step065a-spatial-canary")
                and canary["spatial_diagnostic_only"] is True
                and canary["source_count"] == 218_547
                and {side: canary[f"{side}_manifest_sha256"] for side in "AB"} == bank_sha
                and canary["maximum_required_relative_error"] == 1e-10
                and canary["formal_canary_passed"] is False
                and canary["formal_52_started"] is False, "Full-coordinate canary custody")
        coordinates = canary["observed_all_coordinate_discrepancy"]
        require([coordinates[k]["entries"] for k in ("diagonal", "strict_mixed")]
                == [4740, 11_231_430], "Incomplete all-coordinate comparison")
        all_endpoints = [r for model in canary["candidate_endpoints"].values() for r in model.values()]
        roster = read(CONFIG.with_name("protocol.json"))
        expected_models = {f"{arm}-{seed}" for arm in roster["method_arms"] for seed in roster["seeds"]}
        require(set(canary["candidate_endpoints"]) == expected_models, "Unexpected candidate roster")
        require(len(all_endpoints) == 24 and all(
                row["all_sources_exact"] for row in all_endpoints),
                "Missing all-source endpoint contraction")
        chol = read(root / f"{base}-chol-{center}.json")
        sealed(chol)
        require(chol["center"] == center and chol["protocol_sha256"] == plan_sha
                and chol["known_answer"] == known
                and chol["runner_sha256"] == runner_sha and chol["registration_sha256"] == registration_sha
                and chol["pair"] == "spatial-replacement" and chol["sources_each"] == 218_547
                and chol["coefficient_batches_each"] == 720 and chol["phase_rays_each_source"] == 4
                and chol["original_whitening_allocation"] == threshold
                and chol["original_total_relative_gate"] == 1e-10
                and chol["full_absolute_forward_budget_certified"] is False
                and chol["formal_52_started"] is False, "Invalid local-whitening custody")
        previous = read(PREVIOUS / f"chol-{center}.json")
        old = [
            r["whitening_relative_upper_over_positive_q"] for bank in previous["banks"].values()
            for model in bank["all_source_endpoint_whitening_upper"][
                "full_compensated_foreground_plus_represented_stationary"].values()
            for r in model.values()]
        require(len(old) == 48, "Previous broad whitening denominator changed")
        bounds = {}
        require(len(chol["banks"]) == 2 and set(chol["banks"]) == {"A", "B"},
                "Missing or extraneous control bank")
        point_flags = canary["historical_fourth_anchors"].values()
        point_passes = all(x["passed"] for x in point_flags) and all(
            x["point_gate_passed"] for x in all_endpoints + list(coordinates.values())
        ) and canary["gaussian_history"]["fixed_likelihood_gate_passed"]
        require(point_passes == canary["point_gate_passed"], "Canary gate changed")
        for target in ("factor_only", "combined"):
            values = []
            for side in "AB":
                branch = chol["banks"][side]
                require(branch["bank_manifest_sha256"] == bank_sha[side]
                        and branch["gram_receipt_sha256"] == registration["gram_receipt_sha256"][side],
                        "The local Cholesky audit used different sources")
                endpoints = branch["local_endpoint_enclosures"][target]["endpoints"]
                require(all(r["positive_q_lower"] > 0 for fam in endpoints.values() for r in fam.values()),
                        "Conditional comparison requires a positive scale")
                values.extend(collect_bounds(endpoints, target, "conditional_whitening_upper_over_q_lower",
                                             "whitening_allocation_passed", threshold))
            count = sum(v <= threshold for v in values)
            bounds[target] = {"maximum": max(values), "passes": count, "tested": len(values)}
            aggregate[target + "_tested"] += len(values)
            aggregate[target + "_passes"] += count
        controls[center] = {
            "all_coordinate_maxima": {k: row["maximum_relative_with_nonzero_reference"]
                                      for k, row in coordinates.items()},
            "fixed_likelihood_passed": canary["gaussian_history"]["fixed_likelihood_gate_passed"],
            "endpoint_point_passes": sum(r["point_gate_passed"] for r in all_endpoints),
            "endpoint_historical_interval_passes": sum(r["old_interval_compatible"] for r in all_endpoints),
            "endpoint_point_total": len(all_endpoints), "point_gate_passed": canary["point_gate_passed"],
            "all_source_mixed_fallbacks": sum(r["exact_fallback_from_retained_mixed"] for r in all_endpoints),
            "diagnostic_sign_unresolved": sum(r["diagnostic_sign"] == "unresolved" for r in all_endpoints),
            "canary_seconds": canary["wall_seconds"], "local_whitening_seconds": chol["wall_seconds"],
            "previous_broad_conditional_maximum": max(old),
            "conditional_whitening": bounds,
        }
    require(aggregate["factor_only_tested"] == aggregate["combined_tested"] == 192,
            "The conditional error budget must include all four frozen centers and both banks")
    return controls, dict(aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--whitening", choices=("moments", "direct"), default="moments")
    args = parser.parse_args()
    plan, plan_sha = read(CONFIG), digest(CONFIG)
    require(all(digest(Path(name)) == pin for name, pin in plan["pinned_files"].items()),
            "Historical frozen input changed")
    require(plan["validation"]["positive_scale_and_fallback"]["relative_gate"] == 1e-10
            and plan["new_observation_draws"] == 0
            and not plan["held_out_physical_confirmation_opened"]
            and all(plan["legacy_sampling"].values()), "Sealed experiment contract")
    root = args.evidence
    sources = source_checks(root, plan_sha)
    bank_sha, bands, weak = bank_checks(root, plan_sha)
    controls, endpoint_totals = control_checks(root, plan, plan_sha, bank_sha, args.whitening)
    passes = {"historical_covariance_all_seven": all(n == list(range(7)) for n in bands.values()),
              "all_historical_weak_coordinates": not any(
                  any(x["new_historical_failure_counts"]["forward"].values()) for x in weak),
              "all_four_control_points": all(row["point_gate_passed"] for row in controls.values()),
              "conditional_whitening": endpoint_totals["combined_passes"] == 192,
              "full_absolute_forward_budget": False}
    with args.out.open("x") as stream:
        json.dump({
            "schema": "tdcii-v193-step065a-spatial-whitening-decision-v1",
            "frozen_protocol_sha256": plan_sha,
            "original_rejection_sha256": digest(REJECTION),
            "original_sha256_gate_passed": False,
            "original_total_gate": 1e-10,
            "absolute_forward_budget": plan["validation"]["absolute_forward_budget"],
            "source_verification": sources, "bank_manifest_sha256": bank_sha,
            "historical_covariance_passing_bands": bands,
            "weak_checks": weak, "controls": controls,
            "whitening_method": args.whitening,
            "whitening_endpoint_totals": endpoint_totals, "gates": passes,
            "may_start_formal_52": all(passes.values()), "formal_52_started": False,
            "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
            "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"],
        }, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
