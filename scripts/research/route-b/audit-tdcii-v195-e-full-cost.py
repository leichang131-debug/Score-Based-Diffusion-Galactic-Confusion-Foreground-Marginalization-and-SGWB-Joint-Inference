#!/usr/bin/env python3
"""Reconcile end-to-end CPU accounting for 06.5a E without authorizing a physical run."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path


PREFIX = "results/research/route-b"
PROJECTION = f"{PREFIX}/v194-step065a-tail-engineering/projection-receipt.json"
RESAMPLE = f"{PREFIX}/v194-step065a-tail-engineering/resampling-receipt.json"
ARCHIVE = f"{PREFIX}/v194-step065a-tail-engineering/archive-receipt.json"
FRONTIER = f"{PREFIX}/v194-step065a-tail-engineering/cost-frontier.json"
FULL_COORDINATE = f"{PREFIX}/v194-step065a-bc-readiness/c-a012-candidate-receipt.json"
PHYSICAL_TENSOR = f"{PREFIX}/v193-step065a/controls/tensor-4740-physical-canary.json"
SCORE_TIMING = f"{PREFIX}/v193-step065a/controls/balanced-fd-replay-012.json"
SCORE_CHECK = f"{PREFIX}/v193-step065a/controls/independent-score-0.json"
A010 = f"{PREFIX}/v193-step065a-formal-execution/a800-handoff/a-010-final-evidence/a-010-stage-timings.json"
PLAN = "configs/research/route-b/v194-step065a-tail-design/protocol.json"
LEDGER_INPUT_PATH = "results/research/route-b/v195-step065a-e-cost/full-family-synthetic.json"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def json_input(path):
    return json.loads(path.read_bytes(), parse_constant=lambda token: invalid_number(token))


def invalid_number(token):
    raise ValueError(f"Invalid numeric token: {token}")


def positive(value, label):
    require(type(value) in (int, float) and isfinite(value) and value > 0, f"Invalid timing: {label}")
    return float(value)


def validate_family(family, config, parent):
    specification = config["fixture"]
    gates = config["physical_gates"]
    require(family["schema"] == "tdcii-v195-e-full-family-synthetic-receipt-v1"
            and family["scope"] == config["authorization"]
            and family["fixture"] == specification and family["held"] == config["held"]
            and family["physical_certification"] is False and family["formal_sample_size_issued"] is False
            and family["all_family_endpoints_checked"] is True and family["resume_bitwise_match"] is True,
            "Synthetic receipt altered or promoted")
    rows = family["layer_receipts"]
    require([row["layer"] for row in rows] == parent["layers"], "Incomplete or duplicate layer family")
    require(set(family["rejections"]) == {"incomplete_denominator", "changed_input", "oversized_chunk",
                                        "missing_checkpoint", "corrupted_checkpoint"}
            and all(value is True for value in family["rejections"].values()), "Incomplete reject panel")
    require(gates["probability_endpoints"] % len(rows) == 0 and gates["amplitude_endpoints"] % len(rows) == 0,
            "Inconsistent registered family size")
    for row in rows:
        require(row["probability_endpoints"] == gates["probability_endpoints"] // len(rows)
                and row["amplitude_endpoints"] == gates["amplitude_endpoints"] // len(rows)
                and row["probability_mismatches"] == row["amplitude_mismatches"] == 0
                and row["max_weight_block_bytes"] <= 8 * specification["centers_per_layer"] * specification["chunk_rows"],
                "Incorrect or overallocated full-family receipt")
        for key in ("setup_cpu_seconds", "independent_compare_cpu_seconds", "weight_generation_cpu_seconds",
                    "probability_cpu_seconds", "amplitude_cpu_seconds"):
            positive(row[key], key)
    require(0 < family["expected_draws_per_adjusted_probability_tail"]
            < gates["minimum_expected_draws_per_adjusted_tail"], "Expected engineering-only adjusted tail")
    positive(family["phase_cpu_seconds"], "family end-to-end")


def cost_row(name, charged_per, samples, remaining):
    return dict(component=name, accounting_basis=charged_per, observations=samples,
                missing_eligible_physical_bound=remaining, physical_cpu_seconds_bound=None)


def observation(value, unit, path, scope):
    return dict(value=positive(value, path), unit=unit, file=path, scope=scope)


def inventory(files, family):
    timings = files[PROJECTION]["timings"]
    checkpoint = files[PROJECTION]["checkpoint"]
    rows = family["layer_receipts"]
    fixture = family["fixture"]
    family_scope = ("Full 13-layer continuous synthetic fixture, "
                    f"{fixture['centers_per_layer']}×{fixture['pairs_per_center']} by layer, "
                    f"{fixture['bootstrap_draws_per_layer']} resamples per layer")
    s = "Full-shape synthetic 218,547 sources; existing host timing"
    cent = "CPU seconds / center"
    pair = "CPU seconds / G/P pair"
    return [
        cost_row("input_custody_and_cold_io", "Once per run, plus each cache miss/reload", [
            observation(files[ARCHIVE]["median_staged_timings"]["file_read"]["cpu_seconds"],
                        "CPU seconds / 4-center archive trial", ARCHIVE, "Warm or unknown OS cache; not a rebuilt physical bank"),
        ], "Measure cold source-bank loading and verify check/decompression per worker and concurrent start."),
        cost_row("chart_setup_and_factor", "Once per independent center; add factor rebuilds for score nodes", [
            observation(timings["factor_or_chart_setup"]["cpu_seconds"]["median"], cent, PROJECTION, s),
            observation(files[PHYSICAL_TENSOR]["factor_setup_seconds"], "wall seconds / historical canary",
                        PHYSICAL_TENSOR, "Existing historical 06.4 model and factor, wall only"),
        ], "Measure equilibrium/factor construction, including residual and anchor checks on actual certified inputs."),
        cost_row("all_source_projection_cache", "Once per independent center and changed chart", [
            observation(timings["source_projection_cache"]["cpu_seconds"]["median"], cent, PROJECTION, s),
            observation(checkpoint["cache_fingerprint_cpu_and_wall"]["cpu_seconds"]["median"],
                        "CPU seconds / fixture cache fingerprint", PROJECTION, s),
        ], "Measure physical coefficients, cache footprint, factor/precision cost and residual certifier."),
        cost_row("projection_and_threshold_classification", "Once per paired G/P realization; paired CPU is not doubled", [
            observation(timings["draws"]["128"][key]["cpu_seconds"]["median"] / 128, pair, PROJECTION, key + "; " + s)
            for key in ("keyed_draws_and_projection", "threshold_classification", "combined_fast_path")
        ], "Combined hot charge includes both substeps; verify physical same-key classification and stratified CPU."),
        cost_row("full_observation_fallback", "Pair count × independently measured layer-specific fallback rate", [
            observation(timings["full_reference_or_fallback"]["forced_single_draw"]["cpu_seconds"]["median"],
                        "CPU seconds / forced fixture fallback", PROJECTION, s),
        ], "Natural synthetic zero count does not measure physical threshold-adjacent rate. Measure cost and rate with the actual bound."),
        cost_row("fourth_tensor", "At each center once per registered target; reuse only with a verified identical chart", [
            observation(files[FULL_COORDINATE]["timing"]["candidate_cpu_seconds"],
                        "CPU seconds / full coordinate stage", FULL_COORDINATE,
                        "Physical a-012 control, 720 batches, all diagonal/mixed coordinates; different numerical handoff workload"),
            observation(files[PHYSICAL_TENSOR]["moment_audit_seconds"], "wall seconds / historical moment canary",
                        PHYSICAL_TENSOR, "Archive physical moment canary, historical chart/model, wall only"),
        ], "Measure all diagonal, mixed, direction and full-tensor families for candidate, seed and window. Exclude physical calibration scope drift."),
        cost_row("fixed_observation_gradient", "At registered fixed-y nodes and both finite-difference steps", [
            observation(files[SCORE_TIMING]["new_wall_seconds"], "wall seconds / registered replay", SCORE_TIMING,
                        "a-012 fixed-y three-direction historical replay; independent numerical control is pinned separately"),
        ], "Collect CPU for the same physical observations, all three directions, boundary rules and new weights; record reused factors separately."),
        cost_row("probability_family_resampling", "One shared multinomial center stream per layer; charge generation only once", [
            observation(sum(r["weight_generation_cpu_seconds"] for r in rows), "CPU seconds / weight generation",
                        LEDGER_INPUT_PATH, family_scope),
            observation(sum(r["probability_cpu_seconds"] for r in rows), "CPU seconds / probability family",
                        LEDGER_INPUT_PATH, family_scope),
        ], "Replay 3,822 probability endpoints at registered resampling depth and candidate n×r on continuous physical panels."),
        cost_row("amplitude_family_resampling", "Same weights; separate accumulation and continuous amplitude inverse CDF", [
            observation(sum(r["amplitude_cpu_seconds"] for r in rows), "CPU seconds / amplitude family",
                        LEDGER_INPUT_PATH, family_scope),
        ], "Replay 3,744 amplitudes for candidate n×r and formal bootstrap depth; separately measure support and memory limits."),
        cost_row("checkpoint_resume_and_reporting", "Measure atomic writes, restores, output and crash replay per registered frequency", [
            observation(checkpoint["io"]["cpu_seconds"]["median"], "CPU seconds / projection fixture checkpoint cycle",
                        PROJECTION, s),
            observation(rows[0]["fixture_checkpoint_io_cpu_seconds"], "CPU seconds / one tail fixture checkpoint cycle",
                        LEDGER_INPUT_PATH, family_scope),
            observation(rows[0]["fixture_resume_and_negatives_cpu_seconds"], "CPU seconds / fixture replay including negatives",
                        LEDGER_INPUT_PATH, family_scope),
        ], "Measure actual checkpoint bytes, filesystem, cadence and backlog. Time interrupted work separately when budgeting failure."),
        cost_row("independent_audit", "Each scheduled independent audit and receipt; include worker CPU", [
            observation(sum(r["independent_compare_cpu_seconds"] for r in rows),
                        "CPU seconds / independent synthetic family replay", LEDGER_INPUT_PATH, family_scope),
            observation(files[ARCHIVE]["median_staged_timings"]["archive_decompress_array_audit_and_statistic"]["cpu_seconds"],
                        "CPU seconds / 4-center archive review", ARCHIVE, "Read-only old Development A arrays, missing original factor"),
        ], "Measure full independent physical review and custody, including child processes and all comparison families."),
        cost_row("development_b_calibration", "Account in the separate development schedule before nomination", [],
                 "Freeze null scenarios, power trial counts, independent simulator and method. The 48 core-hour check here is the registered full-band design, not an allocation for unregistered work."),
    ]


def proposal_arithmetic(config, old, projection, subset):
    budget = 3600 * config["physical_gates"]["cpu_core_hours"]
    layers = config["physical_gates"]["layers"]
    rows = []
    for previous in old["projections"]:
        n, r = previous["centers_per_layer"], previous["pairs_per_center"]
        centers, pairs = layers * n, layers * n * r
        hot_batch = min(r, 128)
        applicable_subset = subset.get((n, r))
        subtotal_by_stat = {}
        for stat in ("minimum", "median", "maximum"):
            def cpu(category):
                return float(projection["timings"][category]["cpu_seconds"][stat])
            setup = cpu("factor_or_chart_setup") + cpu("source_projection_cache")
            pair = float(projection["timings"]["draws"][str(hot_batch)]["combined_fast_path"]["cpu_seconds"][stat]) / hot_batch
            known = centers * setup + pairs * pair
            if applicable_subset is not None:
                known += layers * applicable_subset
            subtotal_by_stat[stat] = known
            suffix = {"minimum": "minima", "median": "medians", "maximum": "maxima"}[stat]
            old_total = previous[f"at_measured_synthetic_{suffix}"]["measured_synthetic_component_projection_cpu_core_hours"]
            require(isclose(known / 3600, old_total, rel_tol=1e-14), "Cost subtotal disagrees with archived frontier")

        known = subtotal_by_stat["median"]
        forced_fallback = projection["timings"]["full_reference_or_fallback"]["forced_single_draw"]["cpu_seconds"]["median"]
        fallback = []
        for assumed in config["fallback_rate_sensitivity"]:
            residual = budget - known - pairs * assumed * forced_fallback
            fallback.append(dict(assumed_fallback_fraction=assumed, remaining_cpu_core_hours=residual / 3600,
                                 remaining_cpu_seconds_per_center=residual / centers))
        draft_count = previous["gaussian_13_layer_count_probability_if_independent"]
        limitations = []
        if draft_count < 0.8:
            limitations.append("Insufficient count power even under optimistic conditional G design")
        if known > budget:
            limitations.append("Known synthetic subtotal already exceeds budget in that engineering scenario")
        if applicable_subset is None:
            limitations.append("No matched six-endpoint full-depth bootstrap cost in old archive")
        limitations += ["No candidate physical full-family and setup bounds", "No independent power and error-rate receipts"]
        rows.append(dict(centers_per_layer=n, pairs_per_center=r, centers_all_layers=centers, pairs_all_layers=pairs,
                         synthetic_cost_components_cpu_core_hours={
                             key: val / 3600 for key, val in subtotal_by_stat.items()},
                         measured_bootstrap_six_endpoint_cpu_seconds_per_layer=applicable_subset,
                         full_family_physical_cpu_core_hours_bound=None,
                         remaining_cpu_seconds_per_center_before_other_costs=(budget - known) / centers,
                         expected_count_power_g_only_if_layers_independent=draft_count,
                         fallback_sensitivity_only=fallback, admission_ready=False, reasons=limitations))
    return rows


def build(args):
    config = json_input(args.protocol)
    require(sha(args.protocol) == PROTOCOL_SHA256, "Frozen ledger registration mismatch")
    files = {}
    for name, digest in config["pinned_inputs_sha256"].items():
        path = args.repo / name
        require(sha(path) == digest, f"Changed frozen evidence: {name}")
        if path.suffix == ".json":
            files[name] = json_input(path)
    require(config["authorization"] == "synthetic_full_family_and_read_only_cost_reconciliation",
            "Incompatible ledger authorization")
    family = json_input(args.family)
    require(family["protocol_sha256"] == PROTOCOL_SHA256, "Fixture bound to wrong registration")
    implementation = Path(__file__).with_name("benchmark-tdcii-v195-e-full-tail-family.py")
    require(family["implementation_sha256"] == sha(implementation), "Fixture implementation mismatch")
    parent = files[PLAN]
    validate_family(family, config, parent)
    gates = config["physical_gates"]
    old_needs = files[PLAN]["thresholds"]
    require(gates["cpu_core_hours"] == files[FRONTIER]["budget_cpu_core_hours"] == parent["planning"]["full_band_cpu_core_hours"] == 48
            and gates["minimum_events_per_endpoint"] == old_needs["minimum_events_for_certification"]
            and gates["minimum_contributing_centers"] == old_needs["minimum_centers_with_event"]
            and gates["probability_halfwidth_max"] == old_needs["max_probability_halfwidth"]
            and gates["registered_joint_probability_halfwidth"] == parent["comparison"]["joint_probability_halfwidth"]
            and gates["registered_full_resample_draws_per_layer"] == parent["comparison"]["bootstrap_draws"]
            and gates["minimum_expected_draws_per_adjusted_tail"] == parent["comparison"]["minimum_expected_draws_per_adjusted_tail"],
            "Frozen E budget or physical acceptance criteria changed")
    require(files[SCORE_CHECK]["passed"] and files[SCORE_TIMING]["comparison_passed"]
            and files[SCORE_TIMING]["unchanged_acceptance_limit_nat_per_u"] == gates["fixed_y_step_nat_per_unit_max_difference"],
            "Fixed-y archived control changed")
    require(files[FRONTIER]["formal_sample_size_nominated"] is False and
            files[RESAMPLE]["physical_coverage_or_budget_certified"] is False and
            files[FRONTIER]["projection_receipt_sha256"] == sha(args.repo / PROJECTION) and
            files[FRONTIER]["resampling_receipt_sha256"] == sha(args.repo / RESAMPLE),
            "Historical conclusions or cost binding changed")
    inventory_rows = inventory(files, family)
    subset = {}
    for s in files[RESAMPLE]["scale_runs"]:
        require(s["bootstrap_draws"] == gates["registered_full_resample_draws_per_layer"]
                and s["endpoint_count"] == 6, "Selection must use original measured subtotal scope")
        subset[(s["centers"], s["pairs_per_center"])] = s["cpu_seconds"]
    proposals = proposal_arithmetic(config, files[FRONTIER], files[PROJECTION], subset)
    return dict(schema="tdcii-v195-step065a-e-full-cost-ledger-v1", protocol_sha256=PROTOCOL_SHA256,
                implementation_sha256=sha(Path(__file__)), synthetic_family_receipt_sha256=sha(args.family),
                input_sha256=config["pinned_inputs_sha256"], frozen_gates=gates,
                observed_historical_a010_stage_wall_seconds={stage["stage"]: stage["wall_seconds"] for stage in files[A010]},
                historical_wall_charge_included=False, full_cost_components=inventory_rows,
                sensitivity_proposals=proposals,
                next_admission_prerequisites=[
                    "Signed 06.5a.3/.4 numerical handoff and physical input custody",
                    "Frozen .6 candidate and two seed weights",
                    "Matched-stratum physical timings for every required component and pre-registered audit cost",
                    "Whole-family continuous estimates and independent design calibration",
                ],
                measured_physical_cpu_core_hours_bound=None,
                physical_budget_verified=False, samples_nominated=False, may_open_development_b=False,
                held=config["held"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--family", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args)
    with args.out.open("x") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")


PROTOCOL_SHA256 = "16d27f693b2c5e50e9f09c6831b1ad72f9c0c7cbde7c96da0e3733e8f9417730"

if __name__ == "__main__":
    main()
