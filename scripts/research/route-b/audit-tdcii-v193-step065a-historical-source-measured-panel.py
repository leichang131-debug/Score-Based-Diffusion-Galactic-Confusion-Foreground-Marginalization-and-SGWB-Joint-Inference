#!/usr/bin/env python3
"""Re-evaluate the historical source budget against all physically measured endpoints."""

import argparse
from itertools import product
import json
from pathlib import Path
import runpy

SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
BASE_SCRIPT = SCRIPTS / "audit-tdcii-v193-step065a-historical-source-budget.py"
READ_MEASUREMENT = SCRIPTS / "verify-tdcii-v193-step065a-actual-vs-analytic.py"
DIRECTION_VERIFIER = SCRIPTS / "audit-tdcii-v193-step065a-forward-whitening.py"
BASE_SNAPSHOT = RESULTS / "v193-step065a-forward-coordinate-completion/source/historical-source-budget-audit.json"
CENTERS = ("a-010", "a-012", "a-013", "a-040")
BANKS = ("A", "B")
TARGETS = ("factor_only", "combined")
FAMILIES = ("full", "direction", "diagonal", "mixed")
COORDINATE_FAMILIES = ("full", "diagonal", "mixed")
EXPECTED_BATCHES = 16
EXPECTED_ENDPOINTS = 384
BASE_SHA = "265300aa9abc1deeb0b3055902f5deaba1fcb1a193b064d3ad8ab524aadb2f3d"
SCOPES = ("original_sha256_gate_passed", "formal_52_started", "new_observation_draws",
          "held_out_physical_confirmation_opened", "sealed_streams", "legacy_sampling")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind_numeric(protocol, audit, methods, args, models):
    groups = {}
    endpoints = {}
    for center, bank, target in product(CENTERS, BANKS, TARGETS):
        key = f"{center}-{bank}-{target}"
        available, rows = methods["consider"](args.protocol.parent, args.charts, args.protocol_sha,
                                               protocol, center, bank, target)
        require(available == audit["groups"][key], f"Changed numeric group status for {key}")
        groups[key] = available
        for row in rows:
            name = (center, bank, target, row["model"], row["family"])
            require(name not in endpoints, f"Duplicated numeric endpoint {name}")
            endpoints[name] = row
    declared = {(r["center"], r["bank"], r["target"], r["model"], r["family"]): r for r in audit["endpoints"]}
    require(declared == endpoints and len(declared) == len(audit["endpoints"]) == EXPECTED_ENDPOINTS
            and set(endpoints) == set(product(CENTERS, BANKS, TARGETS, models, FAMILIES)),
            "The independent numeric audit does not re-derive from the supplied artifacts")
    return groups, endpoints


def endpoint(history, represented, numeric, side, target, model, family, passes, methods):
    compare = methods["endpoint_comparison"]
    require(represented["q_lower"] == numeric["q_lower"] and represented["q_lower"] > 0,
            f"Frozen original q changed for {model}/{family}")
    require(numeric["arithmetic_role"] == "measured" and numeric["historical_source_upper_over_q"] is None,
            f"Full-source measurement absent in the numeric audit for {model}/{family}")
    return {"bank": side, "target": target, "model": model, "family": family,
            "current_measured_conditional_numeric_budget_pass": passes,
            "current_independent_numeric_budget_pass": numeric["conditional_numerical_pass"],
            **compare(history, represented, family)}


def compare_group(args, key, center, side, target, models, historical, numeric_measures, numeric_groups,
                  methods, measured_methods):
    base = args.protocol.parent / center / side
    direction = base / "direction/receipt.json"
    direction_receipt = read(direction)
    group = direction_receipt["targets"][target]["direction"]
    require(set(group) == set(models) and all(direction_receipt[k] == args.holds[k] for k in SCOPES),
            f"Wrong direction receipt for {key}")
    rows = [endpoint(historical[model]["direction"], group[model],
                      numeric_measures[(center, side, target, model, "direction")],
                      side, target, model, "direction", group[model]["conditional_numerical_total_pass"], methods)
            for model in models]
    info = {"frozen_direction_receipt_sha256": methods["digest"](direction),
            "coordinate_physical_evaluation": numeric_groups[key]["coordinate_physical_evaluation"]}
    if not info["coordinate_physical_evaluation"]:
        require(args.allow_partial, f"All 16 measured coordinate panels are required, missing {key}")
        return rows, info
    coordinate = base / target
    measurement = measured_methods["audit"](coordinate, args.protocol)
    full = read(coordinate / "actual.json")
    checked_rows = {(r["model"], r["family"]): r for r in measurement["rows"]}
    require(len(checked_rows) == 18 and all(measurement[k] == args.holds[k] for k in SCOPES),
            f"Invalid independently measured coordinate panel {key}")
    for model, family in product(models, COORDINATE_FAMILIES):
        validation = checked_rows[(model, family)]
        represented = full["endpoints"][model][family]
        require(validation["signed_minus_2c"] == represented["signed_minus_2c"]
                and validation["q_lower"] == represented["q_lower"], f"Measured endpoint mismatch for {key}")
        rows.append(endpoint(historical[model][family], represented,
                             numeric_measures[(center, side, target, model, family)],
                             side, target, model, family, validation["measured_conditional_pass"], methods))
    info["coordinate_parent_certificates_sha256"] = measurement["input_sha256"]
    return rows, info


def run(args):
    original = runpy.run_path(str(BASE_SCRIPT))
    numeric_methods = runpy.run_path(str(DIRECTION_VERIFIER))
    measured = runpy.run_path(str(READ_MEASUREMENT))
    digest = original["digest"]
    protocol = read(args.protocol)
    audit = read(args.numeric_audit)
    baseline = read(BASE_SNAPSHOT)
    args.protocol_sha = digest(args.protocol)
    args.holds = {key: baseline[key] for key in SCOPES}
    require(digest(BASE_SNAPSHOT) == BASE_SHA and
            digest(BASE_SCRIPT) == baseline["implementation_sha256"] and
            args.protocol_sha == baseline["whitening_protocol_sha256"] == audit["frozen_protocol_sha256"] and
            protocol["parent_protocol_sha256"] == baseline["triangle_protocol_sha256"] and
            protocol["thresholds"]["source_relative_allocation"] == baseline["historical_source_relative_allocation"] == 4e-11 and
            all(protocol[key] == audit[key] == value for key, value in args.holds.items()) and
            audit["historical_source_forward_error_certified"] is False and
            audit["denominator"] == EXPECTED_ENDPOINTS, "Baseline, thresholds, or independent audit changed")
    models = tuple(protocol["controls"]["hypotheses"])
    numeric_groups, numeric_endpoints = bind_numeric(protocol, audit, numeric_methods, args, models)
    history = {}
    widths = []
    for center in CENTERS:
        manifest_hash = baseline["historical_archive_inventory"]["historical_bank_manifest_sha256"]
        _, tensor, coverage = original["history"](center, manifest_hash)
        previous = baseline["center_details"][center]
        require(coverage == previous["archived_coverage"], f"Historical source bytes changed at {center}")
        history[center] = tensor["candidates"]
        widths.extend(previous["historical_interval_widths"])
    all_rows, refs = {}, {}
    for center, side, target in product(CENTERS, BANKS, TARGETS):
        key = f"{center}-{side}-{target}"
        all_rows[key], refs[key] = compare_group(args, key, center, side, target, models, history[center],
                                                  numeric_endpoints, numeric_groups, original, measured)
    panel = [r for rows in all_rows.values() for r in rows]
    coordinates = sum(item["coordinate_physical_evaluation"] for item in refs.values())
    require(sum(r["family"] == "direction" for r in panel) == 96
            and len(panel) == 96 + coordinates*18 and len(refs) == EXPECTED_BATCHES,
            "Wrong measured full panel or direction denominator")
    require(args.allow_partial or (coordinates == EXPECTED_BATCHES and len(panel) == EXPECTED_ENDPOINTS),
            "Incomplete formal measured panel")
    summary = original["summarize"](panel, widths)
    for family in FAMILIES:
        rows = [r for r in panel if r["family"] == family]
        summary[family]["measured_radius_enclosures_outside_original_numeric_budget"] = sum(
            not r["current_measured_conditional_numeric_budget_pass"] for r in rows)
    return {
        "schema": "tdcii-v193-step065a-measured-panel-historical-source-budget-audit-v1",
        "script_sha256": digest(Path(__file__)),
        "baseline_source_audit_sha256": digest(BASE_SNAPSHOT),
        "baseline_source_audit_implementation_sha256": digest(BASE_SCRIPT),
        "independent_numeric_audit_sha256": digest(args.numeric_audit),
        "independent_numeric_runner_sha256": digest(DIRECTION_VERIFIER),
        "independent_actual_vs_analytic_runner_sha256": digest(READ_MEASUREMENT),
        "whitening_protocol_sha256": args.protocol_sha,
        "measurement_groups_expected": EXPECTED_BATCHES,
        "measurement_groups_completed": coordinates,
        "measured_endpoints_expected": EXPECTED_ENDPOINTS,
        "measured_endpoints_completed": len(panel),
        "all_physical_replays_measured": len(panel) == EXPECTED_ENDPOINTS,
        "historical_source_relative_allocation": baseline["historical_source_relative_allocation"],
        "historical_archive_inventory": baseline["historical_archive_inventory"],
        "historical_and_rebuilt_endpoint_family_summary": summary,
        "per_group_input_receipts_sha256": refs,
        "per_group_source_budget_comparisons": all_rows,
        "interpretation": baseline["interpretation"] + [
            "All source-compatibility remnants use each physical midpoint's own outward arithmetic and whitening radius, including valid radii that exceed the original numerical gate.",
            "An independent adjudication can use a tighter analytic whitening radius. It remains reported separately and is not silently substituted into a measured midpoint's comparison.",
        ],
        "historical_source_forward_error_certified": False,
        "historical_source_budget_violation_proved": False,
        "may_start_formal_52": False,
        **args.holds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("protocol", "charts", "numeric-audit", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Produce a commissioning snapshot only")
    args = parser.parse_args()
    report = run(args)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
