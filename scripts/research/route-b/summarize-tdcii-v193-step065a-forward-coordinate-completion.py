#!/usr/bin/env python3
"""Adjudicate all frozen post-reconstruction endpoints and keep original admission separate."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

SCRIPTS = Path("scripts/research/route-b")
BASE = Path("results/research/route-b/v193-step065a-forward-missing-only")
FROZEN = Path("configs/research/route-b/v193-step065a/forward-coordinate-completion.json")
SOURCE_AUDIT = SCRIPTS / "audit-tdcii-v193-step065a-historical-source-budget.py"
AUDITOR = SCRIPTS / "audit-tdcii-v193-step065a-forward-whitening.py"
MEASURED = SCRIPTS / "verify-tdcii-v193-step065a-actual-vs-analytic.py"
COVARIANCE_SHEET = SCRIPTS / "replay-tdcii-v193-step065a-coordinate-sheet.py"
CELL_AUDITOR = SCRIPTS / "verify-tdcii-v193-step065a-full-coordinate-intervals.py"
MOMENT_AUDITOR = SCRIPTS / "verify-tdcii-v193-step065a-sheet-moment-closure.py"
CENTERS = ("a-010", "a-012", "a-013", "a-040")
HOLD = {"original_sha256_gate_passed": False, "formal_52_started": False, "new_observation_draws": 0,
        "held_out_physical_confirmation_opened": False,
        "sealed_streams": ["development_b","confirmation_a","confirmation_b"],
        "legacy_sampling": {"LC5.9_formal_paused": True,"P6.6.6_original_paused": True}}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open() as stream:
        return json.load(stream)


def flags(obj):
    check(all(obj[k] == value for k, value in HOLD.items()), "Frozen data hold or failure changed")


def scope(plan, baseline):
    keys = tuple(plan["endpoint_id_fields"])
    check(keys == ("center","bank","target","model","family"), "Endpoint IDs changed")
    seen = {tuple(row[k] for k in keys): row for row in baseline["endpoints"]}
    targets = set(map(tuple, plan["missing_families"]))
    check(len(seen) == plan["denominator"] == 384 and len(targets) == plan["baseline_missing"] == 252
          and targets == {key for key, row in seen.items() if row["conditional_numerical_pass"] is None}
          and all(row["conditional_numerical_pass"] is True for key, row in seen.items() if key not in targets),
          "Prior certified or missing endpoints changed")
    return keys, seen, targets


def status(rows, key="conditional_numerical_pass"):
    count = {name: sum(row[key] is val for row in rows)
             for name,val in (("passed",True),("failed",False),("missing",None))}
    check(sum(count.values()) == len(rows), "Non-Boolean endpoint status")
    return count


def records(evidence, limits):
    chart = evidence / "whitening"
    numerical_path = evidence / "independent-audit.json"
    numeric = read(numerical_path)
    flags(numeric)
    protocol_path = chart / "protocol.json"
    protocol_sha = digest(protocol_path)
    prior_sha = limits["parent_whitening_protocol_sha256"]
    check(numeric["frozen_protocol_sha256"] == protocol_sha == prior_sha, "Whitening protocol hash changed")
    primary = runpy.run_path(str(AUDITOR))
    method = runpy.run_path(str(MEASURED))
    protocol = read(protocol_path)
    check(protocol["thresholds"] == limits["thresholds"], "Acceptance budgets changed")
    groups, measures, rows = {}, {}, []
    for center in CENTERS:
        for bank in "AB":
            for target in ("factor_only","combined"):
                key = f"{center}-{bank}-{target}"
                unit = chart / center / bank / target
                groups[key], group_rows = primary["consider"](chart, chart / "charts", protocol_sha, protocol,
                                                               center, bank, target)
                rows.extend(group_rows)
                if not groups[key]["coordinate_physical_evaluation"]:
                    continue
                output = evidence / "measured-vs-analytic" / f"{key}-audit.json"
                recorded = read(output)
                flags(recorded)
                recomputed = method["audit"](unit, protocol_path)
                check(recorded == recomputed, f"Inconsistent independent measurement for {key}")
                measures[key] = {
                    "independent_receipt_sha256": digest(output), "actual_receipt_sha256": digest(unit/"actual.json"),
                    "wall_seconds": recorded["actual_wall_seconds"],
                    "model_endpoint_count": len(recorded["rows"]),
                    "raw_measured_passes": recorded["measured_passes"],
                    "analytic_design_passes": recorded["analytic_design_passes"],
                }
    check(groups == numeric["groups"] and rows == numeric["endpoints"]
          and status(rows) == numeric["statuses"]["conditional_numerical_pass"],
          "Independent recomputation changed full denominator or status")
    return numeric, measures


def all_cells(evidence, protocol, *, require_exact):
    built = {}
    registry = evidence / "sheets"
    for center in CENTERS:
        base = registry / center
        physical = base / "comparison.json"
        exact = base / "exact-chart-comparison.json"
        if not physical.is_file():
            continue
        old = read(physical)
        flags(old)
        check(old["center"] == center and old["threshold"] == protocol["thresholds"]["total_relative"]
              and old["runner_sha256"] == digest(COVARIANCE_SHEET), "Point-comparison scope changed")
        pins = {}
        for side, side_key in (("A","first"),("B","second")):
            folder = base / side
            receipt = folder / "receipt.json"
            row = read(receipt)
            flags(row)
            check(old[f"{side_key}_sha256"] == digest(receipt)
                  and row["registration_sha256"] == digest(folder/"registration.json")
                  and (row["center"],row["bank"],row["target"]) == (center,side,"combined")
                  and row["known_answer"]["passed"] and row["source_count"] == 218547
                  and row["phase_rays"] == 4 and row["coefficient_batches"] == 720,
                  "Wrong full coordinate-sheet lineage")
            pins[side] = digest(receipt)
            closure = folder/"moment-closure.json"
            if require_exact:
                observed = read(closure)
                flags(observed)
                check(observed["sheet_receipt_sha256"] == pins[side]
                      and observed["full_contraction_receipt_sha256"] == digest(
                          evidence/"whitening"/center/side/"combined/actual.json")
                      and observed["implementation_sha256"] == digest(MOMENT_AUDITOR)
                      and observed["recomputed_endpoints"] == observed["passes"] == 12
                      and len(observed["endpoints"]) == 6
                      and observed["diagonal"] == 4740 and observed["strict_mixed"] == 11231430,
                      "Independent explicit and compressed fourth moment closures disagreed")
        counts = old["entries"]
        check((counts["diagonal"]["entries"],counts["strict_mixed"]["entries"]) == (4740,11231430),
              "Coordinate-sheet point denominator changed")
        report = {"sheets_sha256": pins, "point_comparison_sha256": digest(physical), "pointwise": counts}
        closures = {side: digest(base/side/"moment-closure.json") for side in "AB"
                    if (base/side/"moment-closure.json").is_file()}
        if closures:
            report["moment_closure_sha256"] = closures
        if exact.is_file():
            row = read(exact)
            flags(row)
            check(row["center"] == center and not row["replaced_original_point_gate"]
                  and not row["historical_missing_source_error_certified"]
                  and row["program_sha256"] == digest(CELL_AUDITOR)
                  and all(item["receipt_sha256"] == pins[side]
                          and item["actual_sha256"] == digest(evidence/"whitening"/center/side/"combined/actual.json")
                          for side,item in row["sheets"].items()), "Exact-chart endpoint lineage changed")
            for family, denominator in (("diagonal",4740),("strict_mixed",11231430)):
                counts = row["counts"][family]
                check(counts["denominator"] == denominator == sum(counts[k] for k in
                    ("certified_at_or_below","certified_above","unresolved")), "Incomplete exact-chart denominator")
            report.update({"exact_chart_comparison_sha256": digest(exact), "interval_verdict": row["counts"]})
        built[center] = report
    if require_exact:
        check(set(built) == set(CENTERS) and all("interval_verdict" in row for row in built.values()),
              "Incomplete separate coordinate sheets")
    return built


def run(evidence, final=False):
    plan = read(FROZEN)
    prior_path = BASE / "whitening/independent-audit.json"
    prior_history = BASE / "adjudication.json"
    flags(plan)
    prior, old = read(prior_path), read(prior_history)
    flags(prior)
    flags(old)
    check(plan["baseline_whitening_audit_sha256"] == digest(prior_path)
          and plan["baseline_adjudication_sha256"] == digest(prior_history)
          and plan["thresholds"] == {"total_relative":1e-10,"whitening_relative":2e-11,
                                      "source_relative_allocation":4e-11,"arithmetic_relative_allocation":4e-11}
          and all(digest(SCRIPTS/name) == sha for name,sha in plan["implementation_sha256"].items()),
          "Different gate, implementation or immutable baseline")
    keys, seen, missing = scope(plan,prior)
    numeric, measured = records(evidence,plan)
    current = {tuple(row[k] for k in keys): row for row in numeric["endpoints"]}
    check(current.keys() == seen.keys()
          and all(current[key]["conditional_numerical_pass"] is True for key in seen.keys()-missing),
          "Current audit dropped or invalidated earlier passes")
    retired = [current[key] for key in seen if key in missing]
    new_state = status(retired)
    sheet = all_cells(evidence,plan,require_exact=final)
    historical_path = evidence / "source/historical-source-budget-audit.json"
    historical = read(historical_path)
    flags(historical)
    check(historical["implementation_sha256"] == digest(SOURCE_AUDIT)
          and historical["conditional_numeric_audit_sha256"] == digest(prior_path)
          and not historical["may_start_formal_52"], "Independent historical audit scope changed")
    if final:
        check(new_state["missing"] == 0 and len(measured) == 16, "Missing frozen numerical or physical receipts")
    return {
        "schema": "tdcii-v193-step065a-forward-coordinate-completion-adjudication-v1",
        "completion_protocol_sha256": digest(FROZEN), "baseline_132_sha256": digest(prior_path),
        "new_252_status": new_state, "all_384_status": status(numeric["endpoints"]),
        "independent_numeric_receipt_sha256": digest(evidence/"independent-audit.json"),
        "registered_measured_contractions": measured, "explicit_coordinate_sheets": sheet,
        "original_historical_point_status": {key:row["point_gate_passed"] for key,row in old["controls"].items()},
        "original_historical_adjudication_sha256": digest(prior_history),
        "historical_source_budget_audit_sha256": digest(historical_path),
        "historical_source_budget_certified": False,
        "full_absolute_forward_budget_certified": False,
        "may_start_formal_52": False, **HOLD,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    result = json.dumps(run(args.evidence,final=args.final),indent=2,allow_nan=False)+"\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(result)
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
