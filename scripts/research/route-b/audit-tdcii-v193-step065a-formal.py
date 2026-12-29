#!/usr/bin/env python3
"""Independently verify formal 06.5a checkpoint custody and numerical evidence."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import file_digest, sha256
from fractions import Fraction
import json
import math
from pathlib import Path
import re

BASE = Path("results/research/route-b/v193-step065a")
REF = BASE.with_name("v193-step065a-development-reference")
CONFIG = Path("configs/research/route-b/v193-step065a/development-reference.json")
REGISTRY = BASE / "development-a-registry.json"
ARCHIVE = BASE / "development-a"
INVENTORY = REF / "inventory-52-preflight.json"
BASELINE_DECISION = REF / "adjudication.json"
CUSTODY = REF / "bank-custody.json"
SCRIPTS = Path("scripts/research/route-b")
HISTORICAL_REJECTION = BASE.with_name("v193-step065a-numerical-repair") / "input-rejection.json"
THRESHOLDS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
              "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}
HOLDS = {"original_sha256_gate_passed": False, "historical_source_forward_error_certified": False,
         "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}
CENTERS = [f"a-{i:03}" for i in range(52)]
STAGES = ["chart", "contraction", "coordinates"]
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    check(path.is_file() and not path.is_symlink(), f"Missing or indirect file {path}")
    with path.open(encoding="utf-8") as file:
        return json.load(file, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def invalid_constant(token):
    raise ValueError(f"Nonfinite JSON value {token}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, f"Duplicate JSON key {key}")
        result[key] = value
    return result


def digest(path):
    check(path.is_file() and not path.is_symlink(), f"Missing or indirect hash target {path}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def valid_sha(value):
    check(isinstance(value, str) and SHA_PATTERN.fullmatch(value), f"Invalid SHA-256 value: {value!r}")
    return value


def signature(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
                  .encode()).hexdigest()


def check_holds(obj, where, *, optional=()):
    for key, value in HOLDS.items():
        if key in optional and key not in obj:
            continue
        require_fields(obj, {key: value}, where)


def require_fields(obj, wanted, where):
    check(isinstance(obj, dict), f"Expected a JSON object in {where}")
    for key, value in wanted.items():
        check(key in obj and type(obj[key]) is type(value) and obj[key] == value,
              f"{where}: incorrect {key}")


def nonnegative(x, where):
    check(type(x) in {int, float} and math.isfinite(x) and 0 <= x, f"{where}: invalid nonnegative number")
    return float(x)


def inside(root, name):
    parts = name.split("/")
    check(parts and all(NAME.fullmatch(part) and part not in {".", ".."} for part in parts),
          f"Unsafe relative evidence path {name!r}")
    path = root
    check(not path.is_symlink(), f"Indirect evidence root {path}")
    for part in parts:
        path = path / part
        check(not path.is_symlink(), f"Indirect evidence path {path}")
    return path


def scan_files(root):
    """Check all present files. Temporary checkpoint paths are never committed evidence."""
    check(root.is_dir() and not root.is_symlink(), f"Missing or indirect evidence directory {root}")
    names = []
    for entry in sorted(root.rglob("*")):
        name = entry.relative_to(root).as_posix()
        inside(root, name)
        if entry.is_file():
            names.append(name)
        else:
            check(entry.is_dir(), f"Invalid checkpoint filesystem entry {entry}")
    return set(names)


def check_hashes(pins, root=Path("."), *, allowed_missing=()):
    check(isinstance(pins, dict) and pins, "Empty or malformed artifact pin map")
    checked, missing = {}, {}
    for name, sha in sorted(pins.items()):
        path, sha = inside(root, name), valid_sha(sha)
        if not path.exists() and Path(name).suffix in allowed_missing:
            missing[name] = sha
            continue
        check(digest(path) == sha, f"Artifact hash mismatch: {path}")
        checked[name] = sha
    return checked, missing


def verify_registration(path):
    plan, original, inventory, registry = map(read, (path, CONFIG, INVENTORY, REGISTRY))
    identity = {"schema": "tdcii-v193-step065a-formal-executor-plan-v1",
                "baseline_protocol_sha256": digest(CONFIG), "baseline_adjudication_sha256": digest(BASELINE_DECISION),
                "inventory_sha256": digest(INVENTORY), "bank_manifest_sha256": original["bank_manifest_sha256"],
                "thresholds": THRESHOLDS, "centers": CENTERS, "pilot_center": "a-012", "stages": STAGES}
    require_fields(plan, identity, path)
    check_holds(plan, path)
    pins = {"custody_sha256": CUSTODY, "executor_sha256": SCRIPTS / "run-tdcii-v193-step065a-development-executor.py",
            "kernel_sha256": SCRIPTS / "run-tdcii-v193-step065a-formal-center.py"}
    for key, file in pins.items():
        if key in plan:
            check(digest(file) == valid_sha(plan[key]), f"Changed frozen implementation {file}")
    if "independent_auditor_sha256" in plan:
        check(digest(Path(__file__)) == plan["independent_auditor_sha256"], "Changed independent verifier")
    if "pilot_harness_sha256" in plan:
        harness = SCRIPTS / "exercise-tdcii-v193-step065a-formal-resume.py"
        check(digest(harness) == plan["pilot_harness_sha256"], "Changed recovery harness")
    for name, pin in plan.get("pinned_dependencies", {}).items():
        check(digest(inside(Path("."), name)) == valid_sha(pin), f"Changed scientific dependency {name}")
    require_fields(plan, {"production_lanes": [CENTERS[::2], CENTERS[1::2]]}, path)
    require_fields(original, {"formal_52_started": False, "thresholds": THRESHOLDS}, CONFIG)
    check_holds(original, CONFIG)
    custody = read(CUSTODY)
    require_fields(custody, {"bank_manifest_sha256": plan["bank_manifest_sha256"],
                              "primary_and_backup_verified": True, "coefficient_batches": 720,
                              "covariance_bands": 7, "fine_gram_bands": 7}, CUSTODY)
    check(digest(HISTORICAL_REJECTION) == original["pinned_predecessors"][str(HISTORICAL_REJECTION)],
          "Historical SHA-256 rejection evidence changed")
    require_fields(read(BASELINE_DECISION),
                   {"new_control_count": {"passed": 4, "failed": 0, "missing": 0},
                    "new_dev_a_52_numerical_prerequisites_passed": True,
                    "new_dev_a_52_started_this_round": False, "may_start_original_52": False},
                   BASELINE_DECISION)
    require_fields(inventory, {"protocol_sha256": digest(CONFIG),
                               "registry_sha256": digest(REGISTRY), "bank_manifest_sha256": identity["bank_manifest_sha256"],
                               "stage_scope": "development_a_fixed_y", "eligible_unit_inventory_verified": True,
                               "formal_52_started": False, "started_centers": 0}, INVENTORY)
    require_fields(registry, {"stream": "development_a", "registered_centers": 52, "draws_per_center": 16}, REGISTRY)
    all_jobs = inventory["jobs"]
    check(len(all_jobs) == len(registry["centers"]) == 52
          and [row["id"] for row in all_jobs] == CENTERS, "Inventory omits or reorders registered centers")
    check(len({row["theta_sha256"] for row in all_jobs}) == 52, "Duplicate parameter center in inventory")
    jobs = {}
    layers = Counter()
    import numpy as np
    for ordinal, (job, row) in enumerate(zip(all_jobs, registry["centers"], strict=True)):
        center = CENTERS[ordinal]
        receipt_path = ARCHIVE / f"center-{ordinal:03}.json"
        witness_path = receipt_path.with_suffix(".npz")
        receipt = read(receipt_path)
        with np.load(witness_path, allow_pickle=False) as witness:
            data = witness["raw_GP"]
        check(data.shape == (2, 16, 4740) and np.isfinite(data).all(), f"Wrong archived data at {center}")
        raw_sha = sha256(np.ascontiguousarray(data.transpose(0, 2, 1), dtype="<f8")).hexdigest()
        theta_sha = sha256(np.ascontiguousarray(row["theta"], dtype="<f8")).hexdigest()
        require_fields(job, {"id": center, "ordinal": ordinal, "layer": row["layer"], "theta_sha256": theta_sha,
                             "raw_pair_sha256": raw_sha, "archived_receipt_sha256": digest(receipt_path),
                             "archived_witness_sha256": digest(witness_path), "draw_blocks": 2}, INVENTORY)
        require_fields(row, {"id": center, "ordinal": ordinal, "theta_sha256": theta_sha}, REGISTRY)
        require_fields(receipt, {"center": row, "raw_GP_sha256": raw_sha,
                                 "witness_file": witness_path.name, "witness_sha256": job["archived_witness_sha256"]},
                       receipt_path)
        layers[row["layer"]] += 1
        jobs[center] = job
    check(len(layers) == 13 and set(layers.values()) == {4}, "Incorrect formal layer denominators")
    require_fields(inventory["registered_support"], {"centers": 52, "pairs": 832, "layers": dict(layers)}, INVENTORY)
    return plan, jobs, digest(path)


def positive_interval(values, where):
    check(isinstance(values, list) and len(values) == 2, f"Wrong interval in {where}")
    low, high = (Fraction(nonnegative(x, where)) for x in values)
    check(0 < low <= high, f"Nonpositive or reversed interval in {where}")
    return low, high


def finite(x, where):
    check(type(x) in {int, float} and math.isfinite(x), f"Nonfinite evidence in {where}")
    return Fraction(x)


def chart_gate(root, plan, center, job, checkpoint, payload):
    chart = read(root / "chart/chart.json")
    factor = read(root / "factor/receipt.json")
    inverse = read(root / "inverse/receipt.json")
    dominance = read(root / "dominance.json")
    frozen = read(CONFIG)
    archive = read(ARCHIVE / f"center-{job['ordinal']:03}.json")
    chart_sha = digest(root / "chart/chart.json")
    factor_sha = digest(root / "factor/receipt.json")
    require_fields(chart, {"center": center, "dimension": 4740, "model_names": frozen["models"],
                           "theta": archive["center"]["theta"], "bank_manifest_sha256": plan["bank_manifest_sha256"],
                           "fine_gram_sha256": frozen["fine_receipt_sha256"]}, root)
    require_fields(factor, {"center": center, "dimension": 4740, "chart_receipt_sha256": chart_sha}, root)
    require_fields(inverse, {"center": center, "chart_sha256": chart_sha, "factor_sha256": factor_sha,
                             "verified_against_two_limb_triangular_factor": True, "target": "combined"}, root)
    require_fields(dominance, {"center": center, "chart_receipt_sha256": chart_sha, "factor_receipt_sha256": factor_sha,
                              "certified_foreground_upper_ratio_fine": 1.0}, root)
    target = factor["targets"]["combined"]
    relations = {"observed_dimensions": 4740, "observed_band_count": 7,
                 "fine_gram_bundle_sha256": chart["fine_gram_bundle_sha256"],
                 "chart_array_sha256": chart["array_sha256"], "factor_array_sha256": target["outputs"],
                 "inverse_array_sha256": inverse["outputs"], "stationary_sha256": chart["stationary_sha256"],
                 "stationary_positive": dominance["stationary_positive_definite"]["positive_definite"],
                 "factor_upper": target["factor_refinement"][
                     "reference_left_relative_to_exact_factor_error_frobenius_upper"],
                 "inverse_defect_upper": inverse["left_defect_frobenius_upper"]}
    require_fields(payload, relations, root / "science.json")
    pins = checkpoint["artifacts_sha256"]
    for pattern, values in (("chart/{}.npy", relations["chart_array_sha256"]),
                            ("factor/combined/{}", relations["factor_array_sha256"]),
                            ("inverse/{}", relations["inverse_array_sha256"])):
        check(all(pins[pattern.format(key)] == value for key, value in values.items()),
              f"Chart binary enrollment changed at {center}")
    check(len(relations["fine_gram_bundle_sha256"]) == 7, f"Wrong Gram band denominator at {center}")
    if center == plan["pilot_center"]:
        expected = read(REF / "scale-clarification.json")["array_sha256"][center]
        check(all(chart["array_sha256"][key] == value for key, value in expected.items()),
              "Recovery control uses different numerical coordinates")
    return (relations["stationary_positive"] is True and factor["known_answer"]["passed"] is True
            and inverse["known_answer"]["passed"] is True
            and all(nonnegative(relations[key], root) < 1
                    for key in ("factor_upper", "inverse_defect_upper")))


def density_gate(receipt, job):
    where = f"{job['id']} archived D observations"
    require_fields(receipt, {"archived_raw_array_sha256": job["raw_pair_sha256"],
                             "original_nat_budget": .01, "occupied_rows": 32}, where)
    rows = receipt["rows"]
    check(len(rows) == 32 and {(r["law"], r["draw_index"]) for r in rows}
          == {(law, i) for law in ("G", "P") for i in range(16)}, f"Wrong observation denominator at {where}")
    import numpy as np
    with np.load(ARCHIVE / f"center-{job['ordinal']:03}.npz", allow_pickle=False) as archive:
        old = np.asarray(archive["f395-0__dense_logpdf"])
    check(old.shape == (2, 16), f"Wrong fixed D likelihood denominator in {where}")
    gates = []
    for row in rows:
        ref = finite(row["frozen_old_nat"], where)
        law = 0 if row["law"] == "G" else 1
        check(ref == Fraction(float(old[law, row["draw_index"]])), f"Changed frozen D point in {where}")
        a, b = (Fraction(row[key]) for key in ("inverse_nat", "independent_nat"))
        ra, rb = (Fraction(nonnegative(row[key], where))
                  for key in ("inverse_abs_radius_nat", "independent_abs_radius_nat"))
        upper = finite(row["max_old_vs_new_abs_error_upper_nat"], where)
        gap = finite(row["method_point_gap_nat"], where)
        check(max(abs(a-ref)+ra, abs(b-ref)+rb) <= upper and abs(a-b) <= gap,
              f"Inward rounded D likelihood bound in {where}")
        # Producer rounds the sum of the two binary radii outward by eight unit roundoffs.
        unit_pad = math.nextafter((8 * 2.0**-53) / (1 - 8 * 2.0**-53), math.inf)
        padded_radius = math.nextafter(float(ra+rb) / (1 - unit_pad), math.inf)
        require_fields(row, {"method_intervals_overlap": gap <= Fraction(padded_radius)}, where)
        gates.append(upper <= Fraction(.01) and gap <= Fraction(.01) and row["method_intervals_overlap"])
    ball = max(row["max_old_vs_new_abs_error_upper_nat"] for row in rows)
    require_fields(receipt, {"max_old_vs_new_abs_error_upper_nat": ball,
                             "max_method_point_gap_nat": max(row["method_point_gap_nat"] for row in rows),
                             "passed": all(gates)}, where)
    return receipt["known_answer"]["passed"] is True and all(gates), ball


def indexed_rows(data, models, families, where):
    check(set(data) == set(models) and all(set(row) == set(families) for row in data.values()),
          f"Wrong model or family denominator at {where}")
    return [(name, fam, data[name][fam]) for name in models for fam in families]


def limit_gate(bounds, where):
    lim = [THRESHOLDS[k] for k in ("whitening_relative", "arithmetic_relative_allocation", "total_relative")]
    white, arith, total = (Fraction(nonnegative(x, where)) for x in bounds)
    # A few ulps can separate individually outward-rounded components from
    # the separately outward-rounded total for the same exact quantities.
    component_sum = math.nextafter(math.nextafter(float(white+arith), -math.inf), -math.inf)
    check(float(total) >= max(0., component_sum),
          f"Total bound conceals arithmetic or whitening excess at {where}")
    return all(value <= Fraction(upper) for value, upper in zip((white, arith, total), lim, strict=True))


def canonical_science(value):
    volatile = {"wall_seconds", "elapsed_seconds", "runner_sha256", "native", "registration_sha256",
                "chart_sha256", "chart_receipt_sha256", "factor_receipt_sha256", "inverse_receipt_sha256",
                "inputs_sha256"}
    if isinstance(value, dict):
        return {key: canonical_science(item) for key, item in value.items() if key not in volatile}
    if isinstance(value, list):
        return [canonical_science(item) for item in value]
    return value


def contraction_gate(root, center, job, payload):
    models = read(CONFIG)["models"]
    known = read(root / "model-geometry.json")
    d_rows = read(root / "directions.json")
    m_rows = read(root / "models.json")
    fixed_y = read(root / "fixed-y-d.json")
    y_passed, y_max = density_gate(fixed_y, job)
    chart_archive = read(ARCHIVE / f"center-{job['ordinal']:03}.json")["windows"]["f395-0"]["tensor"]["candidates"]
    require_fields(known, {"model_count": 6, "endpoint_count": 24}, root)
    geometry = {}
    for name, fam, row in indexed_rows(known["rows"], models, ["full", "direction", "diagonal", "mixed"], root):
        q = nonnegative(row["q_lower"], root)
        old = nonnegative(row["old_q"], root)
        low, high = positive_interval([row["low"], row["high"]], root)
        check(q > 0 and q <= high and old == chart_archive[name][fam]["model_norm_squared"],
              f"Wrong model positive denominator at {center}/{name}/{fam}")
        width = Fraction(nonnegative(row["interval_width_over_q"], root))
        gap = Fraction(nonnegative(row["old_gap_over_q"], root))
        denominator = min(Fraction(q), low)
        check(width >= (high - low) / denominator and gap >= max(high - old, old - low) / denominator,
              f"Inward model positive norm enclosure at {center}/{name}/{fam}")
        passed = max(width, gap) <= Fraction(THRESHOLDS["total_relative"])
        require_fields(row, {"passed": passed}, root)
        geometry[name, fam] = (q, passed)
    require_fields(d_rows, {"source_count": 218547, "coefficient_batches": 720, "phase_rays": 4,
                             "probes": 24, "center": center}, root)
    proof = d_rows["targets"]["combined"]
    per_projection = proof["per_projection"]
    for key in ("midpoint", "arithmetic_radius", "input_map_radius"):
        check(len(per_projection[key]) == 24, f"Direction coverage changed at {center}/{key}")
        for value in per_projection[key]:
            nonnegative(value, root)
    check(set(proof["direction"]) == set(models), f"Wrong directional model roster at {center}")
    decisions = []
    for name in models:
        row = proof["direction"][name]
        check(row["q_lower"] == geometry[name, "direction"][0], "Directional reference q changed")
        finite(row["repaired_minus2cross_midpoint"], root)
        decisions.append(limit_gate([row["whitening_upper_over_q"], row["arithmetic_upper_over_q"],
                                     row["conditional_numerical_upper_over_q"]], root)
                         and row["zero_increment_verified"] is True)
    require_fields(m_rows["replay"], {"sources": 218547, "batches": 720, "four_phase_rays": 4}, root)
    model_decisions = []
    for name, fam, row in indexed_rows(m_rows["rows"], models, ["full", "diagonal", "mixed"], root):
        q = geometry[name, fam][0]
        check(row["q_lower"] == q, "Contraction reference q changed")
        finite(row["minus_2c"], root)
        check(Fraction(nonnegative(row["arithmetic_relative_upper"], root))
              >= Fraction(nonnegative(row["arithmetic_absolute"], root)) / Fraction(q),
              "Inward rounded contraction arithmetic bound")
        passed = limit_gate([row["white_relative_upper"], row["arithmetic_relative_upper"],
                             row["total_relative_upper"]], root)
        require_fields(row, {"passed": passed}, root)
        model_decisions.append(passed)
    require_fields(payload, {"model_geometry": known, "fixed_y": canonical_science(fixed_y),
                             "directions": canonical_science(proof), "models": canonical_science(m_rows)}, root)
    require_fields(known, {"passed": all(v[1] for v in geometry.values())}, root)
    require_fields(d_rows, {"all_directional_numerical_passed": all(decisions)}, root)
    require_fields(m_rows, {"passed": all(model_decisions)}, root)
    passed = y_passed and known["known_answer"]["passed"] is True and known["passed"] and all(decisions) and all(model_decisions)
    return passed, {"fixed_y_upper_nat": y_max, "directional_endpoints_passed": sum(decisions),
                    "model_contractions_passed": sum(model_decisions), "model_positive_norms_passed":
                    sum(v[1] for v in geometry.values())}


def coordinates_gate(root, center, job, payload):
    data = read(root / "coordinates.json")
    where = f"{center} coordinate enclosure"
    require_fields(data, {"center": center, "thresholds": THRESHOLDS, "source_count": 218547,
                          "coefficient_batches": 720, "phase_rays": 4}, where)
    counts = data["counts"]
    check(set(counts) == {"diagonal", "strict_mixed"}, f"Wrong coordinate families at {where}")
    numbers = {}
    for family, denominator in (("diagonal", 4740), ("strict_mixed", 11231430)):
        group = counts[family]
        require_fields(group, {"checked": denominator}, where)
        compare = next((name for name in ("independent_point", "archive_point") if name+"_qualified" in group), None)
        check(compare is not None, f"Missing independent point at {where}")
        checks = (("arithmetic", 4e-11), ("white", 2e-11), ("total", 1e-10), (compare, 1e-10))
        completions = []
        for metric, limit in checks:
            n = group[metric+"_qualified"]
            check(type(n) is int and 0 <= n <= denominator, f"Wrong count for {metric} at {where}")
            worst = group[metric+"_max"]
            qualifies = worst is not None and nonnegative(worst, where) <= limit
            check(qualifies == (n == denominator), f"Summary count conflicts with {metric} maximum at {where}")
            completions.append(n)
        overlap = group["joint_passed"]
        check(type(overlap) is int and max(0, sum(completions) - 3*denominator) <= overlap <= min(completions),
              f"Wrong coordinate joint count at {where}")
        numbers[family] = overlap
    all_cells = numbers == {"diagonal": 4740, "strict_mixed": 11231430}
    cell_key = "cells_passed" if "cells_passed" in data else "cell_passed"
    require_fields(data, {cell_key: all_cells}, where)
    trace = data["all_source_double_trace"]
    left, right = (positive_interval(trace[f"positive_minus_fourth_double_trace_{stage}_interval"], where)
                   for stage in ("direct", "coordinates"))
    maximum = Fraction(nonnegative(trace["certified_relative_cross_enclosure"], where))
    worst = max(left[1]-right[0], right[1]-left[0]) / max(left[0], right[0])
    check(maximum >= worst, f"Inward rounded double-trace bound at {where}")
    trace_passed = max(left[0], right[0]) <= min(left[1], right[1]) and maximum <= Fraction(1e-10)
    require_fields(trace, {"passed": trace_passed}, where)
    if not payload:
        return all_cells and trace_passed, {"qualified_coordinates": numbers, "double_trace_upper": float(maximum)}
    require_fields(data, {"distinct_directions": 24, "model_count": 6}, where)
    require_fields(payload, {key: value for key, value in data.items() if key not in {"wall_seconds", "native"}},
                   where)
    prior = read(root.parent / "contraction/science.json")
    chart = read(root.parent / "chart/chart/chart.json")
    require_fields(data, {"combined_covariance_sha256": chart["array_sha256"]["combined"]}, where)
    if data["reference_sheet_sha256"] is not None:
        check(data["reference_sheet_sha256"] == read(CONFIG)["reference_sheet_receipts_sha256"][center],
              "Archived control sheet was changed during formal replay")
    models = read(CONFIG)["models"]
    rows = indexed_rows(data["model_rows"], models, ["full", "direction", "diagonal", "mixed"], where)
    model_gates, independent_gates = [], []
    for name, family, row in rows:
        geometry = prior["model_geometry"]["rows"][name][family]
        if family == "direction":
            source = prior["directions"]["direction"][name]
            raw = (source["repaired_minus2cross_midpoint"], source["whitening_upper_over_q"],
                   source["arithmetic_upper_over_q"], source["zero_increment_verified"])
        else:
            source = prior["models"]["rows"][name][family]
            raw = (source["minus_2c"], source["white_relative_upper"], source["arithmetic_relative_upper"], source["passed"])
        require_fields(row, dict(zip(("minus_2c", "white_relative_upper", "arithmetic_relative_upper"), raw[:3],
                                     strict=True)), where)
        require_fields(row, {"q_lower": geometry["q_lower"]}, where)
        q = Fraction(nonnegative(row["q_lower"], where))
        point = finite(row["minus_2c"], where)
        white = Fraction(nonnegative(row["white_relative_upper"], where))
        arith = Fraction(nonnegative(row["arithmetic_relative_upper"], where))
        total = Fraction(nonnegative(row["total_relative_upper"], where))
        radius = (white + arith) * q
        check(q > 0 and total >= white + arith, f"Inward endpoint radius in {where}")
        qlo, qhi = map(Fraction, (geometry["low"], geometry["high"]))
        lo, hi = [finite(x, where) for x in row["signed_loss"]["interval"]]
        check(lo <= qlo + point - radius <= qhi + point + radius <= hi
              and Fraction(nonnegative(row["signed_loss"]["positive_scale_upper"], where)) >= qhi + abs(point) + radius,
              f"Inward signed model loss interval in {where}")
        require_fields(row["signed_loss"], {"sign": "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"},
                       where)
        alternate = row["independent_cell_reduction"]
        if family in {"diagonal", "mixed"}:
            left, right = [finite(x, where) for x in alternate["physical_cross_interval"]]
            check(left <= right < 0, f"Independent all-cell contraction sign or enclosure wrong in {where}")
            gap = Fraction(nonnegative(alternate["difference_upper_over_q"], where))
            calculated = max(abs(point-left), abs(point-right)) / q
            rounded_budget = Fraction(math.nextafter(float(total)*float(q), math.inf))
            overlap = max(point-rounded_budget, left) <= min(point+rounded_budget, right)
            check(gap >= Fraction(math.nextafter(float(calculated), -math.inf)), f"Inward cross-certificate in {where}")
            passed = overlap and gap <= Fraction(1e-10)
            require_fields(alternate, {"intervals_overlap": overlap, "passed": passed}, where)
            independent_gates.append(passed)
        else:
            check(alternate is None, f"Unexpected independent cell designation in {where}")
            passed = True
        gate = passed and raw[3] is True and geometry["passed"] and limit_gate(
            [float(white), float(arith), float(total)], where)
        require_fields(row, {"passed": gate}, where)
        model_gates.append(gate)
    require_fields(data, {"model_rows_passed": sum(model_gates)}, where)
    check(len(independent_gates) == 12, f"Independent cross-reference denominator changed in {where}")
    answer = data["known_answer"]
    check(answer["passed"] is True and answer["alternate_harmonic"]["passed"] is True,
          f"Rational harmonic known answer failed in {where}")
    summary = {"qualified_coordinates": numbers, "double_trace_upper": float(maximum),
               "model_endpoints_passed": sum(model_gates), "independent_model_cross_passed": sum(independent_gates)}
    return prior["passed"] and all_cells and trace_passed and all(model_gates), summary


def audit_stage_science(stage, directory, plan, plan_sha, center, job, checkpoint):
    path = directory / "science.json"
    payload = read(path)
    require_fields(payload, {"center": center, "bank": "A", "stage": stage,
                             "formal_plan_sha256": plan_sha, "parent_protocol_sha256": plan["baseline_protocol_sha256"],
                             "source_bank_sha256": plan["bank_manifest_sha256"], "inventory_sha256": plan["inventory_sha256"],
                             "thresholds": THRESHOLDS, "new_observation_draws": 0}, path)
    if stage == "chart":
        passed = chart_gate(directory, plan, center, job, checkpoint, payload)
        summary = {"dimension": 4740, "bands": 7}
    elif stage == "contraction":
        passed, summary = contraction_gate(directory, center, job, payload)
    else:
        passed, summary = coordinates_gate(directory, center, job, payload)
    require_fields(payload, {"passed": passed}, path)
    return payload, summary


def read_stage(root, plan, plan_sha, center, stage, prior, job, *, allow_compact):
    directory = inside(root, f"{center}/{stage}")
    path = inside(directory, "checkpoint.json")
    record = read(path)
    require_fields(record, {"schema": "tdcii-v193-step065a-formal-stage-v1",
                            "executor_plan_sha256": plan_sha, "center": center, "stage": stage,
                            "prior_checkpoint_sha256": prior, "bank_manifest_sha256": plan["bank_manifest_sha256"],
                            "theta_sha256": job["theta_sha256"], "raw_pair_sha256": job["raw_pair_sha256"]},
                   path)
    check_holds(record, path)
    pins = record["artifacts_sha256"]
    check("checkpoint.json" not in pins, f"Checkpoint cannot pin itself: {path}")
    verified, missing = check_hashes(pins, directory, allowed_missing=(".npy", ".npz", ".dylib", ".so") if allow_compact else ())
    check(scan_files(directory) == set(verified) | {"checkpoint.json"}, f"Unpinned files in artifact set: {directory}")
    intent = read(directory / "intent.json")
    require_fields(intent, {k: v for k, v in record.items() if k != "artifacts_sha256"}, path)
    return path, record, verified, missing


def verify_payload_manifest(receipt, receipt_path, plan, plan_sha, center, job):
    require_fields(receipt, {"schema": "tdcii-v193-step065a-formal-center-v1",
                             "executor_plan_sha256": plan_sha, "center": center,
                             "bank_manifest_sha256": plan["bank_manifest_sha256"], "thresholds": THRESHOLDS,
                             "theta_sha256": job["theta_sha256"], "raw_pair_sha256": job["raw_pair_sha256"]},
                   receipt_path)
    check_holds(receipt, receipt_path)
    valid_sha(receipt["scientific_payload_sha256"])
    check(type(receipt["passed"]) is bool, f"No boolean numeric disposition in {receipt_path}")


def read_center(root, plan, plan_sha, center, job, *, allow_compact=False, allow_prefix=False):
    directory = inside(root, center)
    completed, validated, checkpoint_sha256, scientific_payload, numeric = [], {}, {}, {}, {}
    present = set()
    for entry in directory.iterdir():
        check(not entry.is_symlink(), f"Indirect center artifact {entry}")
        if entry.name.startswith(".preparing-"):
            check(allow_prefix and entry.is_dir(), f"Uncommitted checkpoint preparation {entry}")
            continue
        if entry.name.startswith((".abandoned-", ".chart-attempt-", ".contraction-attempt-", ".coordinates-attempt-")):
            check(entry.is_dir() and (entry / "intent.json").is_file(),
                  f"Unenrolled unfinished attempt {entry}")
            continue
        present.add(entry.name)
    check(present <= set(plan["stages"]) | {"receipt.json"}, f"Unknown paths in committed center {directory}")
    prior, bytes_checked, unchecked = None, 0, {}
    for stage in plan["stages"]:
        if stage not in present:
            check(allow_prefix, f"Missing stage {center}/{stage}")
            break
        path, checkpoint, artifacts, missing = read_stage(root, plan, plan_sha, center, stage, prior, job,
                                                          allow_compact=allow_compact)
        prior = digest(path)
        checkpoint_sha256[stage] = prior
        completed.append(stage)
        validated[stage] = [checkpoint, artifacts]
        scientific_payload[stage], numeric[stage] = audit_stage_science(
            stage, path.parent, plan, plan_sha, center, job, checkpoint)
        bytes_checked += len(artifacts)
        unchecked.update({f"{stage}/{name}": sha for name, sha in missing.items()})
    check(present - {"receipt.json"} == set(completed), f"Gap in stage chain at {center}")
    path = inside(directory, "receipt.json")
    summary, passed = None, None
    if path.exists():
        check(len(completed) == len(plan["stages"]), f"Premature complete receipt {path}")
        summary = read(path)
        verify_payload_manifest(summary, path, plan, plan_sha, center, job)
        passed = all(payload["passed"] for payload in scientific_payload.values())
        require_fields(summary, {"stage_checkpoint_sha256": checkpoint_sha256, "passed": passed,
                                 "scientific_payload_sha256": signature(scientific_payload)}, path)
    else:
        check(allow_prefix, f"Missing final receipt at {center}")
    return {"center": center, "job": job, "completed": completed, "stage_checkpoint_sha256": checkpoint_sha256,
            "receipt": summary, "receipt_sha256": digest(path) if summary is not None else None,
            "validated_artifact_count": bytes_checked, "scientific_passed": passed, "numeric": numeric,
            "compact_artifacts_without_local_bytes": unchecked, "validated_stages": validated}


def timing_rows(path):
    check(path.is_file() and not path.is_symlink(), f"Missing timing evidence {path}")
    with path.open() as stream:
        return [json.loads(row, object_pairs_hook=unique_object, parse_constant=invalid_constant)
                for row in stream]


def audit_timings(path, centers, *, allow_partial=False):
    groups = {center: {stage: [] for stage in STAGES} for center in centers}
    rows = timing_rows(path) if path.exists() else []
    previous = None
    for row in rows:
        stamp = datetime.fromisoformat(row["utc"])
        check(stamp.tzinfo is not None and (previous is None or stamp >= previous),
              "Unordered or unzoned checkpoint timestamp")
        previous = stamp
        center, stage, action = (row[key] for key in ("center", "stage", "action"))
        check(center in groups and stage in STAGES
              and action in {"computed", "reused", "interrupted", "recovered_partial"},
              "Unexpected center, stage or action in timing journal")
        nonnegative(row["wall_seconds"], "timing journal")
        if action in {"computed", "reused"}:
            valid_sha(row["checkpoint_sha256"])
        groups[center][stage].append(row)
    totals = {}
    for center, result in centers.items():
        computed, reused, interrupted = 0., 0., 0.
        for stage, events in groups[center].items():
            published = [r for r in events if r["action"] in {"computed", "reused"}]
            wanted = result["stage_checkpoint_sha256"].get(stage)
            check(all(r["checkpoint_sha256"] == wanted for r in published)
                  and sum(r["action"] == "computed" for r in published) <= 1,
                  f"Timing journal authenticates a different checkpoint at {center}/{stage}")
            check(bool(published) == bool(wanted) or (allow_partial and not published),
                  f"Checkpoint and timing journal disagree at {center}/{stage}")
            for row in events:
                seconds = row["wall_seconds"]
                if row["action"] == "computed":
                    computed += seconds
                elif row["action"] == "reused":
                    reused += seconds
                elif row["action"] == "interrupted":
                    interrupted += seconds
        totals[center] = {"compute_wall_seconds": computed, "reuse_validation_wall_seconds": reused,
                          "interrupted_wall_seconds": interrupted}
    return totals, groups


def verify_run_registration(root, plan, plan_sha, mode, centers):
    path = root / "run-registration.json"
    reg = read(path)
    require_fields(reg, {"executor_plan_sha256": plan_sha, "mode": mode,
                         "bank_manifest_sha256": plan["bank_manifest_sha256"], "centers": centers}, path)
    check_holds(reg, path)
    return reg


def audit_invocations(root, mode, *, allow_incomplete=False):
    rows = timing_rows(root / "invocations.jsonl")
    histories, ongoing, durations = [], None, []
    for row in rows:
        require_fields(row, {"mode": mode}, root)
        pid = row["pid"]
        check(type(pid) is int and pid > 0, f"Invalid invocation identity at {root}")
        if row["event"] == "start":
            if ongoing is not None:
                check(allow_incomplete, f"Unpaired invocation in {root}")
            ongoing = pid
        else:
            check(row["event"] == "exit" and ongoing == pid, f"Wrong invocation exit in {root}")
            durations.append(nonnegative(row["wall_seconds"], root))
            ongoing = None
        histories.append((row["event"], pid))
    check(ongoing is None or allow_incomplete, f"Unterminated invocation in {root}")
    return histories, durations


def verify_pilot(root, plan, plan_sha, jobs, *, allow_compact):
    decision_path = root / "resume-test.json"
    decision = read(decision_path)
    center = plan["pilot_center"]
    require_fields(decision, {"schema": "tdcii-v193-step065a-formal-resume-test-v1",
                              "executor_plan_sha256": plan_sha, "center": center,
                              "passed": True, "completed_prefix_reused": True,
                              "continuous_resumed_science_equal": True}, decision_path)
    check_holds(decision, decision_path)
    log_path = root / "interruption.json"
    check(decision["termination_log_sha256"] == digest(log_path), "Termination log does not match recovery receipt")
    log = read(log_path)
    interruption = decision["interruption"]
    require_fields(interruption, {"signal": 15, "returncode": -15}, decision_path)
    require_fields(log, {"signal": 15, "returncode": -15}, log_path)
    check(interruption == log, "Recovery receipt differs from actual termination record")
    prefix = interruption["completed_before_signal"]
    check(prefix == STAGES[:len(prefix)] and 0 < len(prefix) < len(STAGES),
          "Experiment did not interrupt a real run after a checkpoint")
    require_fields(log, {"stage": plan["interruption_stage"], "marker": plan["interruption_worker_artifact"]}, log_path)
    check(type(log["pid"]) is int and log["pid"] > 0 and nonnegative(log["seconds_to_interrupt"], log_path) > 0,
          "Missing actual pilot process identity or timeout")
    stage = STAGES[len(prefix)]
    name = log["partial_attempt_name"]
    check(re.fullmatch(rf"\.{stage}-attempt-[a-zA-Z0-9_-]+", name), "Invalid interrupted stage attempt name")
    abandoned = root / "resumed" / center / f".abandoned-{name[1:]}"
    marker = inside(abandoned, log["marker"])
    check(digest(marker) == valid_sha(log["marker_sha256"]), "Interrupted worker marker changed after restart")
    marker_values = read(marker)
    require_fields(marker_values, {"center": center, "verified_batches": 1}, marker)
    check(type(marker_values["verified_source_rows"]) is int and 0 < marker_values["verified_source_rows"] <= 218547,
          "Interrupted worker never recorded a genuine source batch")
    archived_intent = read(abandoned / "intent.json")
    require_fields(archived_intent, {"executor_plan_sha256": plan_sha, "center": center,
                  "stage": stage, "prior_checkpoint_sha256": log["prefix_checkpoint_sha256"][prefix[-1]]}, abandoned)
    prefix_hashes = log["prefix_checkpoint_sha256"]
    check(isinstance(prefix_hashes, dict) and set(prefix_hashes) == set(prefix),
          "Pre-signal checkpoint pin map has the wrong denominator")
    check(all(valid_sha(pin) for pin in prefix_hashes.values()), "Invalid pre-signal checkpoint pin")
    results = {}
    histories = {}
    omissions = 0
    for name in ("continuous", "resumed"):
        directory = root / name
        reg = verify_run_registration(directory, plan, plan_sha, "pilot", [center])
        require_fields(reg, {"resume_evidence_sha256": None}, directory)
        part = read_center(directory, plan, plan_sha, center, jobs[center], allow_compact=allow_compact)
        wall, history = audit_timings(directory / "timings.jsonl", {center: part})
        histories[name] = {stage: [item["action"] for item in rows] for stage, rows in history[center].items()}
        check(part["scientific_passed"] is True, f"Recomputed pilot numerical gate failed in {name}")
        invocations, durations = audit_invocations(directory, "pilot")
        if name == "continuous":
            check(len(invocations) == 2, "Continuous pilot was launched more than once")
        else:
            check(len(invocations) == 4 and invocations[:2] == [("start", log["pid"]), ("exit", log["pid"])]
                  and invocations[2][1] != log["pid"], "Authenticated signal PID did not precede restart")
        run_files = {"run_registration_sha256": "run-registration.json", "timings_sha256": "timings.jsonl",
                     "invocations_sha256": "invocations.jsonl", "worker_log_sha256": "worker.log"}
        require_fields(decision["runs"][name], {"receipt_sha256": part["receipt_sha256"],
                                               "stage_checkpoint_sha256": part["stage_checkpoint_sha256"],
                                               "final_scientific_payload_sha256":
                                                   part["receipt"]["scientific_payload_sha256"],
                                               **{k: digest(directory/v) for k, v in run_files.items()}},
                       decision_path)
        results[name] = part
        omissions += len(part["compact_artifacts_without_local_bytes"])
        results[name]["timing"] = {**wall[center], "invocation_wall_seconds": durations}
    for stage in STAGES:
        comparison = [root / name / center / stage / "science.json" for name in ("continuous", "resumed")]
        check(digest(comparison[0]) == digest(comparison[1]), f"Scientific artifact bytes differ at {stage}")
        check(histories["continuous"][stage] == ["computed"], f"Continuous control was not continuous at {stage}")
        replay = histories["resumed"][stage]
        if stage in prefix:
            check(replay == ["computed", "reused"] and results["resumed"]["stage_checkpoint_sha256"][stage]
                  == prefix_hashes[stage], f"Pre-signal checkpoint recomputed or changed at {stage}")
        elif stage == STAGES[len(prefix)]:
            check(replay == ["interrupted", "recovered_partial", "computed"],
                  f"Missing interrupted-in-flight stage evidence at {stage}")
        else:
            check(replay == ["computed"], f"Unexpected post-recovery events at {stage}")
    science_sha = results["continuous"]["receipt"]["scientific_payload_sha256"]
    check(science_sha == results["resumed"]["receipt"]["scientific_payload_sha256"]
          == decision["final_scientific_payload_sha256"], "Recovered science differs from uninterrupted result")
    return {"passed": True, "center": center, "receipt_sha256": digest(decision_path),
            "termination_log_sha256": digest(log_path), "interrupted_after": prefix,
            "prefix_byte_identical": True, "science_sha256": science_sha,
            "compact_artifacts_without_local_bytes": omissions,
            "runs": {name: {"receipt_sha256": row["receipt_sha256"], **row["timing"]} for name, row in results.items()}}


def verify_production(root, plan, plan_sha, jobs, *, allow_compact, allow_partial, pilot_receipt_sha):
    if (root / "run-registration.json").is_file():
        lanes = [(root, CENTERS)]
    else:
        lanes = [(root / f"worker-{i}", centers) for i, centers in enumerate(plan["production_lanes"])]
        check({d.name for d in root.iterdir() if d.is_dir()} <= {lane.name for lane, _ in lanes},
              "Unexpected lane in formal production root")
    results, invocation_summary = [], []
    for lane, frozen in lanes:
        if not lane.exists() and allow_partial:
            continue
        reg = verify_run_registration(lane, plan, plan_sha, "production", frozen)
        require_fields(reg, {"resume_evidence_sha256": pilot_receipt_sha}, lane)
        dirs = {entry.name for entry in lane.iterdir() if entry.is_dir()}
        check(dirs <= set(frozen), f"Unregistered centers present: {sorted(dirs - set(frozen))}")
        records = {center: read_center(lane, plan, plan_sha, center, jobs[center], allow_compact=allow_compact,
                                       allow_prefix=allow_partial)
                   for center in frozen if center in dirs}
        check(len(records) == len(frozen) or allow_partial, f"Missing formal centers in {lane}")
        wall, _ = audit_timings(lane / "timings.jsonl", records, allow_partial=allow_partial)
        _, invocation_walls = audit_invocations(lane, "production", allow_incomplete=allow_partial)
        invocation_summary.append({"worker": lane.name, "recorded_invocation_wall_seconds": invocation_walls})
        for center, record in records.items():
            results.append({"center": center, "layer": record["job"]["layer"], "completed_stages": record["completed"],
                            "receipt_sha256": record["receipt_sha256"], "passed": record.get("scientific_passed"),
                            "numeric": record.get("numeric"), "verified_artifacts": record["validated_artifact_count"],
                            "unavailable_compact_artifacts": len(record["compact_artifacts_without_local_bytes"]),
                            **wall[center]})
    counts = {name: sum(row["passed"] is value for row in results)
              for name, value in (("passed", True), ("failed", False), ("in_progress", None))}
    counts["not_started"] = len(CENTERS) - len(results)
    computed = sum(row["compute_wall_seconds"] for row in results)
    reused = sum(row["reuse_validation_wall_seconds"] for row in results)
    interrupted = sum(row["interrupted_wall_seconds"] for row in results)
    return {"passed": counts["passed"] == len(CENTERS), "expected_centers": len(CENTERS), "counts": counts,
            "summed_worker_seconds": {"compute": computed, "reuse_validation": reused, "interrupted": interrupted},
            "invocations": invocation_summary,
            "expected_draw_pairs": 832, "new_random_draws": 0, "rows": sorted(results, key=lambda row: row["center"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-compact", action="store_true",
                        help="Permit absent binary arrays and native libraries; report omitted artifacts.")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Report incomplete production without issuing a pass.")
    parser.add_argument("--issue-admission", type=Path,
                        help="Issue a verified pilot receipt at the frozen production admission path.")
    args = parser.parse_args()
    plan, jobs, plan_sha = verify_registration(args.registration)
    pilot = (None if args.pilot is None else verify_pilot(args.pilot, plan, plan_sha, jobs,
                                                        allow_compact=args.allow_compact))
    check(args.results is None or pilot is not None, "Production audit requires recovery audit artifacts")
    centers = ({"verified": len(jobs), "total_records": len(CENTERS)}
               if args.results is None else verify_production(
                   args.results, plan, plan_sha, jobs, allow_compact=args.allow_compact,
                   allow_partial=args.allow_incomplete, pilot_receipt_sha=pilot["receipt_sha256"]))
    report = {"schema": "tdcii-v193-step065a-formal-independent-audit-v1",
              "registration_sha256": plan_sha, "centers": centers, "resume_test": pilot,
              "implementation_sha256": digest(Path(__file__)), **HOLDS}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.issue_admission is not None:
        check(pilot is not None and pilot["passed"] and not args.allow_compact and args.results is None,
              "Admission can only be issued from a complete local recovery proof")
        check(args.issue_admission.resolve() == Path(plan["admission_receipt"]).resolve(),
              "Admission output does not match frozen registration")
        with args.issue_admission.open("xb") as stream:
            stream.write((args.pilot / "resume-test.json").read_bytes())


if __name__ == "__main__":
    main()
