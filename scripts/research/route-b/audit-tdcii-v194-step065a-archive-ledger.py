#!/usr/bin/env python3
"""Rebuild the original 06.5a ledger from frozen receipts without changing a gate."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import file_digest, sha256
import json
from math import inf, isfinite, nextafter
from pathlib import Path, PurePosixPath
import tarfile

BASE = Path("results/research/route-b/v193-step065a-development-reference")
CONFIG = Path("configs/research/route-b/v193-step065a")
SNAPSHOT = BASE.with_name("v193-step065a-formal-execution") / "a800-handoff/20261230-morning-evidence"
ARCHIVE = SNAPSHOT / "snapshot-20261230-morning.tar.gz"
DEFAULT_PROTOCOL = CONFIG.with_name("v194-step065a-joint-whitening") / "protocol.json"
DIMENSIONS = {"diagonal": 4740, "strict_mixed": 11231430}
FAMILIES = {"direction", "diagonal", "mixed", "full"}
THRESHOLDS = dict(whitening_relative=2e-11, total_relative=1e-10,
                  source_relative_allocation=4e-11, arithmetic_relative_allocation=4e-11)
HOLDS = dict(original_sha256_gate_passed=False, held_out_physical_confirmation_opened=False,
             new_observation_draws=0, sealed_streams=["development_b", "confirmation_a", "confirmation_b"],
             legacy_sampling={"LC5.9_formal_paused": True, "P6.6.6_original_paused": True})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def confirm(record, expected, where):
    require(all(k in record and type(record[k]) is type(v) and record[k] == v
                for k, v in expected.items()), f"{where}: identity or disposition mismatch")


def digest(data):
    return sha256(data).hexdigest()


def filehash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def exact(x):
    require(type(x) in (int, float, str), "Malformed arithmetic witness")
    require(not isinstance(x, float) or isfinite(x), "Non-finite arithmetic witness")
    return Fraction(x)


def sign(lo, hi):
    return "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"


def load_archive():
    """Read compact evidence without unpacking into a working directory."""
    payload = {}
    with tarfile.open(ARCHIVE, "r:gz") as member_source:
        for member in member_source:
            name = PurePosixPath(member.name)
            require(not name.is_absolute() and ".." not in name.parts and name.parts[0] == ARCHIVE.name[:-7],
                    f"Invalid artifact path {member.name}")
            if member.isdir():
                continue
            relative = str(PurePosixPath(*name.parts[1:]))
            require(member.isfile() and relative not in payload, f"Invalid or repeated artifact {relative}")
            with member_source.extractfile(member) as stream:
                payload[relative] = stream.read()
    origin_file = "origin-independent-audit.json"
    origin_bytes = payload.pop(origin_file)
    require(origin_bytes == (SNAPSHOT / origin_file).read_bytes(), "Origin report and tar differ")
    origin = json.loads(origin_bytes)
    require({k: digest(v) for k, v in payload.items()} == origin["filename_sha256"],
            "Missing, extra or changed compact evidence bytes")
    return payload, origin


def numerical_gate(white, arithmetic, total):
    return (0 <= white <= exact(THRESHOLDS["whitening_relative"])
            and 0 <= arithmetic <= exact(THRESHOLDS["arithmetic_relative_allocation"])
            and 0 <= total <= exact(THRESHOLDS["total_relative"]))


def validate_fixed_y(receipt):
    rows = receipt["rows"]
    require(len(rows) == 32 and {(r["law"], r["draw_index"]) for r in rows}
            == {(law, j) for law in ("G", "P") for j in range(16)}, "Missing or duplicate G/P observation")
    upper = []
    for row in rows:
        old, inv, other = (exact(row[k]) for k in ("frozen_old_nat", "inverse_nat", "independent_nat"))
        inv_r, other_r = (exact(row[k]) for k in ("inverse_abs_radius_nat", "independent_abs_radius_nat"))
        bound = exact(row["max_old_vs_new_abs_error_upper_nat"])
        gap = exact(row["method_point_gap_nat"])
        require(inv_r >= 0 and other_r >= 0 and max(abs(inv - old) + inv_r, abs(other - old) + other_r) <= bound,
                "Fixed-y reference gap outside its reported interval")
        require(abs(inv - other) <= gap and abs(inv - other) <= inv_r + other_r,
                "Fixed-y independent estimates fail overlap")
        upper.append(bound)
    largest = max(upper)
    require(receipt["known_answer"]["passed"] is True and largest <= exact(0.01)
            and receipt["passed"] is True
            and largest == exact(receipt["max_old_vs_new_abs_error_upper_nat"]), "Fixed-y gate mismatch")
    return float(largest)


def validate_cells(record):
    require(set(record["counts"]) == set(DIMENSIONS), "Coordinate family mismatch")
    counts = {}
    for family, length in DIMENSIONS.items():
        row = record["counts"][family]
        require(row["checked"] == length, f"Wrong denominator for {family}")
        marginal = []
        point = "independent_point" if "independent_point_max" in row else "archive_point"
        for measure, limit in (("white", 2e-11), ("arithmetic", 4e-11), ("total", 1e-10), (point, 1e-10)):
            n = row[f"{measure}_qualified"]
            max_value = row[f"{measure}_max"]
            require(type(n) is int and 0 <= n <= length
                    and (n == length) == (max_value is not None and 0 <= max_value <= limit),
                    f"Wrong {family}/{measure} count")
            marginal.append(n)
        count = row["joint_passed"]
        require(type(count) is int and max(0, sum(marginal) - 3 * length) <= count <= min(marginal),
                f"Impossible combined count for {family}")
        counts[family] = count
    cell_flag = record["cells_passed"] if "cells_passed" in record else record["cell_passed"]
    require(cell_flag is (counts == DIMENSIONS), "Full-coordinate flag mismatch")
    trace = record["all_source_double_trace"]
    (left_lo, left_hi), (right_lo, right_hi) = [
        tuple(map(exact, trace[f"positive_minus_fourth_double_trace_{key}_interval"]))
        for key in ("direct", "coordinates")]
    require(0 < left_lo <= left_hi and 0 < right_lo <= right_hi, "Invalid double-trace endpoints")
    calculated = max(left_hi - right_lo, right_hi - left_lo) / max(left_lo, right_lo)
    bound = exact(trace["certified_relative_cross_enclosure"])
    require(calculated <= bound and trace["passed"] is
            (max(left_lo, right_lo) <= min(left_hi, right_hi) and bound <= exact(1e-10)),
            "Double-trace enclosure is invalid")
    return counts, cell_flag and trace["passed"]


def validate_interval(q, low, high, point, white, arithmetic, interval, positive_scale):
    require(0 < q <= low <= high and white >= 0 and arithmetic >= 0, "Invalid endpoint prerequisites")
    radius = q * (white + arithmetic)
    lo, hi = map(exact, interval)
    require(lo <= low + point - radius <= high + point + radius <= hi,
            "Signed interval does not enclose both reconstructed endpoints")
    require(exact(positive_scale) >= high + abs(point) + radius, "Signed scale is not enclosed")
    return sign(lo, hi)


def cross_gate(alternate, point, q, total):
    left, right = map(exact, alternate["physical_cross_interval"])
    require(left <= right < 0, "Invalid independent coordinate contraction")
    worst = max(abs(point - left), abs(point - right)) / q
    registered = exact(alternate["difference_upper_over_q"])
    require(registered >= worst, "Independent cross radius rounded inward")
    radius = exact(nextafter(float(q) * float(total), inf))
    overlap = max(left, point - radius) <= min(right, point + radius)
    passed = overlap and registered <= exact(1e-10)
    confirm(alternate, {"intervals_overlap": overlap, "passed": passed}, "independent cell reduction")
    return passed


def production_endpoints(coordinates, contraction, models):
    results = {}
    records = coordinates["model_rows"]
    require(set(records) == set(models) and all(set(r) == FAMILIES for r in records.values()),
            "Model/family denominator changed")
    directions, cells, qualified, independent = 0, 0, 0, 0
    for model, families in records.items():
        by_family = {}
        for family, row in families.items():
            geometry = contraction["model_geometry"]["rows"][model][family]
            raw = (contraction["directions"]["direction"][model] if family == "direction"
                   else contraction["models"]["rows"][model][family])
            if family == "direction":
                point_key, white_key, arithmetic_key, total_key = (
                    "repaired_minus2cross_midpoint", "whitening_upper_over_q", "arithmetic_upper_over_q",
                    "conditional_numerical_upper_over_q")
            else:
                point_key, white_key, arithmetic_key, total_key = (
                    "minus_2c", "white_relative_upper", "arithmetic_relative_upper", "total_relative_upper")
            confirm(row, dict(q_lower=geometry["q_lower"], minus_2c=raw[point_key],
                              white_relative_upper=raw[white_key], arithmetic_relative_upper=raw[arithmetic_key]),
                    f"{model}/{family} endpoint")
            q, point, white, arithmetic, total = (exact(row[k]) for k in (
                "q_lower", "minus_2c", "white_relative_upper", "arithmetic_relative_upper", "total_relative_upper"))
            require(total >= white + arithmetic, "Registered endpoint total does not cover component radii")
            low, high = (exact(geometry[k]) for k in ("low", "high"))
            norm_ok = max((high - low) / q, max(high - exact(geometry["old_q"]),
                          exact(geometry["old_q"]) - low) / q) <= exact(1e-10)
            require(geometry["passed"] is norm_ok, "Model-norm gate mismatch")
            signed = row["signed_loss"]
            s = validate_interval(q, low, high, point, white, arithmetic, signed["interval"],
                                  signed["positive_scale_upper"])
            require(signed["sign"] == s, "Original loss sign mismatch")
            alt = row["independent_cell_reduction"]
            alternate_pass = True
            if family in {"diagonal", "mixed"}:
                alternate_pass = cross_gate(alt, point, q, total)
                independent += alternate_pass
                cells += 1
            else:
                require(alt is None, "Unexpected independent reduction")
            component = numerical_gate(white, arithmetic, exact(raw[total_key]))
            if family == "direction":
                component = component and raw["zero_increment_verified"] is True
                directions += component
            else:
                require(component == raw["passed"], "Contraction gate mismatch")
            passed = norm_ok and component and alternate_pass and numerical_gate(white, arithmetic, total)
            require(row["passed"] is passed, "Model endpoint decision mismatch")
            qualified += passed
            by_family[family] = {
                "old_whitening_upper": float(white), "old_arithmetic_upper": float(arithmetic),
                "old_total_upper": float(total), "old_interval": signed["interval"],
                "old_sign": s, "old_passed": passed,
            }
        results[model] = by_family
    require(cells == 12 and coordinates["model_rows_passed"] == qualified
            and coordinates["known_answer"]["passed"] is True
            and coordinates["known_answer"]["alternate_harmonic"]["passed"] is True,
            "Model or independent cell-reduction count mismatch")
    return results, directions, qualified, independent



def audit_snapshot(plan, inputs):
    payload, origin = load_archive()
    plan_sha = inputs[(CONFIG / "formal-executor.json").as_posix()]
    confirm(origin, {**HOLDS, "executor_plan_sha256": plan_sha,
                     "bank_manifest_sha256": plan["bank_manifest_sha256"]}, "origin")
    withheld = origin["binary_sha256_rehashed_on_origin_and_held_outside_bundle"]
    expected_ids = {center: f"production/worker-{i}/{center}/"
                    for i, lane in enumerate(plan["production_lanes"]) for center in lane}
    require(sorted(expected_ids) == plan["centers"] and len(expected_ids) == 52, "Missing lane assignment")
    rows = {row["center"]: row for row in origin["origin_production"]["rows"]}
    jobs = {job["id"]: job for job in read(BASE / "inventory-52-preflight.json")["jobs"]}
    require(set(rows) <= set(jobs) == set(expected_ids)
            and len(origin["origin_production"]["rows"]) == len(rows)
            and origin["origin_production"]["expected_centers"] == 52
            and origin["origin_production"]["expected_draw_pairs"] == 832, "Snapshot denominator mismatch")
    binary_pins = {}
    ledger = []
    endpoints = {}
    for center, where in sorted(expected_ids.items()):
        row = rows.get(center, {"completed_stages": [], "passed": None, "receipt_sha256": None})
        job = jobs[center]
        prefix, previous = {}, None
        stage_data = {}
        for stage in plan["stages"]:
            base = f"{where}{stage}/"
            path = base + "checkpoint.json"
            if path not in payload:
                continue
            checkpoint = json.loads(payload[path])
            confirm(checkpoint, {**HOLDS, "center": center, "stage": stage,
                                 "prior_checkpoint_sha256": previous, "executor_plan_sha256": plan_sha,
                                 "bank_manifest_sha256": plan["bank_manifest_sha256"],
                                 "raw_pair_sha256": job["raw_pair_sha256"],
                                 "theta_sha256": job["theta_sha256"]}, path)
            pins = checkpoint["artifacts_sha256"]
            require("science.json" in pins, "Missing scientific payload pin")
            for name, h in pins.items():
                if base + name in payload:
                    require(digest(payload[base + name]) == h, f"Artifact changed at {base}{name}")
                else:
                    require(PurePosixPath(name).suffix in {".npy", ".npz", ".dylib", ".so"},
                            f"Unexpected absent artifact at {base}{name}")
                    binary_pins[base + name] = h
            previous = digest(payload[path])
            prefix[stage] = previous
            stage_data[stage] = json.loads(payload[base + "science.json"])
            confirm(stage_data[stage], {"center": center, "stage": stage, "formal_plan_sha256": plan_sha,
                                       "source_bank_sha256": plan["bank_manifest_sha256"],
                                       "thresholds": THRESHOLDS}, path)
        require(list(prefix) == plan["stages"][:len(prefix)] == row["completed_stages"],
                f"Incomplete stage chain at {center}")
        receipt_data = payload.get(where + "receipt.json")
        status = "in_progress" if prefix else "not_started"
        receipt_hash = None
        if receipt_data is not None:
            require(list(prefix) == plan["stages"], "Terminal receipt lacks a completed stage")
            receipt_hash, receipt = digest(receipt_data), json.loads(receipt_data)
            scientific_hash = digest(json.dumps(stage_data, sort_keys=True, separators=(",", ":"),
                                                allow_nan=False).encode())
            confirm(receipt, {**HOLDS, "center": center, "thresholds": THRESHOLDS,
                             "executor_plan_sha256": plan_sha, "bank_manifest_sha256": plan["bank_manifest_sha256"],
                             "raw_pair_sha256": job["raw_pair_sha256"], "theta_sha256": job["theta_sha256"],
                             "stage_checkpoint_sha256": prefix, "scientific_payload_sha256": scientific_hash}, center)
            coords, contractions = (stage_data[s] for s in ("coordinates", "contraction"))
            fixed_y = validate_fixed_y(contractions["fixed_y"])
            counts, cell_pass = validate_cells(coords)
            endpoint_rows, dirs, qual, independent = production_endpoints(coords, contractions, plan["models"])
            passed = stage_data["chart"]["passed"] is True and cell_pass and dirs == 6 and qual == 24
            require(passed == receipt["passed"] == row["passed"] == coords["passed"],
                    f"Original terminal result differs from arithmetic replay at {center}")
            status = "passed" if passed else "failed"
            endpoints[center] = endpoint_rows
        else:
            require(row["passed"] is None, f"Missing terminal receipt at {center}")
            counts, dirs, qual, independent, fixed_y = None, None, None, None, None
        require(row["receipt_sha256"] == receipt_hash, f"Terminal hash mismatch at {center}")
        ledger.append(dict(id=center, stage_prefix=list(prefix), original_status=status,
                           terminal_sha256=receipt_hash, qualified_coordinates=counts,
                           qualified_direction_endpoints=dirs, qualified_model_endpoints=qual,
                           independent_cell_endpoints=independent, fixed_y_upper_nat=fixed_y,
                           supplemental_receipt_issued=False))
    require(withheld == binary_pins, "Origin binary custody map differs from stage manifests")
    counts = dict(Counter(r["original_status"] for r in ledger))
    require(counts == origin["origin_production"]["counts"], "Snapshot terminal count mismatch")
    return {
        "snapshot_cutoff_utc": origin["snapshot_cutoff_utc"], "verified_compact_files": len(payload),
        "origin_binary_pins_without_local_snapshot_bytes": len(withheld), "counts": counts,
        "ledger": ledger, "old_terminal_model_endpoints": endpoints,
        "direction_artifact_centers": sum("contraction" in r["stage_prefix"] for r in ledger),
    }


def audit_controls(baseline, plan, inputs):
    result = {}
    for center in baseline["new_control_receipts"]:
        panel = baseline["new_control_receipts"][center]
        canary = BASE / "canaries" / center
        whitening = BASE / "whitening" / center / "A"
        chart = BASE / "charts" / center / "A"
        q_file = canary / "model-q.json"
        y_file = canary / "fixed-y.json"
        coordinate_file = canary / "coordinates-tight" / "coordinates.json"
        actual_file = whitening / "combined/actual.json"
        direction_file = whitening / "direction/receipt.json"
        direction_registration = direction_file.with_name("registration.json")
        for path, expected in {
            q_file: panel["geometry"]["sha256"], y_file: panel["fixed_y"]["sha256"],
            coordinate_file: panel["coordinates_tight_fallback"]["sha256"],
            canary / "coordinates.json": panel["coordinates"]["sha256"],
            chart / "chart/chart.json": panel["chart_receipt_sha256"],
            chart / "factor/receipt.json": panel["factor_receipt_sha256"],
            actual_file: inputs[actual_file.as_posix()], direction_file: inputs[direction_file.as_posix()],
            direction_registration: inputs[direction_registration.as_posix()],
        }.items():
            require(filehash(path) == expected, f"Control artifact changed at {path}")
        q_doc, y_doc, c_doc, actual, direction = map(read, (q_file, y_file, coordinate_file, actual_file, direction_file))
        raw_bindings = [actual["inputs_sha256"][k] for k in ("chart", "factor", "source")]
        bindings = [panel["chart_receipt_sha256"], panel["factor_receipt_sha256"], plan["bank_manifest_sha256"]]
        require(raw_bindings == bindings, "Control solve target mismatch")
        require(direction["registration_sha256"] == filehash(direction_registration), "Control direction pin mismatch")
        require([read(direction_registration)["input_sha256"][k] for k in ("chart", "factor", "bank")]
                == bindings, "Control direction target mismatch")
        require(all(r["center"] == center for r in (q_doc, y_doc, c_doc, actual, direction)),
                f"Control center differs at {center}")
        require(c_doc["known_answer"]["passed"] is True and q_doc["known_answer"]["passed"] is True,
                "Control known answer failed")
        counts, cells = validate_cells(c_doc)
        fixed_y = validate_fixed_y(y_doc)
        q_rows = {(r["model"], r["family"]): r for r in q_doc["rows"]}
        expected = {(model, family) for model in plan["models"] for family in FAMILIES}
        require(len(q_doc["rows"]) == 24 and set(q_rows) == expected, "Control model norm denominator changed")
        models = {}
        for row in panel["models"]:
            model, family = row["model"], row["family"]
            require((model, family) not in models, "Duplicate control model endpoint")
            q_doc_row = q_rows[model, family]
            q, low, high = (exact(q_doc_row[k]) for k in (
                "registered_q_lower", "independent_q_low", "independent_q_high"))
            if family == "direction":
                raw = direction["targets"]["combined"]["direction"][model]
                keys = ("repaired_minus2cross_midpoint", "whitening_upper_over_q", "arithmetic_upper_over_q")
            else:
                raw = actual["endpoints"][model][family]
                keys = ("signed_minus_2c", "shared_factor_solver_whitening_relative_upper",
                        "contraction_arithmetic_relative_upper")
            point, white, arithmetic = map(exact, [raw[k] for k in keys])
            confirm(row, dict(q_lower=float(q), minus_2c=float(point), whitening_relative_upper=float(white),
                              arithmetic_relative_upper=float(arithmetic)), center)
            require(exact(raw["q_lower"]) == q and q_doc_row["passed"] is True
                    and q_doc_row["registered_q_lower_verified_by_independent_interval"] is True,
                    "Control denominator proof mismatch")
            signed = row["signed_scientific_contrast"]
            # This historical summary's scale was rounded to nearest. The interval was rounded outward.
            outward_scale = nextafter(signed["signed_positive_scale_upper"], inf)
            s = validate_interval(q, low, high, point, white, arithmetic, signed["signed_loss_interval"],
                                  outward_scale)
            require(s == signed["sign"] and row["passed"] is True and numerical_gate(white, arithmetic, white + arithmetic),
                    "Control endpoint baseline mismatch")
            models[model, family] = {"model": model, "family": family, "old_whitening_upper": float(white),
                                     "old_arithmetic_upper": float(arithmetic),
                                     "old_interval": signed["signed_loss_interval"], "old_sign": s}
        require(set(models) == expected and cells and panel["status"] == "passed", "Control baseline incomplete")
        result[center] = {
            "qualified_coordinates": counts, "fixed_y_upper_nat": fixed_y, "archived_model_count": len(models),
            "endpoint_checks": list(models.values()), "tight_fallback_sha256": filehash(coordinate_file),
            "direction_receipt_sha256": filehash(direction_file), "supplemental_receipt_issued": False,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.protocol)
    confirm(protocol, {**HOLDS, "schema": "tdcii-v194-step065a-joint-whitening-v1",
                       "inherited_thresholds": THRESHOLDS, "historical_source_forward_error_certified": False},
            args.protocol)
    required = [CONFIG / "formal-executor.json", CONFIG / "development-reference.json", ARCHIVE,
                BASE / "adjudication.json"]
    inputs = protocol["inputs_sha256"]
    for path in required:
        require(inputs[path.as_posix()] == filehash(path), f"Frozen input changed at {path}")
    plan = read(CONFIG / "formal-executor.json")
    require(set(protocol["model_families"]) == FAMILIES, "Supplemental model families changed")
    confirm(plan, {**HOLDS, "thresholds": THRESHOLDS,
                   "centers": protocol["frozen_centers"], "models": protocol["models"],
                   "bank_manifest_sha256": protocol["rebuilt_source_manifest_sha256"],
                   "baseline_protocol_sha256": inputs[(CONFIG / "development-reference.json").as_posix()],
                   "baseline_adjudication_sha256": inputs[(BASE / "adjudication.json").as_posix()],
                   "inventory_sha256": filehash(BASE / "inventory-52-preflight.json")}, "original executor")
    baseline = read(BASE / "adjudication.json")
    confirm(baseline, {**HOLDS, "new_control_count": {"passed": 4, "failed": 0, "missing": 0},
                       "historical_source_forward_error_certified": False}, "baseline adjudication")
    snapshot = audit_snapshot(plan, inputs)
    controls = audit_controls(baseline, plan, inputs)
    failures = sorted(row["id"] for row in snapshot["ledger"] if row["original_status"] == "failed")
    require(sorted(controls) == sorted(protocol["control_centers"]) == sorted(plan["archived_controls"])
            and failures == sorted(protocol["failed_centers"]), "Priority panels changed")
    evidence = {
        "schema": "tdcii-v194-step065a-original-ledger-replay-v1", "protocol_sha256": filehash(args.protocol),
        "inputs_sha256": {path.as_posix(): inputs[path.as_posix()] for path in required},
        "original_thresholds": THRESHOLDS, "archived_original_snapshot": snapshot,
        "archived_control_replay": controls, "original_failed_centers": failures,
        "registered_direction_endpoints": 52 * 6, "registered_model_endpoints": 52 * 24,
        "original_terminal_model_endpoints_verified": 24 * len(snapshot["old_terminal_model_endpoints"]),
        "original_control_model_endpoints_verified": sum(c["archived_model_count"] for c in controls.values()),
        "scope": "Original receipt, interval, and custody checks. This replay does not recertify missing matrices.",
        "full_band_supplemental_center_receipts_issued_by_ledger": 0,
        "all_full_band_supplemental_center_receipts_signed": False, "may_open_next_stage": False,
        "historical_source_forward_error_certified": False, **HOLDS,
    }
    with args.out.open("x") as target:
        json.dump(evidence, target, sort_keys=True, allow_nan=False, indent=2)
        target.write("\n")


if __name__ == "__main__":
    main()
