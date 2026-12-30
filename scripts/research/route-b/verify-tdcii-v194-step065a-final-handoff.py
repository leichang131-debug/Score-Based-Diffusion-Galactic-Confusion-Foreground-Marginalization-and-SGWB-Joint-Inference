#!/usr/bin/env python3
"""Validate complete B5/B6 evidence structure and refuse premature 06.5a handoff."""

import argparse
from collections import Counter
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


PIN = "c55958b65856fb96af747d38dca97d6e584b5647ed5f466b9081adc2fc9e2ed7"
JOINT_PROTOCOL = "configs/research/route-b/v194-step065a-joint-whitening/protocol.json"
ARCHIVE = Path("results/research/route-b/v194-step065a-joint-whitening-progress/20261230-1527")
PREVIOUS = Path("scripts/research/route-b/audit-tdcii-v194-step065a-archive-ledger.py")
SCHEMA = "tdcii-v194-step065a-complete-handoff-engineering-v1"
SYNTHETIC = "synthetic_full_handoff_known_answer"
HEX = re.compile(r"[0-9a-f]{64}")
NUMBER = re.compile(r"[+-]?\d+(\.\d+)?([eE][+-]?\d+)?")
COMPONENTS = ("source_relative", "whitening_relative", "arithmetic_relative")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key {key}")
        result[key] = value
    return result


def decode(data):
    return json.loads(data, object_pairs_hook=unique)


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def key_for(value):
    return sha256(encode(value)).hexdigest()


def read_pinned(path, expected):
    path = Path(path)
    require(type(expected) is str and HEX.fullmatch(expected), f"Invalid artifact digest {path.name}")
    require(path.is_file() and not path.is_symlink(), f"Missing or nonregular artifact {path.name}")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Changed artifact {path.name}")
    return decode(raw)


def fields(obj, expected, label):
    require(type(obj) is dict and set(obj) == set(expected), f"Missing or extra fields in {label}")


def indexed(rows, key_fn, expected, label):
    require(type(rows) is list, f"Invalid {label} rows")
    result = {}
    for row in rows:
        idx = key_fn(row)
        require(idx not in result, f"Duplicate {label} {idx}")
        result[idx] = row
    require(set(result) == set(expected), f"Incomplete or extra {label} denominator")
    return result


def load_protocol(path):
    protocol = read_pinned(path, PIN)
    for path, expected in protocol["input_sha256"].items():
        require(digest(Path(path)) == expected, f"Frozen input changed: {path}")
    joint = decode(Path(JOINT_PROTOCOL).read_bytes())
    previous = runpy.run_path(str(PREVIOUS))
    exact = previous["exact"]
    mapping = {
        "source_relative": "source_relative_allocation",
        "whitening_relative": "whitening_relative",
        "arithmetic_relative": "arithmetic_relative_allocation",
        "total_relative": "total_relative",
    }
    require(all(float(protocol["thresholds"][key]) == joint["inherited_thresholds"][name]
                for key, name in mapping.items()), "Inherited numerical gates changed")
    b = protocol["b"]
    require(len(joint["frozen_centers"]) == b["centers"] and
            sorted(joint["failed_centers"]) == sorted(b["original_failure_controls"]) and
            sorted(joint["failed_centers"] + joint["control_centers"]) == sorted(b["independent_proof_controls"]) and
            b["source_batches"] == joint["batches"] and b["diagonal_coordinates"] == joint["dimension"] and
            b["strict_upper_coordinates"] == joint["dimension"] * (joint["dimension"] - 1) // 2
            and exact(protocol["thresholds"]["total_relative"]) == exact("1e-10"),
            "Inherited center or coordinate registration changed")
    return protocol, joint, previous


def checked_numbers(row, exact):
    fields(row, ("q_lower", "q_interval", "cross_interval", "limits"), "numerical input")
    values = [row["q_lower"], *row["q_interval"], *row["cross_interval"], *row["limits"].values()]
    require(len(row["q_interval"]) == len(row["cross_interval"]) == 2
            and all(type(x) is str and len(x) <= 100 and NUMBER.fullmatch(x)
                    and abs(Decimal(x).adjusted()) <= 1000 for x in values),
            "Numerical witnesses require finite decimal strings with two-ended bounds")
    fields(row["limits"], (*COMPONENTS, "total_relative"), "numeric radii")
    q = exact(row["q_lower"])
    low, high = map(exact, row["q_interval"])
    cross_low, cross_high = map(exact, row["cross_interval"])
    components = {name: exact(row["limits"][name]) for name in (*COMPONENTS, "total_relative")}
    require(0 < q <= low <= high, "Nonpositive or unproven q lower bound")
    require(cross_low <= cross_high and all(num >= 0 for num in components.values()),
            "Malformed cross interval or component radius")
    require(components["total_relative"] >= sum(components[k] for k in COMPONENTS),
            "Total error radius fails to contain all components")
    return q, low, high, cross_low, cross_high, components


def fraction_envelope(row, exact, thresholds):
    q, low, high, c1, c2, components = checked_numbers(row, exact)
    uncertainty = q * components["total_relative"]
    gate = all(error <= exact(thresholds[key]) for key, error in components.items())
    return (low + c1 - uncertainty, high + c2 + uncertainty), gate


def independent_decimal_envelope(row, thresholds):
    """Independent outward interval arithmetic on the textual component bounds."""
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        r = Decimal(row["q_lower"]) * Decimal(row["limits"]["total_relative"])
        top = Decimal(row["q_interval"][1]) + Decimal(row["cross_interval"][1]) + r
        context.rounding = ROUND_FLOOR
        bottom = Decimal(row["q_interval"][0]) + Decimal(row["cross_interval"][0]) - r
        gate = all(Decimal(error) <= Decimal(thresholds[key]) for key, error in row["limits"].items())
    return (str(bottom), str(top)), gate


def method_pins():
    return {
        "fraction": sha256(getsource(fraction_envelope).encode()).hexdigest(),
        "decimal_outward": sha256(getsource(independent_decimal_envelope).encode()).hexdigest(),
    }


def proof_result(row, thresholds, previous, reports):
    exact, sign = previous["exact"], previous["sign"]
    a, gate = fraction_envelope(row, exact, thresholds)
    b, independent_gate = independent_decimal_envelope(row, thresholds)
    alo, ahi = a
    blo, bhi = map(exact, b)
    require(blo <= alo <= ahi <= bhi and gate is independent_gate, "Independent interval implementations disagree")
    primary = {"interval": list(map(str, a)), "in_budget": gate}
    alternate = {"interval": list(b), "in_budget": independent_gate}
    require(reports == {"fraction": primary, "decimal_outward": alternate},
            "Stored witness cannot be reproduced by both arithmetic implementations")
    return sign(blo, bhi), gate


def verified_identity(center, binding, indexed_identity, plan, joint):
    names = ("input", "implementation", "factor", "observation", "model", "dependencies")
    fields(indexed_identity, names, f"{center} binding")
    require(all(type(x) is str and HEX.fullmatch(x) for x in indexed_identity.values()), f"Malformed {center} binding")
    require(binding == indexed_identity and binding["input"] == joint["rebuilt_source_manifest_sha256"]
            and binding["implementation"] == plan["input_sha256"]["configs/research/route-b/v193-step065a/formal-executor.json"]
            and binding["dependencies"] == plan["input_sha256"][JOINT_PROTOCOL], f"Changed {center} input/implementation lineage")


def terminal_panel(root, entry, expected_identity, protocol, joint, prev):
    center = entry["center"]
    b = protocol["b"]
    directory = root / center
    require(directory.is_dir() and not directory.is_symlink(), "Center directory missing or redirected")
    terminal = read_pinned(directory / "receipt.json", entry["receipt_sha256"])
    fields(terminal, ("center", "scope", "binding", "stages", "original_pass", "original_failure_reason"), "terminal receipt")
    require(terminal["center"] == center and terminal["scope"] == SYNTHETIC, "Wrong center or stream")
    verified_identity(center, terminal["binding"], expected_identity, protocol, joint)
    stages = indexed(terminal["stages"], lambda x: x["stage"], b["stages"], "stages")
    require([row["stage"] for row in terminal["stages"]] == b["stages"], "Changed stage order")
    parent = None
    payloads = {}
    for stage in b["stages"]:
        stage_doc = read_pinned(directory / (stage + ".json"), stages[stage]["sha256"])
        fields(stage_doc, ("center", "stage", "binding", "previous_stage_sha256", "witness_sha256"), "stage receipt")
        require((stage_doc["center"], stage_doc["stage"], stage_doc["previous_stage_sha256"]) == (center, stage, parent),
                "Broken stage lineage")
        verified_identity(center, stage_doc["binding"], expected_identity, protocol, joint)
        raw = read_pinned(directory / (stage + "-witness.json"), stage_doc["witness_sha256"])
        require(raw["center"] == center and raw["scope"] == SYNTHETIC, "Wrong witness center or scope")
        payloads[stage] = raw
        parent = stages[stage]["sha256"]
    chart, contraction, coordinates = (payloads[name] for name in b["stages"])
    require((chart["dimension"], chart["batches"], chart["bands"]) ==
            (b["diagonal_coordinates"], b["source_batches"], b["covariance_bands"]) and
            chart["source_count"] == joint["sources"], "Chart source or coordinate denominator changed")
    require(contraction["fixed_y_checks"] == 3 and contraction["independent_coordinate_crosschecks"] == 12,
            "Incomplete fixed observation or coordinate cross-check denominator")
    require((coordinates["diagonal"], coordinates["strict_upper"]) ==
            (b["diagonal_coordinates"], b["strict_upper_coordinates"]), "Coordinate denominator changed")
    domain = {(model, family) for model in joint["models"] for family in joint["model_families"]}
    endpoints = indexed(coordinates["endpoints"], lambda x: (x["model"], x["family"]), domain, "model endpoints")
    directions = indexed(contraction["directions"], lambda x: x["model"], joint["models"], "direction endpoints")
    return terminal, endpoints, directions


def two_witness_endpoints(endpoint, direction, thresholds, previous, batches):
    exact = previous["exact"]
    original_interval, original_numeric = fraction_envelope(endpoint["original"], exact, thresholds)
    candidate_sign, candidate_numeric = proof_result(endpoint["candidate"], thresholds, previous, endpoint["candidate_replays"])
    lo, hi = fraction_envelope(endpoint["candidate"], exact, thresholds)[0]
    require(original_interval[0] <= lo <= hi <= original_interval[1], "Candidate enclosure cannot expand original interval")
    fallback_used = candidate_sign == "unresolved"
    fallback = endpoint["fallback"]
    if fallback_used:
        require(fallback is not None, "Missing exact fallback for unresolved signed interval")
        require(fallback["method"] == "full_source_exact_contraction" and fallback["evaluated_batches"] == batches and
                fallback["candidate_input_sha256"] == key_for(endpoint["candidate"]), "Unbound or incomplete exact fallback")
        candidate_sign, fallback_numeric = proof_result(fallback["exact"], thresholds, previous, fallback["replays"])
        low, high = fraction_envelope(fallback["exact"], exact, thresholds)[0]
        require(lo <= low <= high <= hi and candidate_sign != "unresolved",
                "Exact contraction remains unresolved or contradicts the previous enclosure")
        candidate_numeric = candidate_numeric and fallback_numeric
    else:
        require(fallback is None, "Unexpected exact fallback entry")
    if direction is not None:
        bind = {k: endpoint[k] for k in ("model", "original", "candidate", "candidate_replays", "fallback")}
        require(bind == direction, "Direction and model endpoint witnesses disagree")
    original_sign = previous["sign"](*original_interval)
    return original_sign, original_numeric, candidate_sign, candidate_numeric, fallback_used


def adjudicate(protocol, joint, previous, root, expected_index):
    """Reproduce the complete-panel gate under the explicitly synthetic contract."""
    index = read_pinned(root / "index.json", expected_index)
    fields(index, ("schema", "scope", "protocol_sha256", "registration_sha256", "centers"), "complete bundle index")
    require((index["schema"], index["scope"], index["protocol_sha256"]) == (SCHEMA, SYNTHETIC, PIN),
            "This frozen protocol authorizes synthetic complete-panel adjudication only")
    registration = read_pinned(root / "registration.json", index["registration_sha256"])
    fields(registration, ("schema", "scope", "protocol_sha256", "methods", "centers"), "registration")
    require({k: registration[k] for k in ("schema", "scope", "protocol_sha256")} ==
            {k: index[k] for k in ("schema", "scope", "protocol_sha256")} and
            registration["methods"] == method_pins(), "Registration or independent method binding changed")
    centers = joint["frozen_centers"]
    check_centers = indexed(index["centers"], lambda x: x["center"], centers, "terminal centers")
    bindings = indexed(registration["centers"], lambda x: x["center"], centers, "registered centers")
    dispositions, endpoint_count, direction_count, fallback_count = {}, 0, 0, 0
    sign_counts = Counter()
    for center in centers:
        terminal, endpoints, directions = terminal_panel(
            root, check_centers[center], bindings[center]["binding"], protocol, joint, previous,
        )
        center_numeric = []
        for (model, family), endpoint in endpoints.items():
            flags = two_witness_endpoints(endpoint, directions.get(model) if family == "direction" else None,
                                          protocol["thresholds"], previous, protocol["b"]["source_batches"])
            _, old_numeric, new_sign, new_numeric, used = flags
            endpoint_count += 1
            direction_count += family == "direction"
            fallback_count += used
            sign_counts[new_sign] += 1
            center_numeric.append((old_numeric, new_numeric))
        old_result = all(x for x, _ in center_numeric)
        expected_failure = "original_whitening_budget_exceeded" if not old_result else None
        require(terminal["original_pass"] is old_result and terminal["original_failure_reason"] == expected_failure,
                "Original record disagrees with its recomputed disposition")
        require((center in joint["failed_centers"]) == (not old_result), "Original failure record changed")
        candidate_pass = all(y for _, y in center_numeric)
        dispositions[center] = {"original_pass": old_result, "original_reason": expected_failure,
                                "supplemental_numeric_pass": candidate_pass}
    b = protocol["b"]
    require(endpoint_count == b["model_endpoints"] and direction_count == b["directions"],
            "Complete model/direction endpoint denominator changed")
    return {
        "scope": SYNTHETIC,
        "centers": len(dispositions), "directions": direction_count, "model_endpoints": endpoint_count,
        "fallbacks_resolved": fallback_count, "supplemental_signed_endpoints": dict(sign_counts),
        "original_failures_retained": sorted(center for center, row in dispositions.items() if not row["original_pass"]),
        "all_synthetic_supplemental_numeric_gates_passed": all(x["supplemental_numeric_pass"] for x in dispositions.values()),
        "dispositions": dispositions,
        "formal_handoff_issued": False,
        "may_start_model_physical_retest": False,
    }


def snapshot_gate(protocol, joint, path=ARCHIVE):
    """Read pinned compact artifacts and reconstruct coverage without promoting them."""
    registered = protocol["input_sha256"]
    requires_files = ("latest-status.json", "latest-joint.json", "snapshot-prefix.json")
    # A compact capture is not interchangeable with an independently adjudicated complete bundle.
    status, supplemental, prefix = (read_pinned(path / name, registered[str(ARCHIVE / name)])
                                    for name in requires_files)
    require(prefix["latest_independent_status_sha256"] == registered[str(ARCHIVE / requires_files[0])] and
            prefix["latest_joint_sha256"] == registered[str(ARCHIVE / requires_files[1])] and
            status["capture_sha256"] == supplemental["snapshot_capture_sha256"] == prefix["capture_sha256"] and
            supplemental["protocol_sha256"] == registered[JOINT_PROTOCOL],
            "Compact snapshots do not share the same immutable lineage")
    for row in (status, supplemental, prefix):
        require(row["formal_supplemental_receipt_issued"] is False and
                row.get("formal_handoff_ready", False) is False, "Compact evidence cannot claim final receipt")
    centers = indexed(status["ledger"], lambda x: x["center"], joint["frozen_centers"], "compact center roster")
    require(set(supplemental["centers"]) == set(centers), "Incomplete supplemental center roster")
    terminal, directions, endpoints = 0, 0, 0
    failures = []
    for center, original in centers.items():
        update = supplemental["centers"][center]
        require(original["passed"] is update["original_pass"] and
                original["receipt_sha256"] == update["terminal_sha256"] and
                original["completed_stages"] == update["completed_stages"], "Original disposition or stages changed")
        if original["passed"] is not None:
            require(type(original["passed"]) is bool, "Malformed center disposition")
            terminal += 1
            require(set(update["original_model_witness_rows"]) == set(joint["models"]),
                    "Incomplete compact model roster")
            for model, families in update["original_model_witness_rows"].items():
                require(model in joint["models"] and set(families) == set(joint["model_families"]),
                        "Changed original model or endpoint registration")
                endpoints += len(families)
            if original["passed"] is False:
                failures.append(center)
        if "contraction" in update["completed_stages"]:
            require(set(update["directions"]) == set(joint["models"]), "Changed direction model denominator")
            directions += len(update["directions"])
    expected = protocol["b"]
    require(sorted(failures) == sorted(joint["failed_centers"]) and
            directions == supplemental["coverage"]["directions_available"] and
            endpoints == supplemental["coverage"]["terminal_model_intervals_available"] and
            expected["directions"] - directions == prefix["pending_directions"] and
            expected["model_endpoints"] - endpoints == prefix["pending_model_intervals"],
            "Compact denominator does not reproduce")
    return {
        "scope": "pinned_compact_snapshot",
        "capture_cutoff_utc": status["capture_cutoff_utc"],
        "counts": status["counts"],
        "original_terminal_receipts": terminal, "directions": directions, "model_endpoints": endpoints,
        "missing_centers": expected["centers"] - terminal,
        "missing_directions": expected["directions"] - directions,
        "missing_model_endpoints": expected["model_endpoints"] - endpoints,
        "original_failures_retained": sorted(failures),
        "refusal": "Partial compact evidence and digest-only matrix manifests cannot sign a complete production handoff.",
        "formal_handoff_issued": False,
        "may_start_model_physical_retest": False,
    }


def dump(path, value):
    raw = encode(value)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def witnesses(row, protocol, previous):
    interval, numeric = fraction_envelope(row, previous["exact"], protocol["thresholds"])
    independent, second_numeric = independent_decimal_envelope(row, protocol["thresholds"])
    return {"fraction": {"interval": list(map(str, interval)), "in_budget": numeric},
            "decimal_outward": {"interval": list(independent), "in_budget": second_numeric}}


def numerical(q, cross, source, white, arithmetic, total):
    return {
        "q_lower": q[0],
        "q_interval": q[1:],
        "cross_interval": cross,
        "limits": dict(zip((*COMPONENTS, "total_relative"), (source, white, arithmetic, total), strict=True)),
    }


def synthetic_rows(center, joint, protocol, previous, defect):
    coordinate_rows, direction_rows = [], []
    for ordinal, model in enumerate(joint["models"]):
        for family in joint["model_families"]:
            direction = family == "direction"
            first = center == joint["frozen_centers"][0] and ordinal == 0 and direction
            flawed = center in joint["failed_centers"] and direction and (center != "a-004" or ordinal < 3)
            old_white = "3e-11" if flawed else "1.2e-11"
            old_total = "4e-11" if flawed else "2.1e-11"
            # These weak-scale controls also exercise the absolute/relative conversion.
            q = ["1", "1", "1"] if family != "mixed" else ["1e-80", "1e-80", "1e-80"]
            if family == "mixed":
                original_cross = candidate_cross = ["-1.1e-80", "-1.1e-80"]
            else:
                original_cross = candidate_cross = ["-1", "-1"] if first else (
                    ["-0.75", "-0.75"] if ordinal % 3 == 0 else ["-1.25", "-1.25"]
                )
            candidate_white, candidate_total = "4e-12", "9e-12"
            if defect == "supplemental_out_of_budget" and flawed and ordinal == 0:
                candidate_white, candidate_total = "2.1e-11", "2.6e-11"
            if defect == "total_below_components" and flawed and ordinal == 0:
                candidate_total = "3e-12"
            if defect == "threshold_edge" and flawed:
                candidate_white, candidate_total = "2e-11", "2.5e-11"
            if defect == "unrounded_threshold_plus" and flawed and ordinal == 0:
                candidate_white, candidate_total = "2.0000000000000000001e-11", "2.5000000000000000001e-11"
            original = numerical(q, original_cross, "2e-12", old_white, "7e-12", old_total)
            candidate = numerical(q, candidate_cross, "0", candidate_white, "5e-12", candidate_total)
            if defect == "zero_q" and first:
                candidate["q_lower"] = "0"
            fallback = None
            if first and defect != "missing_fallback":
                cross = ["-1","-1"] if defect == "still_unresolved" else ["-0.999999999998", "-0.999999999998"]
                exact_row = numerical(["1", "1", "1"], cross, "0", "0", "1e-14", "1e-14")
                fallback = {
                    "method": "full_source_exact_contraction", "evaluated_batches": 719 if defect == "missing_source_batch" else 720,
                    "candidate_input_sha256": key_for(candidate), "exact": exact_row,
                    "replays": witnesses(exact_row, protocol, previous),
                }
            # Intentional malformed specimens do not run the production arithmetic at construction.
            valid_specimen = not ((defect == "zero_q" and first) or
                                  (defect == "total_below_components" and flawed and ordinal == 0))
            proof = witnesses(candidate, protocol, previous) if valid_specimen else {}
            if defect == "altered_independent_report" and first:
                proof["decimal_outward"]["in_budget"] = False
            row = {"model": model, "original": original, "candidate": candidate,
                   "candidate_replays": proof, "fallback": fallback}
            if direction:
                direction_rows.append(row.copy())
            coordinate_rows.append({"family": family, **row})
    if defect == "duplicate_endpoint" and center == "a-000":
        coordinate_rows[-1] = coordinate_rows[0]
    if defect == "missing_direction" and center == "a-000":
        direction_rows.pop()
    if defect == "false_direction_cross_binding" and center == "a-000":
        direction_rows[0] = {**direction_rows[0], "original": direction_rows[1]["original"]}
    if defect == "unexpected_fallback" and center == "a-000":
        coordinate_rows[0]["fallback"] = direction_rows[0]["fallback"]
    return coordinate_rows, direction_rows


def write_synthetic(protocol, joint, previous, path, defect=None):
    path.mkdir()
    metadata = {"schema": SCHEMA, "scope": "relabelled_real" if defect == "foreign_scope" else SYNTHETIC,
                "protocol_sha256": PIN}
    registration = {**metadata, "methods": method_pins(), "centers": []}
    terminals = []
    for center in joint["frozen_centers"]:
        target = path / center
        target.mkdir()
        binding = {
            "input": joint["rebuilt_source_manifest_sha256"],
            "implementation": protocol["input_sha256"]["configs/research/route-b/v193-step065a/formal-executor.json"],
            "factor": key_for(["synthetic-factor", center]),
            "observation": key_for(["synthetic-observation", center]),
            "model": key_for(["synthetic-models", joint["models"]]),
            "dependencies": protocol["input_sha256"][JOINT_PROTOCOL],
        }
        registration["centers"].append({"center": center, "binding": binding})
        identity = {"center": center, "scope": SYNTHETIC}
        original_pass = center not in joint["failed_centers"]
        terminal = {**identity, "binding": binding, "stages": [],
                    "original_pass": original_pass,
                    "original_failure_reason": None if original_pass else "original_whitening_budget_exceeded"}
        if center == "a-004" and defect == "rewrite_original_failure":
            terminal["original_pass"], terminal["original_failure_reason"] = True, None
        coordinates, directions = synthetic_rows(center, joint, protocol, previous, defect)
        b = protocol["b"]
        values = {
            "chart": {"dimension": b["diagonal_coordinates"], "batches": b["source_batches"],
                      "bands": b["covariance_bands"], "source_count": joint["sources"]},
            "contraction": {"directions": directions, "fixed_y_checks": 3, "independent_coordinate_crosschecks": 12},
            "coordinates": {"endpoints": coordinates, "diagonal": b["diagonal_coordinates"], "strict_upper": b["strict_upper_coordinates"]},
        }
        if defect == "missing_coordinate" and center == "a-000":
            values["coordinates"]["strict_upper"] -= 1
        parent = None
        for stage in b["stages"]:
            member = {"center": center, "stage": stage, "previous_stage_sha256": parent, "binding": binding,
                      "witness_sha256": dump(target / (stage + "-witness.json"), {**identity, **values[stage]})}
            if stage == "coordinates" and center == "a-000":
                if defect == "broken_stage_lineage":
                    member["previous_stage_sha256"] = "0" * 64
                if defect == "changed_factor":
                    member["binding"] = {**binding, "factor": "0" * 64}
            parent = dump(target / (stage + ".json"), member)
            terminal["stages"].append({"stage": stage, "sha256": parent})
        terminals.append({"center": center, "receipt_sha256": dump(target / "receipt.json", terminal)})
    if defect == "missing_terminal":
        terminals.pop()
    if defect == "duplicate_center":
        terminals[-1] = terminals[0]
    if defect == "changed_payload":
        with (path / "a-000/chart-witness.json").open("ab") as stream:
            stream.write(b" ")
    index = {**metadata, "registration_sha256": dump(path / "registration.json", registration), "centers": terminals}
    return dump(path / "index.json", index)


def refusal_action(callback, expected):
    try:
        callback()
    except ValueError as failure:
        require(expected in str(failure), f"Unexpected rejection: {failure}")
        return str(failure)
    raise ValueError(f"Ineligible evidence was accepted despite {expected}")


def self_test(protocol, joint, previous, synthetic_export):
    with TemporaryDirectory(prefix="tdcii-v194-b5b6-") as temp:
        base = Path(temp)
        complete = base / "complete" if synthetic_export is None else synthetic_export
        pinned = write_synthetic(protocol, joint, previous, complete)
        positive = adjudicate(protocol, joint, previous, complete, pinned)
        require(positive["all_synthetic_supplemental_numeric_gates_passed"] and positive["fallbacks_resolved"] == 1,
                "Synthetic full-panel known answer did not pass")
        cases = [
            ("missing_terminal", "terminal centers denominator"),
            ("duplicate_center", "Duplicate terminal centers"),
            ("missing_coordinate", "Coordinate denominator changed"),
            ("duplicate_endpoint", "Duplicate model endpoints"),
            ("missing_direction", "direction endpoints denominator"),
            ("changed_payload", "Changed artifact"),
            ("broken_stage_lineage", "Broken stage lineage"),
            ("changed_factor", "lineage"),
            ("foreign_scope", "synthetic complete-panel adjudication only"),
            ("rewrite_original_failure", "Original record disagrees"),
            ("zero_q", "Nonpositive or unproven q"),
            ("total_below_components", "Total error radius fails"),
            ("altered_independent_report", "arithmetic implementations"),
            ("missing_fallback", "Missing exact fallback"),
            ("still_unresolved", "remains unresolved"),
            ("missing_source_batch", "incomplete exact fallback"),
            ("false_direction_cross_binding", "Direction and model endpoint witnesses disagree"),
            ("unexpected_fallback", "Unexpected exact fallback entry"),
        ]
        rejected = {}
        for case, expectation in cases:
            test_path = base / case
            test_pin = write_synthetic(protocol, joint, previous, test_path, case)
            rejected[case] = refusal_action(
                lambda: adjudicate(protocol, joint, previous, test_path, test_pin), expectation
            )
        boundary = {}
        for case, expected in (("threshold_edge", True), ("unrounded_threshold_plus", False),
                               ("supplemental_out_of_budget", False)):
            test_path = base / case
            test_pin = write_synthetic(protocol, joint, previous, test_path, case)
            decision = adjudicate(protocol, joint, previous, test_path, test_pin)
            actual = decision["all_synthetic_supplemental_numeric_gates_passed"]
            require(actual is expected, f"Unrounded numerical gate differs at {case}")
            boundary[case] = actual

        # Actual compact receipts cannot be supplied as synthetic or full raw proof.
        rejected["compact_cannot_be_promoted"] = refusal_action(
            lambda: adjudicate(protocol, joint, previous, ARCHIVE, pinned), "Missing or nonregular artifact"
        )
        compact = snapshot_gate(protocol, joint)
        require(compact["missing_centers"] > 0 and compact["missing_directions"] > 0
                and compact["missing_model_endpoints"] > 0, "Frozen snapshot should remain incomplete")
    return {
        "protocol_sha256": PIN, "implementation_sha256": digest(Path(__file__)),
        "scope": protocol["scope"], "synthetic_bundle_index_sha256": pinned,
        "synthetic_complete": positive, "negative_cases": rejected, "numeric_boundary_cases": boundary,
        "actual_snapshot": compact, "formal_handoff_issued": False,
        "held": protocol["held"],
    }


def relative_artifact(root, name):
    relative = PurePosixPath(name)
    require(relative.parts and not relative.is_absolute() and len(relative.parts) >= 3 and
            ".." not in relative.parts and relative.parts[0] == "production", f"Invalid artifact path {name}")
    path = root
    for part in relative.parts:
        path = path / part
        require(not path.is_symlink(), f"Redirected artifact {name}")
    return path


def check_prior_prefix(bundle, capture):
    """Anchor future preflights to the most recent published original checkpoint prefix."""
    with tarfile.open(ARCHIVE / "status.tar.gz") as archive:
        member = archive.getmember("status/status-capture.json")
        expected = decode((ARCHIVE / "latest-status.json").read_bytes())["capture_sha256"]
        with archive.extractfile(member) as handle:
            raw = handle.read()
        require(sha256(raw).hexdigest() == expected, "Published capture changed")
        published = decode(raw)
        for key in ("binary_sha256_from_checkpoint_catalogs", "text_sha256"):
            for name, pin in published[key].items():
                require(name in capture[key], f"Published artifact is missing: {name}")
                is_journal = name in {
                    f"production/worker-{lane}/{journal}.jsonl"
                    for lane in range(2) for journal in ("invocations", "timings")
                }
                if is_journal:
                    with archive.extractfile("status/" + name) as handle:
                        prior = handle.read()
                    require(sha256(prior).hexdigest() == pin and
                            relative_artifact(bundle, name).read_bytes().startswith(prior),
                            f"Published journal is not an append-only prefix: {name}")
                else:
                    require(capture[key][name] == pin, f"Published artifact fingerprint changed: {name}")
    return expected


def replay_actual(directory):
    script_root = Path("scripts/research/route-b")
    bundle = directory / "status"
    status_path = directory / "latest-status.json"
    joint_path = directory / "latest-joint.json"
    matrix_path = directory / "matrix-proof.json"
    local = directory / "local-replays"
    require(matrix_path.is_file() == local.is_dir(), "Matrix proof and local receipts must travel together")
    with TemporaryDirectory(prefix="tdcii-v194-b6-preflight-") as tmp:
        status_tmp, joint_tmp = (Path(tmp) / name for name in ("original.json", "joint.json"))
        commands = [
            [str(script_root / "audit-tdcii-v194-step065a-compact-status.py"), "replay",
             "--bundle", str(bundle), "--out", str(status_tmp)],
            [str(script_root / "audit-tdcii-v194-step065a-joint-status.py"),
             "--bundle", str(bundle), "--replayed-status", str(status_tmp), "--out", str(joint_tmp)],
        ]
        if matrix_path.is_file():
            commands[-1].extend(("--matrix-proof", str(matrix_path), "--local-replays", str(local)))
        for command in commands:
            completed = subprocess.run([sys.executable, "-B", *command], capture_output=True, text=True)
            require(completed.returncode == 0, "Independent compact recomputation failed: " + completed.stderr.strip())
        require(status_tmp.read_bytes() == status_path.read_bytes() and joint_tmp.read_bytes() == joint_path.read_bytes(),
                "Supplied actual preflight reports differ from independent replay")
    return bundle, decode(status_path.read_bytes()), decode(joint_path.read_bytes())


def preflight_actual(protocol, joint, directory, snapshot_pin, raw_root):
    """Check an actual committed compact snapshot, inventory full-evidence gaps, never issue a release."""
    bundle = directory / "status"
    capture_path = bundle / "status-capture.json"
    published = decode((ARCHIVE / "latest-status.json").read_bytes())["capture_sha256"]
    capture = read_pinned(capture_path, snapshot_pin or published)
    prior_pin = check_prior_prefix(bundle, capture)
    _, status, supplement = replay_actual(directory)
    capture_sha = digest(capture_path)
    require(status["capture_sha256"] == supplement["snapshot_capture_sha256"] == capture_sha and
            supplement["independent_status_sha256"] == digest(directory / "latest-status.json") and
            supplement["protocol_sha256"] == protocol["input_sha256"][JOINT_PROTOCOL] and
            supplement["formal_handoff_ready"] is False, "Unbound independently replayed reports")

    # The compact origin catalog is already verified by the existing executor audit.
    # Presence of independently rehashed bytes is recorded separately from proof.
    raw_missing = {name: [] for name in joint["frozen_centers"]}
    rehashed = Counter()
    for name, pin in capture["binary_sha256_from_checkpoint_catalogs"].items():
        relative = PurePosixPath(name)
        require(len(relative.parts) >= 5 and relative.parts[2] in raw_missing, f"Invalid original binary roster {name}")
        center = relative.parts[2]
        path = relative_artifact(raw_root, name) if raw_root is not None else None
        if path is not None and path.is_file():
            require(digest(path) == pin, f"Original binary artifact fingerprint changed: {name}")
            rehashed[center] += 1
        else:
            raw_missing[center].append(name)

    ledger = indexed(status["ledger"], lambda x: x["center"], joint["frozen_centers"], "actual center")
    required_pairs = {(model, family) for model in joint["models"] for family in joint["model_families"]}
    models, centers = set(joint["models"]), {}
    stages = protocol["b"]["stages"]
    proof_controls = set(protocol["b"]["independent_proof_controls"])
    for center in joint["frozen_centers"]:
        original = ledger[center]
        effective = supplement["centers"][center]
        got_directions = effective.get("directions", {})
        listed = effective.get("original_model_witness_rows", {})
        got_pairs = {(model, family) for model, members in listed.items() for family in members}
        require(set(got_directions) <= models and got_pairs <= required_pairs, f"Unexpected actual endpoint at {center}")
        failures = None
        if original["passed"] is False:
            path = relative_artifact(bundle, f"production/worker-{int(center[2:]) % 2}/{center}/receipt.json")
            raw = read_pinned(path, original["receipt_sha256"])
            failures = {}
            for stage in stages:
                member = path.parent / stage / "checkpoint.json"
                checkpoint_pin = raw["stage_checkpoint_sha256"][stage]
                checkpoint = read_pinned(member, checkpoint_pin)
                science_pin = checkpoint["artifacts_sha256"]["science.json"]
                science = read_pinned(member.parent / "science.json", science_pin)
                failures[stage] = {"passed": science["passed"], "checkpoint_sha256": checkpoint_pin,
                                   "scientific_payload_sha256": science_pin}
            failures["original_terminal_receipt_sha256"] = original["receipt_sha256"]
            failures["original_signs_and_gates"] = {
                model: {f: family["old_passed"] for f, family in row.items()} for model, row in listed.items()
            }
        models_missing_exact = sorted(model for model, row in got_directions.items()
                                      if row.get("needs_exact_interval_fallback", False))
        fresh_direction_pins = [model for model, row in got_directions.items() if "direct_factor_joint" in row]
        centers[center] = {
            "original_pass": original["passed"], "original_failure_record": failures,
            "terminal_receipt_sha256": original["receipt_sha256"],
            "missing_stages": [stage for stage in stages if stage not in original["completed_stages"]],
            "missing_direction_endpoints": sorted(models - set(got_directions)),
            "missing_model_endpoints": [list(pair) for pair in sorted(required_pairs - got_pairs)],
            "unresolved_direction_endpoints_requiring_exact_full_source_fallback": models_missing_exact,
            "archived_joint_direction_endpoints_in_budget": sorted(
                model for model, row in got_directions.items() if row["joint"]["passed"]
            ),
            "original_binary_catalog_members_rehashed_this_preflight": rehashed[center],
            "missing_original_binary_payloads_in_supplied_input": sorted(raw_missing[center]),
            "independent_control_raw_matrix_replay_required": center in proof_controls,
            "independent_control_raw_matrix_directions_in_this_compact_bundle": sorted(fresh_direction_pins),
            "compact_terminal_all_components_valid": effective.get("all_compact_components_pass"),
        }
    return {
        "scope": "actual_frozen_compact_preflight",
        "protocol_sha256": PIN, "implementation_sha256": digest(Path(__file__)),
        "capture_sha256": capture_sha, "published_capture_prefix_sha256": prior_pin,
        "original_and_joint_inputs_recomputed": True, "snapshot_capture_utc": status["capture_cutoff_utc"],
        "counts": status["counts"], "coverage": supplement["coverage"],
        "raw_root_supplied": raw_root is not None, "centers": centers,
        "release_blocks": [
            "This protocol admits only a compact preflight and synthetic complete-panel adjudication.",
            "Production admission requires two independent complete original-byte and numerical witnesses, "
            "a bound complete control panel, all resolved fallbacks, and a separately registered release receipt.",
        ],
        "formal_handoff_issued": False, "may_start_model_physical_retest": False,
        "held": protocol["held"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--bundle", type=Path)
    mode.add_argument("--preflight-actual", type=Path)
    parser.add_argument("--index-sha256")
    parser.add_argument("--snapshot-sha256")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--export-synthetic", type=Path)
    args = parser.parse_args()
    require((args.bundle is None) == (args.index_sha256 is None), "Bundle requires its independent index fingerprint")
    require(args.export_synthetic is None or args.self_test, "Synthetic fixture export requires self-test")
    require(args.preflight_actual is not None or (args.snapshot_sha256 is None and args.raw_root is None),
            "Only actual preflight accepts snapshot and raw input paths")
    protocol, joint, previous = load_protocol(args.protocol)
    if args.preflight_actual is not None:
        result = preflight_actual(protocol, joint, args.preflight_actual, args.snapshot_sha256, args.raw_root)
    elif args.self_test:
        result = self_test(protocol, joint, previous, args.export_synthetic)
    else:
        result = adjudicate(protocol, joint, previous, args.bundle, args.index_sha256)
    with args.out.open("x") as receipt:
        json.dump(result, receipt, indent=2, sort_keys=True, allow_nan=False)
        receipt.write("\n")
    print("B5/B6 engineering checks complete. Production handoff remains unsigned.")


if __name__ == "__main__":
    main()
