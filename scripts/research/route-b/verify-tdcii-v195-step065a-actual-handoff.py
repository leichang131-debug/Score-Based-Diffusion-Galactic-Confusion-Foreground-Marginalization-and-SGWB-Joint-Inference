#!/usr/bin/env python3
"""Audit the actual rebuilt-bank development A .3/.4 panel using immutable originals."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
import runpy
import sys

ROUTE = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b")
RESULTS = Path("results/research/route-b")
CONTRACT = CONFIG / "v195-step065a-handoff/protocol.json"
PARENT = CONFIG / "v194-step065a-bc-readiness/protocol.json"
ORIGINAL_PLAN = CONFIG / "v193-step065a/formal-executor.json"
B4 = RESULTS / "v194-step065a-joint-whitening"
PROOF = RESULTS / "v194-step065a-joint-whitening-followup"
PILOT = RESULTS / "v193-step065a-formal-execution/control-checkpoint/pilot"
ENTRY = ROUTE / "verify-tdcii-v194-step065a-final-handoff.py"
ORIGINAL = ROUTE / "audit-tdcii-v193-step065a-formal.py"
SCOPE = "rebuilt_bank_development_a_numerical_panel"
PIN = "fbd6d49dfca892bb5b0054b9b010ccfb620554bbf81917fd162942e8211300f8"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind_contract():
    inherited = runpy.run_path(str(ENTRY))
    read_pinned, digest = inherited["read_pinned"], inherited["digest"]
    contract = read_pinned(CONTRACT, PIN)
    require(contract["scope"] == SCOPE, "Wrong numerical handoff scope")
    for name, expected in contract["sha256"].items():
        require(digest(Path(name)) == expected, f"Changed frozen dependency: {name}")
    parent, joint, _ = inherited["load_protocol"](PARENT)
    original = runpy.run_path(str(ORIGINAL))
    require(joint["frozen_centers"] == original["CENTERS"] and
            joint["inherited_thresholds"] == original["THRESHOLDS"] and
            contract["thresholds"] == parent["thresholds"] and contract["held"] == original["HOLDS"],
            "Inherited center, scope or threshold identities changed")
    baseline = contract["denominator"]
    require(baseline == {
        "centers": len(joint["frozen_centers"]), "stages_per_center": len(original["STAGES"]),
        "directions": parent["b"]["directions"], "model_endpoints": parent["b"]["model_endpoints"],
        "coordinate_diagonal_per_center": parent["b"]["diagonal_coordinates"],
        "coordinate_strict_mixed_per_center": parent["b"]["strict_upper_coordinates"],
        "pairs": 16 * len(joint["frozen_centers"]),
        "raw_direction_controls": len(parent["b"]["independent_proof_controls"]) * len(joint["models"]),
    }, "Frozen panel denominator changed")
    return contract, inherited, parent, joint, original


def present_root(root):
    require(root.is_dir() and not root.is_symlink(), f"Evidence root missing or redirected: {root}")


def verify_origin_inventory(capture, report, joint, original):
    """Reconstruct the complete origin byte roster from the snapshot and stage manifests."""
    fields, sha = (original[k] for k in ("require_fields", "valid_sha"))
    cap, snapshot_pin, root = capture
    fields(report, {"schema": "tdcii-v194-step065a-origin-stage-rehash-v1",
                    "snapshot_capture_sha256": snapshot_pin}, "origin rehash")
    require(set(report["centers"]) == set(joint["frozen_centers"]), "Origin rehash lacks the 52-center roster")
    text, binary = cap["text_sha256"], cap["binary_sha256_from_checkpoint_catalogs"]
    require(set(text).isdisjoint(binary), "Overlapping binary and text inventory")
    manifest = text | binary
    listed_binary, stage_count, file_count = {}, 0, 0
    for center in joint["frozen_centers"]:
        lane = int(center[2:]) % 2
        center_root = f"production/worker-{lane}/{center}"
        stages = report["centers"][center]
        require(set(stages) == set(original["STAGES"]), f"Incomplete origin stages at {center}")
        for stage in original["STAGES"]:
            stage_root = f"{center_root}/{stage}"
            check_name = f"{stage_root}/checkpoint.json"
            fields(stages[stage], {"checkpoint_sha256": sha(text[check_name])}, check_name)
            checkpoint = original["read"](original["inside"](root, check_name))
            pins = checkpoint["artifacts_sha256"]
            fields(stages[stage], {"files_sha256": pins}, check_name)
            stage_count += 1
            for leaf, pin in pins.items():
                path = f"{stage_root}/{leaf}"
                require(manifest.get(path) == sha(pin), f"Foreign origin artifact {path}")
                if path in binary:
                    listed_binary[path] = pin
                file_count += 1
    require(listed_binary == binary, "Origin rehash lacks binary manifest members")
    return {"stages": stage_count, "artifacts": file_count, "binary_artifacts": len(listed_binary)}


def confirm_original_bytes(capture, root, joint, original, inherited):
    """Rehash actual files and use the frozen original independent numerical auditor."""
    present_root(root)
    require(root.name == "production", "Point to the original production directory")
    plan, jobs, plan_pin = original["verify_registration"](ORIGINAL_PLAN)
    pilot = original["verify_pilot"](PILOT, plan, plan_pin, jobs, allow_compact=True)
    bundle, _, _ = capture
    # Verify frozen text against the actual input independently of the compact replayer.
    # The original auditor below rehashes all binary files from the stage catalogs.
    for path, pin in bundle["text_sha256"].items():
        target = inherited["relative_artifact"](root.parent, path)
        require(original["digest"](target) == pin, f"Snapshot no longer binds original text {path}")
    result = original["verify_production"](root, plan, plan_pin, jobs, allow_compact=False,
                                          allow_partial=False, pilot_receipt_sha=pilot["receipt_sha256"])
    require(result["expected_centers"] == len(joint["frozen_centers"]) and
            result["expected_draw_pairs"] == 832 and result["new_random_draws"] == 0,
            "Original center, pair or stream denominator changed")
    require(result["counts"]["in_progress"] == result["counts"]["not_started"] == 0 and
            all(row["unavailable_compact_artifacts"] == 0 for row in result["rows"]),
            "Original full byte replay is incomplete")
    require({row["center"]: (row["completed_stages"], row["receipt_sha256"]) for row in result["rows"]} ==
            {center: (row["completed_stages"], row["receipt_sha256"])
             for center, row in bundle["checkpoint_inventory"].items()}, "Original terminal lineage differs")
    return result


def interval_sign(bounds):
    a, b = map(Fraction, bounds)
    require(a <= b, "Invalid signed interval")
    return "positive" if a > 0 else "negative" if b < 0 else "unresolved"


def check_direction(proof, independent, thresholds):
    """Match the independent Fraction/Decimal enclosure and apply each numerical cap."""
    for family, key in (("whitening", "white"), ("total", "total")):
        require(Fraction(proof[f"{family}_upper_over_q"]) >= Fraction(independent[key]) >= 0,
                "Directional joint bound fails to enclose independent arithmetic")
        require(Fraction(proof[f"{family}_upper_over_q"]) <= Fraction(thresholds[f"{family}_relative"]),
                f"Supplemental {family} bound exceeds original budget")
    require(all(proof[k] is True for k in
                ("source_pass", "arithmetic_pass", "whitening_pass", "total_pass", "passed")),
            "Directional conjunctive numeric budget failed")


def check_b4(preflight, supplemental, original, joint, contract):
    """Bind the seven separately archived independent raw-matrix control replays."""
    review = original["read"](B4 / "joint-direction-review.json")
    first = original["read"](B4 / "local-matrix-verification.json")["centers"]
    second = original["read"](PROOF / "matrix-proof.json")["centers"]
    require(set(first).isdisjoint(second) and
            set(first) | set(second) == set(joint["control_centers"] + joint["failed_centers"]),
            "Independent raw control set changed")
    proofs = first | second
    latest_joint = original["read"](PROOF / "latest-joint.json")
    resolved = {}
    for center in joint["control_centers"] + joint["failed_centers"]:
        matrix = proofs[center]
        require(matrix["matching_reconstructed_covariance"] is True and
                matrix["stationary_positivity"]["positive_definite"] is True and
                matrix["kappa"] == 1 and set(matrix["q_direction_by_model"]) == set(joint["models"]),
                f"Independent raw matrix control fails at {center}")
        if center in joint["control_centers"]:
            rows = review["controls"][center]["directions"]
        elif center == "a-004":
            require(preflight["centers"][center]["original_pass"] is False, "Original a-004 failure changed")
            rows = review["development_a_snapshot"][center]["directions"]
        else:
            require(preflight["centers"][center]["original_pass"] is False, f"Original failure changed: {center}")
            rows = supplemental["centers"][center]["directions"]
            for model in joint["models"]:
                prior = latest_joint["centers"][center]["directions"][model]
                for key in ("direct_factor_joint", "direct_factor_decimal", "direct_factor_signed_interval"):
                    require(rows[model][key] == prior[key], f"Original matched-matrix replay changed at {center}/{model}")
        require(set(rows) == set(joint["models"]), f"Incomplete B4 directions at {center}")
        for row in rows.values():
            check_direction(row["direct_factor_joint"], row["direct_factor_decimal"], contract["thresholds"])
        resolved[center] = len(rows)
    return resolved


def summarize_endpoints(preflight, supplemental, joint, contract):
    """Require every registered arithmetic decision, retaining original signs and losses."""
    dispositions = {}
    for center in joint["frozen_centers"]:
        state = supplemental["centers"][center]
        roster = preflight["centers"][center]
        require(not any(roster[k] for k in ("missing_stages", "missing_direction_endpoints", "missing_model_endpoints")),
                f"Missing stage or endpoint denominator at {center}")
        require(state["independent_coordinate_and_other_families_passed"] is True,
                f"Original full-coordinate or non-directional numerical gate fails at {center}")
        models = {}
        for model in joint["models"]:
            row = state["directions"][model]
            if "direct_factor_joint" in row:
                check_direction(row["direct_factor_joint"], row["direct_factor_decimal"], contract["thresholds"])
            else:
                check_direction(row["joint"], row["independent_decimal"], contract["thresholds"])
            intervals = state["original_model_witness_rows"][model]
            passed = {}
            for family in joint["model_families"]:
                old = intervals[family]
                bounds = row["effective_signed_interval"] if family == "direction" else old["old_interval"]
                sign = interval_sign(bounds)
                require(sign != "unresolved", f"Full-source exact contraction still needed at {center}/{model}/{family}")
                if family == "direction":
                    require(row["sign_after_joint_envelope"] == sign and row["needs_exact_interval_fallback"] is False,
                            f"Directional interval contradiction at {center}/{model}")
                else:
                    require(old["old_passed"] is True, f"Original non-directional budget fails at {center}/{model}/{family}")
                passed[family] = {"original_sign": old["old_sign"], "original_pass": old["old_passed"],
                                  "supplemental_sign": sign, "interval": bounds}
            models[model] = passed
        require(state["all_compact_components_pass"] is True, f"Supplemental numerical gate fails at {center}")
        dispositions[center] = {"terminal_sha256": state["terminal_sha256"], "original_pass": state["original_pass"],
                                "original_failure": roster["original_failure_record"], "model_intervals": models}
    return dispositions


def run(args):
    contract, inherited, parent, joint, original = bind_contract()
    present_root(args.evidence)
    expected_snapshot = original["valid_sha"](args.snapshot_sha256)
    compact = inherited["preflight_actual"](parent, joint, args.evidence, expected_snapshot, None)
    supplemental = original["read"](args.evidence / "latest-joint.json")
    no_release = {
        "numerical_handoff_issued": False,
        "may_start_model_physical_retest": False,
        "formal_streams_opened": False,
    }
    observed = compact["coverage"]
    registered = contract["denominator"]
    active = compact["counts"]["in_progress"] + compact["counts"]["not_started"]
    result = {"schema": contract["result_schema"], "scope": SCOPE, "protocol_sha256": PIN,
              "implementation_sha256": original["digest"](Path(__file__)),
              "snapshot_capture_sha256": compact["capture_sha256"],
              "snapshot_cutoff_utc": compact["snapshot_capture_utc"], "held": contract["held"],
              "counts": compact["counts"], "coverage": observed, **no_release,
              "missing": {"terminals": active, "directions": registered["directions"] - observed["directions_available"],
                          "model_endpoints": registered["model_endpoints"] - observed["terminal_model_intervals_available"]},
              "compact_binary_pins": sum(len(row["missing_original_binary_payloads_in_supplied_input"])
                                         for row in compact["centers"].values())}
    if args.action == "preflight":
        result["engineering_preflight_only"] = True
        return result
    require(active == 0 and result["missing"] == {"terminals": 0, "directions": 0, "model_endpoints": 0},
            f"Incomplete actual panel: {result['missing']}")
    prefix = args.evidence / "status"
    cap = inherited["read_pinned"](prefix / "status-capture.json", expected_snapshot)
    capture = (cap, expected_snapshot, prefix)
    origin_proof = inherited["read_pinned"](args.origin_rehash, args.origin_rehash_sha256)
    byte_counts = verify_origin_inventory(capture, origin_proof, joint, original)
    require(set(original["read"](args.evidence / "matrix-proof.json")["centers"]) == {"a-008", "a-022"},
            "The frozen production matrix proofs require exactly a-008 and a-022")
    controls = check_b4(compact, supplemental, original, joint, contract)
    dispositions = summarize_endpoints(compact, supplemental, joint, contract)
    originals = confirm_original_bytes(capture, args.production, joint, original, inherited)
    require(originals["counts"] == compact["counts"], "Independent original byte replay disposition changed")
    require(all(row["passed"] is dispositions[row["center"]]["original_pass"] for row in originals["rows"]),
            "Original failure dispositions disagree")
    require(set(joint["failed_centers"]) <= {c for c, row in dispositions.items() if row["original_pass"] is False},
            "An original failure would be lost")
    endpoints = Counter(x["supplemental_sign"] for row in dispositions.values()
                        for model in row["model_intervals"].values() for x in model.values())
    require(sum(endpoints.values()) == registered["model_endpoints"] and
            sum(controls.values()) == registered["raw_direction_controls"], "Numerical panel counts changed")
    result.update({"independent_origin_rehash_sha256": args.origin_rehash_sha256, "original_rehash": byte_counts,
                   "original_byte_audit": originals, "matrix_control_direction_counts": controls,
                   "model_endpoints": dispositions, "recomputed_model_signs": dict(endpoints),
                   "numerical_handoff_issued": True})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    preflight, complete = (action.add_parser(mode) for mode in ("preflight", "complete"))
    for sub in (preflight, complete):
        sub.add_argument("--evidence", type=Path, required=True)
        sub.add_argument("--snapshot-sha256", required=True)
        sub.add_argument("--out", type=Path, required=True)
    complete.add_argument("--production", type=Path, required=True)
    complete.add_argument("--origin-rehash", type=Path, required=True)
    complete.add_argument("--origin-rehash-sha256", required=True)
    args = parser.parse_args()
    inputs = (args.evidence,) if args.action == "preflight" else (args.evidence, args.production)
    require(not any(args.out.resolve().is_relative_to(root.resolve()) for root in inputs),
            "Write to a separate audit directory")
    result = run(args)
    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print("Complete numerical handoff independently verified." if result["numerical_handoff_issued"]
          else "Compact preflight reproduced. No numerical handoff issued.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as error:
        sys.exit(f"06.5a handoff rejected: {error}")
