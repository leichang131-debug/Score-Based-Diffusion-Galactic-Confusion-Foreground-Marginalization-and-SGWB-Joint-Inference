#!/usr/bin/env python3
"""Recompute joint 06.5a whitening gates from an independently replayed compact snapshot."""

import argparse
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


ROUTE = Path("scripts/research/route-b")
STATUS = Path(__file__).parent / "audit-tdcii-v194-step065a-compact-status.py"
JOINT = ROUTE / "audit-tdcii-v194-step065a-joint-whitening.py"
LEDGER = ROUTE / "audit-tdcii-v194-step065a-archive-ledger.py"
CONFIG = Path("configs/research/route-b/v194-step065a-joint-whitening/protocol.json")
RECEIPTS = Path("results/research/route-b/v194-step065a-joint-whitening")
PREDECESSOR = RECEIPTS / "verification.json"
PREDECESSOR_SHA256 = "8f843de544320c6ecf1354980b9d2d4d46f78bbe02dd36289b29025c06a93781"


def matrix_witness(verifier, proof, protocol):
    require, decode, digest = (verifier[k] for k in ("require", "decode", "digest"))
    data = decode(proof.read_bytes())
    require(data["schema"] == "tdcii-v194-step065a-local-raw-matrix-verification-v1"
            and data["protocol_sha256"] == protocol["sha256"], "Wrong matrix proof protocol")
    for name, expected in data["implementation_sha256"].items():
        require(Path(name).name == name and digest(ROUTE / name) == expected, "Matrix proof code changed")
    return data["centers"]


def proof_passes(check, row, limits, where):
    names = ("source_pass", "whitening_pass", "arithmetic_pass", "total_pass", "passed")
    check(all(type(row[name]) is bool for name in names), f"Malformed gate at {where}")
    check(row["whitening_pass"] is (row["whitening_upper_over_q"] <= limits["whitening_relative"])
          and row["total_pass"] is (row["total_upper_over_q"] <= limits["total_relative"])
          and row["passed"] is all(row[name] for name in names[:-1]), f"Gate contradicts envelope at {where}")
    return row["passed"]


def compare_intervals(check, direction, prior, where):
    low, high = (Fraction(x) for x in direction)
    old_low, old_high = (Fraction(x) for x in prior)
    check(old_low <= low <= high <= old_high, f"Supplemental interval exceeds original enclosure: {where}")
    return "positive" if low > 0 else "negative" if high < 0 else "unresolved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--replayed-status", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-replays", type=Path)
    parser.add_argument("--matrix-proof", type=Path)
    args = parser.parse_args()
    require_dir = Path(args.bundle)
    state = runpy.run_path(str(STATUS))
    verifier = runpy.run_path(str(JOINT))
    old = runpy.run_path(str(LEDGER))
    check, digest, decode = (verifier[k] for k in ("require", "digest", "decode"))
    check((args.local_replays is None) == (args.matrix_proof is None), "Pass matrix proof and replay receipts together")
    check(digest(PREDECESSOR) == PREDECESSOR_SHA256, "Previous 06.5a.4 evidence manifest changed")
    for name, expected in decode(PREDECESSOR.read_bytes())["files_sha256"].items():
        check(digest(Path(name)) == expected, f"Predecessor evidence differs: {name}")
    protocol = decode(CONFIG.read_bytes())
    protocol["sha256"] = digest(CONFIG)
    for name, expected in protocol["inputs_sha256"].items():
        check(digest(Path(name)) == expected, f"Changed frozen input {name}")
    limits = verifier["LIMITS"]
    check(protocol["inherited_thresholds"] == limits and len(protocol["frozen_centers"]) == 52,
          "Changed development denominator or inherited gates")

    with TemporaryDirectory() as tmp:
        ledger_path = Path(tmp) / "independent-status.json"
        state["recheck"](SimpleNamespace(bundle=require_dir, pilot=state["PILOT"], out=ledger_path))
        check(ledger_path.read_bytes() == args.replayed_status.read_bytes(), "Supplied status does not reproduce")
    status = decode(args.replayed_status.read_bytes())
    check(status["counts"]["failed"] >= 3 and
          set(protocol["failed_centers"]) <= set(status["centers_by_status"]["failed"]),
          "A frozen failure lacks its original disposition")
    runner = decode(Path("configs/research/route-b/v193-step065a/protocol.json").read_bytes())["physical_runner"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([
        runner["tail_projection_root"], runner["root_roles"]["diagnostic_projection"]])))
    probes = rng.standard_normal((protocol["probes"], protocol["dimension"]))[:, np.arange(protocol["dimension"])]
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    receiver = BytesIO()
    np.save(receiver, probes, allow_pickle=False)
    probe_sha = sha256(receiver.getvalue()).hexdigest()
    geometry = verifier["probe_geometry"](probes)
    matrices = matrix_witness(verifier, args.matrix_proof, protocol) if args.matrix_proof else {}
    covered = dict.fromkeys(("directions_available", "joint_directions_in_budget", "raw_joint_directions_in_budget",
                            "terminal_model_intervals_available", "terminal_model_intervals_in_budget",
                            "terminal_centers_all_components_valid"), 0)
    output = {}
    for row in status["ledger"]:
        center, stages = row["center"], row["completed_stages"]
        lane = int(center[2:]) % 2
        root = args.bundle / "production" / f"worker-{lane}" / center
        terminal = row["passed"] is not None
        item = dict(terminal_sha256=row["receipt_sha256"], completed_stages=stages, original_pass=row["passed"],
                    formal_supplemental_receipt_issued=False)
        output[center] = item
        if "contraction" not in stages:
            continue
        matrix = matrices.get(center)
        raw_paths = args.local_replays if matrix else None
        if matrix:
            check((raw_paths / center / "receipt.json").is_file(), f"Missing raw direction replay for {center}")
        panel = verifier["panel"](protocol, geometry, probe_sha, lambda path: (root / path).read_bytes(),
                                   center, False, raw_paths, matrix)
        item["archive_receipt_sha256"] = panel["archive_receipt_sha256"]
        item["local_replay_sha256"] = panel["local_replay_sha256"]
        item["directions"] = panel["directions"]
        families = {}
        contraction = decode((root / "contraction/science.json").read_bytes())
        coord_gate = None
        if terminal:
            coordinates = decode((root / "coordinates/science.json").read_bytes())
            numeric = decode((root / "coordinates/coordinates.json").read_bytes())
            families, _, _, independent = old["production_endpoints"](numeric, contraction, protocol["models"])
            _, cells_pass = old["validate_cells"](numeric)
            old["validate_fixed_y"](contraction["fixed_y"])
            coord_gate = (independent == 12 and cells_pass
                          and all(families[m][f]["old_passed"] for m in protocol["models"]
                                  for f in protocol["model_families"] if f != "direction"))
        for model in protocol["models"]:
            witness = item["directions"][model]
            joint_ok = proof_passes(check, witness["joint"], limits, f"{center}/{model}/joint")
            raw_ok = False
            if "direct_factor_joint" in witness:
                raw_ok = proof_passes(check, witness["direct_factor_joint"], limits, f"{center}/{model}/direct")
            chosen, direction_ok = ("direct_factor_signed_interval", raw_ok) if matrix else ("signed_interval", joint_ok)
            covered["directions_available"] += 1
            covered["joint_directions_in_budget"] += joint_ok
            covered["raw_joint_directions_in_budget"] += raw_ok
            if terminal:
                original = families[model]["direction"]["old_interval"]
                witness["effective_signed_interval"] = witness[chosen]
                witness["sign_after_joint_envelope"] = compare_intervals(check, witness[chosen], original,
                                                                       f"{center}/{model}")
                witness["needs_exact_interval_fallback"] = witness["sign_after_joint_envelope"] == "unresolved"
                for family in protocol["model_families"]:
                    covered["terminal_model_intervals_available"] += 1
                    if family == "direction":
                        ok = direction_ok and not witness["needs_exact_interval_fallback"]
                    else:
                        ok = families[model][family]["old_passed"]
                    covered["terminal_model_intervals_in_budget"] += ok

        if terminal:
            item["independent_coordinate_and_other_families_passed"] = coord_gate
            item["original_model_witness_rows"] = families
            item["all_compact_components_pass"] = bool(coord_gate and all(
                ((w["direct_factor_joint"] if matrix else w["joint"])["passed"]
                 and not w["needs_exact_interval_fallback"]) for w in item["directions"].values()))
            covered["terminal_centers_all_components_valid"] += item["all_compact_components_pass"]

    result = {
        "schema": "tdcii-v194-step065a-joint-compact-followup-v1", "scope": "Compact frozen stage arithmetic and identified local matrix evidence",
        "snapshot_capture_sha256": status["capture_sha256"], "snapshot_cutoff_utc": status["capture_cutoff_utc"],
        "independent_status_sha256": digest(args.replayed_status), "protocol_sha256": protocol["sha256"],
        "implementation_sha256": digest(Path(__file__)), "prior_experiment_manifest_sha256": PREDECESSOR_SHA256,
        "thresholds": limits, "formal_handoff_ready": False, "formal_supplemental_receipt_issued": False,
        "may_start_model_physical_retest": False,
        "expected": {"centers": 52, "directions": 312, "model_intervals": 1248},
        "counts": status["counts"], "coverage": covered, "centers": output,
        "probe_sha256": probe_sha, "spectral_row_sum_upper": verifier["float_upper"](geometry.lambda_upper),
        "matrix_proof_sha256": digest(args.matrix_proof) if args.matrix_proof else None,
        "priority_matrix_replay_in_budget": sorted(center for center in protocol["failed_centers"]
                                                  if center in matrices and bool(output[center].get("directions")) and
                                                  all(w["direct_factor_joint"]["passed"]
                                                      for w in output[center]["directions"].values())),
        "retained_holds": {k: status[k] for k in ("original_sha256_gate_passed", "historical_source_forward_error_certified",
                                                "held_out_physical_confirmation_opened", "sealed_streams",
                                                "legacy_sampling", "new_observation_draws")},
        "handoff_limit": "Transcript of committed evidence. Raw binary lineage across the complete enrolled panel and separate supplemental adjudication are required.",
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"counts": status["counts"], "coverage": covered, "formal_handoff_ready": False}, sort_keys=True))


if __name__ == "__main__":
    main()
