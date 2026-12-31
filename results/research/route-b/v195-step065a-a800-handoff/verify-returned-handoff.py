#!/usr/bin/env python3
"""Check a returned 06.5a.3/.4 receipt against independently replayed text and origin lineage."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import runpy

ENTRY = Path("scripts/research/route-b/verify-tdcii-v195-step065a-actual-handoff.py")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--origin-rehash", type=Path, required=True)
    parser.add_argument("--signed-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entry = runpy.run_path(str(ENTRY))
    contract, inherited, parent, joint, original = entry["bind_contract"]()
    status_path = args.evidence / "status/status-capture.json"
    capture_pin = sha(status_path)
    receipt = original["read"](args.signed_receipt)
    compact = inherited["preflight_actual"](parent, joint, args.evidence, capture_pin, None)
    report = original["read"](args.evidence/"latest-joint.json")
    origin = original["read"](args.origin_rehash)
    origin_inventory = entry["verify_origin_inventory"](
        (original["read"](status_path), capture_pin, status_path.parent), origin, joint, original)
    controls = entry["check_b4"](compact, report, original, joint, contract)
    endpoints = entry["summarize_endpoints"](compact, report, joint, contract)
    counts = Counter(t["supplemental_sign"] for row in endpoints.values()
                     for model in row["model_intervals"].values() for t in model.values())
    check(sum(counts.values()) == 1248 and not counts["unresolved"], "Incomplete signed endpoint panel")
    original["require_fields"](receipt, {
        "schema":contract["result_schema"],"protocol_sha256":entry["PIN"],
        "implementation_sha256":sha(ENTRY),"scope":entry["SCOPE"],
        "snapshot_capture_sha256":capture_pin,"snapshot_cutoff_utc":compact["snapshot_capture_utc"],
        "numerical_handoff_issued":True,"may_start_model_physical_retest":False,
        "formal_streams_opened":False,"held":contract["held"],"counts":compact["counts"],
        "coverage":report["coverage"],"missing":{"terminals":0,"directions":0,"model_endpoints":0},
        "independent_origin_rehash_sha256":sha(args.origin_rehash),"original_rehash":origin_inventory,
        "matrix_control_direction_counts":controls,"model_endpoints":endpoints,
        "recomputed_model_signs":dict(counts),
    }, args.signed_receipt)
    packet = original["read"](args.evidence/"latest-status.json")
    row_fields=("center","layer","completed_stages","receipt_sha256","passed","numeric",
                "compute_wall_seconds","reuse_validation_wall_seconds","interrupted_wall_seconds")
    expected={r["center"]:tuple(r[name] for name in row_fields) for r in packet["ledger"]}
    origin_audit=receipt["original_byte_audit"]
    original["require_fields"](origin_audit,{"expected_centers":52,"expected_draw_pairs":832,
        "new_random_draws":0,"counts":packet["counts"]},args.signed_receipt)
    reread=origin_audit["rows"]
    check(len(reread)==52 and all(r["unavailable_compact_artifacts"]==0 for r in reread),
          "The origin audit lacks a full byte replay")
    check({r["center"]:tuple(r[name] for name in row_fields) for r in reread}==expected,
          "The original-byte receipt and independent terminal ledger disagree")
    values=[x.get("direct_factor_joint",x["joint"]) for c in report["centers"].values()
            for x in c["directions"].values()]
    check(len(values)==312,"Incomplete direction panel")
    result={
        "schema":"tdcii-v195-returned-numerical-handoff-replay-v1","scope":"transport and numeric replay",
        "capture_cutoff_utc":compact["snapshot_capture_utc"],"capture_sha256":capture_pin,
        "complete_mode_receipt_sha256":sha(args.signed_receipt),"origin_rehash_sha256":sha(args.origin_rehash),
        "counts":compact["counts"],"coverage":report["coverage"],"recomputed_model_signs":dict(counts),
        "maximum_effective_direction_bounds":{k:max(x[k] for x in values)
              for k in ("whitening_upper_over_q","total_upper_over_q")},
        "origin_rehash":origin_inventory, "local_binary_payloads_rehashed":False,
        "server_numerical_handoff_verified":True,"held":contract["held"],
    }
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
