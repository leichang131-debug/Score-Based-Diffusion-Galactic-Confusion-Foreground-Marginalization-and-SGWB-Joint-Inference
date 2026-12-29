#!/usr/bin/env python3
"""Independently adjudicate a recovery test halted by a numerical FAIL."""

import argparse
import json
from pathlib import Path
import runpy

AUDITOR = Path("scripts/research/route-b/audit-tdcii-v193-step065a-formal.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("registration", "pilot", "out"):
        p.add_argument("--"+key,type=Path, required=True)
    p.add_argument("--allow-compact", action="store_true")
    args = p.parse_args()
    a = runpy.run_path(str(AUDITOR))
    exact_checks = a["check"]
    plan = a["read"](args.registration)
    plan_sha = a["digest"](args.registration)
    # This archived plan refers to the pre-fix executor binary pins, so verify
    # the auditor and immutable evidence with an independent exact plan hash.
    exact_checks(plan["independent_auditor_sha256"] == a["digest"](AUDITOR), "Changed independent auditor")
    a["check_holds"](plan,args.registration)
    a["require_fields"](plan, {"schema":"tdcii-v193-step065a-formal-executor-plan-v1",
                             "thresholds":a["THRESHOLDS"], "centers":a["CENTERS"], "stages":a["STAGES"],
                             "baseline_protocol_sha256":a["digest"](a["CONFIG"]),
                             "baseline_adjudication_sha256":a["digest"](a["BASELINE_DECISION"]),
                             "inventory_sha256":a["digest"](a["INVENTORY"]), "custody_sha256":a["digest"](a["CUSTODY"])},
                        args.registration)
    jobs = {row["id"]:row for row in a["read"](a["INVENTORY"])["jobs"]}
    root, center = args.pilot, plan["pilot_center"]
    interruption_path = root/"interruption.json"
    interruption = a["read"](interruption_path)
    a["require_fields"](interruption, {"returncode":-15,"signal":15,"stage":"coordinates",
                                     "completed_before_signal":["chart","contraction"]}, interruption_path)
    marker_dir = root / "resumed" / center / f".abandoned-{interruption['partial_attempt_name'][1:]}"
    proof = a["inside"](marker_dir, interruption["marker"])
    exact_checks(a["digest"](proof)==interruption["marker_sha256"],"Changed interrupted stage marker")
    log = {}
    for name in ("continuous","resumed"):
        folder = root / name
        a["verify_run_registration"](folder,plan,plan_sha,"pilot",[center])
        result = a["read_center"](folder, plan, plan_sha, center, jobs[center], allow_prefix=name=="resumed",
                                allow_compact=args.allow_compact)
        timings, events = a["audit_timings"](folder/"timings.jsonl",{center:result},
                                           allow_partial=name=="resumed")
        a["audit_invocations"](folder, "pilot", allow_incomplete=name=="resumed")
        log[name] = {"stages":result["completed"],"numerics":result["numeric"],
                    "numeric_passed":result["scientific_passed"],"center_receipt_sha256":result["receipt_sha256"],
                    "completed_stage_sha256":result["stage_checkpoint_sha256"],
                    "omitted_binary_artifacts":len(result["compact_artifacts_without_local_bytes"]),
                    "timing":timings[center],
                    "recovery_events":{stage:[x["action"] for x in rows] for stage,rows in events[center].items()}}
    exact_checks(log["continuous"]["numeric_passed"] is False, "A numerically failed continuous test was expected")
    expected = interruption["prefix_checkpoint_sha256"]
    exact_checks(all(expected[stage] == log["resumed"]["completed_stage_sha256"][stage]
                     and log["resumed"]["recovery_events"][stage] == ["computed", "reused"]
                     for stage in interruption["completed_before_signal"]),
                "Old pilot did not exactly reuse both completed stages")
    exact_checks(log["resumed"]["recovery_events"]["coordinates"][:2] ==
                ["interrupted","recovered_partial"],"Unexpected interrupted-stage events")
    out = {"schema":"tdcii-v193-step065a-formal-negative-pilot-independent-v1",
           "plan_sha256":plan_sha,"interruption_sha256":a["digest"](interruption_path),
           "implementation_sha256":a["digest"](Path(__file__)),
           "continuous_pilot_qualifies":False,"production_admission":False,
           "production_examined":False,"pilot_runs":log,**a["HOLDS"]}
    with args.out.open("x") as file:
        json.dump(out,file,indent=2,allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
