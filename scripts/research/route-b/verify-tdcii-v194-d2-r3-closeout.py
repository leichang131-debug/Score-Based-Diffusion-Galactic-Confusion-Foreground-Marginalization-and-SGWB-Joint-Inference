#!/usr/bin/env python3
"""Audit the round-three stage receipts and D3 admission."""

from __future__ import annotations

import argparse
from pathlib import Path

from tdcii_v194_d2_r3_common import (
    PROTOCOL_SHA256, digest, load_protocol, read_json, require, validate_selection, write_json,
)
from tdcii_v194_d2_r3_selection import comparison, selection_record, validate_runner


PREFLIGHT = Path("results/research/route-b/v194-step065a-bc-readiness/b-actual-preflight.json")
PRIOR_CLOSEOUT = Path("results/research/route-b/v194-step065a-d2-round2/closeout.json")


def run(protocol_path, advance, lock_path, confirmation_path):
    p=load_protocol(protocol_path)
    saved=read_json(lock_path)
    require(saved==selection_record(p,advance), "D2 selection lock does not reproduce")
    bundle=advance.parent
    require(bundle.resolve()==lock_path.parent.resolve(),"Foreign selection bundle")
    prior=read_json(PRIOR_CLOSEOUT)
    require(prior["existing_raw_box_gram_failure_preserved"] is True
            and prior["weak_development_positive_candidate_selected"] is False,
            "Prior D2 verdict changed")
    confirmation={"opened":False,"passed":False,"reason":"No positive candidate passed frozen development screen"}
    if saved["confirmation_allowed"]:
        validate_selection(lock_path,p,advance)
        require(confirmation_path is not None,"Selected candidate still needs independent confirmation")
        arm=saved["candidate"]["arm"]
        n=saved["confirmation_replicates_per_cell"]
        arms=["baseline","uniform",arm]
        receipt=validate_runner(p,advance,confirmation_path,"confirmation",arms,n)
        dev=read_json(bundle/"weak-development.json")
        dev_seeds={row["episode_seed"] for rows in dev["families"].values() for row in rows}
        conf_seeds={row["episode_seed"] for rows in receipt["families"].values() for row in rows}
        require(not (dev_seeds & conf_seeds) and receipt["selection_sha256"]==digest(lock_path),
                "Confirmation stream or lock differs")
        restore=receipt["recovery"]
        require(restore["exact_fresh_process"] is True and restore["checked_arms"]==arms
                and restore["step"]==p["adam"]["interrupt_after"],
                "Confirmation must exactly recover every locked arm")
        metrics=comparison(receipt["families"],p["acceptance"],arm)
        confirmation={"opened":True,"passed":metrics["passed"],"sha256":digest(confirmation_path),"metrics":metrics}
    else:
        require(confirmation_path is None and not (bundle/"weak-confirmation.json").exists(),
                "Independent confirmation is sealed without a qualified candidate")
    state=read_json(PREFLIGHT)
    require(state["formal_handoff_issued"] is False and state["may_start_model_physical_retest"] is False,
            "A new formal handoff requires another D3 admission review")
    coverage=state["coverage"]
    return {
        "schema":"tdcii-v194-d2-round3-closeout-v1","protocol_sha256":PROTOCOL_SHA256,
        "advance_sha256":digest(advance),"selection_sha256":digest(lock_path),
        "gram_joint_synthetic_and_calculus_passed":True,"prior_round_two_failures_preserved":True,
        "selected":saved["candidate"],"weak_development_passed":saved["confirmation_allowed"],
        "independent_synthetic_confirmation":confirmation,
        "D3":{"admitted":False,"A800_live_status_observed":False,"archive_utc":state["snapshot_capture_utc"],
              "archive_deficits":{"centers":52-coverage["terminal_centers_all_components_valid"],
                                  "direction_endpoints":312-coverage["directions_available"],
                                  "model_endpoints":1248-coverage["terminal_model_intervals_available"]},
              "positive_synthetic_confirmation_still_missing":not confirmation["passed"],
              "remaining":["signed_full_.3/.4_handoff_and_release",
                           "same_chart_256_axis_physical_labels_and_joint_uncertainty",
                           "fixed_128_axis_held_independent_physical_fit_selection_retest_design"]},
        "held":p["held"],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--advance",type=Path,required=True)
    parser.add_argument("--selection",type=Path,required=True)
    parser.add_argument("--confirmation",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    write_json(args.out,run(args.protocol,args.advance,args.selection,args.confirmation))


if __name__=="__main__":
    main()
