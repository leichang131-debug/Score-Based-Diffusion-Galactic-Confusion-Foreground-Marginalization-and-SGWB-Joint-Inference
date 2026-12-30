#!/usr/bin/env python3
"""Audit the round-four stop or confirmation gate and the D3 boundary."""

from __future__ import annotations

import argparse
from pathlib import Path

from tdcii_v194_d2_r3_selection import comparison
from tdcii_v194_d2_r4_common import (
    PROTOCOL_SHA256, digest, load_protocol, read_json, require, validate_advance,
    validate_feasibility, validate_gram, validate_selection, write_json,
)
from tdcii_v194_d2_r4_selection import selection_record, validate_runner


PREFLIGHT = Path("results/research/route-b/v194-step065a-bc-readiness/b-actual-preflight.json")
PRIOR = Path("results/research/route-b/v194-step065a-d2-round3/closeout.json")


def closeout(protocol, directory):
    directory=Path(directory)
    prior=read_json(PRIOR)
    require(not prior["weak_development_passed"] and not prior["independent_synthetic_confirmation"]["opened"],
            "Changed original D2 round three failures")
    original=validate_feasibility(directory/"original.json",protocol,"original")
    hashes={"original.json":digest(directory/"original.json")}
    ready=original
    gram_result={"required":not original["effective_weak_budget_sufficient"],"passed":False}
    if gram_result["required"]:
        path=directory/"gram.json"
        gram=read_json(path)
        if gram["passed"]:
            validate_gram(path,protocol)
            ready=validate_feasibility(directory/"anisotropic.json",protocol,"anisotropic")
            require(ready["gram_sha256"]==digest(path),"Anisotropic update unbound from Gram")
            hashes["anisotropic.json"]=digest(directory/"anisotropic.json")
        else:
            require(gram["protocol_sha256"]==PROTOCOL_SHA256 and gram["held"]==protocol["held"]
                    and gram["old_historical_gate_passed"] is False
                    and gram["implementation_sha256"]==digest(Path(__file__).parent/"verify-tdcii-v194-d2-r4-gram.py")
                    and gram["original_feasibility_sha256"]==hashes["original.json"],
                    "Unbound failed Gram receipt")
            require(not (directory/"anisotropic.json").exists(),"Expanded update ran against a failed certificate")
        hashes["gram.json"]=digest(path)
        gram_result["passed"]=gram["passed"]
    else:
        require(not (directory/"gram.json").exists(),"Conditional expanded Gram not authorized")

    can_open=ready["effective_weak_budget_sufficient"]
    development={"opened":False,"passed":False,"reason":"Frozen weak-block update gate failed"}
    confirmation={"opened":False,"passed":False,"reason":"No qualifying positive candidate"}
    if can_open:
        advance=directory/"advance.json"
        validate_advance(advance,protocol)
        lock=directory/"selection-lock.json"
        selection=read_json(lock)
        require(selection==selection_record(protocol,advance),"Selection does not reproduce")
        development={"opened":True,"passed":selection["confirmation_allowed"],"candidate":selection["candidate"],
                     "selection_sha256":digest(lock),"advance_sha256":digest(advance)}
        if selection["confirmation_allowed"]:
            validate_selection(lock,protocol,advance)
            arm=selection["candidate"]["arm"]
            count=selection["confirmation_replicates_per_cell"]
            path=directory/"weak-confirmation.json"
            receipt=validate_runner(protocol,advance,path,"confirmation",["baseline","uniform",arm],count)
            dev=read_json(directory/"weak-development.json")
            require(receipt["selection_sha256"]==digest(lock)
                    and {row["episode_seed"] for rows in dev["families"].values() for row in rows}.isdisjoint(
                        row["episode_seed"] for rows in receipt["families"].values() for row in rows),
                    "Independent stream and candidate must match exactly")
            risks=comparison(receipt["families"],protocol["acceptance"],arm)
            confirmation={"opened":True,"passed":risks["passed"],"sha256":digest(path),"risks":risks}
    else:
        require(not any((directory/name).exists() for name in
                        ("advance.json","selection-lock.json","weak-development.json","weak-confirmation.json")),
                "Dependent receipts exist after a failed effective-budget gate")
    if not confirmation["opened"]:
        require(not (directory/"weak-confirmation.json").exists(),"Unqualified confirmation receipt")
    archive=read_json(PREFLIGHT)
    require(not archive["formal_handoff_issued"] and not archive["may_start_model_physical_retest"],
            "A newly signed physical handoff needs independent D3 review")
    coverage=archive["coverage"]
    return {"schema":"tdcii-v194-d2-round4-closeout-v1","protocol_sha256":PROTOCOL_SHA256,
            "engineering_receipts_sha256":hashes,"original_cap_weak_update_sufficient":original["effective_weak_budget_sufficient"],
            "conditional_gram":gram_result,"active_policy":ready["policy"],
            "last_weak_update_sufficient":can_open,
            "development":development,"independent_synthetic_confirmation":confirmation,
            "D3":{"admitted":False,"archive_utc":archive["snapshot_capture_utc"],"A800_live_status_observed":False,
                  "archive_coverage":{"centers":coverage["terminal_centers_all_components_valid"],
                                      "directions":coverage["directions_available"],
                                      "model_endpoints":coverage["terminal_model_intervals_available"]},
                  "remaining":["pass_locked_independent_synthetic_candidate","signed_full_.3/.4_handoff_and_release",
                               "same_chart_256_axis_physical_labels_joint_uncertainty_and_fixed_128_axis_registration"]},
            "prior_round_three_failures_preserved":True,"held":protocol["held"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    write_json(args.out,closeout(load_protocol(args.protocol),args.bundle))


if __name__=="__main__":
    main()
