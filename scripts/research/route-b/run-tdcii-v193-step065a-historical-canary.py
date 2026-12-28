#!/usr/bin/env python3
"""Replay all-source physical and covariance anchors under the historical source audit."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy


CONFIG=Path("configs/research/route-b/v193-step065a")
FROZEN=CONFIG/"historical-common-bias.json"
BANK_FREEZE=CONFIG/"high-precision-delay-repair.json"
PARENT=CONFIG/"rebuilt-equivalence.json"
CANARY=Path("scripts/research/route-b/verify-tdcii-v193-step065a-rebuild-canary.py")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--ordinal",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    plan=read(FROZEN)
    require(plan["schema"]=="tdcii-v193-step065a-historical-common-bias-v1", "Wrong historical review freeze")
    require(f"a-{a.ordinal:03d}" in plan["centers"] and plan["new_observation_draws"]==0
            and not plan["held_out_physical_confirmation_opened"] and not a.out.exists(),
            "Outside registered control purpose")
    for p,h in plan["pinned_files"].items():
        require(digest(p)==h,"Changed frozen input: "+p)
    require(a.source.resolve()!=a.reference.resolve(), "Independent delay paths required")
    for bank,label in ((a.source,"A"),(a.reference,"B")):
        manifest=bank/"source-bank.json"
        require(digest(manifest)==plan["frozen_bank_manifests"][label.lower()], "The development bank has changed")
        sealed=read(manifest)
        require(sealed["stable_response_protocol_sha256"]==digest(BANK_FREEZE)==plan["parent_delay_protocol_sha256"]
                and sealed["stable_response_copy"]==label
                and not sealed["original_custody_gate_passed"],"Wrong stable bank")
    methods=runpy.run_path(str(CANARY))
    receipt=methods["run"](read(PARENT),PARENT,a.source,a.reference,a.ordinal)
    require(receipt["retained_original_assets_matching_sha256"]==
            {"A":{"moments":3,"coefficient_files":606},"B":{"moments":3,"coefficient_files":606}},
            "Exact historical assets changed")
    receipt["history_protocol_sha256"]=digest(FROZEN)
    receipt["history_wrapper_sha256"]=digest(Path(__file__))
    receipt["may_start_formal_52"]=False
    previous=Path("results/research/route-b/v193-step065a-precise-delay")/f"canary-{receipt['center']}.json"
    prior=read(previous)
    require(digest(previous)==plan["pinned_files"][previous.as_posix()], "Historical control receipt changed")
    stable_keys=("gaussian_history","historical_fourth_anchors","observed_all_coordinate_discrepancy",
                 "candidate_endpoints","point_gate_passed","formal_canary_passed")
    receipt["prior_precise_delay_receipt_sha256"]=digest(previous)
    receipt["agrees_with_prior_control_replay"]={k:receipt[k]==prior[k] for k in stable_keys}
    with a.out.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
