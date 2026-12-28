#!/usr/bin/env python3
"""Replay all-source historical anchors on the two registered spatial diagnostic banks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy


CONFIG=Path("configs/research/route-b/v193-step065a")
FROZEN=CONFIG/"spatial-whitening-recheck.json"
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
    p.add_argument("--manifest-sha-a",required=True)
    p.add_argument("--manifest-sha-b",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    plan=read(FROZEN)
    require(plan["schema"]=="tdcii-v193-step065a-spatial-whitening-recheck-v1", "Wrong spatial and whitening freeze")
    require(f"a-{a.ordinal:03d}" in plan["centers"] and plan["new_observation_draws"]==0
            and not plan["held_out_physical_confirmation_opened"] and not a.out.exists(),
            "Outside registered control purpose")
    for p,h in plan["pinned_files"].items():
        require(digest(p)==h,"Changed frozen input: "+p)
    require(a.source.resolve()!=a.reference.resolve(), "Independent delay paths required")
    for bank,label,pin in ((a.source,"A",a.manifest_sha_a),(a.reference,"B",a.manifest_sha_b)):
        manifest=bank/"source-bank.json"
        require(digest(manifest)==pin,"Changed registered diagnostic bank")
        sealed=read(manifest)
        require(sealed["stable_response_protocol_sha256"]==sealed["spatial_response_protocol_sha256"]==digest(FROZEN)
                and sealed["stable_response_copy"]==label
                and not sealed["original_custody_gate_passed"],"Wrong stable bank")
    methods=runpy.run_path(str(CANARY))
    receipt=methods["run"](read(PARENT),PARENT,a.source,a.reference,a.ordinal)
    require(receipt["retained_original_assets_matching_sha256"]==
            {"A":{"moments":3,"coefficient_files":606},"B":{"moments":3,"coefficient_files":606}},
            "Exact historical assets changed")
    receipt["spatial_protocol_sha256"]=digest(FROZEN)
    receipt["spatial_wrapper_sha256"]=digest(Path(__file__))
    receipt["may_start_formal_52"]=False
    previous=Path("results/research/route-b/v193-step065a-precise-delay")/f"canary-{receipt['center']}.json"
    prior=read(previous)
    require(digest(previous)==plan["pinned_files"][previous.as_posix()], "Historical control receipt changed")
    receipt["prior_precise_delay_receipt_sha256"]=digest(previous)
    receipt["prior_precise_delay_point_gate_passed"]=prior["point_gate_passed"]
    receipt["spatial_diagnostic_only"]=True
    with a.out.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
