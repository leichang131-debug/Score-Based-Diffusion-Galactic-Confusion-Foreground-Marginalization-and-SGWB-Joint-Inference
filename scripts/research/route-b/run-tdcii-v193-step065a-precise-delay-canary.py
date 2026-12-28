#!/usr/bin/env python3
"""Replay the original four development controls with precise-delay banks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy


CONFIG=Path("configs/research/route-b/v193-step065a")
FROZEN=CONFIG/"high-precision-delay-repair.json"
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
    require(plan["schema"]=="tdcii-v193-step065a-high-precision-delay-repair-v1", "Wrong delay freeze")
    require(f"a-{a.ordinal:03d}" in plan["centers"] and plan["new_observation_draws"]==0
            and not plan["held_out_physical_confirmation_opened"] and not a.out.exists(),
            "Outside registered control purpose")
    for p,h in plan["pinned_files"].items():
        require(digest(p)==h,"Changed frozen input: "+p)
    require(a.source.resolve()!=a.reference.resolve(), "Independent delay paths required")
    for bank,label in ((a.source,"A"),(a.reference,"B")):
        sealed=read(bank/"source-bank.json")
        require(sealed["stable_response_protocol_sha256"]==digest(FROZEN)
                and sealed["stable_response_copy"]==label
                and not sealed["original_custody_gate_passed"],"Wrong stable bank")
    methods=runpy.run_path(str(CANARY))
    receipt=methods["run"](read(PARENT),PARENT,a.source,a.reference,a.ordinal)
    require(receipt["retained_original_assets_matching_sha256"]==
            {"A":{"moments":3,"coefficient_files":606},"B":{"moments":3,"coefficient_files":606}},
            "Exact historical assets changed")
    receipt["delay_protocol_sha256"]=digest(FROZEN)
    receipt["delay_wrapper_sha256"]=digest(Path(__file__))
    receipt["may_start_formal_52"]=False
    with a.out.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
