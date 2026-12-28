#!/usr/bin/env python3
"""Localize remaining A/B binary64 orbit-state effects with a common MP renderer."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter

import mpmath as mp
import numpy as np


SCRIPTS=Path("scripts/research/route-b")
PLAN=Path("configs/research/route-b/v193-step065a/stable-response-repair.json")
TARGET=Path("configs/research/route-b/v193-step065a/high-precision-recheck.json")
REFERENCE=SCRIPTS/"audit-tdcii-v193-step065a-highprec-response.py"
BANK=Path("results/research/route-b/v193-step065a-rebuilt-equivalence/path-a-source-bank.json")
CLASSES=(
    ("arm_direction_and_polarization",("arm","polarization_arm")),
    ("link_delays",("receiver_delay","sender_delay")),
    ("delayed_spacecraft_positions",("receiver_position_s","sender_position_s")),
)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(ok,message):
    if not ok: raise ValueError(message)


def shape_for_day(a,b):
    """Cumulatively replace blocks from A geometry in frozen B TDI term order."""
    require(len(a)==len(b) and all(x.channel==y.channel and x.sign==y.sign
                                 for x,y in zip(a,b,strict=True)), "Different TDI topology")
    variants=[b]
    raw={}
    for label,fields in CLASSES:
        variants.append([
            replace(prior,**{key:getattr(source,key) for key in fields})
            for prior,source in zip(variants[-1],a,strict=True)
        ])
        raw[label]={
            key:float(max(np.max(np.abs(getattr(x,key)-getattr(y,key)))
                          for x,y in zip(a,b,strict=True)))
            for key in fields
        }
    return variants,raw


def diagnostic(args):
    start_time=perf_counter()
    plan=read(PLAN)
    for key,signature in plan["pinned_files"].items():
        require(digest(Path(key))==signature,f"Changed frozen file {key}")
    require(plan["new_observation_draws"]==0 and not plan["held_out_physical_confirmation_opened"],
            "Forbidden observation scope")
    require(digest(args.source/"source-bank.json")==digest(BANK),"Input bank is not frozen path A")
    dom=read(TARGET)["failing_band00_batches"]
    require(len(dom)==19,"Unexpected preregistered row count")
    reference=runpy.run_path(str(REFERENCE))
    _,dim,bins,ids,rows,nfft,cadence,harmonics,nodes,starts,paths,a,b=reference["setup"]()
    days=[
        shape_for_day(reference["snapshot_a"](a[i],paths,len(nodes)),reference["snapshot_b"](b[i]))
        for i in range(2)
    ]
    results=[]
    with mp.workdps(100):
        basis=reference["harmonic_operator"](len(nodes),harmonics)
        for spec in dom:
            file=args.source/spec["file"]
            require(digest(file)==spec["A_payload_sha256"],"Changed input batch payload")
            with np.load(file,allow_pickle=False) as payload:
                indices=np.flatnonzero(payload["source_ids"]==spec["source_id"])
                require(len(indices)==1,"Cannot find registered row")
                row=int(payload["source_rows"][indices[0]])
                cols=payload["columns"]
            require(ids[row]==spec["source_id"],"Invalid tied row and source ID")
            retained=bins[(cols[cols<dim//2]//6)[::6]]
            source=rows[row]
            per_day=[]
            for day,(variants,_) in enumerate(days):
                projected=[]
                raw=[]
                for nodes_for_variant in variants:
                    values=reference["finite_arm"](nodes_for_variant,b[day].times,starts[day],source)
                    raw.append(reference["flat"](values))
                    fit=reference["harmonic_fit"](values,basis)
                    projected.append(reference["packed_reference"](fit,source[1],cadence,retained,harmonics,nfft))
                stages={}
                for j,(name,_) in enumerate(CLASSES):
                    stages[name]={
                        "conditional_node_relative_delta":reference["rel"](raw[j+1],raw[j],reference=raw[0]),
                        "conditional_projected_relative_delta":reference["rel"](projected[j+1],projected[j],reference=projected[0]),
                    }
                per_day.append({
                    "day":day+1,"A_B_full_projected_relative":reference["rel"](projected[-1],projected[0]),
                    "A_B_full_node_relative":reference["rel"](raw[-1],raw[0]),"geometry_components":stages,
                })
            results.append({"file":spec["file"],"source_id":spec["source_id"],"days":per_day})
    maxima={
        name:max((v["geometry_components"][name]["conditional_projected_relative_delta"],
                  row["source_id"],v["day"]) for row in results for v in row["days"])
        for name,_ in CLASSES
    }
    out={
        "schema":"tdcii-v193-step065a-stable-geometry-component-diagnostic-v1",
        "protocol_sha256":digest(PLAN),"input_pins_verified":True,"runner_sha256":digest(Path(__file__)),
        "geometry_state_order":"B sequential → substitute A orientation/polarization arm → A link delays → A delayed positions",
        "binary64_upstream_interpolation_uncertainty_bounded":False,
        "mp_decimal_digits":100,"target_rows":len(results),"cases":len(results)*2,
        "geometry_block_raw_max_absolute_difference_by_day":[raw for _,raw in days],
        "max_projected_component_relative_with_source_day":maxima,
        "cells":results,"wall_seconds":perf_counter()-start_time,
        "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
        "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"],
        "original_sha256_gate_passed":False,"affects_original_reference_material":False,
    }
    with args.out.open("x") as file:
        json.dump(out,file,indent=2,allow_nan=False)
        file.write("\n")
    print(f'{out["cases"]} geometry attribution checks',flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    diagnostic(p.parse_args())
