#!/usr/bin/env python3
"""Compare compiled compensated finite arm values with the frozen 100-digit scalar reference."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import runpy
import subprocess
from time import perf_counter

import mpmath as mp
import numpy as np

from tdcii_stable_finite_arm import StableFiniteArm


ROOT=Path("results/research/route-b")
PLAN=Path("configs/research/route-b/v193-step065a/stable-response-repair.json")
TARGET=Path("configs/research/route-b/v193-step065a/high-precision-recheck.json")
SCRIPT=Path("scripts/research/route-b/audit-tdcii-v193-step065a-highprec-response.py")
MANIFEST=ROOT/"v193-step065a-rebuilt-equivalence/path-a-source-bank.json"


def digest(path):
    with path.open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def require(ok,message):
    if not ok: raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def as_mp(nodes):
    """Use high and low components separately on each side of the sum."""
    return [[mp.mpc(mp.mpf(float(re_hi))+mp.mpf(float(re_lo)),
                    mp.mpf(float(im_hi))+mp.mpf(float(im_lo)))
             for re_hi,re_lo,im_hi,im_lo in channel]
            for channel in nodes.transpose(1,0,2)]


def audit(args):
    started=perf_counter()
    freeze=subprocess.check_output(["git","log","-1","--format=%H","--",PLAN.as_posix()], text=True).strip()
    require(freeze and subprocess.check_output(["git","show",f"{freeze}:{PLAN.as_posix()}"])==PLAN.read_bytes(),
            "Registered compiled method must be frozen before evaluating")
    protocol=read(PLAN)
    require(protocol["new_observation_draws"]==0 and not protocol["held_out_physical_confirmation_opened"],
            "Forbidden new physical observation")
    for name,signature in protocol["pinned_files"].items():
        require(digest(Path(name))==signature,f"Changed registered body: {name}")
    inputs=read(TARGET)["failing_band00_batches"]
    archive=read(MANIFEST)
    require(digest(args.source/"source-bank.json")==digest(MANIFEST),"Changed path-A coefficient manifest")
    records={x["file"]:x for x in archive["coefficient_files"]}
    mp_reference=runpy.run_path(str(SCRIPT))
    _,_,_,ids,rows,_,_,_,nodes,starts,paths,original,independent=mp_reference["setup"]()
    # Both providers supply their own binary64 interpolation, delay and position snapshot.
    snapshots=[
        [mp_reference["snapshot_a"](provider,paths,len(nodes)) for provider in original],
        [mp_reference["snapshot_b"](provider) for provider in independent],
    ]
    cases=[]
    batch_time=[]
    for item in inputs:
        fname=item["file"]
        payload=args.source/fname
        require(records[fname]["sha256"]==item["A_payload_sha256"] and
                digest(payload)==records[fname]["sha256"],"Reference control batch bytes changed")
        with np.load(payload,allow_pickle=False) as f:
            idx=np.flatnonzero(f["source_ids"]==item["source_id"])
            require(len(idx)==1,"Missing frozen source ID")
            row=int(f["source_rows"][idx[0]])
            require(ids[row]==item["source_id"],"Changed aligned source index")
        for provider,scheme in zip(snapshots,("A_additive","B_sequential"),strict=True):
            for day,terms in enumerate(provider):
                time=independent[day].times
                render=StableFiniteArm(args.library,terms,time,starts[day])
                # Larger batch timing in addition to singleton verification.
                if len(batch_time)<2:
                    tick=perf_counter()
                    trial=render.render(rows[row:row+32])
                    batch_time.append({
                        "rows":len(trial),"seconds":perf_counter()-tick,
                        "provider":scheme,"day":day+1,"links":len(terms),
                    })
                obtained=render.render(rows[row:row+1])
                with mp.workdps(100):
                    exact=mp_reference["finite_arm"](terms,time,starts[day],rows[row])
                    error=mp_reference["rel"](mp_reference["flat"](as_mp(obtained[0])),
                                               mp_reference["flat"](exact))
                cases.append({"file":fname,"source_id":item["source_id"],"day":day+1,
                              "provider":scheme,"relative_node_error":error})
    require(len(cases)==76,"Incomplete validation of compiled finite-arm node response")
    max_err=max(item["relative_node_error"] for item in cases)
    require(max_err<=1e-21,"Compiled node implementation exceeds scalar precision check")
    files=Path(__file__).parent
    evidence={
        "schema":"tdcii-v193-step065a-stable-dd-node-reference-v1",
        "protocol_sha256":digest(PLAN),"preflight_commit":freeze,
        "header_sha256":digest(files/"tdcii_dd.h"),
        "renderer_sha256":digest(files/"tdcii_stable_finite_arm.c"),
        "wrapper_sha256":digest(files/"tdcii_stable_finite_arm.py"),
        "runner_sha256":digest(Path(__file__)),
        "compiled_library_sha256":digest(args.library),"scalar_reference_sha256":digest(SCRIPT),
        "platform":platform.platform(),"multiprecision_digits":100,
        "node_scope":"Frozen binary64 geometry; high/low nodes compared separately, no bound on original geometry.",
        "cases":cases,"case_count":len(cases),"maximum_relative_node_error":max_err,
        "timed_small_batches":batch_time,"wall_seconds":perf_counter()-started,
        "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
        "legacy_sampling":protocol["legacy_sampling"],"sealed_streams":protocol["sealed_streams"],
        "original_sha256_gate_passed":False,
    }
    with args.out.open("x") as out:
        json.dump(evidence,out,indent=2,allow_nan=False)
        out.write("\n")
    print(f'{len(cases)} stable node checks; max relative {max_err:.6g}',flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("library","source","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    audit(parser.parse_args())
