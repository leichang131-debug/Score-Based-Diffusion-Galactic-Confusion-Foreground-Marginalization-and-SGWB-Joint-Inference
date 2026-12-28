#!/usr/bin/env python3
"""Replay historical conditional fourth-order bounds on the precise-delay banks."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_reference import blocked_factor


ROOT=Path("results/research/route-b")
SCRIPTS=Path("scripts/research/route-b")
CONFIG=Path("configs/research/route-b/v193-step065a")
PROTOCOL=CONFIG/"high-precision-delay-repair.json"
OLD=ROOT/"v193-step065a-rebuilt-equivalence"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def setup(args):
    plan=read(args.protocol)
    require(args.source.resolve()!=args.reference.resolve(), "Both delay paths are required")
    require(plan["schema"]=="tdcii-v193-step065a-high-precision-delay-repair-v1"
            and not plan["held_out_physical_confirmation_opened"] and plan["new_observation_draws"]==0,
            "Stable protocol or state differs")
    for file,expected in plan["pinned_files"].items():
        require(digest(Path(file))==expected,f"Changed pin {file}")
    tag=f"a-{args.ordinal:03d}"
    require(tag in plan["centers"],"Center not in preregistration")
    helper=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065a-rebuild-canary.py"))
    eq=read(CONFIG/"rebuilt-equivalence.json")
    a,a_ids,a_custody=helper["inputs"](eq,args.source)
    b,b_ids,b_custody=helper["inputs"](eq,args.reference)
    require(np.array_equal(a_ids,b_ids) and a_custody==b_custody=={"moments":3,"coefficient_files":606},
            "Recovered source bank identity changed")
    require(a["stable_response_protocol_sha256"]==b["stable_response_protocol_sha256"]==digest(args.protocol)
            and a["stable_response_copy"]=="A" and b["stable_response_copy"]=="B","Stable pair not authenticated")
    old_side=OLD/f"canary-{tag}.json"
    require(plan["pinned_files"][old_side.as_posix()]==digest(old_side),"Frozen endpoint changed")
    parent=read(old_side)
    archived,_,_=helper["history"](args.ordinal)
    plan["propagation"]={"total_relative_gate":plan["validation"]["positive_scale_and_fallback"]["relative_gate"],
                         "additive_forward_budget":plan["validation"]["absolute_forward_budget"]}
    require(plan["propagation"]["total_relative_gate"]==1e-10,"Original tolerance changed")
    # Use only the frozen candidate q as lower positive scale. The previous
    # physical c cannot supply a denominator for a repaired source bank.
    for families in parent["candidate_endpoints"].values():
        for endpoint in families.values():
            endpoint["c"]=0.
    ca,cb,_,weights=helper["assemble"](args.source,a,args.reference,b,np.asarray(archived["center"]["theta"]),
                                       read(CONFIG/"protocol.json"))
    pa=DenseGaussian.factor(ca)
    pb_base=DenseGaussian.factor(cb)
    pb=DenseGaussian(blocked_factor(cb,pb_base.scale,block_size=160)[0],pb_base.scale)
    return plan,parent,pa,pb,weights,a,b,a_ids,tag


def run(args):
    parent=SCRIPTS/"replay-tdcii-v193-step065a-highprec-endpoints.py"
    functions=runpy.run_path(str(parent))
    fun=functions["evaluate"]
    # Reuse precisely the vetted arithmetic after substituting the newly
    # registered manifests and the more conservative denominator.
    fun.__globals__["setup"]=setup
    result=fun(args)
    result.update({"schema":"tdcii-v193-step065a-precise-delay-reconditioned-endpoint-v1",
                   "protocol_sha256":digest(args.protocol),"runner_sha256":digest(Path(__file__)),
                   "base_arithmetic_runner_sha256":digest(parent),
                   "positive_scale":"frozen model q lower surrogate for q+2|c|, q arithmetic not enclosed here",
                   "conditional_scope":result["conditional_scope"]+
                   " Covariance source/white deviations are between the two stable geometry snapshots, "
                   "not errors to unknown historical source coefficients.",
                   "decoded_precise_delay_pair_only":True})
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--protocol",type=Path,default=PROTOCOL)
    p.add_argument("--ordinal",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    require(not args.out.exists(),"Refusing to replace immutable receipt")
    datum=run(args)
    with args.out.open("x") as out:
        json.dump(datum,out,indent=2,allow_nan=False)
        out.write("\n")
