#!/usr/bin/env python3
"""Evaluate frozen FITPACK spline coefficients in multiprecision for both delay paths."""

import argparse
from bisect import bisect_right
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import mpmath as mp


PLAN=Path("configs/research/route-b/v193-step065a/stable-response-repair.json")
REF=Path("scripts/research/route-b/audit-tdcii-v193-step065a-highprec-response.py")
GEOMETRY_CONTEXT=Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file,"sha256").hexdigest()


def require(ok,message):
    if not ok: raise ValueError(message)


def scalar(x):
    return mp.mpf(float(x))


def spline(fit):
    # FITPACK's native representation is (knots, coefficients, degree), with extra
    # trailing coefficients ignored by de Boor's local evaluation.
    knots,coefficients,d=fit._eval_args
    ts=list(map(scalar,knots))
    cs=list(map(scalar,coefficients))

    def evaluate(x):
        knot=bisect_right(ts,x)-1
        require(ts[d]<=x<=ts[-d-1],"Retarded query outside frozen knot domain")
        knot=min(knot,len(ts)-d-2)
        values=cs[knot-d:knot+1]
        for depth in range(1,d+1):
            for j in range(d,depth-1,-1):
                lo=ts[knot-d+j]
                hi=ts[knot+j+1-depth]
                require(hi!=lo,"Repeated active spline knots")
                fraction=(x-lo)/(hi-lo)
                values[j]=(1-fraction)*values[j-1]+fraction*values[j]
        return values[-1]
    return evaluate


def aggregate(path,epoch,functions):
    terms,step=[],mp.mpf(0)
    for code in path:
        require(not code.startswith("-"),"This frozen XYZ2 case uses only positive delays")
        terms.append(functions[code](epoch))
        step+=functions[code](epoch-step)
    return mp.fsum(terms),step


def evaluate(dps,orbit,paths,built_a,built_b,times):
    with mp.workdps(dps):
        functions={code:spline(fit) for code,fit in orbit.LTTfunctions().items()}
        groups={}
        for day,grid in enumerate(times):
            max_values={name:mp.mpf(0) for name in ("mp_additive_vs_sequential_receiver_s",
                            "mp_additive_vs_sequential_sender_s","A_binary64_vs_mp_same_formula_s",
                            "B_binary64_vs_mp_same_formula_s")}
            term=0
            for channel in paths:
                for link,branches in channel.items():
                    for _,path in branches:
                        aa,bb=built_a[day][term],built_b[day][term]
                        for i,time in enumerate(grid):
                            t=scalar(time)
                            additive,sequential=aggregate(path,t,functions)
                            as_=additive+functions[link](t-additive)
                            bs=sequential+functions[link](t-sequential)
                            outputs={
                                "mp_additive_vs_sequential_receiver_s":abs(additive-sequential),
                                "mp_additive_vs_sequential_sender_s":abs(as_-bs),
                                "A_binary64_vs_mp_same_formula_s":max(abs(additive-scalar(aa.receiver_delay[i])),
                                    abs(as_-scalar(aa.sender_delay[i]))),
                                "B_binary64_vs_mp_same_formula_s":max(abs(sequential-scalar(bb.receiver_delay[i])),
                                    abs(bs-scalar(bb.sender_delay[i]))),
                            }
                            for metric,value in outputs.items():
                                max_values[metric]=max(max_values[metric],value)
                        term+=1
            require(term==len(built_a[day])==len(built_b[day]),"Term denominator")
            groups[str(day+1)]={k:float(v) for k,v in max_values.items()}
        return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    plan=json.loads(PLAN.read_text())
    for name,value in plan["pinned_files"].items():
        require(digest(Path(name))==value,f"Frozen artifact changed: {name}")
    require(plan["new_observation_draws"]==0 and not plan["held_out_physical_confirmation_opened"],"Invalid scope")
    ctx=runpy.run_path(str(GEOMETRY_CONTEXT))["layout_setup"]()[0]
    orbit=ctx[5]
    mp_reference=runpy.run_path(str(REF))
    _,_,_,_,_,_,_,_,nodes,_,paths,aa,bb=mp_reference["setup"]()
    frozen_a=[mp_reference["snapshot_a"](entry,paths,len(nodes)) for entry in aa]
    frozen_b=[mp_reference["snapshot_b"](entry) for entry in bb]
    times=[list(entry.times) for entry in bb]
    first=evaluate(70,orbit,paths,frozen_a,frozen_b,times)
    second=evaluate(100,orbit,paths,frozen_a,frozen_b,times)
    convergence=max(abs(first[day][k]-second[day][k]) for day in first for k in first[day])
    receipt={
        "schema":"tdcii-v193-step065a-conditional-mp-delay-spline-v1",
        "precision_decimal_digits":[70,100],"matches_between_precisions_at_binary64_output":first==second,
        "max_tracking_difference_s":convergence,
        "method":"Local high-precision de Boor evaluation of unchanged FITPACK binary64 knots and coefficients. Recursive vs additive path arithmetic evaluated in MP.",
        "upstream_spline_fit_interpolation_error_bounded":False,
        "scope":"Diagnostic only, no replacement of original orbit table or stable response producers.",
        "max_delay_differences_by_day_s":second,"terms_per_day":len(frozen_a[0]),
        "nodes_per_day":len(times[0]),"protocol_sha256":digest(PLAN),
        "runner_sha256":digest(Path(__file__)),"original_sha256_gate_passed":False,
        "no_gate_changed":True,"new_observation_draws":0,
        "held_out_physical_confirmation_opened":False,
        "sealed_streams":plan["sealed_streams"],"legacy_sampling":plan["legacy_sampling"],
    }
    with args.out.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
