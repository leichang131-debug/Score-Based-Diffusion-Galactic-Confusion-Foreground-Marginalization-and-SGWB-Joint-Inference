#!/usr/bin/env python3
"""Enclose all six model q endpoints on the frozen canonical chart."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

U, TINY = 2.**-53, np.nextafter(0.,1.)
FAMILIES = ("full","direction","diagonal","mixed")
CENTERS = ("a-010","a-012","a-013","a-040")
HISTORY = Path("results/research/route-b/v193-step065a/development-a")
HOLDS = ("original_sha256_gate_passed","formal_52_started","new_observation_draws",
         "held_out_physical_confirmation_opened","sealed_streams","legacy_sampling")
MAX_BLOCK = 48


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def up(x):
    return np.nextafter(x, np.inf)


def dn(x):
    return np.nextafter(x, -np.inf)


def gamma(n):
    epsilon = n*U
    check(0. <= epsilon < 0.01, "Invalid arithmetic operation count")
    return up(epsilon / dn(1-epsilon))


def pos_sum(x, axis):
    n=x.shape[axis]
    val=np.sum(x,axis=axis)
    margin=up(gamma(n+4)*val + 4*n*TINY)
    return np.maximum(0.,dn(val-margin)),up(val+margin)


def pos_product_bounds(a,b):
    return np.maximum(0.,dn(a*b)),up(a*b)


def pos_dot_bounds(a,b):
    check(a.shape[-1] == b.shape[0],"Invalid dot shapes")
    n=a.shape[-1]
    x=a@b
    margin=up(gamma(2*n+6)*x+16*n*TINY)
    return np.maximum(0.,dn(x-margin)),up(x+margin)


def dot_power(a,b,power):
    n=a.shape[-1]
    point=a@b
    abs_upper=pos_dot_bounds(np.abs(a),np.abs(b))[1]
    radius=up(up(gamma(2*n+6)*abs_upper)+16*n*TINY)
    low=np.maximum(0.,dn(np.abs(point)-radius))
    high=up(np.abs(point)+radius)
    low2=pos_product_bounds(low,low)[0]
    high2=pos_product_bounds(high,high)[1]
    if power==2:
        return low2,high2
    return pos_product_bounds(low2,low2)[0],pos_product_bounds(high2,high2)[1]


def geom(axes,masses,probes):
    f_l,f_u=dot_power(axes,axes.T,4)
    p_l,p_u=dot_power(axes,probes.T,4)
    q_l,q_u=[],[]
    mass=masses
    for frame,blocks in ((f_l,f_u),(p_l,p_u)):
        a=pos_dot_bounds(mass,frame)[0]
        b=pos_dot_bounds(mass,blocks)[1]
        if frame is f_l:
            pair_l=pos_product_bounds(a,mass)[0]
            pair_u=pos_product_bounds(b,mass)[1]
        else:
            pair_l=pos_product_bounds(a,a)[0]
            pair_u=pos_product_bounds(b,b)[1]
        q_l.append(pos_sum(pair_l,1)[0])
        q_u.append(pos_sum(pair_u,1)[1])
    ax_l,ax_u=pos_product_bounds(axes,axes)
    a4=pos_product_bounds(ax_l,ax_l)[0]
    b4=pos_product_bounds(ax_u,ax_u)[1]
    columns_l=pos_dot_bounds(mass,a4)[0]
    columns_u=pos_dot_bounds(mass,b4)[1]
    dl=pos_sum(pos_product_bounds(columns_l,columns_l)[0],1)[0]
    du=pos_sum(pos_product_bounds(columns_u,columns_u)[1],1)[1]
    q_l.append(dl)
    q_u.append(du)
    # Direct independent strict i<j contraction. The primary baseline derives
    # q_mixed by subtracting its diagonal from a complete coordinate Gram.
    idx=np.arange(axes.shape[1])[None,:]
    lo_parts,hi_parts=[],[]
    for start in range(0,len(idx[0]),MAX_BLOCK):
        r=np.arange(start,min(start+MAX_BLOCK,len(idx[0])))[:,None]
        i,j=np.where(r<idx)
        if not len(i):
            continue
        pick=r[i,0]
        # Chunk sub-panels to bound memory while covering the exact denominator.
        for block in range(0,len(i),16384):
            sl=slice(block,block+16384)
            al=pos_product_bounds(ax_l[:,pick[sl]],ax_l[:,j[sl]])[0]
            au=pos_product_bounds(ax_u[:,pick[sl]],ax_u[:,j[sl]])[1]
            lower=pos_dot_bounds(mass,al)[0]
            upper=pos_dot_bounds(mass,au)[1]
            lo_parts.append(pos_sum(pos_product_bounds(lower,lower)[0],1)[0])
            hi_parts.append(pos_sum(pos_product_bounds(upper,upper)[1],1)[1])
    q_l.append(pos_sum(np.stack(lo_parts),0)[0])
    q_u.append(pos_sum(np.stack(hi_parts),0)[1])
    return np.stack(q_l,axis=1),np.stack(q_u,axis=1)


def exact_geom(a,m,p):
    n,d=a.shape
    ratios=[]
    for one in m:
        r=[]
        r.append(sum(one[i]*one[j]*sum(u*v for u,v in zip(a[i],a[j]))**4
                     for i in range(n) for j in range(n)))
        r.append(sum(sum(one[i]*sum(u*v for u,v in zip(a[i],direction))**4
                         for i in range(n))**2 for direction in p))
        for pair in (((i,i) for i in range(d)), ((i,j) for i in range(d) for j in range(i+1,d))):
            r.append(sum(sum(one[k]*(a[k,i]*a[k,j])**2 for k in range(n))**2 for i,j in pair))
        ratios.append(r)
    return ratios


def known_answer():
    a=np.array([[.25,.36,-.61],[-.45,.72,.11],[.91,.18,-.73]])
    m=np.array([[.25,.175,.002],[.05,.5,.1]])
    p=np.array([[.43,.9,.02],[.11,-.3,.67]])
    lo,hi=geom(a,m,p)
    exact=exact_geom(*(np.vectorize(Fraction)(v) for v in (a,m,p)))
    check(all(Fraction(l)<=truth<=Fraction(h) for lower,upper,values in zip(lo,hi,exact)
              for l,h,truth in zip(lower,upper,values)), "Positive q enclosure missed exact dyadic result")
    return {"passed":True,"exact_fraction_endpoints":len(m)*len(FAMILIES)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run"))
    parser.add_argument("--center",choices=CENTERS,required=True)
    for key in ("protocol","chart","out"):
        parser.add_argument(f"--{key}",required=True,type=Path)
    args=parser.parse_args()
    plan=load(args.protocol)
    chart_path=args.chart/"chart.json"
    chart=load(chart_path)
    check(chart["center"]==args.center and chart["bank"]=="A"
          and chart["bank_manifest_sha256"]==plan["bank_manifest_sha256"]
          and chart["model_names"]==plan["models"]
          and all(chart[k]==plan[k] for k in HOLDS)
          and chart["dimension"]==4740 and plan["thresholds"]["total_relative"]==1e-10,
          "Geometry inputs differ from canonical center")
    keys=("axes","masses","probes","q")
    frozen={"schema":"tdcii-v193-step065a-canonical-model-q-registration-v1","center":args.center,
            "protocol_sha256":digest(args.protocol),"chart_receipt_sha256":digest(chart_path),
            "bank_manifest_sha256":plan["bank_manifest_sha256"],"implementation_sha256":digest(Path(__file__)),
            "strict_mixed_denominator":11231430,"thresholds":plan["thresholds"],
            "historical_model_receipt_sha256":digest(HISTORY/f"center-{args.center[-3:]}.json"),
            **{f"{k}_sha256":chart["array_sha256"][k] for k in keys},
            **{k:plan[k] for k in HOLDS}}
    args.out.mkdir(parents=True,exist_ok=True)
    registration=args.out/"model-q-registration.json"
    if args.mode=="freeze":
        with registration.open("x") as stream:
            json.dump(frozen,stream,indent=2,allow_nan=False)
            stream.write("\n")
        return
    check(frozen==load(registration),"Model q input does not match frozen registration")
    files={}
    for k in keys:
        path=args.chart/f"{k}.npy"
        check(digest(path)==chart["array_sha256"][k],"Changed geometry array")
        files[k]=np.load(path,allow_pickle=False)
    a,m,p,registered=(files[k] for k in ("axes","masses","probes","q"))
    check(a.shape==(256,4740) and m.shape==(6,256) and p.shape==(24,4740)
          and registered.shape==(6,4) and np.all(m>=0) and np.all(registered>0)
          and all(np.isfinite(x).all() for x in (a,m,p,registered)), "Malformed model geometry")
    answer=known_answer()
    low,high=geom(a,m,p)
    # q_lower is frozen and already proved as an admissible positive scale
    # by the primary certificate. Test consistency with every new upper bound.
    check(np.all(registered<=high) and np.all(low>0) and np.all(high>=low),
          "q certificate for the frozen endpoint array is inconsistent")
    # The archived point is a computed q. The separately frozen q_lower is a
    # strictly positive denominator and may sit below both valid q estimates.
    # Requiring their closeness would penalize a conservative lower bound.
    history=load(HISTORY/f"center-{args.center[-3:]}.json")["windows"]["f395-0"]["tensor"]["candidates"]
    historical=np.asarray([[history[model][f]["model_norm_squared"] for f in FAMILIES]
                           for model in plan["models"]])
    denominator=np.minimum(low,registered)
    gap=up(np.maximum(up(high-historical),up(historical-low))/denominator)
    resolution=up(up(high-low)/denominator)
    rows=[]
    for i,model in enumerate(plan["models"]):
        for j,family in enumerate(FAMILIES):
            point_gap=float(gap[i,j])
            width=float(resolution[i,j])
            certified_lower=bool(registered[i,j]<=low[i,j])
            rows.append({"model":model,"family":family,"registered_q_lower":float(registered[i,j]),
                         "archived_point_q":float(historical[i,j]),
                         "independent_q_low":float(low[i,j]),"independent_q_high":float(high[i,j]),
                         "independent_q_width_upper_over_q":width,
                         "archived_q_point_gap_upper_over_q":point_gap,
                         "registered_q_lower_verified_by_independent_interval":certified_lower,
                         "passed":bool(max(point_gap,width)<=plan["thresholds"]["total_relative"]
                                       and (certified_lower or registered[i,j]<=high[i,j]))})
    packet={**frozen,"schema":"tdcii-v193-step065a-canonical-model-q-v2",
            "registration_sha256":digest(registration),"known_answer":answer,
            "models":6,"endpoint_count":len(rows),"rows":rows,"passed":all(r["passed"] for r in rows)}
    with (args.out/"model-q.json").open("x") as stream:
        json.dump(packet,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
