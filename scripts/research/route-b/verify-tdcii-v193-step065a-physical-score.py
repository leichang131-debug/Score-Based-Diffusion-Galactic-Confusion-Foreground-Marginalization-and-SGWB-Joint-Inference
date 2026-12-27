#!/usr/bin/env python3
"""Independently replay physical ACC–AST conditional scores and FD arithmetic."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit, logsumexp

from tdcii_v193_step065_physical import (
    prepare_context, prepare_center, covariance_increments, covariance_stencil_delta, submatrix,
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def ratio(z,state,theta):
    bounds = state["bounds"]
    q = 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1.
    h = np.tanh(q@state["hidden_in"]+state["hidden_bias"])
    out = h@state["hidden_out"]+state["output_bias"]
    groups,rank = state["axis"].shape[:2]
    margins = np.nextafter(float(state["delta_cap"]),0.)*expit(out[groups:]).reshape(groups,rank)**.25
    mixture = out[:groups]-logsumexp(out[:groups])
    widths = 1-margins**2
    data = np.einsum("grd,nd->ngr",state["axis"],z)
    forward = -(data-margins)**2/(2*widths)
    backward = -(data+margins)**2/(2*widths)
    lp = np.logaddexp(forward,backward)-np.log(2)-.5*np.log(widths)+.5*data**2
    return np.logaddexp(np.log1p(-state["lam"]),np.log(state["lam"])+logsumexp(
        mixture+lp.sum(axis=2),axis=1))


def kd(mat,raw,factor):
    white=mat/factor.scale[:,None]/factor.scale[None,:]
    balanced=cholesky((white+white.T)*.5,lower=True,check_finite=False)
    zs=solve_triangular(balanced,raw.T/factor.scale[:,None],lower=True,check_finite=False)
    return -.5*np.sum(zs**2,axis=0)-np.log(balanced.diagonal()).sum(), zs


def direct_diff(factor,base,delta,raw):
    scale=factor.scale
    c=base/scale[:,None]/scale[None,:]
    d=delta/scale[:,None]/scale[None,:]
    c+=d
    lower=cholesky((c+c.T)*.5,lower=True,check_finite=False)
    old=factor.whiten(raw.T)
    scaled=raw.T/scale[:,None]
    moved=solve_triangular(lower,scaled,lower=True,check_finite=False)
    x_old=solve_triangular(factor.lower.T,old,lower=False,check_finite=False)
    x_alt=solve_triangular(lower.T,moved,lower=False,check_finite=False)
    det=-np.log1p((lower.diagonal()-factor.lower.diagonal())/factor.lower.diagonal()).sum()
    return det+.5*np.sum(x_old*(d@x_alt),axis=0),moved


def verify(protocol,registry,archive,source,ordinal,direction_name):
    collection=read(registry)
    case=collection["centers"][ordinal]
    metadata=read(archive/f"center-{ordinal:03d}.json")
    assert case==metadata["center"]
    witness=archive/metadata["witness_file"]
    assert metadata["witness_sha256"]==digest(witness)
    context=prepare_context(protocol,source,"development_a")
    center=prepare_center(context,case)
    direction=context.directions[direction_name]
    fd_steps=context.opts["fd_two_prior_scaled_step_sizes"]
    signs=np.array([-1.,1.]) if metadata["fixed_y"][direction_name]["scheme"]=="centered_second_order" else np.array([0.,1.,2.])
    weights=np.array([-1.,1.]) if len(signs)==2 else np.array([-3.,4.,-1.])
    offsets=np.asarray(fd_steps)[:,None]*signs
    bank={}
    with np.load(witness,allow_pickle=False) as obs:
        count = context.opts["fd_observations_per_law"]
        for name in context.windows:
            select=context.windows[name]
            raw=obs["raw_GP"][:,:count,select].reshape(2*count,len(select))
            tag=name+"__"+direction_name+"__"
            canonical={key.removeprefix(tag):obs[key] for key in obs.files
                       if key.startswith(tag) and key.endswith("__finite_difference")}
            chart=center.factors[name]
            z=chart.whiten(raw.T).T
            base={label:ratio(z,state,center.theta) for label,state in context.models[name].items()}
            bank[name]={"raw":raw,"canonical":canonical,"ratio":base,"updates":{0.:(np.zeros(len(raw)),z)}}
    for u in np.unique(offsets):
        if u==0:
            continue
        move=covariance_stencil_delta(context,center,direction,u)
        for name,val in bank.items():
            ix=context.windows[name]
            base=submatrix(center.dense,ix)
            changed=submatrix(move,ix)
            value, z=direct_diff(center.factors[name],base,changed,val["raw"])
            val["updates"][u] = (value,z.T)
    result={}
    for name,val in bank.items():
        arms={"D_score": []}
        arms.update({label+"_score":[] for label in context.models[name]})
        for mags,step in zip(offsets,fd_steps,strict=True):
            components=[val["updates"][u] for u in mags]
            gauss=np.stack([v for v,_ in components])
            arms["D_score"].append(weights@gauss/(2*step))
            for label,state in context.models[name].items():
                incr=np.stack([ratio(z,state,center.theta+u*direction)-val["ratio"][label]
                               for u,(_,z) in zip(mags,components,strict=True)])
                arms[label+"_score"].append(weights@(gauss+incr)/(2*step))
        result[name]={}
        for key,evaluated in arms.items():
            compare=val["canonical"][key+"__finite_difference"]
            max_error=float(np.max(np.abs(compare-evaluated)))
            if max_error>1e-3:
                raise ValueError(f"Independent stable raw-observation derivative error {max_error:.3e} for {name} {key}")
            result[name][key]=max_error
    return {"center":case["id"],"direction":direction_name,"max_per_method_nat_per_u":result,
            "witness_sha256":digest(witness),"protocol_sha256":digest(protocol),"passed":True}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocol",type=Path,required=True)
    cli.add_argument("--registry",type=Path,required=True)
    cli.add_argument("--source-bank",type=Path,required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("ordinal",type=int)
    cli.add_argument("--direction",default="acc_ast")
    args=cli.parse_args()
    report=verify(args.protocol,args.registry,args.archive,args.source_bank,args.ordinal,args.direction)
    report["code_sha256"]=digest(Path(__file__))
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
