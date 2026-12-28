#!/usr/bin/env python3
"""Independent linear-spline and finite-arm oracle for packed spatial limbs."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import mpmath as mp
import numpy as np
from Triangle.Constants import C
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from tdcii_precise_delay_nodes import as_binary64, fingerprint
from tdcii_precise_spatial_nodes import PreciseSpatialFiniteArm, oracle_terms, spatial_snapshot


SCRIPTS=Path("scripts/research/route-b")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def make_finite_arm_case():
    # Single-interval degree-three/five B-spline equals a Bernstein polynomial.
    # An affine series of Bernstein coefficients gives an affine exact answer.
    endpoint=4099
    light,arms,positions={}, {}, {}
    def knots(degree):
        return np.array([0.]*(degree+1)+[float(endpoint)]*(degree+1))
    links=("12","13","21","23","31","32")
    for idx,link in enumerate(links):
        c=1.+idx/32+np.arange(6)*2.**-17
        t=knots(5)
        light[link]=SimpleNamespace(_eval_args=(t,np.pad(c,(0,len(t)-len(c))),5))
        direction=np.array([.25,.5,.125])+idx/32
        a=direction+np.arange(4)[:,None]*np.array([2.**-16,-2.**-16,2.**-17])
        arms[link]=SimpleNamespace(_spline=SimpleNamespace(k=3,t=knots(3),c=a))
    for idx,key in enumerate(("1","2","3")):
        initial=np.array([900.,200.,300.])*float(C)*(1.+idx/128)
        change=np.array([2.**-15,-2.**-15,2.**-16])*float(C)
        p=initial+np.arange(4)[:,None]*change
        positions[key]=SimpleNamespace(_spline=SimpleNamespace(k=3,t=knots(3),c=p))
    return SimpleNamespace(LTTfunctions=lambda:light,ArmVectorfunctions=lambda:arms,
                           Positionfunctions=lambda:positions),endpoint


def analytic_geometry(orbit,endpoint,terms,grid):
    with mp.workdps(110):
        def scalar(c,x):
            c=list(map(as_binary64,c))
            z=x/endpoint
            # Direct Bernstein basis with exponential series absent from the native evaluator.
            degree=len(c)-1
            return mp.fsum(mp.binomial(degree,i)*a*z**i*(1-z)**(degree-i) for i,a in enumerate(c))
        def light(link,epoch): return scalar(orbit.LTTfunctions()[link]._eval_args[1][:6],epoch)
        def spatial(tracks,label,epoch): return [scalar(v,epoch) for v in tracks[label]._spline.c.T]
        result=np.empty((2,48,16,14),dtype=object)
        for i,(_,_,link,branch) in enumerate(terms):
            partner = link if link in {"12","23","31"} else link[::-1]
            for j,t in enumerate(map(as_binary64,grid)):
                a = mp.fsum(light(label,t) for label in branch)
                r = t
                for label in branch:
                    r -= light(label,r)
                b = t-r
                arm=spatial(orbit.ArmVectorfunctions(),link,t)
                polar=spatial(orbit.ArmVectorfunctions(),partner,t)
                for side,d in enumerate((a,b)):
                    reception=t-d
                    send=d+light(link,reception)
                    p=[q/as_binary64(C) for q in spatial(orbit.Positionfunctions(),link[0],reception)]
                    q=[q/as_binary64(C) for q in spatial(orbit.Positionfunctions(),link[1],reception)]
                    result[side,i,j]=[*arm,*polar,d,send,*p,*q]
    return result


def mp_relative(left,right):
    return mp.sqrt(mp.fsum(abs(x-y)**2 for x,y in zip(left,right,strict=True))/
                   mp.fsum(abs(y)**2 for y in right))


def run(args):
    orbit,end=make_finite_arm_case()
    times=(np.arange(16,dtype=float)*4+200.,np.arange(16,dtype=float)*4+1000.)
    terms,geometry,_,audit=spatial_snapshot(orbit,xyz2_p_strings(),times,C,
                                         split_gate=1e-26,basis_gate=1e-55)
    env=runpy.run_path(str(SCRIPTS/"audit-tdcii-v193-step065a-historical-spatial.py"))["envelope"]
    source=np.array([3e-21,0.00187,1e-12,0.,.72,1.21,1.75,-.4,1.20])
    maximum={"position_abs":mp.mpf(0),"arm_abs":mp.mpf(0),"delay_abs":mp.mpf(0),"envelope_rel":mp.mpf(0)}
    with mp.workdps(100):
        for day,grid in enumerate(times):
            oracle=analytic_geometry(orbit,end,terms,grid)
            split=geometry[:,day].reshape(2,48,16,14,2)
            for side in range(2):
                def diff(domain):
                    return max(abs(as_binary64(a)+as_binary64(b)-q)
                               for (a,b),q in zip(split[side,:,:,domain,:].reshape(-1,2),
                                                   oracle[side,:,:,domain].flat,strict=True))
                for key,cols in (("position_abs",slice(8,14)),("arm_abs",slice(0,6)),("delay_abs",slice(6,8))):
                    maximum[key]=max(maximum[key],diff(cols))
                native=PreciseSpatialFiniteArm(args.library,terms,grid,grid[0],geometry[side,day])
                n=native.render(source[None,:])[0]
                parsed=[mp.mpc(as_binary64(a)+as_binary64(b),as_binary64(c)+as_binary64(d))
                        for a,b,c,d in n.reshape(-1,4)]
                ready=oracle_terms(terms,oracle[side])
                exact=env(ready,grid,grid[0],source,oracle[side,:,:,6:8])
                exact=list(np.asarray(exact,dtype=object).T.flat)
                maximum["envelope_rel"]=max(maximum["envelope_rel"],mp_relative(parsed,exact))
    require(maximum["position_abs"]<=1e-26 and maximum["arm_abs"]<=1e-26
            and maximum["delay_abs"]<=1e-26 and maximum["envelope_rel"]<=1e-17,
            f"Independent synthetic contract failed: {maximum}")
    def digest(path):
        with Path(path).open("rb") as file:
            return file_digest(file,"sha256").hexdigest()

    return {"schema":"tdcii-v193-step065a-spatial-synthetic-v1",
            "verification_sha256":digest(__file__),"native_library_sha256":digest(args.library),
            "fitted_epoch_endpoint":end,"max_error":{k:float(v) for k,v in maximum.items()},
            "node_count":audit["node_count"],"scalar_count":audit["scalar_count"],
            "corpus":"Constructed Bernstein coefficients, independent native-vs-MP envelope comparison",
            "positions_share_link_reception_epoch":True,"geometry_sha256":fingerprint(geometry),
            "original_sha256_gate_passed":False,"new_observation_draws":0,
            "held_out_physical_confirmation_opened":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--library",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    with args.out.open("x") as f:
        json.dump(run(args),f,indent=2)
        f.write("\n")
