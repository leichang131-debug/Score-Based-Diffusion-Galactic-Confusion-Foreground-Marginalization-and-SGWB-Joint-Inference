#!/usr/bin/env python3
"""Check the physical RK4/adaptive switch and the registered 3-by-3 peak grid."""

import argparse
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import brentq
from scipy.special import logit

S = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-closure.py")))
M = S["M"]


def probes(law):
    spec = M["read"](S["PROTOCOL"])
    plan = M["read"](M["S"]["PLAN"])
    cfg = M["read"](M["CONFIG"])
    ref, _ = M["load_target"](law)
    posterior = M["Posterior"](ref,cfg)
    files = sorted((S["SOURCE"]/law).glob("*proposal.json"))
    modes = [np.array(M["read"](f)["mode_code"]) for f in files]
    floors = [ref.proxy(t)-cfg["strict_fallback_base_drop_nat"] for t in modes]
    np.testing.assert_allclose(floors,floors[0],atol=1e-9,rtol=0)
    posterior.base_floor = floors[0]
    lo,hi = ref.ref.prior_bounds.T
    eps = 1e-8*(hi-lo)
    center = np.clip(np.array(M["read"](S["SOURCE"]/law/"proposal.json")["mode_code"]),lo+eps,hi-eps)
    cases = {"switch":[], "peak_grid":[]}
    for k in (0,1,8):
        for end in (lo[k],hi[k]):
            edge = center.copy()
            edge[k] = end+1e-8*(center[k]-end)
            def point(s):
                return (1-s)*center+s*edge
            def f(s):
                return ref.proxy(point(s))-posterior.base_floor
            if f(1)>=0:
                continue
            crossing=brentq(f,0,1,xtol=1e-13)
            for delta in (-1e-4,-1e-6,1e-6,1e-4):
                cases["switch"].append(point(np.clip(crossing+delta,0,1)))
    for fp in plan["peak_frequency"]["development_scan_deltas"]:
        for amplitude in (-.05,0,.05):
            t=center.copy()
            t[-2:]+= [amplitude*(hi[-2]-lo[-2]),fp]
            cases["peak_grid"].append(np.clip(t,lo+eps,hi-eps))
    receipt={}
    for name,points in cases.items():
        z=logit((np.array(points)-lo)/(hi-lo))
        theta=posterior.transform(z)
        y=posterior.evaluate(z)-posterior.log_jac(z)
        tight=np.array([ref.evaluate(t,ref.tight).log_b-ref.normalization for t in theta])
        errors=y-tight
        branch=np.array([ref.proxy(t)>=posterior.base_floor for t in theta])
        gate=float(np.ptp(errors))<=spec["numerical_pair_error_max_nat"]
        gate=gate and (len(set(branch))==2 if name=="switch" else len(np.unique(theta,axis=0))==9)
        receipt[name]={"passed":bool(gate),"max_pair_error_nat":float(np.ptp(errors)),
            "points":[{"theta":t.tolist(),"above_floor":bool(b),"evaluated":float(v),"strict":float(s)}
                      for t,b,v,s in zip(theta,branch,y,tight,strict=True)]}
    return {"floor":floors[0],"checks":receipt,"passed":all(r["passed"] for r in receipt.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    evidence={law:probes(law) for law in ("G","P")}
    M["S"]["write"](a.report,evidence)
    if not all(r["passed"] for r in evidence.values()):
        raise SystemExit(1)


if __name__=="__main__":
    main()
