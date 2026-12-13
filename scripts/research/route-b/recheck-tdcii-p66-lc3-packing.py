#!/usr/bin/env python3
"""Replay the LC3 raw-B interval family in the formally packed coordinates."""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import nct

ROOT = Path.cwd()
VERIFY = runpy.run_path(str(ROOT/"scripts/research/route-b/verify-tdcii-p66-lc3.py"))
ARCHIVE = VERIFY["RESULTS"]/"p66-tdcii-lc3"


def corrected_scores(y, mu, cov, steps):
    terms = np.empty((*mu.shape[:-1],*y.shape[:-1]))
    for ix in np.ndindex(mu.shape[:-1]):
        c = cov[ix]
        scale = np.sqrt(c.diagonal())
        root = np.linalg.cholesky((c+c.T)*0.5/scale[:,None]/scale)
        v = solve_triangular(root,(y-mu[ix]).reshape(-1,len(scale)).T/scale[:,None],lower=True)
        terms[ix] = (-0.5*np.sum(v*v,axis=0)).reshape(y.shape[:-1])-np.log(root.diagonal()*scale).sum()
    return (terms[:,:,1]-terms[:,:,0])/(2*steps)[None,:,None,None,None]


def main():
    cfg = VERIFY["read"](VERIFY["CONFIG"])
    report = VERIFY["read"](ARCHIVE/"verification.json")
    for name, expected in report["evidence_sha256"].items():
        path = ARCHIVE/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Archive changed: {name}")
    center, mean, cov = VERIFY["contract"](ARCHIVE,cfg)
    signs = np.tile([1,1,1,-1,-1,-1],10)
    corrected_mean = mean[...,2:,:]*signs
    corrected_cov = cov[...,2:,:,:]*signs[:,None]*signs
    steps = cfg["h"]*np.asarray(cfg["finite_difference_levels"])
    output = []
    with np.load(ARCHIVE/"confirmation.npz",allow_pickle=False) as confirmation, \
         np.load(ARCHIVE/"pilot.npz",allow_pickle=False) as pilot:
        for ci, (name,_,_) in enumerate(cfg["centers"]):
            close = corrected_scores(confirmation[f"states_{ci}"],corrected_mean[ci],corrected_cov[ci],steps)
            prior = corrected_scores(pilot[f"states_{ci}"],corrected_mean[ci],corrected_cov[ci],steps)
            analytic = np.empty(corrected_mean[ci].shape[:-1])
            for ix in np.ndindex(analytic.shape):
                analytic[ix] = VERIFY["average_direct_density"](corrected_cov[(ci,*ix)],
                                                                corrected_mean[(ci,*ix)],center[ci])
            analytic = (analytic[:,:,1]-analytic[:,:,0])/(2*steps)[None,:,None]
            for j, direction in enumerate(cfg["direction_names"]):
                for k, model in enumerate(cfg["model_names"][2:]):
                    for l, law in enumerate("GP"):
                        old, = [r for r in report["rows"] if r["condition"]==name and r["direction"]==direction
                                and r["method"]==model and r["law"]==law]
                        n = old["n"]
                        values = close[j,1,k,l]
                        mean_score = float(np.mean(values))
                        se = float(np.std(values,ddof=1)/np.sqrt(n))
                        fd = max(*(float(np.max(np.abs(s[j,1,k,l]-s[j,0,k,l]))) for s in (close,prior)),
                                 abs(analytic[j,1,k]-analytic[j,0,k]))
                        ode = max(*(float(np.max(np.abs(s[j,:,k,l]-s[j,:,k+2,l]))) for s in (close,prior)),
                                  abs(analytic[j,1,k]-analytic[j,1,k+2]))
                        width = old["critical"]*se+fd+ode
                        low,high = mean_score-width,mean_score+width
                        effect = cfg["minimum_effect_nat_per_u"]
                        power = (nct.sf(old["critical"],n-1,effect/se)+
                                 nct.cdf(-old["critical"],n-1,effect/se)) if se else 1.
                        if not np.isfinite(power):
                            # Bound the omitted lower tail by its normal-at-zero
                            # probability. For an unresolvably large positive nc,
                            # scipy's CDF can return NaN; the upper tail is one.
                            power = float(nct.sf(old["critical"],n-1,effect/se))
                        if not np.isfinite(power):
                            raise ValueError("Nonfinite power")
                        a = cfg["equivalence_abs"]
                        if fd>cfg["max_step_error"] or ode>cfg["max_ode_error"]:
                            label = "numerical_budget_failed"
                        elif low>a or high< -a:
                            label = "failed_material_shift"
                        elif low>=-a and high<=a and width<=cfg["preferred_halfwidth"] and power>=cfg["planning_power"]:
                            label = "passed_equivalent"
                        else:
                            label = "insufficient_evidence"
                        output.append(dict(center=name,direction=direction,model=model,law=law,n=n,
                            historical_mean=old["mean"],historical_status=old["status"],mean=mean_score,
                            analytic_expected_score=float(analytic[j,1,k]),interval=[low,high],power=float(power),
                            fd=float(fd),ode=float(ode),status=label))
    counts = dict((s,sum(r["status"]==s for r in output)) for s in sorted(set(r["status"] for r in output)))
    print(json.dumps(dict(replay_only=True,interval_family_size=report["family_size"],counts=counts,
                          max_change=max(abs(r["mean"]-r["historical_mean"]) for r in output),
                          classification_changes=sum(r["status"]!=r["historical_status"] for r in output),
                          entries=output),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
