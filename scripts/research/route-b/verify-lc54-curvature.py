#!/usr/bin/env python3
"""LC5.4 numerical refinement using center-relative normalized log densities."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, cho_solve, lu_factor, lu_solve, solve_triangular

ROOT = Path.cwd()
RUNNER = ROOT/"scripts/research/route-b/audit-tdcii-p66-lc54.py"
METHOD = ROOT/"configs/research/route-b/tdcii-p66-lc54-curvature.json"
M = runpy.run_path(str(RUNNER))
read, digest = M["read"], M["DENSE"]["digest"]


def relative_density(delta, y0):
    """Likelihood difference from the center, with stable quadratic cancellation."""
    center_shift = (delta+delta.T)*.5
    matrix = center_shift.copy()
    matrix.flat[::len(matrix)+1] += 1.
    root = cholesky(matrix,lower=True,check_finite=True)
    chol_solve = cho_solve((root,True),y0)
    lu,piv = lu_factor(matrix)
    lu_diag = lu.diagonal()
    if (np.count_nonzero(lu_diag<0)+np.count_nonzero(piv!=np.arange(len(piv))))%2 != 0:
        raise ValueError("Invalid control LU determinant")
    lu_solution = lu_solve((lu,piv),y0)
    move = center_shift @ y0
    primary = -np.log(root.diagonal()).sum()+0.5*np.sum(move*chol_solve,axis=0)
    secondary = -0.5*np.log(np.abs(lu_diag)).sum()+0.5*np.sum(move*lu_solution,axis=0)
    return primary, float(np.max(np.abs(primary-secondary))), root


def max_rescaled(a,b):
    return float(np.max(np.abs(a-b)/np.maximum(1,np.abs(b))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    start=perf_counter()
    cfg,_,registry,theta,near,_,_=M["setup"]()
    from sgwb_diffusion.models.vp import VPSchedule
    study=runpy.run_path(str(RUNNER.with_name("run-tdcii-p6-gp-sampler.py")))
    schedule=VPSchedule(**read(study["HANDOFF"])["vp_schedule"])
    th=cfg["thresholds"]
    phys=read(args.physical/"physical.json")
    report=read(args.reference/"verification.json")
    archive=args.reference/"known-answer.npz"
    if digest(archive)!=report["archive_sha256"] or digest(args.physical/"physical.json")!=report["physical_receipt_sha256"]:
        raise ValueError("Original receipt mismatch")
    paths=[args.physical/f"cov-{i}.npy" for i in range(len(theta))]
    if [digest(f) for f in paths]!=phys["dense_sha256"]:
        raise ValueError("Physical covariance archive mismatch")
    matrices=[np.load(path,mmap_mode="r",allow_pickle=False) for path in paths]
    details, arrays = {}, {}
    for domain,bins in (("full",np.arange(395)),("marginal",np.asarray(cfg["coordinates"]["projection"]))):
        with np.load(archive,allow_pickle=False) as data:
            ids = np.arange(4740).reshape(2,395,6)[:,bins].ravel()
            y = data["G_observations"][...,ids]
            d = data[f"{domain}_reference"]
            score = data[f"{domain}_analytic_direction"]
            curve = data[f"{domain}_analytic_curvature"]
        c0 = M["projected"](matrices[0],ids)
        l0,s,_ = M["LC5"]["factor"](c0)
        y0 = solve_triangular(l0,y.T/s[:,None],lower=True)
        region = np.r_[0,near.ravel()]
        nflow = cfg["draws"]["flow_draws"]
        density_center = 4*len(bins)*np.log(6)-np.log(s*l0.diagonal()).sum()
        stable_zero = []
        zero_state_error = []
        center_density = density_center - 0.5*(len(ids)*np.log(2*np.pi)+np.sum(y0*y0,axis=0))
        values = np.zeros_like(d)
        independent_gaps = []
        for i,matrix in enumerate(matrices):
            if i==0:
                values[i] = 0.
                log_jac = density_center
                state = y0[:,:nflow].T
                gap = 0.
            else:
                offset = M["projected"](matrix,ids)-c0
                delta = M["congruence"](offset,l0,s)
                values[i],gap,root=relative_density(delta,y0)
                log_jac=density_center-np.log(root.diagonal()).sum()
                state=solve_triangular(root,y0[:,:nflow],lower=True).T
            zero,state_error,div,identity,_=M["zero_control"](state,log_jac,schedule,registry)
            stable_zero.append(zero)
            zero_state_error.append(max(*state_error,*div,*identity))
            independent_gaps.append(gap)
            print(f"{domain} stable ratio and zero flow {i+1}/{len(theta)}",flush=True)
        zero_values = np.moveaxis(stable_zero,1,0)
        normalized = values + center_density
        zero_vs_dense = zero_values-normalized[None,:,:nflow]
        pair_spans = np.ptp(zero_values[[0,1,3]]-zero_values[2],axis=1).max(axis=1)
        zero_score,zero_curve=M["finite"](zero_values[2],near,cfg["steps"])
        stable_score,stable_curve=M["finite"](normalized,near,cfg["steps"])
        ds,dc = M["finite"](values,near,cfg["steps"])
        ds0,dc0 = M["finite"](d,near,cfg["steps"])
        # Richardson on log likelihood is independent of covariance Richardson.
        r_score=(4*ds[:,-1]-ds[:,-2])/3
        r_curve=(4*dc[:,-1]-dc[:,-2])/3
        curvature_excess=np.abs(r_curve-curve)-th["curvature_identity_relative"]*np.abs(curve)
        limits = dict(stable_loglike_pair=float(np.ptp(normalized-d,axis=0).max()),
                      max_stable_vs_initial_abs_nat=float(np.max(np.abs(normalized-d))),
                      independent_lu_gap=max(independent_gaps),
                      zero_vs_stable_abs_nat=float(np.max(np.abs(zero_vs_dense))),
                      zero_state_and_identity_max=max(zero_state_error),
                      zero_score_error=float(np.max(np.abs(stable_score[:,:,:nflow]-zero_score))),
                      zero_curvature_error=float(np.max(np.abs(stable_curve[:,:,:nflow]-zero_curve))),
                      production_strict_terminal_pair_spans=pair_spans.tolist(),
                      step_coarse=max_rescaled(dc[:,0],dc[:,2]),
                      step_refined=max_rescaled(dc[:,1],dc[:,2]),
                      analytic_refined_excess_max=float(np.max(np.abs(dc[:,2]-curve)-
                                                   th["curvature_identity_relative"]*np.abs(curve))),
                      analytic_richardson_excess_max=float(curvature_excess.max()),
                      richardson_score_error_max=float(np.abs(r_score-score).max()),
                      max_curvature_movement_vs_direct=float(np.max(np.abs(dc-dc0))))
        limits["fine_step_and_richardson_pass"]=(limits["step_refined"]<=th["curvature_step_scaled_max"] and
            limits["analytic_richardson_excess_max"]<=th["curvature_identity_absolute_nat_per_u2"] and
            limits["richardson_score_error_max"]<=th["step_score_nat_per_u"] and
            limits["stable_loglike_pair"]<th["strict_pair_span_nat"] and
            limits["independent_lu_gap"]<=th["reference_factorization_nat"])
        limits["original_h_step_pass"] = limits["step_coarse"]<=th["curvature_step_scaled_max"]
        limits["zero_pass"] = bool(limits["zero_vs_stable_abs_nat"]<=th["zero_absolute_nat"] and
                               limits["zero_state_and_identity_max"]<=th["zero_state_abs"] and
                               limits["zero_score_error"]<=th["ode_score_nat_per_u"] and
                               limits["zero_curvature_error"]<=th["curvature_identity_absolute_nat_per_u2"] and
                               pair_spans[0]<=th["production_pair_span_nat"] and
                               pair_spans[1]<th["strict_pair_span_nat"] and
                               pair_spans[2]<th["terminal_pair_span_nat"])
        details[domain]=limits
        arrays[f"{domain}_near_relative"]=values[region]
        arrays[f"{domain}_stable_reference"]=normalized
        arrays[f"{domain}_stable_zero"]=zero_values
        arrays[f"{domain}_stable_score"]=ds
        arrays[f"{domain}_stable_curvature"]=dc
        arrays[f"{domain}_richardson_curvature"]=r_curve
        arrays[f"{domain}_richardson_score"]=r_score
        print(domain,json.dumps(limits),flush=True)
    args.out.mkdir(exist_ok=False)
    dest=args.out/"curvature.npz"
    np.savez_compressed(dest,near_rows=np.r_[0,near.ravel()],**arrays)
    elapsed=perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    if elapsed>cfg["budget"]["seconds_per_stage"] or rss>cfg["budget"]["rss_gib"]*1024**3:
        raise ValueError("Numerical refinement over budget")
    M["write"](args.out/"curvature.json",dict(results=details,archive_sha256=digest(dest),
         script_sha256=digest(Path(__file__)),method_sha256=digest(METHOD),protocol_sha256=digest(M["PROTOCOL"]),
         baseline_receipt=digest(args.reference/"verification.json"),wall_seconds=elapsed,rss_bytes=rss))


if __name__=="__main__":
    main()
