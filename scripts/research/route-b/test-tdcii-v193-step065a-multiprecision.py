"""Multiprecision direct triangular action and source-coordinate norm probes."""
import json
import numpy as np
import mpmath as mp
from scipy.linalg import solve_triangular
from tdcii_v193_step065_reference import (ActionCertificate,CoordinateRounding,OmissionCertificate,
    phase_norm2_intervals,symmetric_error_endpoint)


def mp_forward(L,rhs):
    with mp.workdps(90):
        low=[[mp.mpf(float(t)) for t in row] for row in L]
        b=[mp.mpf(float(t)) for t in rhs]
        x=[]
        for j,(row,q) in enumerate(zip(low,b,strict=True)):
            x.append((q-mp.fsum(row[i]*x[i] for i in range(j)))/row[j])
        return np.array([float(q) for q in x])


def known():
    # Deterministic structured test. No seed or observation stream.
    n=28
    a=np.arange(1.,n*n+1).reshape(n,n)
    leading=np.linalg.qr(np.sin(a*.3183)+np.cos(a*.497)+np.eye(n))[0]
    L=np.linalg.cholesky((leading*np.geomspace(1,1e-7,n))@leading.T)
    inv=solve_triangular(L,np.eye(n),lower=True)
    action=ActionCertificate.build(L,inv)
    omission=OmissionCertificate()
    sheet=CoordinateRounding()
    truth_tensor=np.zeros((n*n,n*n))
    fitted_tensor=np.zeros_like(truth_tensor)
    max_rel=0.
    max_ratio=0.
    maximum_guard_relative=0.
    for column in (np.arange(0,n,2),np.arange(1,n,2),np.arange(n)):
        basis=np.arange(1.,1+len(column))
        u=np.sin(np.arange(1.,8.)[:,None]*basis*.291)
        v=np.cos(np.arange(1.,8.)[:,None]*basis*.448)
        U,eu=action.action(u,column)
        V,ev=action.action(v,column)
        X=[]; Y=[]
        for first,second in zip(u,v,strict=True):
            c=np.zeros(n); s=np.zeros(n)
            c[column]=first
            s[column]=second
            X.append(mp_forward(L,c))
            Y.append(mp_forward(L,s))
        X,Y=np.stack(X),np.stack(Y)
        for actual,exc,expect in ((U,eu,X),(V,ev,Y)):
            norms=np.linalg.norm(expect,axis=1)
            gap=np.linalg.norm(actual-expect,axis=1)
            max_rel=max(max_rel,float(np.max(gap/norms)))
            max_ratio=max(max_ratio,float(np.max(gap/exc)))
            maximum_guard_relative=max(maximum_guard_relative,float(np.max(exc/norms)))
            if np.any(gap>exc):
                raise ArithmeticError("Multiprecision action outside the outward guard")
        lo,hi=phase_norm2_intervals(U,V,eu,ev)
        omission.add(lo,hi)
        sheet.add(U,V,eu,ev,source_support=len(column))
        midpoint_angle=np.pi/4
        for weight,Z,A in [(.25,X,U),(.0625,X+Y,U+V),(.25,Y,V),(.0625,X-Y,U-V)]:
            w=np.einsum("ni,nj->nij",Z,Z).reshape(len(Z),-1)
            v=np.einsum("ni,nj->nij",A,A).reshape(len(A),-1)
            truth_tensor+=weight*w.T@w
            fitted_tensor+=weight*v.T@v
    bound=sheet.finalize()
    bracket=omission.finalize([1,5,6,9])
    seq=(np.arange(n)*n+np.arange(n))
    truth_sheet=truth_tensor[seq[:,None],seq[None,:]]
    calc_sheet=fitted_tensor[seq[:,None],seq[None,:]]
    observed=float(np.linalg.norm(truth_sheet-calc_sheet))
    if observed>bound["all_coordinate_sheet_error_frobenius_upper"]:
        raise ArithmeticError("Multiprecision sheet outside the guard")
    H=float(np.trace(truth_tensor))
    if not bracket["total_H_interval"][0]<=H<=bracket["total_H_interval"][1]:
        raise ArithmeticError("Multiprecision total H outside the guard")
    coef=np.r_[.002,np.zeros(n-2),.001]
    model=np.outer(coef,coef)
    indices=np.triu_indices(n,1)
    model=model[indices]
    expected_c=float(truth_sheet[indices]@model)
    measured_c=float(calc_sheet[indices]@model)
    q=float(model@model)
    interval=symmetric_error_endpoint(q,measured_c,np.linalg.norm(model),bound["strict_upper_triangle_error_norm_upper"])
    if not interval["raw_signed_delta_interval"][0] <= q-2*expected_c <= interval["raw_signed_delta_interval"][1]:
        raise ArithmeticError("Multiprecision candidate delta outside the guard")
    return {"case": "deterministic 28-dimensional Cholesky with covariance condition approximately 10^7",
            "mp_digits":90,"whitened_rows":42,"max_relative_action_error":max_rel,
            "max_error_fraction_of_outward_action_guard":max_ratio,
            "max_relative_action_guard":maximum_guard_relative,"action":action.report(),
            "true_H":H,"H_bracket":bracket,"coordinate_sheet_observed_diff":observed,
            "coordinate_sheet_guard":bound,"mixed_endpoint_interval":interval,"passed":True}

if __name__=="__main__":
    print(json.dumps(known(),indent=2,allow_nan=False))
