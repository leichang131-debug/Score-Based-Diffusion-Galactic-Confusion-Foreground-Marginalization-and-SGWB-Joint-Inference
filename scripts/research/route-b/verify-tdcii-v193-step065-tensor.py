"""Independent dense known-answer including explicit coordinate tensors."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step065_tensor import audit_tensor


class Gaussian:
    def __init__(self,covariance):
        self.lower = np.linalg.cholesky(covariance)
        self.scale = np.ones(len(covariance))

    def whiten(self,data):
        return solve_triangular(self.lower,data,lower=True,check_finite=False)

    def whiten_adjoint(self,data):
        return solve_triangular(self.lower.T,data,lower=False,check_finite=False)


def physical_answer(batches,factor,probes):
    tensor = np.zeros((4,)*4)
    variance = np.zeros((4,4))
    six = np.zeros(len(probes))
    phase = 2*np.pi*np.arange(40)/40
    for col,a,b in batches:
        ca,cb = np.zeros((len(a),4)),np.zeros((len(a),4))
        ca[:,col],cb[:,col] = a,b
        aw,bw = (np.linalg.solve(factor.lower,value.T).T for value in (ca,cb))
        for ca,cb in zip(aw,bw,strict=True):
            values = np.cos(phase[:,None])*ca+np.sin(phase[:,None])*cb
            cov = (values.T@values)/len(values)
            variance += cov
            wick = (np.einsum("ij,kl->ijkl",cov,cov)+np.einsum("ik,jl->ijkl",cov,cov)
                    +np.einsum("il,jk->ijkl",cov,cov))
            tensor += np.einsum("ni,nj,nk,nl->ijkl",values,values,values,values)/len(values)-wick
            s = values@probes.T
            m2,m4,m6 = [np.mean(s**p,axis=0) for p in (2,4,6)]
            six += m6-15*m4*m2+30*m2**3
    return tensor,variance,six


def witness():
    covariance = np.array([[3.0,0.2,-0.5,0.3],[0.2,1.1,0.2,-0.1],
                           [-0.5,0.2,1.9,-0.35],[0.3,-0.1,-0.35,.7]])
    factor = Gaussian(covariance)
    axes = np.array([[1.,0.,0.,0.],[-1.,2.,3.,.5],[.7,.2,-.3,1.]])
    probes = np.array([[1.,1.,1.,1.],[1.,-2.,1.,0.],[0.,2.,0.,-1.]])
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    probes /= np.linalg.norm(probes,axis=1,keepdims=True)
    masses = np.array([[.92,.12,.33],[.04,.12,.13],[0.,0.,0.]])
    names = ["overweighted","candidate","zero"]
    batches = [
        (np.array([0,2]),np.array([[.32,1.33],[.31,-.50]]),np.array([[.12,.31],[-.21,.50]])),
        (np.array([0,1,3]),np.array([[.31,-.12,.30],[.08,-.40,.91]]),
         np.array([[.11,-.13,.18],[.09,.23,-.08]])),
        (np.arange(4),np.zeros((1,4)),np.zeros((1,4))),
    ]
    tensor,variance,six = physical_answer(batches,factor,probes)
    mixed_index = np.triu_indices(4,k=1)

    def endpoints(t):
        slice4 = np.einsum("iijj->ij",t)
        projected = np.einsum("ijkl,ni,nj,nk,nl->n",t,probes,probes,probes,probes)
        return {"full":t,"diagonal":slice4.diagonal(),"mixed":slice4[mixed_index],"direction":projected}

    truth = endpoints(tensor)
    models = {n:endpoints(-np.einsum("a,ai,aj,ak,al->ijkl",w,axes,axes,axes,axes))
              for n,w in zip(names,masses,strict=True)}
    checks = []
    for atom_cap,exact in ((2,False),(7,False),(99,False),(2,True)):
        receipt = audit_tensor(factor,lambda: iter(batches),axes,masses,probes,
                               retained_atoms=atom_cap,exact_slices=exact,candidate_names=names)
        physical = receipt["physical"]
        np.testing.assert_allclose(physical["projection_k6"],six,rtol=0.,atol=2e-14)
        np.testing.assert_allclose(physical["projection_k4"],truth["direction"],rtol=0.,atol=2e-14)
        np.testing.assert_allclose(physical["total_atom_mass"],-np.einsum("iijj->",tensor),rtol=0.,atol=2e-14)
        np.testing.assert_allclose(physical["second_trace"],variance.trace(),rtol=0.,atol=2e-14)
        assert physical["phase_atom_count"]==16 and physical["source_count"]==5
        widths = []
        for name,r in receipt["candidates"].items():
            for end,value in truth.items():
                base,model = value.ravel(),models[name][end].ravel()
                delta = float(np.sum((model-base)**2)-base@base)
                cross,norm = float(model@base),float(np.linalg.norm(base))
                fields = {"raw_squared_error_delta":delta,"physical_contraction":cross,
                          "physical_norm":norm,"relative_squared_error_delta":delta/norm**2}
                for field,result in fields.items():
                    lower,upper = r[end][field]
                    assert lower-2e-13<=result<=upper+2e-13,(atom_cap,exact,name,end,field,lower,result,upper)
                    if end in ("full","direction") and field in ("raw_squared_error_delta","physical_contraction"):
                        assert upper-lower<2e-13
                width = np.ptp(r[end]["raw_squared_error_delta"])
                if (exact or atom_cap==99) and end in ("diagonal","mixed"):
                    assert width<2e-13
                widths.append(width)
        checks.append({"retention":atom_cap,"exact_coordinate_mode":exact,
                       "maximum_delta_width":float(max(widths)),
                       "relative_phase_mass_closure":physical["mass_phase_closure_relative_error"],
                       "relative_phase_direction_closure":physical["direction_phase_closure_relative_error"],
                       "relative_coordinate_closure":physical["coordinate_phase_closure_relative_error"]})
    assert checks[1]["maximum_delta_width"]<checks[0]["maximum_delta_width"]
    assert all(row["relative_phase_mass_closure"]<1e-14 for row in checks)
    return {"checks":checks,"truth_moments_from_uniform_phases":40,
            "uniform_moments_include_wick_subtraction":True,"verdict":"pass"}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    result = witness()
    with args.out.open("x") as file:
        json.dump(result,file,allow_nan=False,indent=2)
        file.write("\n")
