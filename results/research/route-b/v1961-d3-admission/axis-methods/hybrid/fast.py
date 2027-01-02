from fractions import Fraction
from pathlib import Path
import json
import math
import runpy
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065a_projected_rays import safe_norms

stage=Path("scripts/research/route-b")
base=runpy.run_path(str(stage/"verify-tdcii-v193-step065a-stationary-dominance.py"))
core=base["CORE"]
original=core["OLD"]
up, down, frob, gamma = (core[k] for k in ("upper","down","frob","gamma"))
gemm=original["matmul"]
tiny=np.nextafter(0.,1.)
here=Path(__file__).parent

def enclosed_product(a,b):
    n=a.shape[1]
    point=gemm(a,b)
    # With gamma bound g, exact absolute dot ≤ (abs GEMM+underflow)/(1−g).
    # Keep a scalar underflow term for n products and n additions.
    g=gamma(2*n+8)
    under=(8*n+8)*tiny
    error=up((g*gemm(abs(a),abs(b))+under)/down(1-g),16)
    return point,error

def triangular_residual(inv,l):
    p,r=enclosed_product(inv,l)
    diag=np.arange(len(p))
    p[diag,diag],lost=core["two_sum"](p[diag,diag], -1.)
    r[diag,diag]=up(r[diag,diag]+np.abs(lost),8)
    val=up(np.abs(p)+r,8)
    rows=safe_norms(val)
    defect=float(up(math.hypot(*rows),24))
    return rows,defect,float(frob(p)),float(frob(r))

def certify_stationary(lib, cov):
    start, t=perf_counter(),{}
    d=DenseGaussian.factor(cov)
    t["chol"]=perf_counter()-start
    point, radius=enclosed_product(d.lower,d.lower.T)
    zeros=np.zeros_like(cov)
    residual, rerror=original["compensated_residual"](lib,(cov,zeros,zeros),d,point,zeros,radius)
    residual,rerror=core["symmetrize"](residual,rerror)
    t["scaled_residual"]=perf_counter()-start-sum(t.values())
    bound=float(up(frob(residual)+frob(rerror),12))
    inv=solve_triangular(d.lower,np.eye(len(cov)),lower=True,check_finite=False)
    _,rho,_,_=triangular_residual(inv,d.lower)
    inv_bound=float(up(frob(inv)/down(1-rho),12))
    eta=float(up(inv_bound*inv_bound*bound,12))
    t["inv_and_enclosure"]=perf_counter()-start-sum(t.values())
    require=lambda v: v or (_ for _ in ()).throw(ValueError("Stationary PD not certified"))
    require(0<=rho<1 and 0<=eta<1)
    return {"positive_definite":True,"preconditioned_min_eigen_lower":float(down(1-eta)),
            "preconditioned_covariance_residual_frobenius_upper":eta,"inverse_left_defect_frobenius_upper":rho,
            "inverse_frobenius_upper":inv_bound,"covariance_residual_frobenius_upper":bound,
            "dimension":len(cov),"timing_s":t,"wall_seconds":perf_counter()-start}

def known():
    a=np.array([[1.,2**-53,.3,-.2],[-1.,2**-60,3.4,0.],
                [124.,2**-45,0.,.4],[.7,0.,-.55,1.3],[1e-65,-3.6,8.2,1.]])
    b=a[:,::-1].copy()
    p,r=enclosed_product(a.T,b)
    errors=[]
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            exact=sum(Fraction(x)*Fraction(y) for x,y in zip(a.T[i],b[:,j],strict=True))
            e=abs(Fraction(p[i,j])-exact)
            assert e<=Fraction(r[i,j])
            errors.append(float(e/Fraction(r[i,j])))
    return {"checked":len(errors),"worst_fraction":max(errors)}

bank=Path("/Users/leichang/Documents/Codex/tdcii-065a-development-reference-runtime/primary")
data=Path("results/research/route-b/v1961-d3-admission/centers/d3-002/receipt.json")
job=json.loads(data.read_bytes())
assert job["center"]["id"]=="d3-002"
library, native=core["OLD"]["PART"]["native_engine"](stage/"tdcii_cov_eft.c",here/"stationary.dylib")
cov,weights=base["STATIONARY"](np.asarray(job["center"]["theta"]),json.loads((bank/"source-bank.json").read_bytes()))
print("stationary exact same preflight",core["array_pin"](cov), "source weights",core["array_pin"](weights),flush=True)
print("known-answer",known(),flush=True)
print("2x2",certify_stationary(library,np.array([[2.,.375],[.375+2**-40,1.]])),flush=True)
print("fast",json.dumps(certify_stationary(library,cov)), flush=True)
start,cpu=perf_counter(),process_time()
ref=base["check_positive"](library,cov)
ref.update(wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
print("prior",json.dumps(ref),flush=True)
