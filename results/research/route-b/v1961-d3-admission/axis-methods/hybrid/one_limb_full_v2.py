from fractions import Fraction
from pathlib import Path
import json
import math
import runpy
from time import perf_counter, process_time
from tempfile import TemporaryDirectory

import numpy as np

stage=Path("scripts/research/route-b")
orig=runpy.run_path(str(stage/"build-tdcii-v193-step065a-repaired-chart-blocked.py"))
core=orig["CORE"]
base=orig["FACTOR"]
axis=runpy.run_path(str(stage/"audit-tdcii-v1961-d3-formal-axes.py"))
gemm, up, upper, gamma, frob, require=(base[k] for k in ("matmul","up","upper","gamma","frob","require"))
tiny=core["TINY"]
block=orig["blocked"]

def split(a,bits):
    _,k=np.frexp(np.max(np.abs(a),axis=0))
    scaled=np.ldexp(a,-k)
    require(np.array_equal(np.ldexp(scaled,k),a),"Inexact column scale")
    high=np.ldexp(np.trunc(np.ldexp(scaled,bits)),-bits)
    require(np.all((high==0.)|(np.abs(scaled)<=2*np.abs(high))),"Sterbenz failed")
    return high,scaled-high,k

def ordinary(a,b):
    n=a.shape[0]
    point=gemm(a.T,b)
    g=gamma(2*n+8)
    # Nonnegative returned sum can be rounded low, so divide by (1-g).
    bound=upper((g*gemm(abs(a).T,abs(b))+(8*n+8)*tiny)/np.nextafter(1-g,-np.inf),16)
    return point,bound

def one_limb_product(left,right,symmetric=False,block_size=None):
    n=len(left)
    bits=20
    require(0<n==len(right) and n*2**(2*bits)<2**53,"Exact high product bound failed")
    x,xt,ex=split(left,bits)
    if symmetric:
        require(left is right,"Mismatched symmetric operands")
        y,yt,ey=x,xt,ex
    else:
        y,yt,ey=split(right,bits)
    h=gemm(x.T,y)
    l,r=np.zeros_like(h),np.zeros_like(h)
    p,b=ordinary(x,yt)
    h,l,r=core["represented_sum"](h,l,r,p)
    r=up(r+b)
    if symmetric:
        h,l,r=core["represented_sum"](h,l,r,p.T)
        r=up(r+b.T)
    else:
        p,b=ordinary(xt,y)
        h,l,r=core["represented_sum"](h,l,r,p)
        r=up(r+b)
    p,b=ordinary(xt,yt)
    h,l,r=core["represented_sum"](h,l,r,p)
    r=up(r+b)
    return core["pack_product"](h,l,r,ex[:,None]+ey[None,:])

def measure(start, cpu):
    return {"wall_seconds":perf_counter()-start,"cpu_seconds":process_time()-cpu}

def benchmark_product(left,right,symmetric=False):
    start,cpu=perf_counter(),process_time()
    one=one_limb_product(left,right,symmetric)
    first=dict(measure(start,cpu),radius_frobenius=float(frob(one[2])),radius_max=float(one[2].max()))
    start,cpu=perf_counter(),process_time()
    multi=block.dot_enclosure(left,right,symmetric=symmetric)
    old=dict(measure(start,cpu),radius_frobenius=float(frob(multi[2])),radius_max=float(multi[2].max()))
    h,e=core["two_sum"](one[0],-multi[0])
    v,f=core["two_sum"](h,one[1]-multi[1])
    absdiff=upper(np.abs(v)+np.abs(e)+np.abs(f)+gamma(4)*(np.abs(one[1])+np.abs(multi[1]))+16*tiny,12)
    combined=upper(one[2]+multi[2]+32*tiny,8)
    # This check is deliberately conservative about comparison rounding.
    if not np.all(absdiff <= combined):
        peak=(np.max(absdiff-combined),np.max(absdiff),np.max(combined))
    else:
        peak=(0.,np.max(absdiff),np.max(combined))
    return {"one_limb":first,"original":old,"arithmetic_overlap_test":list(map(float,peak))}

def known():
    a = np.array([[1.,2**-53,.3,-.2],[-1.,2**-60,3.4,0.],[124.,2**-45,0.,.4],[.7,0.,-.55,1.3],
                 [1e-65,-3.6,8.2,1.]])
    results=[]
    for x,y,sy in ((a,a,True),(a,a[:,::-1].copy(),False)):
        h,l,r=one_limb_product(x,y,sy)
        ratios=[]
        for i in range(x.shape[1]):
            for j in range(y.shape[1]):
                exact=sum(Fraction(v)*Fraction(w) for v,w in zip(x[:,i],y[:,j],strict=True))
                error=abs(exact-Fraction(h[i,j])-Fraction(l[i,j]))
                assert error<=Fraction(r[i,j])
                ratios.append(float(error/Fraction(r[i,j])))
        results.append({"symmetric":sy,"cells":len(ratios),"max_ratio":max(ratios)})
    return results

print("known",json.dumps(known()),flush=True)
row=Path("results/research/route-b/v1961-d3-admission/centers/d3-002/receipt.json")
job=json.loads(row.read_bytes())
root=Path("/Users/leichang/Documents/Codex/tdcii-065a-development-reference-runtime/primary")
man,fine=axis["frozen_bank"](root)
theta=np.asarray(job["center"]["theta"])
if __import__("sys").argv[1] == "products":
    S,w=core["OLD"]["centered_stationary"](theta,man)
    assert axis["array_sha"](S)==job["stationary_sha256"]
    cov=S.copy()
    for term, record in zip(w,man["moments"],strict=True):
        cov += float(term)*np.load(root/record["file"],allow_pickle=False,mmap_mode="r")
    from tdcii_v193_step062_gaussian import DenseGaussian
    from scipy.linalg import solve_triangular
    C=DenseGaussian.factor((cov+cov.T)*.5).lower
    del S,cov
    ct=np.ascontiguousarray(C.T)
    print("anchor LLt",json.dumps(benchmark_product(ct,ct,True)),flush=True)
    inv=solve_triangular(C,np.eye(len(C)),lower=True,check_finite=False)
    print("anchor BL",json.dumps(benchmark_product(np.ascontiguousarray(inv.T),C)),flush=True)
else:
    with TemporaryDirectory(prefix="new-map-",dir=Path(__file__).parent) as folder:
        expected=job
        def positive_fast(lib, cov):
            tools=runpy.run_path(str(Path(__file__).with_name("fast-lib.py")),run_name="fast_lib")
            return tools["certify_stationary"](lib,cov)
        # Supply a standalone alternative for the internal anchor matrix products.
        # Preserve refined Cholesky and final compensated inverse.
        maker=axis["covariance_and_map"]
        original_runpy=runpy.run_path
        def shim(filepath,*args,**kwargs):
            module=original_runpy(filepath,*args,**kwargs)
            if Path(filepath).name=="build-tdcii-v193-step065a-repaired-chart-blocked.py":
                cert=module["block_inverse_certificate"]
                globs=cert.__globals__
                globs["blocked"].dot_enclosure=one_limb_product
                module["STATIONARY"]["check_positive"]=positive_fast
            return module
        maker.__globals__["dot_enclosure"]=one_limb_product
        maker.__globals__["runpy"].run_path=shim
        start,cpu=perf_counter(),process_time()
        try:
            hi,lo,scale,w,receipt=maker(root,man,fine,theta,Path(folder),expected)
            print("map",json.dumps(dict(proof=receipt,**measure(start,cpu))),flush=True)
            labels,count=axis["source_axis_labels"](root,man,axis["load_axes"](),hi,lo,scale,w,receipt,"d3-002")
            gates=axis["axis_passes"](labels)
            modes=("phase","four_ray")
            print("gates",json.dumps(dict(
                count=count,passes=sum(r["passed"] for r in gates),total_axes=len(gates),
                maximum={name:max(r[mode]["relative"][name] for mode in modes for r in gates)
                         for name in ("arithmetic","whitening","total")},**measure(start,cpu))),flush=True)
        finally:
            maker.__globals__["runpy"].run_path=original_runpy
