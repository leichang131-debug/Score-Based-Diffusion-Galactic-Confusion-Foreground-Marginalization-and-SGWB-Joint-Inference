#!/usr/bin/env python3
"""Bound rounded phase-Gram and Cholesky actions for the fixed 06.5a controls."""

import argparse
import ctypes
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian, balanced_covariance
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor


REPO = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
CONFS = Path("configs/research/route-b/v193-step065a")
PLAN = CONFS/"spatial-whitening-recheck.json"
LOCAL_PATH = SCRIPTS/"replay-tdcii-v193-step065a-precise-delay-local-bounds.py"
HELPER_PATH = SCRIPTS/"verify-tdcii-v193-step065a-rebuild-canary.py"
DIM = 4740
CHART_BUDGET = 2e-11
RESIDUAL_BLOCK = 128
UNIT = 2.0**-53
TINY = float.fromhex("0x0.0000000000001p-1022")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def gamma(n):
    x = n*UNIT
    require(0 <= x < 1, "Noncontractive binary64 roundoff count")
    return float(up(x/(1-x)))


def outward_nonnegative(x, n):
    return up(x/(1-gamma(n)))


def positive_sum(values):
    return float(outward_nonnegative(math.fsum(values), 4))


def frob_upper(x):
    # Pairwise variation is immaterial here. Split into rows so the norm
    # roundoff bound grows with dimension rather than total entry count.
    tiles = []
    for i in range(0, len(x), 128):
        cell = x[i:i+128].copy()
        absolute = np.abs(cell)
        a = np.max(absolute, axis=1)
        mask = a > 0
        scaled = absolute[mask]/a[mask,None]
        local = np.sum(scaled**2, axis=1)**0.5*a[mask]
        if len(local):
            tiles.extend(outward_nonnegative(local, 2*x.shape[1]+10).tolist())
    if not tiles:
        return 0.0
    return outward_nonnegative(math.hypot(*tiles), 6)


def high_low(values):
    """Select power-of-two integers after a per-column exponent shift."""
    _, exponent = np.frexp(np.max(np.abs(values), axis=0))
    normalized = np.ldexp(values, -exponent)[...]
    require(np.all(np.ldexp(normalized, exponent) == values),
            "A source product cannot be normalized without loss")
    # 20 high bits ensure exact sums even for 4740 terms in each dot.
    # The same recipe applies to all supports and both factor products.
    base = np.ldexp(np.trunc(np.ldexp(normalized, 20)), -20)
    if len(values):
        require(len(values)*2**40 < 2**53, "High fixed-point dot exceeds exact accumulator")
    rest=normalized-base
    require(np.all(base+rest==normalized),"Mantissa split lost a bit")
    return base, rest, exponent


def raw_split(value, radius):
    return value, np.zeros_like(value), radius


def split_product(left, right):
    """Outward product enclosure of exact decoded columns via fixed-point split."""
    require(left.shape[0]==right.shape[0] and left.shape[0]>0,
            "Split dot dimensions differ")
    h, l, s = high_low(left)
    k, m, t = high_low(right)
    count = left.shape[0]
    hh = matmul(h.T,k)
    cross = matmul(h.T,m)+matmul(l.T,k)
    tail = matmul(l.T,m)
    correction = cross + tail
    bound = (matmul(abs(h).T,abs(m))+matmul(abs(l).T,abs(k))+
             matmul(abs(l).T,abs(m)))
    radius = outward_nonnegative(gamma(2*count+16)*bound, 6)
    scale = s[:,None] + t[None,:]
    # Validated in the data range before exposing an enclosure.
    high, low, error = (np.ldexp(x,scale) for x in (hh, correction,radius))
    require(np.isfinite(high).all() and np.isfinite(low).all()
            and np.isfinite(error).all(), "Split exponent overflow")
    require(all(np.array_equal(np.ldexp(y,-scale),x)
                for y,x in ((high,hh),(low,correction),(error,radius))),
            "A split exponent loses precision")
    # Scale the absolute underflow allowance from normalized coordinates.
    tiny_guard=np.ldexp((32*count+64)*TINY,scale)
    require(np.isfinite(tiny_guard).all(),"Underflow allowance exponent overflow")
    error=up(error+up(tiny_guard))
    return high, low, error


def native_engine(cfile, output):
    compiler = "clang"
    flags = ["-O3", "-std=c99", "-Wall", "-Wextra", "-Werror",
             "-fno-fast-math", "-ffp-contract=off",
             "-dynamiclib" if sys.platform=="darwin" else "-shared"]
    subprocess.run([compiler,*flags,str(cfile),"-o",str(output)], check=True)
    lib = ctypes.CDLL(str(output.resolve()))
    pd = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    pi = np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS")
    lib.tdcii_cov_insert_banded.argtypes=[ctypes.c_size_t,ctypes.c_size_t,pi]+[pd]*6
    lib.tdcii_cov_dense_add.argtypes=[ctypes.c_size_t]+[pd]*6+[ctypes.c_double]
    lib.tdcii_cov_scaled_residual.argtypes=[ctypes.c_size_t]+[pd]*9
    for name in ("tdcii_cov_insert_banded", "tdcii_cov_dense_add", "tdcii_cov_scaled_residual"):
        getattr(lib,name).restype=None
    return lib, {"c_source_sha256":digest(cfile),"binary_sha256":digest(output),
                 "compiler_flags":flags}


def numerical_known_answer(lib):
    source = np.array([[.3,.0000014,.08],[.59,-.000004,-.13],
                       [1e-12,3.1e-7,.021],[-.17,.0000066,1e-16]])
    high,low,rad=split_product(source,source)
    f=Fraction.from_float
    counts=0
    cov=np.array([[.2,.01,.11],[.01,.3,.04],[.11,.04,12.]])
    diag=np.sqrt(cov.diagonal())
    coef=np.float64(.8633)
    fgram=[]
    for i in range(3):
        for j in range(3):
            v=sum(f(aa)*f(bb) for aa,bb in zip(source[:,i],source[:,j],strict=True))
            require(abs(v-f(high[i,j])-f(low[i,j]))<=f(rad[i,j]),"Exact dot escaped bound")
            fgram.append(v)
            counts+=1
    a,b,c=(np.zeros((3,3)) for _ in range(3))
    lib.tdcii_cov_insert_banded(3,3,np.array([0,1,2],dtype=np.intc),a,b,c,high,low,rad)
    ha,la,ra=cov.copy(),np.zeros_like(cov),np.zeros_like(cov)
    lib.tdcii_cov_dense_add(9,ha,la,ra,a,b,c,float(coef))
    fac=DenseGaussian.factor(cov)
    fhi,flo,frad=split_product(fac.lower.T,fac.lower.T)
    signed,error=(np.empty_like(cov) for _ in range(2))
    lib.tdcii_cov_scaled_residual(3,signed,error,diag,ha,la,ra,fhi,flo,frad)
    for i in range(3):
        for j in range(3):
            v=(f(cov[i,j])+f(coef)*fgram[3*i+j]/2)/f(diag[i])/f(diag[j])
            ref=sum(f(x)*f(y) for x,y in zip(fac.lower[i],fac.lower[j],strict=True))
            require(abs(v-ref-f(signed[i,j]))<=f(error[i,j]),"Exact residual escaped bound")
            counts+=1
    return {"scope":"Synthetic exact rational dots, EFT accumulation and equilibration",
            "exact_cases":counts, "passed":True}


def freeze(implementation, signature):
    plan=read(PLAN)
    require(plan["schema"]=="tdcii-v193-step065a-spatial-whitening-recheck-v1" and
            not plan["new_observation_draws"] and not plan["held_out_physical_confirmation_opened"],
            "Wrong or unsealed protocol")
    require(plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"]==CHART_BUDGET and
            plan["validation"]["positive_scale_and_fallback"]["relative_gate"]==1e-10,"Changed allocation")
    for path, expected in plan["pinned_files"].items():
        require(digest(Path(path))==expected,"Changed frozen artifact: "+path)
    receipt=read(signature)
    require(receipt["runner_sha256"]==digest(Path(__file__)) and
            receipt["protocol_sha256"]==digest(PLAN) and
            receipt["native_sha256"]==digest(implementation),
            "Subrun not registered with these sources before production")
    return plan


def bands(args, lib, plan):
    start=perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    bank_root=args.source
    frozen=read(CONFS/"rebuilt-equivalence.json")
    helpers=runpy.run_path(str(HELPER_PATH))
    bank, roster, retained=helpers["inputs"](frozen,bank_root)
    expected=read(args.registration)["bank_manifests"][args.label]
    require(digest(bank_root/"source-bank.json")==expected
            and bank["spatial_response_protocol_sha256"]==digest(PLAN)
            and bank["stable_response_copy"]==args.label
            and retained=={"moments":3,"coefficient_files":606},"Wrong bank, chart or original asset scope")
    seen=np.zeros(len(roster),dtype=bool)
    results=[]
    for i in range(len(bank["moments"])):
        high,low,rad=(np.zeros((DIM,DIM)) for _ in range(3))
        moments=bank["moments"][i]
        batches=[r for r in bank["coefficient_files"] if r["band_index"]==i]
        seen_band=0
        for row in batches:
            path=bank_root/row["file"]
            require(digest(path)==row["sha256"],"Changed source bytes")
            with np.load(path,allow_pickle=False) as batch:
                cols,rows,ids=(batch[k] for k in ("columns","source_rows","source_ids"))
                require(len(np.unique(cols))==len(cols)
                        and np.all(0<=cols) and np.all(cols<DIM)
                        and len(np.unique(rows))==len(ids)==len(rows)==row["count"]
                        and not np.any(seen[rows]) and np.array_equal(roster[rows],ids),"Changed support or roster")
                seen[rows]=True
                c,s=(batch[k] for k in ("cosine","sine"))
            require(c.shape==s.shape==(row["count"],len(cols)) and
                    np.isfinite(c).all() and np.isfinite(s).all(),"Invalid coefficient arrays")
            ph=np.concatenate((c,s),axis=0)
            q=tuple(np.ascontiguousarray(x) for x in split_product(ph,ph))
            lib.tdcii_cov_insert_banded(DIM,len(cols),np.asarray(cols,dtype=np.intc),
                                      high,low,rad,*q)
            seen_band+=row["count"]
        # Each off-diagonal has two equally valid intervals. The exact Gram
        # is symmetric. Intersecting intervals is unnecessary for a safe bound.
        plane=np.load(bank_root/moments["file"],mmap_mode="r")
        difference=np.empty((DIM,DIM),dtype=np.float64)
        for j in range(0,DIM,RESIDUAL_BLOCK):
            sl=slice(j,j+RESIDUAL_BLOCK)
            difference[sl]=(high[sl]-plane[sl])+low[sl]
        row={"band":i,"sources":seen_band,"batches":len(batches),
             "stored_plane_sha256":moments["sha256"],
             "maximum_absolute_compensated_difference":float(np.max(np.abs(difference))),
             "compensated_difference_frobenius_upper":float(frob_upper(difference)),
             "accumulation_radius_frobenius_upper":float(frob_upper(rad)),
             "compensated_vs_stored_maximum_positive_diagonal_relative":float(np.max(
                 np.divide(np.abs(difference.diagonal()),plane.diagonal(),out=np.zeros(DIM),
                           where=plane.diagonal()!=0)))}
        bundle=args.out/f"band-{i:02}.npy"
        mapped=np.lib.format.open_memmap(bundle,mode="w+",dtype=np.float64,shape=(3,DIM,DIM))
        for ch,a in enumerate((high,low,rad)):
            mapped[ch]=a
        mapped.flush()
        del mapped, difference, high, low, rad, plane
        row["bundle_sha256"]=digest(bundle)
        results.append(row)
        print(args.label, i, "phase Gram complete", flush=True)
    require(seen.all() and len(roster)==218547 and sum(x["batches"] for x in results)==720,
            "Incomplete source/covariance denominator")
    return {"schema":"tdcii-v193-step065a-spatial-compensated-Gram-v1",
            "label":args.label,"bank_manifest_sha256":digest(bank_root/"source-bank.json"),
            "batches":720,"sources":int(seen.sum()),"historical_sha_matches":retained,
            "bands":results, "elapsed_seconds":perf_counter()-start}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--label",choices=("A","B"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--registration",type=Path)
    p.add_argument("--known-answer",action="store_true")
    args=p.parse_args()
    require(not args.out.exists(),"Do not overwrite a numerical receipt")
    native=Path(__file__).with_name("tdcii_cov_eft.c")
    if args.known_answer:
        args.out.mkdir(parents=True)
        plan={}
    else:
        plan=freeze(native,args.registration)
        args.out.parent.mkdir(parents=True,exist_ok=True)
    library_path=args.out.with_suffix(".dylib" if sys.platform=="darwin" else ".so")
    require(not library_path.exists(),"Do not overwrite registered native library")
    library,native_meta=native_engine(native,library_path)
    known=numerical_known_answer(library)
    result=known.copy() if args.known_answer else bands(args,library,plan)
    result.update({"runner_sha256":digest(Path(__file__)),"known_answer":known,"native":native_meta})
    if plan:
        result.update({"protocol_sha256":digest(PLAN),"registration_sha256":digest(args.registration),
                       "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
                       "original_sha256_gate_passed":False,"sealed_streams":plan["sealed_streams"],
                       "legacy_sampling":plan["legacy_sampling"]})
    write(args.out/"receipt.json",result)


if __name__=="__main__":
    main()
