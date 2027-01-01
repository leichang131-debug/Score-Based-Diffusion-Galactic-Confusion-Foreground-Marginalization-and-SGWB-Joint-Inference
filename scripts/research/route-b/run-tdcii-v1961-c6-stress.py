#!/usr/bin/env python3
"""Registered native-coordinate Cholesky damping and compensated true-action audit."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter as clock
import numpy as np
from scipy.linalg import solve_triangular
from tdcii_v193_step062_gaussian import DenseGaussian, native_algebra_probes

SRC=Path("scripts/research/route-b")
RES=Path("results/research/route-b")
PIN="2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rel_columns(current, reference):
    return np.linalg.norm(current-reference,axis=0) / np.linalg.norm(reference,axis=0)


def solve(matrix,y,transpose=False):
    return solve_triangular(matrix,y,trans="T" if transpose else "N",lower=True,check_finite=False)


def corrections(cov, factor, probes, dot):
    # Deliberately use the original unsymmetrized native action in both tests.
    L=factor.lower
    A=cov/factor.scale[:,None]/factor.scale[None,:]
    def refined(y,dual=False):
        first=solve(L,y,dual)
        residual,_=dot(L.T if dual else L,first.T,-y)
        return first-solve(L,residual,dual)
    result={}
    for label,triangular in [("ordinary",lambda x,t=False:solve(L,x,t)),("one_refinement",refined)]:
        y=triangular(L@probes)
        for name,target in [("true_white_congruence",probes),("true_solve",y)]:
            v=triangular(target,True)
            action,radius=dot(A,v.T)
            out=triangular(action)
            result[label+"_"+name]=dict(relative=rel_columns(out,target).tolist(),
                action_radius_max=float(radius.max()))
    return result


def test(i,a,rhs,models,theta,archive,legacy,plan,dot):
    data=json.loads((a.out/f"input-{i:02d}.json").read_bytes())
    check(all(sha(a.work/k)==v for k,v in data["artifacts"].items()),"Scratch drift")
    def load(k):
        return np.load(a.work/f"{k}-{i:02d}.npy",allow_pickle=False)
    cov,low,high=map(load,("cov","original","refined"))
    scale=np.sqrt(cov.diagonal())
    native,comp=DenseGaussian(low,scale),DenseGaussian(high,scale)
    start=clock()
    lower=low+plan["factor_fraction"]*(high-low)
    check(np.isfinite(lower).all() and np.all(lower.diagonal()>0) and
          np.array_equal(np.tril(lower),lower),"Not positive lower")
    factor=DenseGaussian(lower,scale)
    z0=native.whiten(rhs)
    check(legacy["stable_key"](z0)==archive["reference"]["white_sha256"]==
          data["white_sha256"],"White fingerprint")
    z=factor.whiten(rhs)
    d=factor.logpdf(rhs,raw_xyz_measure=True)
    rho=models["head"](models["nets"],theta,z.T)
    b=d+rho
    actual=np.stack([m["axis"]@z for m in models["nets"]])
    expected=np.stack([m["axis"]@z0 for m in models["nets"]])
    oracle=np.asarray([legacy["REFERENCE"]["ratio_oracle"](theta,z.T,m) for m in models["nets"]])
    eval_seconds=clock()-start
    ref=archive['reference']
    grid=np.arange(1,len(rhs)+1,dtype=float)
    probes=np.stack([np.sin(grid/j)/np.sqrt(len(grid)) for j in (1,3,7,11)],axis=1)
    alg={k:native_algebra_probes(f,cov,probes)
         for k,f in (("original",native),("refined",comp),("candidate",factor))}
    action=corrections(cov,factor,probes,dot)
    errors=dict(white=rel_columns(z,z0).tolist(),
        projected=np.max(abs(actual-expected),axis=(0,1,2)).tolist(),
        ratio=np.max(abs(rho-ref["rho"]),axis=0).tolist(),
        ratio_oracle=np.max(abs(oracle-rho),axis=0).tolist(),D=abs(d-ref["D"]).tolist(),
        B=np.max(abs(b-ref["B"]),axis=0).tolist())
    maxerr={k:max(v) for k,v in errors.items()}
    record=dict(node=i,input_sha256=sha(a.out/f"input-{i:02d}.json"),
        baseline_native=archive["original_chart_algebra"],algebra=alg,
        refined_white_max=float(rel_columns(comp.whiten(rhs),z0).max()),compensated=action,
        candidate_white_sha256=legacy["stable_key"](z),white_reference_sha256=data['white_sha256'],
        relative_logdet_change=float((factor.logdet-native.logdet)/abs(native.logdet)),
        logdet=factor.logdet,quad=(z*z).sum(axis=0).tolist(),
        D=d.tolist(),rho=rho.tolist(),B=b.tolist(),oracle=oracle.tolist(),
        errors=errors,maxerr=maxerr,seconds_including_controls=clock()-start,
        seconds_damping_and_evaluation=eval_seconds)
    print(i,max(alg["candidate"].values()),max(max(q["relative"]) for q in action.values()),maxerr,flush=True)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("protocol","work","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    check(sha(a.protocol)==PIN,"Child protocol")
    plan=json.loads(a.protocol.read_bytes())
    check(all(sha(k)==v for k,v in plan["inputs_sha256"].items()),"Pinned inputs")
    source=json.loads((a.out/"source.json").read_bytes())
    check(sha(a.work/"rhs.npy")==source["rhs"] and source["protocol"]==PIN,"RHS")
    rhs=np.load(a.work/"rhs.npy",allow_pickle=False)
    legacy=runpy.run_path(str(SRC/"run-tdcii-v196-c6-1-exact-cache.py"))
    controls=runpy.run_path(str(SRC/"audit-tdcii-v196-c6-1-algebra.py"))
    models=runpy.run_path("docs/research-plan/route-ab/v1.9.5-audit/benchmark.py")
    models["nets"]=models["load_models"]()
    rows=[json.loads(s) for s in (RES/"v196-first-parallel/cache/raw/nodes.jsonl").read_text().splitlines()]
    with np.load(RES/"v193-step062/solver-witness.npz",allow_pickle=False) as w:
        theta=w["theta"]
    with TemporaryDirectory() as tmp:
        lib=Path(tmp)/"dot.dylib"
        subprocess.run([*plan["compiler"],str(controls["SRC"]),"-o",str(lib)],check=True)
        dot=controls["OLD"]["CompensatedProduct"](lib)
        known=controls["OLD"]["known_answer"](dot)
        results=[test(i,a,rhs,models,theta[i],rows[i],legacy,plan,dot) for i in plan["stress"]]
    with (a.out/"stress.json").open("x") as f:
        json.dump(dict(protocol=PIN,runner=sha(__file__),rows=results,kernel_check=known),f,
                  indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
