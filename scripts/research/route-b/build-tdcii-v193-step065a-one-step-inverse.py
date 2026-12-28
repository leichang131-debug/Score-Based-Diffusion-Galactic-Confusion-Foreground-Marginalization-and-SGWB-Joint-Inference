#!/usr/bin/env python3
"""Build a compensated one-step whitening inverse with an analytic residual certificate."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
FULL_INVERSE = "build-tdcii-v193-step065a-two-limb-whitener.py"
CORE_PATH = Path(__file__).with_name(FULL_INVERSE)
if not CORE_PATH.exists():
    CORE_PATH = SCRIPTS / FULL_INVERSE
BASE = runpy.run_path(str(CORE_PATH))
CORE, FACTOR = BASE["CORE"], BASE["REPAIR"]
require, digest, read, write, upper, frob, two_sum = (
    BASE[k] for k in ("require", "digest", "read", "write", "outward", "frob", "two_sum"))
TINY = CORE["TINY"]


def refine(anchor, fhi, flo):
    """Apply one Newton step and bound its residual without a second dense product."""
    rmid, rrad, rho = BASE["left_defect"](anchor, np.zeros_like(anchor), fhi, flo)
    initial_radius = float(frob(rrad))
    require(0 <= rho < 1, "Initial inverse proof is not contractive")
    del rrad
    # Compensated B' = B - Rmid B, with a certificate for the split storage.
    m, l, radius = FACTOR["dot_enclosure"](np.ascontiguousarray(rmid.T), anchor)
    high, residual = two_sum(anchor, -m)
    low, dropped = two_sum(residual, -l)
    high, low = two_sum(high, low)
    storage = float(frob(upper(radius + np.abs(dropped) + 16*TINY, 10)))
    factor_norm = float(upper(frob(fhi) + frob(flo), 10))
    # B'F-I=(R-Rmid)-Rmid R+ (B'_stored-B'_algebraic) F.
    # Rmid*R = R² - (R-Rmid) R. Each term has its own operator bound.
    proof = float(upper(initial_radius * (1.+rho) + rho*rho + storage*factor_norm, 20))
    require(np.array_equal(high, np.tril(high)) and np.array_equal(low, np.tril(low))
            and np.all(high.diagonal() > np.abs(low.diagonal()))
            and 0 <= proof < 1, "One-step shared matrix is not certified")
    return high, low, {"left_defect_frobenius_upper": proof,
                      "left_defect_enclosure_frobenius_upper": proof,
                      "baseline_left_defect_frobenius_upper": rho,
                      "baseline_left_defect_radius_frobenius_upper": initial_radius,
                      "split_storage_frobenius_upper": storage,
                      "factor_frobenius_upper": factor_norm,
                      "iterations": [{"left_defect_frobenius_upper": rho},
                                     {"left_defect_frobenius_upper": proof}],
                      "certificate": "analytic Newton residual identity",
                      "verified_against_two_limb_triangular_factor": True}


def known_answer():
    from scipy.linalg import solve_triangular
    import mpmath as mp

    witnesses = []
    for diagonal in (1., 4e-6, 3e-8):
        factor = np.array([[1.,0.,0.],[.37,diagonal,0.],[-.12,.25,1.3]])
        tail = np.tril(np.array([[8.,0.,0.],[-1.,2.,0.],[3.,4.,-5.]]))*1e-19
        anchor = solve_triangular(factor,np.eye(len(factor)),lower=True)
        hi,lo,cert=refine(anchor,factor,tail)
        with mp.workdps(100):
            represented = mp.matrix(hi.tolist())+mp.matrix(lo.tolist())
            exact_factor = mp.matrix(factor.tolist()) + mp.matrix(tail.tolist())
            residual = mp.norm(represented*exact_factor-mp.eye(3))
            require(residual <= mp.mpf(cert["left_defect_frobenius_upper"])
                    < mp.mpf(cert["baseline_left_defect_frobenius_upper"]),
                    "100-digit inverse residual certificate failed")
            witnesses.append({"diagonal":diagonal,"mp_digits":100,
                              "mp_residual_frobenius":float(residual),**cert})
    return {"passed":True,"cases":witnesses}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("freeze","run","known-answer"),required=True)
    for name in ("chart","factor","priority-gate","out"):
        p.add_argument("--"+name,type=Path,required=name=="out")
    p.add_argument("--target",choices=("factor_only","combined"))
    a=p.parse_args()
    if a.mode=="known-answer":
        a.out.mkdir(parents=True,exist_ok=False)
        write(a.out/"known-answer.json",known_answer())
        return
    frozen=BASE["registration"](a)
    frozen["initial_inverse_implementation_sha256"]=frozen["implementation_sha256"]
    frozen["implementation_sha256"]=digest(Path(__file__))
    frozen["one_step_algorithm"]="compensated Dyson/Newton residual with exact leading product"
    reg=a.out/"registration.json"
    if a.mode=="freeze":
        a.out.mkdir(parents=True,exist_ok=False)
        write(reg,frozen)
        return
    require(read(reg)==frozen and not (a.out/"receipt.json").exists(),
            "One-step inverse not enrolled or already computed")
    start=perf_counter()
    pins=frozen["inputs"]

    def load(path,pin):
        require(digest(path)==pin,f"Frozen inverse input changed: {path.name}")
        return np.load(path,allow_pickle=False,mmap_mode="r")
    anchor=load(a.factor/"inverse.npy",pins["inverse"])
    hi,lo=(load(a.factor/a.target/name,pins[name]) for name in ("factor-hi.npy","factor-lo.npy"))
    out_hi,out_lo,certificate=refine(anchor,hi,lo)
    outputs={}
    for name,array in (("inverse-hi.npy",out_hi),("inverse-lo.npy",out_lo)):
        path=a.out/name
        np.save(path,array,allow_pickle=False)
        outputs[name]=digest(path)
    write(a.out/"receipt.json",{
        **frozen,"schema":"tdcii-v193-step065a-shared-two-limb-whitener-v1",
        "registration_sha256":digest(reg),"outputs":outputs,**certificate,
        "wall_seconds":perf_counter()-start})


if __name__=="__main__":
    main()
