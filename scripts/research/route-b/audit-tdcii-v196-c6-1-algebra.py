#!/usr/bin/env python3
"""Separate matrix action roundoff, asymmetry and residual in the original chart."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import solve_triangular
from tdcii_v193_step062_gaussian import DenseGaussian, native_algebra_probes

SCRIPTS = Path("scripts/research/route-b")
OLD = runpy.run_path(str(SCRIPTS / "replay-tdcii-v193-step065a-historical-coordinates.py"))
PARENT = runpy.run_path(str(SCRIPTS / "run-tdcii-v195-c6-1.py"))
SRC = SCRIPTS / "tdcii_step065a_compensated_dot.c"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rel(a, b):
    return float(np.max(np.linalg.norm(a-b,axis=0)/np.linalg.norm(b,axis=0)))


def evaluate(dot, covariance, probes, factor):
    raw = covariance / factor.scale[:, None] / factor.scale[None, :]
    sym = (raw+raw.T)*.5
    lower = factor.lower

    def tri(v, dual=False):
        return solve_triangular(lower, v, lower=True, trans="T" if dual else "N", check_finite=False)

    rhs = lower @ probes
    goal = tri(rhs)
    operands = {"true_white_congruence":(tri(probes, True), probes),
                "true_solve_residual":(tri(goal, True), goal)}
    values={}
    for name, (rhs, expected) in operands.items():
        raw_round = raw @ rhs
        raw_fixed, radius = dot(raw, rhs.T)
        sym_fixed, _ = dot(sym, rhs.T)
        values[name] = dict(raw_BLAS=rel(tri(raw_round),expected),
                            compensated_raw=rel(tri(raw_fixed),expected),
                            compensated_symmetric=rel(tri(sym_fixed),expected),
                            raw_vs_symmetric_action_whitened_relative=rel(tri(raw_fixed),tri(sym_fixed)),
                            raw_BLAS_vs_compensated_action_whitened_relative=rel(tri(raw_round),tri(raw_fixed)),
                            dot_componentwise_error_nonnegative=bool(np.all(radius>=0)),
                            dot_max_radius=float(radius.max()))
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--cache-protocol",type=Path,required=True)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    plan=json.loads(a.protocol.read_text())
    if plan["parent_sha256"]!=sha(a.cache_protocol) or any(sha(x)!=q for x,q in plan["inputs_sha256"].items()):
        raise ValueError("Changed numerical inputs")
    ctx=PARENT["ReplayContext"](Path("configs/research/route-b/v195-c6-1/protocol.json"), a.bank)
    with np.load("results/research/route-b/v193-step062/solver-witness.npz",allow_pickle=False) as w:
        theta=w["theta"]
    grid=np.arange(1,4741,dtype=float)
    probes=np.stack([np.sin(grid/j)/np.sqrt(len(grid)) for j in (1,3,7,11)],axis=1)
    output={}
    args=["clang",*plan["compiler_flags"],str(SRC)]
    with TemporaryDirectory() as tmp:
        library=Path(tmp)/"dot.dylib"
        subprocess.run(args+["-o",str(library)],check=True)
        dot=OLD["CompensatedProduct"](library)
        known=OLD["known_answer"](dot)
        for node in plan["nodes"]:
            cov=ctx.physical.direct(theta[node])
            factor=DenseGaussian.factor(cov)
            output[str(node)]=dict(original=native_algebra_probes(factor,cov,probes),
                                   decomposition=evaluate(dot,cov,probes,factor))
            del cov, factor
            print("Algebra pressure node",node,flush=True)
    with a.out.open("x") as f:
        json.dump(dict(protocol_sha256=sha(a.protocol),runner_sha256=sha(Path(__file__)),
                       kernel_known_answer=known,nodes=output,gate=plan["gates"],
                       native_chart_modified=False,held_streams_opened=False),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
