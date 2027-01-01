#!/usr/bin/env python3
"""Pressure-only blocked Cholesky diagnostic preserving the lower-triangular chart."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian, balanced_covariance, native_algebra_probes
from tdcii_v193_step065a_block_factor_product import dot_enclosure, known_answer

SCRIPTS = Path("scripts/research/route-b")
PARENT = runpy.run_path(str(SCRIPTS / "run-tdcii-v195-c6-1.py"))


def sha(path):
    return PARENT["digest"](Path(path))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def relative_cols(got, wanted):
    return float(np.max(np.linalg.norm(got-wanted, axis=0)/np.linalg.norm(wanted, axis=0)))


def refined_factor(covariance, width):
    # Keep diagonal equilibration, coordinate order and positive Cholesky diagonal.
    matrix, scales = balanced_covariance(covariance)
    dim = len(matrix)
    L = np.zeros_like(matrix)
    max_radius = 0.
    for start in range(0, dim, width):
        end = min(start+width, dim)
        block = matrix[start:, start:end]
        if start:
            left = L[start:,:start]
            right = L[start:end,:start]
            high, low, radius = dot_enclosure(left.T, right.T)
            block = (block-high)-low
            max_radius = max(max_radius,float(radius.max()))
        top = block[:end-start]
        diagonal = cholesky((top+top.T)*.5, lower=True, check_finite=False)
        L[start:end, start:end] = diagonal
        L[end:, start:end] = solve_triangular(diagonal, block[end-start:].T, lower=True,
                                             check_finite=False).T
    check(np.all(L.diagonal()>0) and np.isfinite(L).all(),"Invalid refined factor")
    return DenseGaussian(L,scales), max_radius


def density(ctx, factor, theta, rhs, white):
    d=factor.logpdf(rhs,raw_xyz_measure=True)
    return d, ctx.module.head(ctx.physical.models, theta, white.T)+d


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--protocol",type=Path,required=True)
    pa.add_argument("--bank",type=Path,required=True)
    pa.add_argument("--out",type=Path,required=True)
    a=pa.parse_args()
    p=json.loads(a.protocol.read_text())
    check(all(sha(k)==v for k,v in p["pinned_sha256"].items()),"Changed inputs")
    check(all(sha(a.protocol.parent/k)==v for k,v in p["parents_sha256"].items()),"Changed plan")
    small=known_answer()
    ctx=PARENT["ReplayContext"](Path("configs/research/route-b/v195-c6-1/protocol.json"),a.bank)
    with np.load("results/research/route-b/v193-step062/solver-witness.npz",allow_pickle=False) as w:
        theta=w["theta"]
    cfg=PARENT["load_json"](Path("configs/research/route-b/v193-step062/protocol.json"))
    hist=cfg["inputs"]["historical_g"]
    reference=ctx.module.field(ctx.module.checked(Path(hist["archive"]),hist["sha256"]),hist["key"])
    rhs=np.concatenate((reference,ctx.physical.y),axis=0).T
    grid=np.arange(1,4741,dtype=float)
    probes=np.stack([np.sin(grid/j)/np.sqrt(len(grid)) for j in (1,3,7,11)],axis=1)
    rows={}
    gates=p["limits"]
    for node in p["nodes"]:
        point=theta[node]
        cov=ctx.physical.direct(point)
        orig=DenseGaussian.factor(cov)
        start=perf_counter()
        refined, radius=refined_factor(cov,p["layout"]["factor_tile"])
        seconds=perf_counter()-start
        z0,z1=orig.whiten(rhs),refined.whiten(rhs)
        d0,b0=density(ctx,orig,point,rhs,z0)
        d1,b1=density(ctx,refined,point,rhs,z1)
        alg=native_algebra_probes(refined,cov,probes)
        coords=relative_cols(z1,z0)
        projection=float(max(np.max(np.abs(m["axis"] @ (z1-z0))) for m in ctx.physical.models))
        density_max=float(max(np.max(abs(d1-d0)),np.max(abs(b1-b0))))
        rows[str(node)]=dict(old_algebra=native_algebra_probes(orig,cov,probes),refined_algebra=alg,
             refined_factor_seconds=seconds,max_enclosure_radius_panel_products=radius,
             white_relative_to_original_max=coords,head_projection_abs_max=projection,
             D_B_abs_max_nat=density_max,passed_pressure_probe=(
             max(alg.values())<=gates["native_algebra_relative_max"] and
             coords<=gates["white_against_original_relative_per_rhs"] and
             projection<=gates["head_projection_max_absolute"] and
             density_max<=gates["D_B_max_absolute_nat"]))
        print(f"Refinement node {node} {seconds:.3f}s",flush=True)
        del cov,orig,refined
    with a.out.open("x") as f:
        json.dump(dict(protocol_sha256=sha(a.protocol),runner_sha256=sha(Path(__file__)),nodes=rows,
             exact_product_known_answer=small,complete_panel_admitted=False,held_streams_opened=False),
             f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
