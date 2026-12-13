#!/usr/bin/env python3
"""Recheck LC5 dense reference in a fixed center-whitened coordinate system."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, lu_factor, lu_solve, solve_triangular

ROOT = Path.cwd()
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc5.json"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def dense_stable(factors, unit_states, covariance, determinant):
    """Apply center-derived scaling and triangular congruence to a candidate."""
    l0,scale = factors
    c = covariance/scale[:,None]/scale
    stable = solve_triangular(l0,c,lower=True)
    stable = solve_triangular(l0,stable.T,lower=True)
    antisym = np.max(np.abs(stable-stable.T))
    stable = (stable+stable.T)*0.5
    root = cholesky(stable,lower=True)
    lu,piv = lu_factor(stable)
    diagonal = lu.diagonal()
    if (np.count_nonzero(piv!=np.arange(len(piv)))+np.count_nonzero(diagonal<0))%2:
        raise ValueError("Unexpected determinant sign")
    x = solve_triangular(root,unit_states,lower=True)
    solved = lu_solve((lu,piv),unit_states)
    value = determinant-np.log(root.diagonal()).sum()-0.5*np.sum(x*x,axis=0)
    alternate = determinant-0.5*np.log(np.abs(diagonal)).sum()-0.5*np.sum(unit_states*solved,axis=0)
    return value, float(np.max(np.abs(value-alternate))), float(antisym), \
        float(np.max(np.abs(stable@solved-unit_states))), float(root.diagonal().min())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical",type=Path,required=True)
    parser.add_argument("--scale",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    start = perf_counter()
    cfg = json.loads(CONFIG.read_text())
    th = cfg["thresholds"]
    receipt_path = args.physical/"generator.json"
    origin = json.loads(receipt_path.read_text())
    paths = [args.physical/f"cov-{i}.npy" for i in range(13)]
    if [digest(p) for p in paths]!=origin["dense_sha256"]:
        raise ValueError("Generated density cache changed")
    matrices = [np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]
    draws_path = args.physical/"diagnostic.npz"
    if digest(draws_path)!=origin["states_sha256"]:
        raise ValueError("Diagnostic state archive changed")
    with np.load(draws_path,allow_pickle=False) as d:
        y = d["states"]
    raw_receipt = json.loads((args.scale/"scale.json").read_text())
    likelihoods = args.scale/"scale-loglike.npz"
    if digest(likelihoods)!=raw_receipt["likelihood_archive_sha256"]:
        raise ValueError("Scale receipt array mismatch")
    args.out.mkdir()
    rows = []
    payload = {}
    with np.load(likelihoods,allow_pickle=False) as published:
        for band in raw_receipt["bands"]:
            start_band = perf_counter()
            width,low = band["width"],band["start"]
            index = np.arange(4740).reshape(2,395,6)[:,low:low+width].ravel()
            subset = lambda a: a if width==395 else a[np.ix_(index,index)]
            c0 = subset(matrices[0])
            scale = np.sqrt(c0.diagonal())
            l0 = cholesky(c0/scale[:,None]/scale,lower=True)
            v = y[...,index].reshape(-1,len(index)).T/scale[:,None]
            v = solve_triangular(l0,v,lower=True)
            const = -np.log(scale*l0.diagonal()).sum()-0.5*len(index)*np.log(2*np.pi)
            const += 4*width*np.log(6)
            results = [dense_stable((l0,scale),v,subset(c),const) for c in matrices]
            values = np.stack([r[0] for r in results]).reshape(13,*y.shape[:-1])
            err,asym,resid,decomp = zip(*(r[1:] for r in results),strict=True)
            name = f"w{width}_s{low}_dense"
            delta = values-published[name]
            pair_error = np.ptp(delta,axis=0).max()
            raw = values[1:].reshape(3,2,2,*y.shape[:-1])
            fd = (raw[:,:,1]-raw[:,:,0])/(2*np.asarray(cfg["stencil_h"]))[None,:,None,None]
            step = np.max(np.abs(fd[:,1]-fd[:,0]))
            passed = (max(err)<=th["normalized_logpdf_abs_nat"] and
                      max(max(resid),max(asym))<=th["normalized_operator_abs"] and min(decomp)>0 and
                      pair_error<th["strict_pair_span_nat"] and step<=th["step_nat_per_u"])
            rows.append(dict(width=width,start=low,absolute_logpdf_error_nat=max(err),
                             solve_residual=max(resid),pre_symmetry_error=max(asym),min_root_diagonal=min(decomp),
                             unconditioned_absolute_change=float(np.max(np.abs(delta))),
                             unconditioned_pair_span_nat=float(pair_error),score_step_max=float(step),
                             numerically_qualified=bool(passed),wall_seconds=perf_counter()-start_band))
            payload[name] = values
            print(f"Stable dense {width} from {low}: {passed}, maximum Cholesky/LU error {max(err):.3g} nat",flush=True)
    archive = args.out/"dense-stable-loglike.npz"
    np.savez_compressed(archive,**payload)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
    receipt=dict(config_sha256=digest(CONFIG),script_sha256=digest(Path(__file__)),
                 physical_receipt_sha256=digest(receipt_path),initial_scale_sha256=digest(args.scale/"scale.json"),
                 archive_sha256=digest(archive),bands=rows,numerically_qualified=all(x["numerically_qualified"] for x in rows),
                 wall_seconds=perf_counter()-start,peak_rss_bytes=rss,python=sys.version.split()[0],numpy=np.__version__,
                 platform=platform.platform())
    if rss>cfg["budget"]["peak_rss_gib"]*1024**3 or receipt["wall_seconds"]>cfg["budget"]["stage_seconds"]:
        raise ValueError("Resource budget")
    (args.out/"dense-stable.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
