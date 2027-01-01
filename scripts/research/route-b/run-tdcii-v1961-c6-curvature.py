#!/usr/bin/env python3
"""Evaluate the SW fine stencil by centered Cholesky/LU and compensated forms."""
import argparse
from decimal import Decimal,localcontext
import hashlib
import json
from pathlib import Path
import runpy
from time import perf_counter as clock

import numpy as np
from scipy.linalg import solve_triangular, cholesky
from tdcii_v193_step062_gaussian import DenseGaussian
from sgwb_diffusion.likelihoods.tdcii_stationary_spectrum import stationary_component_psds

SRC=Path('scripts/research/route-b')
RES=Path('results/research/route-b')
PIN="2df8b659cc252fe1fa2e25f12e069ed101762271e4b491c9ed16a48de69fb3b6"


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(condition,label):
    if not condition:
        raise ValueError(label)


def precise_scalar(delta,y0):
    # High-precision scalar reduction only. Triangles and determinant pivots
    # are still floating point and must be checked by an independent LU.
    delta=(delta+delta.T)*.5
    mat=delta.copy()
    mat.flat[::len(mat)+1]+=1.
    root=cholesky(mat,lower=True,check_finite=False)
    x=solve_triangular(root,y0,lower=True)
    x=solve_triangular(root,x,trans='T',lower=True)
    move=delta@y0
    with localcontext() as context:
        context.prec=72
        ld=sum(Decimal(float(u)).ln() for u in root.diagonal())
        q=sum(Decimal(float(u))*Decimal(float(v)) for u,v in zip(move,x,strict=True))
        return str(-ld+q/2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("protocol","work","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    check(digest(a.protocol)==PIN,"Changed child freeze")
    plan=json.loads(a.protocol.read_bytes())
    check(all(digest(k)==v for k,v in plan['inputs_sha256'].items()),"Changed inputs")
    check(digest(a.work/"rhs.npy")==json.loads((a.out/"source.json").read_bytes())["rhs"],"RHS drift")
    rhs=np.load(a.work/"rhs.npy",allow_pickle=False)
    study=runpy.run_path(str(SRC/"build-tdcii-v193-step0604-physical.py"))
    dense=runpy.run_path(str(SRC/"verify-tdcii-v193-step0603-reference.py"))['dense_band_periodic']
    with np.load(RES/"v193-step062/solver-witness.npz",allow_pickle=False) as w:
        theta=w["theta"]
    spec=study['load'](study["SPECTRA"])
    sw=lambda j:stationary_component_psds(spec,theta[j],spec['hubble_si'].item())['SW']
    def load(k,i):
        path=a.work/f'{k}-{i:02d}.npy'
        if k in ('cov','original','refined'):
            record=json.loads((a.out/f'input-{i:02d}.json').read_bytes())
            check(digest(path)==record['artifacts'][path.name],str(path))
        else:
            identity=json.loads((a.out/'history-identity.json').read_bytes())
            check(digest(path)==identity["nodes"][k][str(i)]['actual'],str(path))
        return np.load(path,allow_pickle=False)
    base=load("cov",0)
    factor=DenseGaussian(load("refined",0),np.sqrt(base.diagonal()))
    z=factor.whiten(rhs)
    values={}
    for label in ["current","sw_delta_diagnostic","v062","lc54"]:
        t=clock()
        if label in ("lc54","v062"):
            if not (a.out/"history-identity.json").exists():
                raise ValueError("First complete old spectral reconstructions")
            center=load(label,0)
            native=DenseGaussian.factor(center)
            y=native.whiten(rhs)
        else:
            center=base
            native=DenseGaussian.factor(center)
            y=native.whiten(rhs)
        rows={}
        for i in [17,18]:
            if label=="sw_delta_diagnostic":
                # Isolate projection/assembly roundoff. This changes the input
                # point, hence never use it to replace any archived budget term.
                check(np.array_equal(theta[i,:8],theta[0,:8]),"Non-SW move")
                change=dense((sw(i)-sw(0)).conj()/10.,17280,17214,np.arange(87,482))
            else:
                change=load("cov" if label=="current" else label,i)-center
            delta=study['congruence'](change,native.lower,native.scale)
            val,lu=study['relative_density'](delta,y)
            hi=precise_scalar(delta,y[:,37])
            rows[i]=dict(relative_chol=val.tolist(),relative_lu=lu.tolist(),g37_scalar72=hi)
            if label in ("current","sw_delta_diagnostic"):
                delta2=study['congruence'](change,factor.lower,factor.scale)
                hi2=precise_scalar(delta2,z[:,37])
                rows[i]["g37_compensated_center_scalar72"]=hi2
                del delta2
            del change,delta
        values[label]=dict(nodes=rows,seconds=clock()-t)
        print(label,(rows[17]["relative_chol"][37]+rows[18]["relative_chol"][37])*512**2,
              values[label]["seconds"],flush=True)
    with (a.out/'centered.json').open('x') as f:
        json.dump(dict(protocol=PIN,runner=digest(__file__),history=digest(a.out/'history-identity.json'),
                       rows=values),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
