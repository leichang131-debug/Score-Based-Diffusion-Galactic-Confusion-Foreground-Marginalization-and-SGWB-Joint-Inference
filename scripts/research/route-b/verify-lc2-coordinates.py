#!/usr/bin/env python3
"""Verify the LC2 raw-to-model coordinate map against its stored projected densities."""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.linalg import block_diag

ROOT = Path.cwd()
SCRIPTS = ROOT/"scripts/research/route-b"
LC3 = runpy.run_path(str(SCRIPTS/"audit-tdcii-p66-lc3.py"))
LC2 = LC3["LC2"]
ARCHIVE = ROOT/"results/research/route-b/p66-tdcii-lc2"


def main():
    import jax
    jax.config.update("jax_enable_x64",True)
    _, registry, _, _ = LC3["protocol"]()
    prepare = runpy.run_path(str(SCRIPTS/"prepare-tdcii-p66.py"))
    baseline = LC3["read"](ARCHIVE/"physical.json")
    with np.load(ARCHIVE/"oracle.npz",allow_pickle=False) as f:
        points,names,positions,covs = [f[k] for k in ("theta","names","positions","components")]
    with np.load(ARCHIVE/"affine-marginals.npz",allow_pickle=False) as f:
        affine = dict(f)
    order = np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    signs = np.tile([1,1,1,-1,-1,-1],10)
    out = []
    for ind in range(2):
        targets = []
        for law in "GP":
            key = f"{law}-B-linear"+("-seed2" if ind else "")
            binding = registry["bindings"][key]["contract"]
            actual,*_,target = prepare["bind"](LC3["ARCHIVE"]/"observation",
                 registry["protocol"]["observation_id"],law,"B-linear",binding["generation_sha256"],ind)
            if actual!=binding:
                raise ValueError("Frozen LC2 target changed")
            targets.append((key,target))
        first = targets[0][1]
        w = np.broadcast_to(first.white.matrix,(*first.state.shape,6))[:,positions]
        for i,(theta,name,raw) in enumerate(zip(points,names,covs,strict=True)):
            prepared = first.ref.prepare(theta,first.schedule,whitening=first.white).gaussian
            v,m,var,_ = prepared.eigen_coordinates(0.)
            v,m,r = v[:,positions],m[:,positions],np.sqrt(var[:,positions])
            packed = block_diag(*((v.swapaxes(-1,-2)@w)/r[...,None]).reshape(-1,6,6))
            # Here the *input* oracle uses Re, +Im. A single sign conversion
            # maps it to the state passed to FixedWhitening.
            coordinate = (packed*signs)[:,np.argsort(order)]
            oracle = coordinate @ raw.sum(axis=0) @ coordinate.T
            jacobian = np.linalg.slogdet(coordinate)[1]
            for key, target in targets:
                x = (((v.swapaxes(-1,-2)@target.state[:,positions,:,None])[...,0]-m)/r).ravel()
                values = dict(A=LC2["gaussian_terms"](x,0*x,np.eye(60))["loglike"]+jacobian,
                    B=LC2["gaussian_terms"](x,affine[f"B{ind}_mean"][i],affine[f"B{ind}_cov"][i])["loglike"]+jacobian,
                    G_star=LC2["gaussian_terms"](x,0*x,oracle)["loglike"]+jacobian)
                saved = baseline["targets"][key]["rows"][name]
                errors = {k:abs(val-saved[k]["loglike"]) for k,val in values.items()}
                out.append(dict(seed_index=ind,target=key,node=str(name),absolute_error_nat=errors))
    max_delta = max(max(r["absolute_error_nat"].values()) for r in out)
    if max_delta > 1e-7:
        raise ValueError(f"LC2 density mismatch: {max_delta}")
    print(json.dumps(dict(replay_only=True,checked_rows=len(out),maximum_error_nat=max_delta,
                          inputs={k: hashlib.sha256((ARCHIVE/k).read_bytes()).hexdigest() for k in
                                  ("oracle.npz","physical.json","affine-marginals.npz")},
                          rows=out),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
