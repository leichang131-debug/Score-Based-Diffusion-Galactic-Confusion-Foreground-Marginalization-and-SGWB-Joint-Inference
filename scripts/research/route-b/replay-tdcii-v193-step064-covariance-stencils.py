#!/usr/bin/env python3
"""Transport frozen physical fixed-observation stencils into each D chart."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian


CFG=Path("configs/research/route-b/v193-step064/protocol.json")
PRIOR=Path("scripts/research/route-b/build-tdcii-v193-step0604-physical.py")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as src:
        return file_digest(src,"sha256").hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def checked_array(path,row):
    file=path/row["file"]
    require(digest(file)==row["sha256"],f"Changed covariance stencil {file.name}")
    return np.load(file,mmap_mode="r",allow_pickle=False)


def selected(matrix,positions):
    return matrix if len(positions)==len(matrix) else matrix[np.ix_(positions,positions)]


def white_covariance(model,covariance):
    cy=model.whiten(model.whiten(covariance).T).T
    return (cy+cy.T)*.5


def run(protocol,bank,stencil,out):
    begin=perf_counter()
    cfg=read(protocol)
    dense=read(bank/"covariance-bank.json")
    perturbations=read(stencil/"derivative-bank.json")
    require(dense["protocol_sha256"]==perturbations["protocol_sha256"]==digest(protocol)
            and perturbations["covariance_bank_sha256"]==digest(bank/"covariance-bank.json"),
            "Frozen derivative custody changed")
    physical=cfg["derivatives"]
    labels=physical["direction_labels"]
    d=cfg["layout"]["full_real_dimension"]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([physical["seed"],0])))
    z_full=rng.standard_normal((d,physical["fixed_y_observations"]))
    full_z_chart={}
    arrays={}
    raw_records=[]
    relative_density=runpy.run_path(str(PRIOR))["relative_density"]
    for source in perturbations["registered_stencils"]:
        key,tag=source["center"],source["direction_label"]
        node=dense["nodes"][source["base_node"]]
        require(node["id"]==key and key in physical["physical_centers"]
                and source["direction"]==physical["directions"][labels.index(tag)],
                "Incomplete fixed-raw-y direction registration")
        cov=checked_array(bank,node)
        components=[checked_array(stencil,row) for row in source["files"].values()]
        u=np.array([row["u"] for row in source["files"].values()])
        steps=np.asarray(perturbations.get("relative_step_sizes",physical["relative_step_sizes"]))
        np.testing.assert_array_equal(u,np.r_[0.,steps,-steps])
        if key not in full_z_chart:
            full_z_chart[key]=DenseGaussian.factor(cov).unwhiten(z_full)
        raw=full_z_chart[key]
        for w in cfg["windows"]:
            label=w["id"]
            positions=perturbations["windows"][label]
            model=DenseGaussian.factor(selected(cov,positions))
            y=raw[positions]
            z=model.whiten(y)
            differential=white_covariance(model,selected(components[0],positions))
            tangent=np.tril(differential)
            diagonal=np.diag_indices(len(differential))
            tangent[diagonal]*=.5
            dz=-tangent@z
            gscore=-np.einsum("dn,dn->n",z,dz)-np.trace(tangent)
            del differential,tangent
            checks=[]
            parts=[]
            white=[z]
            for change in components[1:]:
                relative=white_covariance(model,selected(change,positions))
                lr,independent=relative_density(relative,z)
                checks.append(float(np.max(np.abs(lr-independent))))
                # Cholesky of C+Delta is the existing lower times this lower.
                relative[diagonal]+=1.
                transport=cholesky(relative,lower=True,check_finite=False)
                white.append(solve_triangular(transport,z,lower=True,check_finite=False))
                parts.append(lr)
            parts=np.asarray(parts)
            fd=(parts[:2]-parts[2:])/(2*u[1:3,None])
            error=float(np.max(np.abs(fd[-1]-gscore)))
            passed=error<=cfg["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"] and max(checks)<=1e-9
            prefix=f"{key}__{label}__{tag}__"
            for field,value in (("theta",node["theta"]),("direction",source["direction"]),("u",u),("z",white),
                                ("dz",dz),("gaussian_score",gscore),("gaussian_rel_logpdf",np.r_[np.zeros((1,z.shape[1])),parts]),
                                ("gaussian_score_stencil",fd)):
                arrays[prefix+field]=np.asarray(value)
            raw_records.append({"label":prefix[:-2],"dimension":len(positions),"score_max_nat_per_u":error,
                                "relative_reference_max_abs_nat":max(checks),"passed":passed})
        print(f"06.4 independent fixed-y Gaussian chart {key} {tag}",flush=True)
    require(len(raw_records)==len(physical["physical_centers"])*len(cfg["windows"])*len(labels),
            "Physical derivatives denominator is incomplete")
    out.mkdir(parents=True,exist_ok=False)
    witness=out/"fixed-y-stencil.npz"
    np.savez_compressed(witness,**arrays)
    result={"protocol_sha256":digest(protocol),"covariance_bank_sha256":digest(bank/"covariance-bank.json"),
            "derivative_bank_sha256":digest(stencil/"derivative-bank.json"),"implementation_sha256":digest(Path(__file__)),
            "witness_sha256":digest(witness),"records":raw_records,
            "passed":all(row["passed"] for row in raw_records),
            "refinement_sha256":perturbations.get("refinement_sha256"),
            "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
            "wall_seconds":perf_counter()-begin}
    (out/"fixed-y-stencil.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--protocol",type=Path,default=CFG)
    cmd.add_argument("--bank",type=Path,required=True)
    cmd.add_argument("--stencil",type=Path,required=True)
    cmd.add_argument("--out",type=Path,required=True)
    opts=cmd.parse_args()
    run(opts.protocol,opts.bank,opts.stencil,opts.out)


if __name__=="__main__":
    main()
