#!/usr/bin/env python3
"""Independently attribute the frozen full-band pressure stencil discrepancy."""
import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from tdcii_v193_step062_gaussian import DenseGaussian


CFG=Path("configs/research/route-b/v193-step064/protocol.json")


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def load(root,row):
    p=root/row["file"]
    check(digest(p)==row["sha256"],"Changed physical bank input")
    return np.load(p,mmap_mode="r",allow_pickle=False)


def contrast(change, z):
    a=change.copy()
    a[np.diag_indices(len(a))]+=1.
    chol,lower=cho_factor(a,lower=True,check_finite=False,overwrite_a=True)
    w=cho_solve((chol,lower),z,check_finite=False)
    return .5*np.sum(z*(change@w),axis=0)-np.sum(np.log(np.diag(chol)))


def run(protocol,bank,old,out):
    cfg=read(protocol)
    trace=read(old/"derivative-bank.json")
    cov=read(bank/"covariance-bank.json")
    check(trace["protocol_sha256"]==cov["protocol_sha256"]==digest(protocol)
          and trace["covariance_bank_sha256"]==digest(bank/"covariance-bank.json"),"Physical derivative custody changed")
    [record]=[x for x in trace["registered_stencils"]
              if x["center"]=="low-acc-low-peak-validation" and x["direction_label"]=="acc_ast"]
    C=load(bank,cov["nodes"][record["base_node"]])
    d=len(C)
    model=DenseGaussian.factor(C)
    opts=cfg["derivatives"]
    key=[opts["seed"],0]
    z0=np.random.Generator(np.random.PCG64(np.random.SeedSequence(key))).standard_normal((d,opts["fixed_y_observations"]))
    raw=model.unwhiten(z0)
    z=model.whiten(raw)

    def white(name):
        change=load(old,record["files"][name])
        update=model.whiten(model.whiten(change).T).T
        return .5*(update+update.T)

    deriv=white("derivative")
    analytic=.5*(np.sum(z*(deriv@z),axis=0)-np.trace(deriv))
    del deriv
    parts={}
    for name,row in record["files"].items():
        if row["u"]:
            parts[float(row["u"])]=contrast(white(name),z)
    h,half=opts["relative_step_sizes"]
    fd=np.stack([(parts[u]-parts[-u])/(2.*u) for u in (h,half)])
    correction=(4.*fd[1]-fd[0])/3.
    by_step=np.abs(fd-analytic)
    limit=cfg["acceptance"]["fixed_y_derivative_abs_nat_per_u_max"]
    output={"protocol_sha256":digest(protocol),"derivative_bank_sha256":digest(old/"derivative-bank.json"),
            "implementation_sha256":digest(Path(__file__)),"frozen_seed_key":key,"fixed_observations":z.shape[1],
            "center":record["center"],"direction":record["direction_label"],"dimension":d,
            "analytic_gaussian":analytic.tolist(),"original_stencils":fd.tolist(),
            "steps":opts["relative_step_sizes"],"original_step_abs_error":by_step.tolist(),
            "old_finest_max_abs":float(by_step[-1].max()),
            "smallest_step_richardson_scores":correction.tolist(),
            "richardson_abs_max_nat_per_u":float(np.max(np.abs(correction-analytic))),
            "original_criterion_passed":bool(by_step[-1].max()<=limit),
            "scope":"Independent analytic trace and stable Cholesky-factorized contrast. Richardson is a diagnostic of stencil truncation, preserving the original verdict.",
            "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False}
    with out.open("x") as file:
        json.dump(output,file,indent=2,allow_nan=False)
        file.write("\n")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,default=CFG)
    ap.add_argument("--bank",type=Path,required=True)
    ap.add_argument("--old",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    opts=ap.parse_args()
    run(opts.protocol,opts.bank,opts.old,opts.out)


if __name__=="__main__":
    main()
