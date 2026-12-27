#!/usr/bin/env python3
"""Independently estimate covariance conditions by inverse eigensolves."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from tdcii_v193_step062_gaussian import DenseGaussian, balanced_covariance


PROTOCOL = Path("configs/research/route-b/v193-step063/protocol.json")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def top_eigen(apply, d, start):
    operator = LinearOperator((d,d),matvec=apply,dtype=np.float64)
    eigen,vector = eigsh(operator,k=1,which="LA",v0=start,tol=5e-12,maxiter=1000)
    residual = np.linalg.norm(apply(vector[:,0])-eigen[0]*vector[:,0])/abs(eigen[0])
    return float(eigen[0]),float(residual)


def extremes(matrix):
    normalized,scale = balanced_covariance(matrix)
    scale_factor = float(scale.max()**2)
    raw = matrix/scale_factor
    dims = len(scale)
    v = np.cos(np.arange(1,dims+1,dtype=np.float64))
    rows = {}
    for name,cov,units in (("raw",raw,scale_factor),("diagonal_equilibrated",normalized,1.)):
        factor = DenseGaussian.factor(cov)
        maxeig,upper_error = top_eigen(cov.__matmul__,dims,v)
        maxinverse,inverse_error = top_eigen(factor.solve,dims,v)
        check(min(maxeig,maxinverse)>0. and max(upper_error,inverse_error)<1e-8,
              "Independent extremal eigensolve did not converge")
        rows[name] = {
            "condition_2":maxeig*maxinverse,"lambda_min":units/maxinverse,"lambda_max":units*maxeig,
            "eigensolve_relative_residual":upper_error,"inverse_eigensolve_relative_residual":inverse_error,
        }
    return rows


def run(protocol, bank):
    start = perf_counter()
    cfg = read(protocol)
    record = read(bank/"covariance-bank.json")
    check(record["protocol_sha256"]==digest(protocol)
          and len(record["nodes"])==len(cfg["centers"]),"D bank does not match the freeze")
    first,last = cfg["layout"]["full_fft_bin_inclusive"]
    packed = np.arange(record["matrix_dimension"]).reshape(2,last-first+1,6)
    windows = {w["id"]:packed[:,np.asarray(w["fft_bins"])-first,:].ravel()
               for group in cfg["ladders"] for w in group["windows"]}
    centers = {}
    for center,node in zip(cfg["centers"],record["nodes"],strict=True):
        file = bank/node["file"]
        check(node["id"]==center["id"] and node["theta"]==center["theta"]
              and digest(file)==node["sha256"],"Source matrix changed")
        full = np.load(file,mmap_mode="r",allow_pickle=False)
        centers[center["id"]] = {key:extremes(full if len(idx)==len(full) else full[np.ix_(idx,idx)])
                                 for key,idx in windows.items()}
        print(f"Covariance inverse-spectrum audit complete for {center['id']}",flush=True)
    return {
        "stage":"v1.9.3 06.3 independent covariance-condition diagnostic",
        "protocol_sha256":digest(protocol),"covariance_bank_sha256":digest(bank/"covariance-bank.json"),
        "implementation_sha256":digest(Path(__file__)),"centers":centers,"window_count":len(windows),
        "numerical_method":"Dominant eigenvalues of C and its Cholesky inverse using symmetric Lanczos.",
        "elapsed_seconds":perf_counter()-start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--bank",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.protocol,args.bank)
    with args.out.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")


if __name__=="__main__":
    main()
