#!/usr/bin/env python3
"""Replay the archived 06.3 dense Gaussian witnesses with no observation draws."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import runpy

import numpy as np

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_reference import symmetric


SCRIPTS=Path("scripts/research/route-b")
RESULTS=Path("results/research/route-b")
CONFIG=Path("configs/research/route-b")
FROZEN=CONFIG/"v193-step065a/rebuilt-equivalence.json"
OLD=RESULTS/"v193-step063"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def require(ok,label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def values(settings,key):
    item=settings["inputs"][key]
    archive=Path(item["archive"])
    require(digest(archive)==item["sha256"],"Frozen observation archive changed")
    with np.load(archive,allow_pickle=False) as f:
        return f[item["key"]]


def relative(a,b):
    reference=np.linalg.norm(b)
    require(reference>0,"Missing scale for positive historical dense anchor")
    return float(np.linalg.norm(a-b)/reference)


def run(source,reference,out):
    freeze=read(FROZEN)
    scope=read(CONFIG/"v193-step063/protocol.json")
    previous=read(CONFIG/"v193-step062/protocol.json")
    for path,pin in freeze["pinned_files"].items():
        require(digest(Path(path))==pin,"Changed frozen path: "+path)
    dense_witness=read(OLD/"dense-bridge.json")
    observations=np.vstack((values(previous,"historical_g"),values(previous,"disclosed_gp")))
    oid=sha256(np.ascontiguousarray(observations,dtype="<f8")).hexdigest()
    require(observations.shape==(66,4740) and oid==dense_witness["observation_sha256"],
            "Archived fixed observations changed")
    old=read(OLD/"covariance-bank.json")
    diagnostics=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065-stress-tensor.py"))
    means=runpy.run_path(str(SCRIPTS/"measure-tdcii-v193-step063-information.py"))
    stationary=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    kernel=diagnostics["load"](RESULTS/"p66-tdcii-lc57/kernel/kernel.npz")
    spectra=diagnostics["load"](RESULTS/"v193-step0603/spectral-tables.npz")
    bins=np.asarray(old["fft_bins"])
    require(len(bins)==395,"Archived bin count changed")
    native=np.arange(4740).reshape(2,395,6)
    windows={w["id"]:native[:,np.asarray(w["fft_bins"])-bins[0]].ravel()
             for level in scope["ladders"] for w in level["windows"]}
    require(len(windows)==14 and len(old["nodes"])==6,"Historic dense anchor denominator changed")
    tol=freeze["acceptance"]["total_relative"]
    nat=scope["acceptance"]["same_matrix_density_abs_nat_max"]
    report=[]
    with np.load(OLD/"dense-bridge-witness.npz",allow_pickle=False) as witness:
        for label,bank in (("A",source),("B",reference)):
            manifest=read(bank/"source-bank.json")
            require(manifest["equivalence_protocol_sha256"]==digest(FROZEN),"Unbound rebuilt bank")
            for band in manifest["moments"]:
                require(digest(bank/band["file"])==band["sha256"],"Plane bytes changed")
            windows_seen=0
            for i,node in enumerate(old["nodes"]):
                cov,weight=diagnostics["dense_covariance"](
                    np.asarray(node["theta"]),bank,manifest,scope,kernel,spectra,means,stationary)
                cov=symmetric(cov)
                for window,select in windows.items():
                    block=cov if len(select)==4740 else cov[np.ix_(select,select)]
                    factor=DenseGaussian.factor(block)
                    quad=factor.quad(observations[:,select].T)
                    prefix=f"c{i:02}__{window}"
                    q_ref=witness[prefix+"__quadratic"][0]
                    ld_ref=float(witness[prefix+"__logdet"][0])
                    diag_ref=witness[prefix+"__covariance_diagonal"]
                    er_diag=relative(block.diagonal(),diag_ref)
                    er_quad=relative(quad,q_ref)
                    delta_logdet=factor.logdet-ld_ref
                    err_nat=float(np.max(np.abs((quad-q_ref+delta_logdet)*.5)))
                    report.append({"path":label,"node":node["id"],"window":window,"dimension":len(select),
                                   "diagonal_relative_l2":er_diag,"quadratic_relative_l2":er_quad,
                                   "logdet_difference":delta_logdet,"density_max_abs_nat":err_nat,
                                   "passed":max(er_diag,er_quad)<=tol and err_nat<=nat})
                    windows_seen+=1
                print(f"{label} {node['id']} complete",flush=True)
            require(windows_seen==84,"Incomplete archived window replay")
    receipt={"schema":"tdcii-v193-step065a-rebuilt-dense-anchor-v1",
             "protocol_sha256":digest(FROZEN),"witness_sha256":digest(OLD/"dense-bridge-witness.npz"),
             "observation_array_sha256":oid,"fixed_observations":66,"checks":report,
             "natural_cholesky_reference_rows":0,"total_window_checks":len(report),
             "passed_count":sum(x["passed"] for x in report),
             "numeric_relative_gate":tol,"density_nat_gate":nat,
             "maximum_density_error_nat":max(x["density_max_abs_nat"] for x in report),
             "maximum_quadratic_relative_error":max(x["quadratic_relative_l2"] for x in report),
             "maximum_diagonal_relative_error":max(x["diagonal_relative_l2"] for x in report),
             "new_observation_draws":0,"does_not_establish_endpoint_forward_bound":True}
    with out.open("x") as handle:
        json.dump(receipt,handle,indent=2,allow_nan=False)
        handle.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    run(opts.source,opts.reference,opts.out)
