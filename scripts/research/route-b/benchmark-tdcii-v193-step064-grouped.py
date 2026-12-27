#!/usr/bin/env python3
"""Local single-thread timings for 06.4 full-band prepared likelihood calls."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import runpy
from time import perf_counter

import numpy as np

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from tdcii_v193_step062_gaussian import DenseGaussian


CONFIG = Path("configs/research/route-b/v193-step064/protocol.json")
TRAINER = Path("scripts/research/route-b/train-tdcii-v193-step064-grouped.py")
WINDOW = "f395-0"
CENTER = "low-acc-low-peak-validation"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def timed(action,repetitions):
    action()
    times = []
    for _ in range(repetitions):
        start = perf_counter()
        action()
        times.append(perf_counter()-start)
    return {"raw_seconds":times,"median_seconds":float(np.median(times))}


def run(cfg_path,panel,bench,bank):
    cfg = read(cfg_path)
    shared = read(panel/"panel-receipt.json")
    matrices = read(bank/"covariance-bank.json")
    trained = read(bench/"training-receipt.json")
    if not (shared["protocol_sha256"]==matrices["protocol_sha256"]==trained["protocol_sha256"]==digest(cfg_path)
            and shared["frame_sha256"]==digest(panel/"frames.npz") and trained["panel_receipt_sha256"]==digest(panel/"panel-receipt.json")
            and shared["dense_bank_sha256"]==digest(bank/"covariance-bank.json")):
        raise ValueError("Inputs do not share the frozen panel")
    center = next(c for c in shared["centers"] if c["id"]==CENTER)
    node = matrices["nodes"][center["index"]]
    if node["theta"]!=center["theta"] or node["sha256"]!=digest(bank/node["file"]) or center["sha256"]!=digest(panel/center["file"]):
        raise ValueError("Benchmark input changed")
    with np.load(panel/"frames.npz",allow_pickle=False) as frame:
        axes = frame[WINDOW+"__axis"]
    with np.load(panel/center["file"],allow_pickle=False) as data:
        obs = data["raw_GP"][:,0,:]
        expected = data[WINDOW+"__native_GP"][:,0,:]
    C = np.load(bank/node["file"],allow_pickle=False)
    factor = DenseGaussian.factor(C)
    z = factor.whiten(obs.T).T
    if not np.allclose(z,expected,rtol=1e-10,atol=1e-12):
        raise ValueError("Paired benchmark whitening differs from training panel")
    constant = ((len(C)//3)*np.log(6.)-.5*(len(C)*np.log(2*np.pi)+factor.logdet))

    def prepared_d():
        return constant-.5*np.sum(factor.whiten(obs.T)**2,axis=0)

    groups,rank,d = axes.shape

    def absolute_from_z(whitened):
        return constant-.5*np.sum(whitened**2,axis=1)

    def setup_d():
        return DenseGaussian.factor(C)

    d_prepared = timed(prepared_d,40)
    d_setup = timed(setup_d,4)
    head = runpy.run_path(str(TRAINER))["group_head"]
    report = {}
    for seed in cfg["training"]["seeds"]:
        slots = trained["windows"][WINDOW]["runs"][str(seed)]["arms"]
        outcomes = {}
        for arm in ("E_group","B","B_noDSM"):
            reference = slots[arm]
            path = bench/reference["model_file"]
            if digest(path)!=reference["model_sha256"]:
                raise ValueError("Trained model checkpoint changed")
            with np.load(path,allow_pickle=False) as state:
                delta,lp,_,_ = head(center["theta"],state,cfg["prior_bounds"],cfg["models"]["delta_cap"])
            distribution = GroupedNormalization(axes,delta,np.exp(lp),cfg["models"]["lambda"])
            archived = np.array(reference["validation"][CENTER]["log_ratio_nat"])[:,0]
            value = distribution.evaluate(z).log_ratio
            if not np.allclose(value,archived,atol=1e-10,rtol=0):
                raise ValueError("Prepared benchmark likelihood does not reproduce training output")

            def prepared():
                whitened = factor.whiten(obs.T).T
                return absolute_from_z(whitened)+distribution.evaluate(whitened).log_ratio

            outcomes[arm] = {"model_sha256":reference["model_sha256"],
                "correction_from_z_with_data_score":timed(lambda: distribution.evaluate(z),40),
                "prepared_raw_density_and_correction":timed(prepared,40)}
        report[str(seed)] = outcomes
    return {"stage":"06.4 optional local full-band cost diagnostic","protocol_sha256":digest(cfg_path),
            "training_sha256":digest(bench/"training-receipt.json"),"panel_sha256":digest(panel/"panel-receipt.json"),
            "dense_bank_sha256":digest(bank/"covariance-bank.json"),"runner_sha256":digest(__file__),
            "center":CENTER,"window":WINDOW,"dimension":d,"group_count":groups,"group_rank":rank,"observation_batch":len(obs),
            "scope":"Single thread. Covariance already assembled in RAM. Dense setup times equilibrated Cholesky only. Prepared modes reuse that factor and the fitted group head. Grouped evaluator also computes its data score.",
            "platform":platform.platform(),"legacy_sampling":cfg["legacy_sampling"],
            "prepared_D":d_prepared,"D_factor_setup":d_setup,"groups":report}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--training",type=Path,required=True)
    parser.add_argument("--dense",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data = run(args.protocol,args.panel,args.training,args.dense)
    with args.out.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
