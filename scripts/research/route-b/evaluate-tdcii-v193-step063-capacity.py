#!/usr/bin/env python3
"""Replay the two frozen projected B masses and validate single-axis B/E limits."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from tdcii_dictionary_fit import _numpy_parameters
from tdcii_dictionary_training import chart, training_config


CFG = Path("configs/research/route-b/v193-step063/protocol.json")
FREEZE = Path("results/research/route-b/v193-step063/input-freeze.json")
B = Path("configs/research/route-b/tdcii-v191-step028-redo.json")
E = Path("configs/research/route-b/tdcii-v191-step025.json")
WEIGHTS = Path("results/research/route-b/v191-step028-redo/weights")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as source:
        return dict(source)


def evaluate(protocol, freeze):
    cfg = read(protocol)
    if read(freeze)["protocol_sha256"] != digest(protocol):
        raise ValueError("Projected replay uses a different freeze")
    b,e = read(B),read(E)
    options = training_config(b,"physical")
    lam,delta_cap = options["lambda_value"],options["delta_cap"]
    capacity = cfg["capacity"]
    cap_b = 2*lam*delta_cap**4
    cap_e = 2*e["design"]["lambda"]*e["design"]["delta_max"]**4
    if cap_b != capacity["B_single_axis_cap"] or cap_e != capacity["E_single_axis_cap"]:
        raise ValueError("Frozen single-active-axis family limit changed")
    seeds = capacity["B_seed_order"]
    files = [B,E,WEIGHTS/"physical-anchor.npz",*(WEIGHTS/f"physical-B-{seed}.npz" for seed in seeds)]
    for file in files:
        if digest(file)!=cfg["pinned_repository_sha256"][str(file)]:
            raise ValueError(f"Frozen projected input changed: {file}")
    points = np.asarray([row["theta"] for row in cfg["centers"]])
    anchor = load(WEIGHTS/"physical-anchor.npz")
    features = chart(b,points)
    seeds_out = {}
    for seed,file in zip(seeds,files[3:],strict=True):
        delta,logweights,amplitudes,_,_ = _numpy_parameters(features,load(file),anchor,options)
        prob = np.exp(logweights)
        mass = amplitudes.sum(axis=1)
        limit = cfg["acceptance"]["moment_and_tensor_relative_max"]
        np.testing.assert_allclose(prob.sum(axis=1),1.,atol=limit,rtol=0)
        np.testing.assert_allclose(mass,2*lam*delta**4,atol=limit,rtol=0)
        if not np.all((delta>0)&(delta<delta_cap)):
            raise ValueError("Frozen projected model violates positive variance")
        seeds_out[str(seed)] = {
            "weight_sha256":digest(file),"delta":delta.tolist(),"sum_weights":prob.sum(axis=1).tolist(),
            "negative_double_trace":mass.tolist(),"directions":prob.shape[1],
        }
    return {
        "protocol_sha256":digest(protocol),"input_freeze_sha256":digest(freeze),
        "implementation_sha256":digest(Path(__file__)), "centers":[c["id"] for c in cfg["centers"]],
        "scope":"Existing B weights replayed in the 60-dimensional marginal.",
        "B":{"lambda":lam,"strict_delta_cap":delta_cap,"strict_H_cap":cap_b,"projected_seeds":seeds_out},
        "E":{"lambda":e["design"]["lambda"],"strict_delta_cap":e["design"]["delta_max"],"strict_H_cap":cap_e,
             "complete_physical_tensor_match_requires_delta":"(H_P/(2 lambda))**(1/4)"},
        "strict_positive_variance_single_axis_H_cap_if_delta_cap_relaxed":2*lam,
        "simultaneous_group_rule":"H_B < 2 lambda delta_cap^4 max_g rank_g; rank lower bound is floor(H_P/cap)+1.",
        "held_out_physical_confirmation_opened":False,"legacy_sampling":cfg["legacy_sampling"],"passed":True,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CFG)
    parser.add_argument("--freeze-receipt",type=Path,default=FREEZE)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.protocol,args.freeze_receipt)
    with args.out.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
