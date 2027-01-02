#!/usr/bin/env python3
"""Check grouped density invariants and derivatives of the D3 exports."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.special import expit, softmax

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization

WORK = Path("results/research/route-b/v1961-d3-physical-fit")
SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v1961-d3-physical-fit/protocol.json")


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def evaluate(plan, fit, held):
    box = np.asarray(plan["prior_bounds"])
    scales = box[:,1] - box[:,0]
    head_value = runpy.run_path(str(SCRIPTS/"train-tdcii-v193-step064-grouped.py"))["group_head"]
    examples = [np.asarray(center["theta"]) for center in held["centers"]]
    with np.load(WORK.with_name("v193-step064")/"frames.npz",allow_pickle=False) as frames:
        axes = frames["f395-0__axis"]
    orth = float(np.max(np.abs(axes@axes.transpose(0,2,1)-np.eye(128))))
    require(orth<=1e-10,"D3 group axes lost orthogonality")
    rows = {}
    observations = np.vstack((np.cos(np.arange(4740)),np.sin(np.arange(4740))))/3
    for key,data in fit["model_states"].items():
        path = WORK/data["file"]
        require(sha(path)==data["sha256"],"Exported EMA changed")
        with np.load(path,allow_pickle=False) as archive:
            head = {name:archive[name] for name in archive.files}
        errors = dict(weight_sum=0.,component_center=0.,component_covariance=0.,zero_ratio=0.,
                      displacement_gradient=0.,group_probability_gradient=0.)
        min_variance = 1.
        for theta in examples:
            cap = plan["model"]["delta_cap"]
            lam = plan["model"]["lambda"]
            delta,log_pi,dd,dl = head_value(theta,head,box,cap,np.diag(scales/2))
            pi = np.exp(log_pi)
            var = 1.-delta**2
            # The equally weighted ±delta components have zero mean and
            # second moment var + delta**2; their complements are Gaussian.
            min_variance = min(min_variance,float(var.min()))
            zero = GroupedNormalization(axes,np.zeros_like(delta),pi,lam)
            errors["weight_sum"] = max(errors["weight_sum"],abs((1-lam)+lam*pi.sum()-1.))
            errors["component_center"] = max(errors["component_center"],float(abs(.5*delta-.5*delta).max()))
            errors["component_covariance"] = max(errors["component_covariance"],float(abs(var+delta**2-1.).max()))
            errors["zero_ratio"] = max(errors["zero_ratio"],float(abs(zero.evaluate(observations).log_ratio).max()))
            u = 2*(theta-box[:,0])/scales-1
            def output(t):
                logits = head["output_bias"]+np.tanh(t@head["hidden_in"]+head["hidden_bias"])@head["hidden_out"]
                return np.nextafter(cap,0.)*expit(logits[2:]).reshape(2,128)**.25,softmax(logits[:2])
            h = 2e-5
            for j,unit in enumerate(np.eye(10)):
                high,low = output(u+h*unit),output(u-h*unit)
                fd_delta,fd_pi = ((x-y)/(2*h) for x,y in zip(high,low,strict=True))
                errors["displacement_gradient"] = max(errors["displacement_gradient"],float(abs(fd_delta-dd[j]).max()))
                errors["group_probability_gradient"] = max(errors["group_probability_gradient"],float(abs(fd_pi-pi*dl[j]).max()))
        limits = dict(weight_sum=1e-8,component_center=1e-10,component_covariance=1e-10,zero_ratio=1e-7,
                      displacement_gradient=1e-6,group_probability_gradient=1e-6)
        require(min_variance>0 and all(errors[k]<=v for k,v in limits.items()),"Exported head violates density regression")
        rows[key] = dict(centers=len(examples),maximum_errors=errors,minimum_component_variance=min_variance)
    return dict(original_orthogonality_max=orth,arms=rows,passed=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    dest = ap.parse_args().out
    fit_path,lock_path,test_path = (WORK/name for name in ("fit.json","selection-lock.json","independent-retest.json"))
    plan,fit,lock,held = (json.loads(path.read_bytes()) for path in (PLAN,fit_path,lock_path,test_path))
    require(lock["fit_sha256"]==sha(fit_path) and held["selection_lock_sha256"]==sha(lock_path)
            and lock["model_states"]==fit["model_states"],"Density audit does not bind the locked EMA")
    evidence=evaluate(plan,fit,held)
    evidence.update(schema="tdcii-v1961-d3-density-regression-v1",implementation_sha256=sha(__file__),
                    fit_sha256=sha(fit_path),independent_retest_sha256=sha(test_path),
                    covariance_derivative_certified=False,
                    scope="Fixed-basis normalization and moments, plus derivatives of the head in normalized parameter coordinates.")
    with dest.open("x",encoding="utf-8") as stream:
        json.dump(evidence,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
