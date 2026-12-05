#!/usr/bin/env python3
"""Inject faults at the physical P6.5 checkpoint and re-audit continuation."""

import argparse
from pathlib import Path
import runpy
from shutil import copy2
import subprocess
import sys

import numpy as np
from scipy.special import logit
from sgwb_diffusion.likelihoods.gaussian_reference import ReferenceError

S = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-closure.py")))
M = S["M"]
FIT = S["SOURCE"]/"G/proposal.json"
METHOD = "delayed_acceptance_mh"
STEM = f"G-{METHOD}"


def worker(a):
    cfg = M["read"](M["CONFIG"])
    reference, identity = M["load_target"]("G")
    p = M["Posterior"](reference,cfg)
    fit = M["read"](FIT)
    if a.mode == "fault":
        def nonfinite(points):
            return np.full(len(points),np.nan)

        def fail(*args, **kwargs):
            raise ReferenceError("injected_adaptive_failure","Deliberate fallback failure")

        p.reference = nonfinite
        p.target.evaluate = fail
    M["sample"]("G",METHOD,p,fit,cfg,identity,a.output,a.resume,a.stop,None,FIT)


def validate(directory):
    for folder in ("whole","split"):
        (directory/folder).mkdir(parents=True,exist_ok=False)
    command = [sys.executable,__file__]
    def launch(folder,n,*flags,mode="worker"):
        return subprocess.run(command+[mode,"--output",str(directory/folder),"--stop",str(n),*flags],
                              check=mode!="fault",capture_output=True,text=True)

    launch("whole",40)
    launch("split",19)
    split = directory/"split"/f"{STEM}.npz"
    digest = M["S"]["digest"]
    prior = digest(split)
    copy2(split,directory/"last-valid-step-19.npz")
    result = launch("split",40,"--resume",mode="fault")
    failures = list((directory/"split").glob("*-failure-*.json"))
    if result.returncode == 0 or digest(split) != prior or len(failures)!=1:
        raise ValueError("Fault failed to preserve the last valid checkpoint")
    receipt = M["read"](failures[0])
    if (receipt["status"]!="injected_adaptive_failure"
            or receipt["last_checkpoint_sha256"]!=prior
            or receipt["calls"]["fallback_failure"]!=1 or receipt["calls"]["nonfinite_mesh"]<1):
        raise ValueError("Wrong failure accounting")
    launch("split",40,"--resume")
    whole = directory/"whole"/split.name
    with np.load(whole,allow_pickle=False) as a,np.load(split,allow_pickle=False) as b:
        fields = [k for k in a.files if k != "wall_seconds"]
        for k in fields:
            np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(np.all(a["draws"][:,1:]==a["draws"][:,:-1],axis=-1),
                                      a["actions"][:,1:]!=2)
    reference,_ = M["load_target"]("G")
    p = M["Posterior"](reference,M["read"](M["CONFIG"]))
    z = logit(np.full((1,10),.5))
    p.reference = lambda points: np.full(len(points),np.nan)
    result = p.evaluate(z)
    theta = p.transform(z)[0]
    expected = reference.evaluate(theta,reference.tight).log_b-reference.normalization+p.log_jac(z)[0]
    np.testing.assert_array_equal(result,[expected])
    if p.calls["nonfinite_mesh"]!=1 or p.calls["strict"]!=1 or p.calls["fallback_failure"]:
        raise ValueError("Wrong successful fallback counts")
    fallback_counts = p.calls.copy()
    p.correction = lambda points: np.full(len(points),np.nan)
    screen = p.evaluate(z,screen=True)
    np.testing.assert_array_equal(screen,[reference.proxy(theta)+p.log_jac(z)[0]])
    if p.calls["screen_fallback"]!=1 or p.calls["strict"]!=1:
        raise ValueError("Screen fallback incorrectly invoked the strict solver")
    screen_counts = p.calls.copy()
    proposal = M["Proposal"](M["read"](FIT),M["read"](M["CONFIG"]))
    extreme = np.full_like(z,100.)
    value,logq = result.copy(),proposal.logpdf(z).reshape(1)
    actions = M["batch_transition"](p,proposal,[np.random.default_rng(6)],z,value,None,logq,extreme,[False])
    np.testing.assert_array_equal(actions,[3])
    np.testing.assert_array_equal(z,np.zeros((1,10)))
    if p.calls["prior_boundary"]!=1 or p.calls["strict"]!=fallback_counts["strict"]:
        raise ValueError("Boundary evaluation incorrectly invoked fallback")
    M["S"]["write"](directory/"failure.json",{"status":"passed","failure":receipt,
        "split_at":19,"total_steps":40,"exact_fields":fields,"boundary_action":int(actions[0]),
        "fallback_success_counts":fallback_counts,"screen_fallback_counts":screen_counts,"boundary_counts":p.calls,"whole_sha256":digest(whole),
        "resumed_sha256":digest(split)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("validate","worker","fault"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--stop",type=int)
    cli.add_argument("--resume",action="store_true")
    a=cli.parse_args()
    if a.mode=="validate":
        validate(a.output)
    else:
        worker(a)


if __name__=="__main__":
    main()
