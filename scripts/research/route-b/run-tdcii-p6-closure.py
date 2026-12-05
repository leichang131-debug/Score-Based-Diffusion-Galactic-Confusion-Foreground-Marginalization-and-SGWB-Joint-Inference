#!/usr/bin/env python3
"""Replay the P6.5 fixed-budget controls using the qualified batched transition."""

import argparse
from pathlib import Path
import runpy

M = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-mixing.py")))
ROOT = M["ROOT"]
PROTOCOL = ROOT/"configs/research/route-b/tdcii-p6-closure.json"
SOURCE = ROOT/"results/research/route-b/p6-tdcii-sampler-mixing"
METHODS = ("direct_mh", "delayed_acceptance_mh")


def physical(mode, law, output, methods, resume):
    settings = M["read"](PROTOCOL)
    cfg = M["read"](M["CONFIG"])
    gates = M["read"](M["S"]["PLAN"])["acceptance"]["mcmc"]
    if any(settings[k] != gates[v] for k, v in
           (("rhat_max","rhat_max"),("bulk_min","bulk_ess_min"),("tail_min","tail_ess_min"))):
        raise ValueError("Protocol differs from P6.1 convergence gates")
    cfg["namespace"] = settings["namespace"]+settings["seeds"][f"{mode}_{law}"]
    cfg["warmup"] = settings["warmup"]
    budget = settings["fair_steps"] if mode == "fair" else settings["repeat_steps"][law]
    cfg["first_stop"], cfg["extension"] = 2048, 2048
    reference, identity = M["load_target"](law)
    identity |= {"closure_protocol_sha256":M["S"]["digest"](PROTOCOL),"experiment":mode,
                 "fixed_budget":budget}
    initial = None
    if mode == "fair":
        initial = M["read"](SOURCE/law/f"{law}-direct_mh-run.json")["starts"]
    for method in methods:
        fit_path = SOURCE/law/f"{method}-proposal.json"
        if mode == "fair" or not fit_path.exists():
            fit_path = SOURCE/law/"proposal.json"
        target = M["Posterior"](reference,cfg)
        M["sample"](law,method,target,M["read"](fit_path),cfg,identity,output,resume,None,None,fit_path,
                    fixed_budget=budget,initial=initial)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("fair","repeat"))
    cli.add_argument("law",choices=("G","P"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--method",choices=METHODS)
    cli.add_argument("--resume",action="store_true")
    a = cli.parse_args()
    if a.mode == "fair" and (a.law != "P" or a.method):
        cli.error("The P fairness control runs both methods sequentially")
    a.output.mkdir(parents=True,exist_ok=True)
    physical(a.mode,a.law,a.output,METHODS if a.method is None else (a.method,),a.resume)


if __name__ == "__main__":
    main()
