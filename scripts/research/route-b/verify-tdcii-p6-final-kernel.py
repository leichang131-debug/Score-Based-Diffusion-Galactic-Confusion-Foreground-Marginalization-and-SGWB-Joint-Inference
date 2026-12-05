#!/usr/bin/env python3
"""Independent, known-answer tests for the final batched Hastings transition."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
from scipy.special import expit, logit

from sgwb_diffusion.data.checkpoint import atomic_npz

S = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p6-closure.py")))
M = S["M"]
MEANS = {"beta": np.array([[.4,.6]]), "mixture": np.array([[.2,.75],[.8,.35]])}


class Known:
    lower, upper, width = np.zeros(2), np.ones(2), np.ones(2)

    def __init__(self, name):
        from scipy.special import betaln
        self.calls = {}
        self.weights = np.array([1.]) if name == "beta" else np.array([.4,.6])
        concentration = 5 if name == "beta" else 25
        self.a = MEANS[name]*concentration
        self.b = (1-MEANS[name])*concentration
        self.constant = np.log(self.weights)-betaln(self.a,self.b).sum(axis=1)

    def transform(self, z):
        return expit(z)

    def evaluate(self, z, *, screen=False):
        # Density in logit coordinates. Beta a,b replace a-1,b-1
        # after multiplying by the physical coordinate Jacobian.
        left, right = -np.logaddexp(0,-z), -np.logaddexp(0,z)
        if screen:
            return (left+right).sum(axis=-1)
        return (M["logsumexp"](left@(self.a-1).T+right@(self.b-1).T+self.constant,axis=-1)
                + M["NumericalPosterior"].log_jac(self,z))

    def moments(self):
        from scipy.special import betainc
        return self.weights@ (self.a/(self.a+self.b)), float(self.weights @ betainc(self.a[:,0],self.b[:,0],.5))


def worker(args):
    from scipy.stats import multivariate_t
    cfg = M["read"](S["PROTOCOL"])
    p = Known(args.case)
    seed = cfg["namespace"]+cfg["seeds"]["oracle"]
    streams = [np.random.default_rng([seed,int(args.case=="mixture"),i]) for i in range(4)]
    proposal = multivariate_t([.3,-.15],[[1.7,.21],[.21,1.4]],df=6)
    q = logit(np.array([[.2,.75],[.35,.2],[.65,.8],[.8,.35]]))
    direct = args.method == "direct_mh"
    path = args.output
    value, proxy, logq = p.evaluate(q), None if direct else p.evaluate(q,screen=True), proposal.logpdf(q)
    draws, actions = [], []
    if args.resume:
        with np.load(path,allow_pickle=False) as a:
            q,value,logq = (a[k] for k in ("q","value","logq"))
            proxy = None if direct else a["proxy"]
            draws,actions = list(a["draws"]),list(a["actions"])
            p.calls = json.loads(a["calls"].item())
            for rng,state in zip(streams,json.loads(a["rng"].item()),strict=True):
                rng.bit_generator.state = state
    for _ in range(len(draws),args.steps):
        candidate = np.stack([proposal.rvs(random_state=rng) for rng in streams])
        actions.append(M["batch_transition"](p,proposal,streams,q,value,proxy,logq,candidate,np.zeros(4,bool)))
        draws.append(p.transform(q))
    atomic_npz(path,draws=np.array(draws),actions=np.array(actions),q=q,value=value,logq=logq,
               proxy=[] if direct else proxy,calls=json.dumps(p.calls),
               rng=json.dumps([r.bit_generator.state for r in streams]))


def validate(out):
    out.mkdir(parents=True,exist_ok=False)
    cfg = M["read"](S["PROTOCOL"])
    records = {}
    for case in MEANS:
        expected, mass = Known(case).moments()
        for method in S["METHODS"]:
            prefix = [sys.executable,__file__,"worker","--case",case,"--method",method]
            whole = out/f"{case}-{method}-continuous.npz"
            split = out/f"{case}-{method}.npz"
            for path,n,flags in [(whole,cfg["oracle_steps"],[]),(split,4133,[]),(split,cfg["oracle_steps"],["--resume"])]:
                subprocess.run(prefix+["--output",str(path),"--steps",str(n),*flags],check=True)
            with np.load(whole,allow_pickle=False) as a,np.load(split,allow_pickle=False) as b:
                for name in a.files:
                    np.testing.assert_array_equal(a[name],b[name])
                held = a["draws"]
                np.testing.assert_array_equal(np.all(held[1:]==held[:-1],axis=-1),a["actions"][1:]!=2)
            stats = M["diagnose"](held.swapaxes(0,1),cfg["oracle_warmup"],{"axis":0,"upper_exclusive":.5})
            reg = stats["region"]
            deviation = np.abs(np.array(stats["mean"])-expected)/stats["mean_mcse"]
            diff = abs(reg["mass"]-mass)
            gates = {"mean":bool(np.max(deviation)<=cfg["agreement_mcse_max"]),
                     "region":diff<=min(cfg["oracle_region_absolute_error_max"],cfg["agreement_mcse_max"]*reg["mean_mcse"]),
                     "rhat":max(stats["rhat_rank"])<=cfg["rhat_max"],
                     "bulk":min(stats["ess_bulk"])>=cfg["bulk_min"],"tail":min(stats["ess_tail"])>=cfg["tail_min"],
                     "crossings":min(reg["transitions_per_chain"])>=cfg["crossings_min_per_chain"]}
            records[f"{case}/{method}"] = dict(gates=gates,stats=stats,analytic_mean=expected.tolist(),
                analytic_region_mass=mass,mean_error_mcse=deviation.tolist(),split_at=4133,replay_exact=True,
                archive_sha256=M["S"]["digest"](split),continuous_sha256=M["S"]["digest"](whole))
    M["S"]["write"](out/"oracle.json",records)
    if not all(all(r["gates"].values()) for r in records.values()):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("validate","worker"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--case",choices=MEANS)
    parser.add_argument("--method",choices=S["METHODS"])
    parser.add_argument("--steps",type=int)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
    else:
        validate(args.output)


if __name__ == "__main__":
    main()
