#!/usr/bin/env python3
"""Run P6.5 frozen oracle tests, including restart in separate processes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import numpy as np

from sgwb_diffusion.inference.p6_delayed_mh import DelayedMH
from sgwb_diffusion.inference.p6_diagnostics import GaussianMixtureOracle, diagnose

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
CONFIG = ROOT/"configs/research/route-b/tdcii-p6-sampler-preflight.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def identity(spec, method, chain):
    return {"protocol_sha256":digest(CONFIG),"target":spec["id"],"method":method,"chain":chain}


def worker(args,cfg):
    spec = cfg["targets"][args.index]
    plan = cfg["sampler"]
    oracle = GaussianMixtureOracle(spec)
    proxy = GaussianMixtureOracle(spec["proxy"]).logpdf if args.method=="delayed_acceptance_mh" else None
    for chain, start in enumerate(spec["initial_states"]):
        ident = identity(spec,args.method,chain)
        path = args.output/f"{chain}.npz"
        if args.resume:
            state, before, actions = DelayedMH.load(path,ident,spec["proposal_scale"])
            if len(before)!=plan["checkpoint_after_transition"]:
                raise ValueError("Unexpected oracle resume offset")
        else:
            seed = np.random.SeedSequence([plan["seed_namespaces"][args.method],args.index,chain])
            state = DelayedMH.initialize(start,spec["proposal_scale"],seed,oracle.logpdf,proxy)
            before, actions = np.empty((0,2)),np.empty(0,dtype="U12")
        until = plan["checkpoint_after_transition"] if args.split else plan["maximum_transitions_per_chain"]
        new = [state.advance(oracle.logpdf,proxy) for _ in range(len(before),until)]
        draws = np.concatenate((before,np.array([entry[0] for entry in new])))
        outcomes = np.concatenate((actions,np.array([entry[1] for entry in new])))
        state.save(path,ident,draws,outcomes)


def run(args,cfg):
    parent_path = ROOT/cfg["p6_1"]["path"]
    if digest(parent_path)!=cfg["p6_1"]["sha256"]:
        raise ValueError("P6.1 protocol hash mismatch")
    gates = json.loads(parent_path.read_bytes())["acceptance"]
    args.output.mkdir(parents=True,exist_ok=False)
    records={}
    for index,spec in enumerate(cfg["targets"]):
        oracle=GaussianMixtureOracle(spec)
        mean,covariance=oracle.moments()
        region=spec.get("mode_region")
        for method in cfg["sampler"]["methods"]:
            name=f"{spec['id']}/{method}"
            base=args.output/name
            reference, split=base/"continuous",base/"resumed"
            cmd=[sys.executable,str(HERE),"worker","--index",str(index),"--method",method]
            for folder,flags in ((reference,[]),(split,["--split"]),(split,["--resume"])):
                folder.mkdir(parents=True,exist_ok=True)
                subprocess.run(cmd+["--output",str(folder),*flags],check=True)
            chains,counts,hashes=[],[],[]
            for i in range(4):
                a,x,p=DelayedMH.load(reference/f"{i}.npz",identity(spec,method,i),spec["proposal_scale"])
                b,y,q=DelayedMH.load(split/f"{i}.npz",identity(spec,method,i),spec["proposal_scale"])
                np.testing.assert_array_equal(x,y)
                np.testing.assert_array_equal(p,q)
                if (a.value!=b.value or a.proxy_value!=b.proxy_value or
                    a.rng.bit_generator.state!=b.rng.bit_generator.state or
                    {k:v for k,v in a.counts.items() if k!="wall_seconds"}!=
                    {k:v for k,v in b.counts.items() if k!="wall_seconds"}):
                    raise ValueError("Oracle restart changed transition state")
                chains.append(y)
                counts.append(b.counts)
                hashes.append(digest(split/f"{i}.npz"))
            stats=diagnose(np.stack(chains),cfg["sampler"]["warmup_draws_per_chain"],region)
            standard=np.abs(np.array(stats["mean"])-mean)/stats["mean_mcse"]
            g=gates["known_answer_sampler"]
            m=gates["mcmc"]
            checks={"mean":bool(standard.max()<=g["moment_and_mode_mass_mcse_max_multiple"]),
                    "rank_rhat":bool(max(stats["rhat_rank"])<=m["rhat_max"]),
                    "bulk":bool(min(stats["ess_bulk"])>=m["bulk_ess_min"]),
                    "tail":bool(min(stats["ess_tail"])>=m["tail_ess_min"])}
            if region:
                error=abs(stats["region"]["mass"]-oracle.region_mass(region))
                checks["mode_mass"] = bool(stats["region"]["mean_mcse"] is not None and
                    error<=g["mode_mass_absolute_error_max"] and
                    error<=g["moment_and_mode_mass_mcse_max_multiple"]*stats["region"]["mean_mcse"])
            records[name]={"restart_exact":True,"counts":counts,"archive_sha256":hashes,"diagnostics":stats,
                           "mean_error_in_mcse":standard.tolist(),"analytic_covariance":covariance.tolist(),
                           "analytic_region_mass":None if not region else oracle.region_mass(region),
                           "gates":checks}
            print(name,checks,flush=True)
    write(args.output/"oracle.json",{"phase":"P6.5","config_sha256":digest(CONFIG),
          "status":"passed" if all(all(v["gates"].values()) for v in records.values()) else "failed",
          "runs":records})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("oracle","worker"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--index",type=int)
    p.add_argument("--method")
    p.add_argument("--split",action="store_true")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    cfg=json.loads(CONFIG.read_bytes())
    (worker if args.mode=="worker" else run)(args,cfg)


if __name__=="__main__":
    main()
