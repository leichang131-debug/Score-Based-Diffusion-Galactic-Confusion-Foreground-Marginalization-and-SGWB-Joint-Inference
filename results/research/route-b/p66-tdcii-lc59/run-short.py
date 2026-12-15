#!/usr/bin/env python3
"""Qualify the frozen projected LC5.9 targets with direct MH and exact restart."""
import argparse
import fcntl
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import expit

from sgwb_diffusion.data.checkpoint import atomic_npz
from sgwb_diffusion.inference.p66_evidence import stream_keys


BASE = Path("results/research/route-b")
LC4 = BASE / "p66-tdcii-lc58-lc4"
FROZEN = BASE / "p66-tdcii-lc59"
RUN = Path("runs/research/route-b/tdcii-lc59-pilot")
ORIGINAL = Path("runs/research/route-b/tdcii-lc58-confirmation")
SOURCE = Path("scripts/research/route-b")
PLAN_SHA = "b51eb25a80026a91080887497b563b10f6e1415d13b16f55b867a28d619fd3f6"
API = runpy.run_path(str(SOURCE / "run-tdcii-p66-lc58-confirm.py"))
M = runpy.run_path(str(SOURCE / "run-tdcii-p6-mixing.py"))
check, read, digest, write = (API[key] for key in ("check","read","digest","write"))


class Target:
    """Use the exact LC4 analytic endpoint and the registered code-coordinate prior."""

    def __init__(self, P, s, observation, index):
        self.P, self.s, self.observation = P, s, observation
        self.online = P["kernel"]()
        self.op, weights = P["models"](s)
        self.weights = [weights[index]]
        self.lower, self.upper = np.asarray(s["bounds"]).T
        self.calls = {"full":0,"prior_boundary":0}

    def transform(self, z):
        return self.lower+(self.upper-self.lower)*expit(z)

    def log_likelihood(self, theta):
        if not len(theta):
            return np.empty(0)
        transformed = [self.P["state"](self.online(p),self.observation,p,self.s) for p in theta]
        z,q,det = zip(*transformed, strict=True)
        return self.P["density"](self.op,self.weights,np.concatenate(z),np.concatenate(q),np.asarray(det))[:,1]

    def evaluate(self, z):
        theta = self.transform(z)
        check(np.isfinite(z).all() and np.all((theta>self.lower)&(theta<self.upper)),
              "The sampler must filter proposals outside the open prior support")
        self.calls["full"] += len(z)
        # Normalized uniform code prior cancels the width factors of the logit Jacobian.
        jac = (-np.logaddexp(0,z)-np.logaddexp(0,-z)).sum(axis=1)
        return self.log_likelihood(theta)+jac


def setup(law):
    check(digest(FROZEN/"plan.json")==PLAN_SHA,"Frozen LC5.9 plan identity")
    plan=read(FROZEN/"plan.json")
    for path,sha in plan["hashes"].items():
        check(digest(Path(path))==sha,f"Frozen prerequisite {path}")
    for path,sha in API["PINNED"].items():
        check(digest(path)==sha,f"Original frozen input {path}")
    old=read(ORIGINAL/"run.json")
    canonical=read(API["PREP"]/"confirmation-plan.json")
    check(old==API["expected_run"]("formal",canonical),"Canonical source and target identity")
    check(not (ORIGINAL/"lc4").exists(),"Original LC3 gate remains frozen")
    bindings,probes,*_=API["stage_bindings"](ORIGINAL,"generate",old,digest(ORIGINAL/"run.json"))
    admission=read(LC4/"admission.json")
    lc4=read(LC4/"lc4/receipt.json")
    handoff=read(LC4/"lc59-handoff.json")
    check(lc4["result"]["passed"] and handoff["LC59_projected_target_freeze_eligible"]
          and handoff["preferred_seed"]==plan["training_seed"]
          and handoff["p66_long_chains_paused"] and not handoff["original_lc3_one_shot_passed"],
          "LC4 projected handoff")
    for k in ("lc1","lc2","probe_receipts","run_sha256"):
        check(admission[k]==bindings[k] and lc4["bindings"][k]==bindings[k],f"LC4 lineage {k}")
    P=runpy.run_path(str(SOURCE/"run-tdcii-p66-lc58-prep.py"))
    s=P["setup"]()
    check(s["cfg"]["lambda"]==plan["lambda_value"] and plan["positions"]==s["cfg"]["positions"]
          and plan["prior"]["bounds_code"]==s["bounds"].tolist(),"Projected target, prior and coordinates")
    weight=Path(s["weights"]["physical"][str(plan["training_seed"])])
    check(digest(weight)==plan["weight_sha256"],"Frozen main EMA")
    key=plan["laws"][law]
    (spec,source),= [(spec,data) for spec,data in probes if (spec["center"],spec["law"])==(key["center"],law)]
    check(str(source["observation_hash"][0])==key["observation_hash"] and int(source["replicate"][0])==key["replicate"],
          "Projected observation bytes")
    target=Target(P,s,source["y"],s["cfg"]["seeds"].index(plan["training_seed"]))
    return plan,target,s["centers"][spec["center"]]


def validate_likelihood(plan,target,law):
    raw=API["load_npz"](LC4/"lc4/lc4-grids.npz")
    key=f"center-{plan['laws'][law]['center']}/{law}"
    theta=raw[f"{key}/theta"]
    # Exact registered grid reference, including corners and peak-frequency boundaries.
    nodes=np.unique(np.r_[0,np.linspace(0,len(theta)-1,40,dtype=int),
                          np.argmin(theta[:,9]),np.argmax(theta[:,9])])
    actual=target.log_likelihood(theta[nodes])
    expected=raw[f"{key}/raw"][nodes,2]
    error=float(np.max(np.abs(actual-expected)))
    check(error<=1e-8,"LC5.9 analytic numeric density differs from accepted LC4")
    return dict(nodes=nodes.tolist(),maximum_lc4_absolute_error_nat=error,tolerance_nat=1e-8)


def fit(plan,target,truth,folder,law):
    destination=folder/"proposal.json"
    if destination.exists():
        record=read(destination)
        check(record["plan_sha256"]==PLAN_SHA and record["law"]==law,"Existing proposal identity")
        return
    start=perf_counter()
    conformance=validate_likelihood(plan,target,law)
    fit_fn=runpy.run_path(str(FROZEN/"fit-proposal.py"))["fit"]
    fitted=fit_fn(target.evaluate,plan["prior"]["bounds_code"],truth)
    fitted.update(plan_sha256=PLAN_SHA,law=law,likelihood_conformance=conformance,
                  proposal_fit_target_calls=target.calls["full"],proposal_fit_wall_seconds=perf_counter()-start,
                  fit_rng_used=False)
    M["Proposal"](fitted,M["read"](M["CONFIG"]))
    write(destination,fitted)


def run_chain(plan,target,folder,law,phase):
    protocol=plan["short_chain"]
    path=folder/"proposal.json"
    fitted=read(path)
    check(fitted["plan_sha256"]==PLAN_SHA and fitted["law"]==law,"Frozen law-specific proposal")
    proposal_sha=digest(path)
    binding=dict(plan_sha256=PLAN_SHA,law=law,proposal_sha256=proposal_sha)
    master=plan["streams"]["pilot"]
    init=stream_keys(master,"LC59-pilot-initialization",binding)
    transitions=stream_keys(master,"LC59-pilot-transition",binding)
    fit_cfg=M["read"](M["CONFIG"])
    proposal=M["Proposal"](fitted,fit_cfg)
    local=M["local_update"](fitted,10)
    q=[]
    for i,entropy in enumerate(init):
        rng=np.random.default_rng(entropy)
        for _ in range(4096):
            point=proposal.draw(rng,1)[0]
            theta=target.transform(point)
            fp=theta[9]
            if np.all((theta>target.lower)&(theta<target.upper)) and (fp< -2.95 if i<2 else fp> -2.5):
                q.append(point)
                break
        else:
            raise ValueError("Dispersed peak-frequency initialization missing")
    q=np.asarray(q)
    identity=dict(**binding,target_implementation_sha256=digest(Path(__file__)),
                  initialization_keys=init,transition_keys=transitions,starts=target.transform(q).tolist(),
                  observation_hash=plan["laws"][law]["observation_hash"])
    rngs=[np.random.default_rng(entropy) for entropy in transitions]
    part=folder/phase
    part.mkdir(exist_ok=True)
    dest=part/"checkpoint.npz"
    check(not dest.exists(),"Pilot attempt already published")
    limit=protocol["pilot_split"] if phase=="split" else protocol["pilot_steps"]
    draws,actions,branches=[],[],[]
    previous=0.
    started=perf_counter()
    if phase=="resumed":
        source=folder/"split"/"checkpoint.npz"
        with np.load(source,allow_pickle=False) as a:
            check(json.loads(str(a["identity"]))==identity,"Restart checkpoint identity")
            q,values,logq=(a[k] for k in ("q","values","logq"))
            draws,actions,branches=(list(a[k].swapaxes(0,1)) for k in ("draws","actions","local"))
            check(len(draws)==protocol["pilot_split"],"Exact interrupted prefix")
            previous=float(a["wall_seconds"])
            target.calls=json.loads(str(a["calls"]))
            for rng,state in zip(rngs,json.loads(str(a["rng"])),strict=True):
                rng.bit_generator.state=state
    else:
        values=target.evaluate(q)
        logq=proposal.logpdf(q)
    for step in range(len(draws),limit):
        candidate,branch=M["draw_transition_candidates"](q,proposal,rngs,*local)
        labels=M["batch_transition"](target,proposal,rngs,q,values,None,logq,candidate,branch)
        draws.append(target.transform(q))
        actions.append(labels)
        branches.append(branch)
        if (step+1)%protocol["checkpoint_every"]==0 or step+1==limit:
            atomic_npz(dest,identity=json.dumps(identity,sort_keys=True),q=q,values=values,logq=logq,
                       draws=np.asarray(draws).swapaxes(0,1),actions=np.asarray(actions).T,local=np.asarray(branches).T,
                       calls=json.dumps(target.calls,sort_keys=True),rng=json.dumps([r.bit_generator.state for r in rngs]),
                       wall_seconds=previous+perf_counter()-started)
            print(law,phase,step+1,limit,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","continuous","split","resumed"))
    parser.add_argument("law",choices=("G","P"))
    args=parser.parse_args()
    plan,target,truth=setup(args.law)
    API["resource_preflight"](RUN.resolve(),plan)
    folder=RUN/args.law
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase=="fit":
            fit(plan,target,truth,folder,args.law)
        else:
            run_chain(plan,target,folder,args.law,args.phase)


if __name__=="__main__":
    main()
