#!/usr/bin/env python3
"""Requalify G by fixed global, conditional-ridge and frequency-region MH moves."""
import argparse
import fcntl
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import expit, logit, logsumexp
from scipy.stats import t as student

from sgwb_diffusion.data.checkpoint import atomic_npz
from sgwb_diffusion.inference.p66_evidence import stream_keys


ORIGINAL = Path("results/research/route-b/p66-tdcii-lc59")
BASE = Path("results/research/route-b/p66-tdcii-lc59-g-retry")
RUN = Path("runs/research/route-b/tdcii-lc59-g-retry")
PLAN_SHA = "565aa91b68548ff51fffc9639b43416175d8d2a68bfcc63ceaa1142cecf27ea8"
MAIN = runpy.run_path(str(ORIGINAL/"run-short.py"))
S = runpy.run_path("scripts/research/route-b/sample-tdcii-p66.py")
M, API = MAIN["M"], MAIN["API"]
read, digest, check, write = (API[k] for k in ("read","digest","check","write"))


def setup():
    plan_path = BASE/"plan.json"
    check(digest(plan_path) == PLAN_SHA, "Frozen G retry plan")
    plan = read(plan_path)
    for key in ("hashes","original_pilot"):
        for path, sha in plan[key].items():
            check(digest(Path(path)) == sha, f"Changed input {path}")
    predecessor, target, truth = MAIN["setup"]("G")
    for field in ("training_seed","lambda_value","weight_sha256","prior","positions",
                  "short_chain","supplemental_short_chain","formal_gates","resources"):
        check(predecessor[field] == plan[field],f"Original target and gate field {field}")
    check(plan["laws"] == {"G":predecessor["laws"]["G"]}, "Exact original G observation")
    original_rng = {v for v in predecessor["streams"].values() if v is not None}
    new_rng = {plan["streams"][k] for k in ("proposal_fit","pilot")}
    check(len(new_rng)==2 and not new_rng & original_rng, "New fit and pilot random streams")
    check(all(plan["streams"][k]==v for k,v in predecessor["streams"].items() if k.endswith("_reserved"))
          and not plan["formal_sampling_authorized"] and plan["p66_long_chains_paused"],
          "Formal and historical streams remain paused")
    return plan,target


def fit_component(points, fallback, df=12):
    spread = np.cov(points,rowvar=False,ddof=1)
    shape = .72*spread + .28*fallback
    shape = (shape+shape.T)/2 + .02*np.eye(10)
    np.linalg.cholesky(shape)
    return dict(center=points.mean(axis=0).tolist(),shape=shape.tolist(),df=df)


def proposal_dict(parent, weights, components):
    return dict(center=parent["center"],covariance=parent["covariance"],
                tail_mixture=dict(version=1,weights=np.asarray(weights).tolist(),components=components))


def regional_masses(proposal, bounds, cut):
    v = logit((cut-bounds[9][0])/(bounds[9][1]-bounds[9][0]))
    return float(sum(w*student.cdf((v-m.loc[9])/np.sqrt(m.shape[9,9]),m.df)
                for w,m in zip(proposal.weights,proposal.models,strict=True)))


def fit(plan,target,root):
    path = root/"proposal.json"
    check(not path.exists(),"Proposal already frozen")
    start = perf_counter()
    posterior_reference = MAIN["validate_likelihood"](plan,target,"G")
    parent = read(ORIGINAL/"G/proposal.json")
    cfg = M["read"](M["CONFIG"])
    old = M["Proposal"](parent,cfg)
    with np.load(ORIGINAL/"G/continuous/checkpoint.npz",allow_pickle=False) as a:
        retained = a["draws"][:,plan["short_chain"]["pilot_discard"]:].reshape(-1,10)
    lower,upper = target.lower,target.upper
    logits = logit((retained-lower)/(upper-lower))
    fallback = np.asarray(parent["covariance"])
    settings = plan["proposal_design"]
    ast_cut = settings["ast_split"]
    low_cut,high_cut = settings["fp_regions"][1],settings["fp_regions"][-2]
    strata=[]
    components=[]
    for ast_side in (retained[:,6]<ast_cut,retained[:,6]>=ast_cut):
        for fp in (retained[:,9]<low_cut,
                   (retained[:,9]>=low_cut)&(retained[:,9]<high_cut),retained[:,9]>=high_cut):
            points = logits[ast_side & fp]
            check(len(points)>=12,"Empirical ridge stratum too small")
            components.append(fit_component(points,fallback))
            strata.append(len(points))
    prev_components = parent["tail_mixture"]["components"]
    base_weights = .5*np.asarray(parent["tail_mixture"]["weights"])
    boosted_tail = np.flatnonzero(np.array([target.transform(np.asarray(c["center"]))[9]
                                            for c in prev_components])<low_cut)
    base_weights[boosted_tail] += .06/len(boosted_tail)
    empirical_weights = .24*np.asarray(strata)/sum(strata) + .20/len(strata)
    all_weights = np.r_[base_weights,empirical_weights]
    all_components = prev_components+components
    initial = M["Proposal"](proposal_dict(parent,all_weights,all_components),cfg)
    entropy=stream_keys(plan["streams"]["proposal_fit"],"LC59-G-retry-importance-fit",
                       dict(plan_sha256=PLAN_SHA),count=1)[0]
    rng=np.random.default_rng(entropy)
    points=initial.draw(rng,settings["importance_rows"])
    theta=target.transform(points)
    valid=np.all((theta>lower)&(theta<upper),axis=1)
    check(np.any(valid),"No valid proposal-fit sample")
    points=points[valid]
    score=np.concatenate([target.evaluate(chunk) for chunk in np.array_split(
                          points,int(np.ceil(len(points)/128)))])
    component_values=np.stack([np.log(w)+model.logpdf(points)
                              for w,model in zip(all_weights,initial.models,strict=True)])
    logq=logsumexp(component_values,axis=0)
    relative=score-logq
    importance=np.exp(relative-logsumexp(relative))
    responsibility=np.exp(component_values-logq)
    update=responsibility@importance
    # Keep defensive axes/support and temper weight adaptation.
    new_weights=.57*all_weights+.43*update
    new_components=[]
    for old_component, membership in zip(all_components,responsibility,strict=True):
        scaled=importance*membership
        scaled/=scaled.sum()
        ess=float(1/(scaled@scaled))
        reference=np.asarray(old_component["shape"])
        mean=scaled@points
        centered=points-mean
        cov=(centered.T*scaled)@centered
        alpha=.45*min(1.,ess/120)
        location=(1-alpha)*np.asarray(old_component["center"])+alpha*mean
        shape=(1-alpha)*reference+alpha*cov+.004*np.eye(10)
        new_components.append(dict(center=location.tolist(),shape=((shape+shape.T)/2).tolist(),
                                   df=old_component["df"]))
    fitted=proposal_dict(parent,new_weights,new_components)
    mixture=M["Proposal"](fitted,cfg)
    record=dict(plan_sha256=PLAN_SHA,law="G",likelihood_conformance=posterior_reference,
                proposal_fit_entropy=entropy,empirical_stratum_sizes=strata,
                importance_valid_rows=int(valid.sum()),importance_ess=1/float(importance@importance),
                proposal_fit_target_calls=target.calls["full"],wall_seconds=perf_counter()-start,
                old_proposal_low_fp_mass=regional_masses(old,plan["prior"]["bounds_code"],low_cut),
                new_proposal_low_fp_mass=regional_masses(mixture,plan["prior"]["bounds_code"],low_cut),
                old_proposal_high_fp_mass=1-regional_masses(old,plan["prior"]["bounds_code"],high_cut),
                new_proposal_high_fp_mass=1-regional_masses(mixture,plan["prior"]["bounds_code"],high_cut),
                conditional_axes=settings["conditional_axes"],transition_probabilities=settings["probabilities"],
                **fitted)
    write(path,record)


class FrequencyProposal:
    """Sample uniformly within fixed physical fp regions with a logit-density ratio."""

    def __init__(self, design):
        self.edges=np.asarray(design["fp_regions"])
        self.mass=np.asarray(design["fp_region_masses"])
        self.widths=np.diff(self.edges)
        self.width=self.edges[-1]-self.edges[0]

    def logpdf(self,z):
        physical=self.edges[0]+self.width*expit(z)
        j=np.searchsorted(self.edges,physical,side="right")-1
        return (np.log(self.mass[j]/self.widths[j])+np.log(self.width)
                -np.logaddexp(0,z)-np.logaddexp(0,-z))

    def draw(self,z,rng):
        j=int(rng.choice(len(self.mass),p=self.mass))
        value=rng.uniform(self.edges[j],self.edges[j+1])
        result=z.copy()
        result[9]=logit((value-self.edges[0])/self.width)
        return result,self.logpdf(z[9])-self.logpdf(result[9])


def construct(plan,fit_record):
    proposal=M["Proposal"](fit_record,M["read"](M["CONFIG"]))
    design=plan["proposal_design"]
    block=S["ConditionalProposal"](proposal,design["conditional_axes"])
    return proposal,block,FrequencyProposal(design)


def transition(target,proposal,block,frequency,rngs,q,values,logq,probabilities):
    candidates,ratios=[],[]
    labels=np.asarray([rng.choice(3,p=probabilities) for rng in rngs],dtype=np.uint8)
    for i,(kind,rng) in enumerate(zip(labels,rngs,strict=True)):
        if kind==0:
            point=proposal.draw(rng,1)[0]
            ratio=logq[i]-proposal.logpdf(point)
        elif kind==1:
            point,ratio=block.draw(q[i],rng)
        else:
            point,ratio=frequency.draw(q[i],rng)
        candidates.append(point)
        ratios.append(ratio)
    candidates=np.asarray(candidates)
    theta=target.transform(candidates)
    valid=np.all((theta>target.lower)&(theta<target.upper),axis=1)
    target.calls["prior_boundary"]+=int((~valid).sum())
    indices=np.flatnonzero(valid)
    updates=target.evaluate(candidates[valid])
    accepted=np.log([rngs[i].random() for i in indices])<np.minimum(
        0.,updates-values[valid]+np.asarray(ratios)[valid])
    i=indices[accepted]
    q[i]=candidates[i]
    values[i]=updates[accepted]
    if i.size:
        logq[i]=proposal.logpdf(q[i])
    actions=np.where(valid,1,3).astype(np.uint8)
    actions[i]=2
    return actions,labels


def run_chain(plan,target,root,phase):
    protocol=plan["short_chain"]
    sha=digest(root/"proposal.json")
    check(read(root/"proposal-freeze.json")==dict(plan_sha256=PLAN_SHA,proposal_sha256=sha),
          "Only the preregistered frozen proposal can run")
    fit_record=read(root/"proposal.json")
    proposal,block,frequency=construct(plan,fit_record)
    binding=dict(plan_sha256=PLAN_SHA,law="G",proposal_sha256=sha)
    init=stream_keys(plan["streams"]["pilot"],"LC59-pilot-initialization",binding)
    transitions=stream_keys(plan["streams"]["pilot"],"LC59-pilot-transition",binding)
    points=[]
    for i,key in enumerate(init):
        rng=np.random.default_rng(key)
        for _ in range(4096):
            z=proposal.draw(rng,1)[0]
            theta=target.transform(z)
            if np.all((theta>target.lower)&(theta<target.upper)) and (theta[9]<-2.95 if i<2 else theta[9]>-2.5):
                points.append(z)
                break
        else:
            raise ValueError("Missing dispersed peak-frequency start")
    q=np.asarray(points)
    identity=dict(**binding,target_implementation_sha256=digest(Path(__file__)),starts=target.transform(q).tolist(),
                  initialization_keys=init,transition_keys=transitions,
                  observation_hash=plan["laws"]["G"]["observation_hash"])
    rngs=[np.random.default_rng(key) for key in transitions]
    part=root/phase
    part.mkdir(exist_ok=True)
    path=part/"checkpoint.npz"
    audit=part/"branches.npz"
    check(not path.exists() and not audit.exists(),"Retry phase already committed")
    limit=protocol["pilot_split"] if phase=="split" else protocol["pilot_steps"]
    draws,actions,kernels=[],[],[]
    previous=0.
    start=perf_counter()
    if phase=="resumed":
        with np.load(root/"split/checkpoint.npz",allow_pickle=False) as old, np.load(
                root/"split/branches.npz",allow_pickle=False) as branch_data:
            check(json.loads(str(old["identity"]))==identity and str(branch_data["checkpoint_sha256"])
                  ==digest(root/"split/checkpoint.npz"),"Checkpoint and branch prefix identity")
            q,values,logq=(old[k] for k in ("q","values","logq"))
            draws=list(old["draws"].swapaxes(0,1))
            actions=list(old["actions"].T)
            kernels=list(branch_data["kernel"].T)
            check(len(draws)==len(kernels)==protocol["pilot_split"],"Correct stopped prefix")
            target.calls=json.loads(str(old["calls"]))
            previous=float(old["wall_seconds"])
            for rng,state in zip(rngs,json.loads(str(old["rng"])),strict=True):
                rng.bit_generator.state=state
    else:
        values=target.evaluate(q)
        logq=proposal.logpdf(q)
    for i in range(len(draws),limit):
        a,k=transition(target,proposal,block,frequency,rngs,q,values,logq,plan["proposal_design"]["probabilities"])
        draws.append(target.transform(q))
        actions.append(a)
        kernels.append(k)
        if (i+1)%protocol["checkpoint_every"]==0 or i+1==limit:
            labels=np.asarray(kernels).T
            atomic_npz(path,identity=json.dumps(identity,sort_keys=True),q=q,values=values,logq=logq,
                       draws=np.asarray(draws).swapaxes(0,1),actions=np.asarray(actions).T,local=labels!=0,
                       calls=json.dumps(target.calls,sort_keys=True),rng=json.dumps([r.bit_generator.state for r in rngs]),
                       wall_seconds=previous+perf_counter()-start)
            atomic_npz(audit,kernel=labels,checkpoint_sha256=digest(path))
            print(phase,i+1,limit,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("fit","continuous","split","resumed"))
    phase=cli.parse_args().phase
    plan,target=setup()
    API["resource_preflight"](RUN.resolve(),plan)
    if phase!="fit":
        check(digest(RUN/"G/proposal.json")==digest(BASE/"G/proposal.json"),"Proposal differs from frozen publication")
    else:
        check(not (BASE/"G/proposal.json").exists(),"Previously frozen proposal")
    root=RUN/"G"
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if phase=="fit":
            fit(plan,target,root)
        else:
            run_chain(plan,target,root,phase)


if __name__=="__main__":
    main()
