#!/usr/bin/env python3
"""Verify three-way Hastings ratios, exact branch-history replay, and G target identity."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


BASE=Path("results/research/route-b/p66-tdcii-lc59-g-retry")
PHASES=("continuous","split","resumed")


def check(value,message):
    if not value:
        raise ValueError(message)


def verify(live):
    mod=runpy.run_path(str(BASE/"run-short.py"))
    plan,target=mod["setup"]()
    digest,read=mod["digest"],mod["read"]
    sha=digest(live/"G/proposal.json")
    check(sha==digest(BASE/"G/proposal.json"),"Frozen global and conditional proposal hash")
    check(read(live/"G/proposal-freeze.json")=={"plan_sha256":digest(BASE/"plan.json"),"proposal_sha256":sha},
          "Frozen proposal receipt")
    proposal,block,frequency=mod["construct"](plan,read(live/"G/proposal.json"))
    measured={}
    labels={}
    replay={}
    for phase in PHASES:
        source=live/"G"/phase/"checkpoint.npz"
        with np.load(source,allow_pickle=False) as z:
            raw={k:z[k] for k in z.files}
        with np.load(live/"G"/phase/"branches.npz",allow_pickle=False) as z:
            branch=z["kernel"]
            check(str(z["checkpoint_sha256"])==digest(source),"Branch file wrong checkpoint")
        check(branch.shape==raw["actions"].shape and np.isin(branch,[0,1,2]).all(),"All branch IDs valid")
        np.testing.assert_array_equal(branch!=0,raw["local"])
        labels[phase]=branch
        measured[phase]=raw
        errors=[float(np.max(np.abs(target.evaluate(raw["q"])-raw["values"]))),
                float(np.max(np.abs(proposal.logpdf(raw["q"])-raw["logq"])))]
        check(max(errors)<=1e-10,"Frozen terminal likelihood and proposal replay")
        replay[phase]=dict(checkpoint=digest(source),branch_file=digest(live/"G"/phase/"branches.npz"),
                           target_max_error_nat=errors[0],proposal_max_error_nat=errors[1])
    np.testing.assert_array_equal(labels["continuous"],labels["resumed"])
    np.testing.assert_array_equal(labels["split"],labels["continuous"][:,:labels["split"].shape[1]])

    # The held complement is unchanged in a conditional MH proposal. Therefore
    # its marginal density cancels and the ratio equals that of the joint t mixture.
    rng=np.random.default_rng(721)
    start=measured["continuous"]["q"]
    conditional_error=frequency_error=0.
    for current in start:
        for _ in range(8):
            nxt,ratio=block.draw(current,rng)
            np.testing.assert_array_equal(nxt[block.fixed],current[block.fixed])
            conditional_error=max(conditional_error,abs(float(proposal.logpdf(current)-proposal.logpdf(nxt))-ratio))
            nxt,ratio=frequency.draw(current,rng)
            np.testing.assert_array_equal(current[:9],nxt[:9])
            z=np.stack((current,nxt))
            theta=target.transform(z)
            widths=np.diff(frequency.edges)
            ids=np.searchsorted(frequency.edges,theta[:,9],side="right")-1
            region=np.log(frequency.mass[ids]/widths[ids])
            # Compare in physical coordinates by cancelling the logit Jacobians.
            full=target.evaluate(z)
            numeric=float(full[1]-full[0]+ratio)
            physical=target.log_likelihood(theta)
            independent=float(physical[1]-physical[0]+region[0]-region[1])
            frequency_error=max(frequency_error,abs(numeric-independent))
    check(max(conditional_error,frequency_error)<1e-10,"Conditional and frequency exact Hastings ratios")

    discard=plan["short_chain"]["pilot_discard"]
    raw=measured["continuous"]
    draws=raw["draws"][:,discard:,9]
    acts=raw["actions"][:,discard:]
    branch=labels["continuous"][:,discard:]
    evidence={}
    for i,name in enumerate(("global_joint","conditional_ACC_AST_SW","fp_region")):
        use=branch==i
        moved=acts==2
        count=int(use.sum())
        check(count>0,"Expected this branch in retained pilot")
        cross={}
        for cut in plan["short_chain"]["regions"]:
            crossings=np.diff(draws<cut,axis=1)
            cross[str(cut)]=((branch[:,1:]==i)&crossings).sum(axis=1).tolist()
        evidence[name]=dict(attempts=count,accepted=int((moved&use).sum()),acceptance=float(moved[use].mean()),
                            per_chain_crossings=cross)
    return dict(verified=True,frozen_target_replay=mod["MAIN"]["validate_likelihood"](plan,target,"G"),
                proposal_sha256=sha,plan_sha256=digest(BASE/"plan.json"),checkpoint_replay=replay,
                branch_replay_exact=True,hastings_audit_points=32,
                max_conditional_ratio_error_nat=conditional_error,max_fp_ratio_error_nat=frequency_error,
                branch_diagnostics=evidence)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    args=cli.parse_args()
    print(json.dumps(verify(args.run),indent=2,sort_keys=True,allow_nan=False))
