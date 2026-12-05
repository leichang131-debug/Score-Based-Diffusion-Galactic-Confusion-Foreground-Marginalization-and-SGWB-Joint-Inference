#!/usr/bin/env python3
"""Recalculate the R3 decision from frozen inputs and archived evaluations."""

import argparse
from pathlib import Path
import runpy

import numpy as np
from scipy.special import logit, logsumexp

S = runpy.run_path(str(Path(__file__).with_name("screen-tdcii-p6-proposals.py")))
M, PROTOCOL = S["M"], S["PROTOCOL"]


def acceptance_oracle():
    # From the second point, the first has target ratio 1/2 and screen
    # ratio 1/4. The residual-stage ratio is 2, so DA accepts with 1/4.
    actual = S["acceptance"](np.array([0., np.log(2.), -np.inf]),
                             np.array([0., np.log(4.), -np.inf]),
                             np.log(2.), np.log(4.))
    expected = {"direct_mh":[.5,1.,0.], "delayed_acceptance_mh":[.25,1.,0.]}
    for method, values in expected.items():
        np.testing.assert_allclose(actual[method],values,rtol=0,atol=1e-15)
    return expected


def verify(directory):
    oracle = acceptance_oracle()
    root = M["ROOT"]
    plan, cfg = M["read"](PROTOCOL), M["read"](M["CONFIG"])
    digest = M["S"]["digest"]
    report = M["read"](directory/"screening.json")
    if report["protocol_sha256"] != digest(PROTOCOL) or report["inputs"] != plan["inputs"]:
        raise ValueError("R3 protocol or inputs differ from the reported run")
    sources = {name: M["S"]["verify_file"](root,ref) for name,ref in plan["inputs"].items()}
    target, identity = M["load_target"](plan["law"])
    for k in ("target_sha256","screen_sha256"):
        if identity[k] != report[k] or report[k] != plan[k]:
            raise ValueError(f"R3 {k} mismatch")
    p = M["Posterior"](target,cfg)
    holds = M["read"](sources["holds"])
    theta = np.array([row["theta"] for row in holds.values()])
    hz = logit((theta-p.lower)/p.width)
    full, screen = p.evaluate(hz), p.evaluate(hz, screen=True)
    rows, stats, batches = {}, {}, {}
    for index, name in enumerate(("original","r2")):
        record = report["proposals"][name]
        path = directory/f"{name}.npz"
        if record["archive_sha256"] != digest(path):
            raise ValueError(f"{name} evaluation archive hash mismatch")
        with np.load(path, allow_pickle=False) as a:
            data = dict(a)
        key = [plan["namespace"],index]
        if record["seed_key"] != key:
            raise ValueError("R3 seed key differs from the preregistered key")
        q = M["Proposal"](M["read"](sources[name]),cfg)
        z = q.draw(np.random.default_rng(key),plan["draws_per_proposal"])
        np.testing.assert_array_equal(data["log_fp"],p.transform(z)[:,9])
        np.testing.assert_allclose(data["log_q"],q.logpdf(z),rtol=0,atol=1e-12)
        # Recompute deterministic full-target and screen subsets directly.
        selected = np.linspace(0,len(z)-1,plan["chunk_size"],dtype=int)
        np.testing.assert_allclose(data["full"][selected],p.evaluate(z[selected]),rtol=0,atol=1e-8)
        np.testing.assert_allclose(data["screen"][selected],p.evaluate(z[selected],screen=True),rtol=0,atol=1e-8)
        held = {k: {"full":f,"screen":s,"log_q":l} for k,f,s,l in
                zip(holds,full,screen,q.logpdf(hz),strict=True)}
        rows[name], stats[name] = S["summarize"](data,held,plan)
        if rows[name] != {k:record[k] for k in rows[name]}:
            raise ValueError(f"{name} winner statistics differ from the archive")
        lw = (data["full"]-data["log_q"]).reshape(plan["pilot_batches"],-1)
        weights = np.exp(lw-logsumexp(lw,axis=1,keepdims=True))
        fractions = 1/(np.sum(weights**2, axis=1)*lw.shape[1])
        batches[name] = {"num_batches":len(lw),"draws_per_batch":lw.shape[1],
                         "importance_ess_fraction_quantiles":np.quantile(fractions,[0,.25,.5,.75,1]).tolist()}
    decision = S["compare"](rows,stats,plan)
    if decision != report["decision"]:
        raise ValueError("R3 decision does not match archived pointwise results")
    M["S"]["write"](directory/"replay.json",{
        "status":"passed","acceptance_oracle":oracle,
        "reproduced_proposal_draws_per_model":plan["draws_per_proposal"],
        "recomputed_likelihood_points_per_model":plan["chunk_size"],"decision":decision,
        "batch_ess_diagnostic":batches,"screening_sha256":digest(directory/"screening.json"),
    })


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    verify(parser.parse_args().artifacts)
