#!/usr/bin/env python3
"""Freeze a fallback mixture before new pilot and production randomness."""
import argparse
from pathlib import Path
import runpy

import numpy as np

from sgwb_diffusion.inference.p66_evidence import digest, read, stream_keys, write_receipt

HERE = Path(__file__).resolve()
S = runpy.run_path(str(HERE.with_name("sample-tdcii-p66.py")))
ROOT = S["ROOT"]
CONFIG = ROOT / "configs/research/route-b/tdcii-p66-joint-retry-v4.json"
ARCHIVE = ROOT / "results/research/route-b/p66-tdcii-joint-retry"


def build(output):
    cfg = read(CONFIG)
    paths = [ARCHIVE / f"G-B-linear-joint-v{i}/proposal.json" for i in (2,3)]
    v2, v3 = [read(p) for p in paths]
    target = v3["target_receipt_sha256"]
    if v2["target_receipt_sha256"] != target:
        raise ValueError("Frozen target mismatch")
    mixes = [v["tail_mixture"] for v in (v2,v3)]
    mass = [cfg["v2_mixture_mass"],cfg["v3_mixture_mass"]]
    proposal = {k:v3[k] for k in ("center","covariance","target_receipt_sha256","local_kernel","conditional_axes")}
    proposal["tail_mixture"] = dict(version=1,
        components=[c for m in mixes for c in m["components"]],
        weights=[w*s for m,s in zip(mixes,mass,strict=True) for w in m["weights"]])
    binding = dict(target_sha256=target, proposals_sha256=[digest(p) for p in paths],config_sha256=digest(CONFIG))
    fit_master = 2606961
    key, = stream_keys(fit_master,"blend-verification",binding,count=1)
    rng = np.random.default_rng(key)
    g = S["M"]["Proposal"](proposal,S["M"]["read"](S["M"]["CONFIG"]))
    c = S["ConditionalProposal"](g,np.asarray(proposal["conditional_axes"]))
    errors = []
    for x in g.draw(rng,128):
        y,r = c.draw(x,rng)
        np.testing.assert_array_equal(x[c.fixed],y[c.fixed])
        errors.append(r-(g.logpdf(x)-g.logpdf(y)))
    np.testing.assert_allclose(errors,0,rtol=0,atol=1e-8)
    proposal["retry_fit"] = dict(rng_plan={"master_seed":fit_master,"validation_key":key},
                               **binding, script_sha256=digest(HERE))
    output.mkdir(parents=True,exist_ok=False)
    p = output/"proposal.json"
    write_receipt(p,proposal)
    rp = output/"rng-plan.json"
    write_receipt(rp,dict(version=1,attempt=output.name,target_sha256=target,proposal_sha256=digest(p),
        proposal_fit=fit_master,pilot=cfg["pilot_master"],production=cfg["production_master"],
        confirmation=cfg["confirmation_masters"]))
    write_receipt(output/"fit-audit.json",dict(**binding, proposal_sha256=digest(p),
                                               rng_plan_sha256=digest(rp),
                                               conditional_ratio_max_error_nat=float(np.max(np.abs(errors)))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    build(p.parse_args().output)
