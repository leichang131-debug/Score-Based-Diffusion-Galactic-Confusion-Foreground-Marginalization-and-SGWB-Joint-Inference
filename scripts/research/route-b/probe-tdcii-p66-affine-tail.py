#!/usr/bin/env python3
"""Estimate rare peak-frequency mass for proposal diagnosis with the admitted target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.special import expit, logsumexp

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "sample-tdcii-p66.py"))


def run(args):
    started = perf_counter()
    key = args.key
    admission = S["M"]["read"](args.evidence / "admission.json")
    receipt = args.evidence / "targets" / (key + ".json")
    expected = admission["receipt_sha256"][key]
    posterior = S["P"]["load_posterior"](receipt, args.evidence / "observation", expected_sha256=expected)
    proposal = S["M"]["read"](args.proposal)
    if proposal["target_receipt_sha256"] != expected:
        raise ValueError("Diagnostic proposal belongs to a different target")
    cfg = S["M"]["read"](S["M"]["CONFIG"])
    q = S["M"]["Proposal"](proposal, cfg)
    _, matrix, _, _ = S["P"]["registry"]()
    low, high = np.asarray(matrix["prior"]["bounds_code"]).T
    location = np.array([model.loc[9] for model in q.models])
    # Oversample components centered above the registered peak-frequency cut.
    high_center = low[9] + (high[9] - low[9]) * expit(location) > -2.5
    if not np.any(high_center) or np.all(high_center):
        raise ValueError("Need defensively supported proposals on both sides")
    q.weights = np.where(high_center, .5 * q.weights / q.weights[high_center].sum(),
                         .5 * q.weights / q.weights[~high_center].sum())
    rng = np.random.default_rng(args.seed)
    values, regions = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, args.draws, args.workers):
            points = q.draw(rng, min(args.workers,args.draws-start))
            loglike = np.asarray(list(pool.map(posterior,points)))
            values.extend(loglike - q.logpdf(points))
            regions.extend(low[9]+(high[9]-low[9])*expit(points[:,9]) > -2.5)
    logweights = np.asarray(values)
    membership = np.asarray(regions, dtype=bool)
    if not np.isfinite(logweights).any() or np.isnan(logweights).any():
        raise ValueError("Invalid exact-target weights")
    weights = np.exp(logweights - logsumexp(logweights))
    mass = float(weights[membership].sum())
    ess = float(1/(weights @ weights))
    raw = np.where(membership, weights, 0.)
    rare_ess = float(mass*mass/(raw @ raw)) if mass > 0 else 0.
    evidence = dict(key=key, scope="proposal diagnosis only", target_receipt_sha256=expected,
        proposal_sha256=S["digest"](args.proposal), seed=args.seed, full_calls=args.draws,
        seconds=perf_counter()-started, above_cut_raw_draws=int(membership.sum()),
        cut=float(-2.5), mass=mass, importance_ess=ess, rare_ess=rare_ess,
        max_normalized_weight=float(weights.max()))
    S["write"](args.output, evidence)
    print(json.dumps(evidence),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", choices=("G-B-affine-VP","P-B-affine-VP"),required=True)
    for field in ("proposal","evidence","output"):
        parser.add_argument(f"--{field}", type=Path,required=True)
    parser.add_argument("--draws",type=int,default=1024)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seed",type=int,required=True)
    run(parser.parse_args())
