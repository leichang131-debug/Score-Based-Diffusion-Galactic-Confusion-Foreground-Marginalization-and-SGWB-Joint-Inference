#!/usr/bin/env python3
"""Fit a frozen Student-t proposal from a separate ensemble development run."""
import argparse
from pathlib import Path
import runpy
from time import perf_counter

import emcee
import numpy as np
from scipy.cluster.vq import kmeans2

S = runpy.run_path(str(Path(__file__).with_name("sample-tdcii-p66.py")))
M, P = S["M"], S["P"]


def fit(args):
    start = perf_counter()
    d = M["read"](args.seed_proposal)
    spec = M["read"](args.receipt)["contract"]
    row = spec["run"]
    key = f"{row['cell']}-{row['method']}"
    expected = M["read"](args.admission)["receipt_sha256"][key]
    if d["target_receipt_sha256"] != expected:
        raise ValueError("Development proposal belongs to a different target")
    post = P["load_posterior"](args.receipt, args.observation, expected_sha256=expected)
    rng = np.random.default_rng([args.seed, ord(row["cell"])])
    q = M["Proposal"](d, M["read"](M["CONFIG"]))
    initial = q.draw(rng, 64)
    sampler = emcee.EnsembleSampler(len(initial), 10, post, moves=[
        (emcee.moves.StretchMove(a=2), .45), (emcee.moves.DEMove(), .55)])
    sampler.random_state = np.random.RandomState(args.seed + ord(row["cell"])).get_state()
    sampler.run_mcmc(initial, 9000)
    samples = sampler.get_chain(discard=3000, thin=8, flat=True)
    cov = np.cov(samples,rowvar=False)
    white = np.linalg.cholesky(cov)
    coordinates = np.linalg.solve(white, (samples - samples.mean(axis=0)).T).T
    _, label = kmeans2(coordinates, 32, minit="++", iter=60, seed=rng)
    labels, counts = np.unique(label, return_counts=True)
    components = []
    for k in labels:
        a = samples[label == k]
        shape = np.cov(a,rowvar=False) if len(a) > 20 else cov
        components.append(dict(center=a.mean(axis=0).tolist(), shape=(.9*shape+1e-4*np.eye(10)).tolist(), df=16))
    mix = d["tail_mixture"]
    d["tail_mixture"] = dict(version=1, weights=np.r_[.75*counts/counts.sum(), .25*np.asarray(mix["weights"])].tolist(),
                             components=components+mix["components"])
    d["local_kernel"] = dict(version=1, probability=.25, axes=list(range(10)), covariance=(.10*cov).tolist())
    d["ensemble_development"] = dict(walkers=64, steps=9000, discard=3000, thin=8,
                                      acceptance=float(sampler.acceptance_fraction.mean()), seed=args.seed,
                                      input_proposal_sha256=S["digest"](args.seed_proposal),
                                      seconds=perf_counter()-start)
    S["write"](args.output,d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt","observation","admission","seed-proposal","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--seed", type=int, default=2606608)
    fit(parser.parse_args())
