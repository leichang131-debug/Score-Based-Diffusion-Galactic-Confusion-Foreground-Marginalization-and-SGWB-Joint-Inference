#!/usr/bin/env python3
"""Fit a defensive Student-t mixture from exploratory P6.6 draws."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logit, softmax


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fit(args):
    proposal = json.loads(args.base.read_text())
    matrix = json.loads(args.matrix.read_text())
    low, high = np.asarray(matrix["prior"]["bounds_code"], dtype=float).T
    draws = []
    rng = np.random.default_rng(args.seed)
    for checkpoint in args.checkpoints or []:
        with np.load(checkpoint, allow_pickle=False) as data:
            identity = json.loads(data["identity"].item())
            if identity["receipt_sha256"] != proposal["target_receipt_sha256"]:
                raise ValueError(f"Exploratory draws belong to another target: {checkpoint}")
            chain = data["draws"]
            if chain.ndim != 3 or chain.shape[-1] != len(low) or chain.shape[1] <= args.discard:
                raise ValueError(f"Invalid exploratory chain: {checkpoint}")
            draws.append(chain[:, args.discard::4].reshape(-1, len(low)))
    if args.weighted:
        with np.load(args.weighted, allow_pickle=False) as data:
            if data["receipt_sha256"].item() != proposal["target_receipt_sha256"]:
                raise ValueError("Weighted exploratory draws belong to another target")
            weighted = data["samples"]
            weights = softmax(data["logwt"])
            if weighted.shape != (len(weights), len(low)) or not np.isfinite(weights).all():
                raise ValueError("Invalid weighted exploratory draws")
            # Nested development integrates in prior-unit coordinates.
            draws.append(low + (high - low) * weighted[rng.choice(len(weights), size=16000, p=weights)])
    if not draws:
        raise ValueError("Supply an exploratory chain or weighted draws")

    units = (np.concatenate(draws) - low) / (high - low)
    if not np.all(np.isfinite(units) & (units > 0) & (units < 1)):
        raise ValueError("Exploratory draws must lie strictly inside the registered prior")
    draws = logit(units)
    covariance = np.cov(draws, rowvar=False)
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), (draws - draws.mean(axis=0)).T).T
    _, labels = kmeans2(whitened, args.components, iter=60, minit="++",
                       seed=rng, missing="raise")
    old = proposal["tail_mixture"]
    components, counts = [], []
    for label, count in zip(*np.unique(labels, return_counts=True)):
        if count < 25:
            continue
        cluster = draws[labels == label]
        shape = .88 * np.cov(cluster, rowvar=False) + .12 * covariance
        components.append(dict(center=cluster.mean(axis=0).tolist(), shape=shape.tolist(), df=12))
        counts.append(count)
    if not counts:
        raise ValueError("No adequately populated mixture components")
    weights = np.r_[.75 * np.asarray(counts) / sum(counts), .25 * np.asarray(old["weights"])]
    proposal["tail_mixture"] = dict(version=1, weights=weights.tolist(), components=components + old["components"])
    proposal.pop("difference_bank", None)
    proposal["directional_slice"] = args.slice
    proposal["local_kernel"] = dict(version=1, axes=list(range(len(low))),
                                    probability=args.local_probability,
                                    covariance=(args.local_scale * covariance).tolist())
    proposal["chain_proposal_fit"] = dict(base_sha256=digest(args.base), seed=args.seed,
                                         input_sha256=[digest(p) for p in args.checkpoints or []],
                                         weighted_sha256=digest(args.weighted) if args.weighted else None,
                                         discard=args.discard, thin=4, requested_components=args.components,
                                         retained_components=len(counts),
                                         scope="exploratory draws for proposal fitting only")
    with args.output.open("x") as stream:
        json.dump(proposal, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "base", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path)
    parser.add_argument("--weighted", type=Path)
    parser.add_argument("--discard", type=int, default=1024)
    parser.add_argument("--components", type=int, default=48)
    parser.add_argument("--seed", type=int, default=2606618)
    parser.add_argument("--local-probability", type=float, default=.3)
    parser.add_argument("--local-scale", type=float, default=.15)
    parser.add_argument("--slice", action="store_true")
    fit(parser.parse_args())
