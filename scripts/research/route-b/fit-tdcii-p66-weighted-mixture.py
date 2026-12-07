#!/usr/bin/env python3
"""Fit an importance-weighted Student-t mixture to exploratory nested draws."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logit, logsumexp, softmax


def fit(points, weights, count, seed):
    rng = np.random.default_rng(seed)
    draw = points[rng.choice(len(points), p=weights, size=8000)]
    centers, labels = kmeans2(draw, count, minit="++", iter=40, seed=rng, missing="raise")
    covariance = np.stack([
        .85 * np.cov(draw[labels == i].T) + .15 * np.eye(10) for i in range(count)
    ])
    proportions = np.bincount(labels, minlength=count) / len(draw)
    objective = []
    df = 12
    for _ in range(60):
        scores, scales = [], []
        for center, cov, fraction in zip(centers, covariance, proportions, strict=True):
            diff = points - center
            sq = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff, optimize=True)
            scores.append(np.log(fraction) - np.linalg.slogdet(cov)[1] / 2
                          - (df + 10) / 2 * np.log1p(sq / df))
            scales.append((df + 10) / (df + sq))
        joint = np.array(scores)
        total = logsumexp(joint, axis=0)
        objective.append(float(weights @ total))
        responsibilities = weights * np.exp(joint - total)
        proportions = responsibilities.sum(axis=1)
        leverage = responsibilities * np.array(scales)
        centers = (leverage @ points) / leverage.sum(axis=1, keepdims=True)
        for i in range(count):
            diff = points - centers[i]
            covariance[i] = (diff.T * leverage[i]) @ diff / proportions[i] + .002 * np.eye(10)
    return centers, covariance, proportions / proportions.sum(), objective


def main():
    src, base, out, count, seed, variant = sys.argv[1:]
    count, seed = int(count), int(seed)
    with np.load(src, allow_pickle=False) as data:
        points, weights = logit(data["samples"]), softmax(data["logwt"])
        receipt = data["receipt_sha256"].item()
    if not np.isfinite(points).all() or not np.isfinite(weights).all():
        raise ValueError("Nonfinite exploratory inputs")
    proposal = json.loads(Path(base).read_text())
    if receipt != proposal["target_receipt_sha256"]:
        raise ValueError("Proposal and exploratory draws have different receipts")
    center = weights @ points
    rotated = points - center
    root = np.linalg.cholesky((rotated.T * weights) @ rotated)
    standardized = np.linalg.solve(root, rotated.T).T
    means, covs, proportions, objectives = fit(standardized, weights, count, seed)
    components = [dict(center=(center + root @ mean).tolist(),
                       shape=(root @ covariance @ root.T).tolist(), df=12)
                  for mean, covariance in zip(means, covs, strict=True)]
    old = proposal["tail_mixture"]
    proposal["tail_mixture"] = dict(version=1,
        weights=np.r_[.90 * proportions, .10 * np.asarray(old["weights"])].tolist(),
        components=components + old["components"])
    if variant not in {"conditional", "random-walk"}:
        raise ValueError("Unknown local proposal variant")
    axes = [6, 7, 8, 9] if variant == "conditional" else list(range(10))
    if variant == "conditional":
        proposal["conditional_axes"] = axes
    proposal["local_kernel"] = dict(version=1, axes=axes, probability=.35 if variant == "conditional" else .22,
        covariance=(.14 * (root @ root.T)[np.ix_(axes, axes)]).tolist())
    with open(src, "rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    proposal["weighted_em_development"] = dict(source_sha256=digest, seed=seed, components=count,
        scope="Exploratory nested draws used only to fit a frozen independence proposal",
        objective=objectives, variant=variant)
    with Path(out).open("x") as stream:
        stream.write(json.dumps(proposal, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
