#!/usr/bin/env python3
"""Build target-specific Student-t components from conditional Laplace fits."""
import argparse
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, softmax

S = runpy.run_path(str(Path(__file__).with_name("sample-tdcii-p66.py")))
M, P = S["M"], S["P"]
read, write = M["read"], S["write"]


def fit(args):
    receipt = read(args.receipt)
    ident = receipt["contract"]["run"]
    expected = read(args.admission)["receipt_sha256"][f"{ident['cell']}-{ident['method']}"]
    posterior = P["load_posterior"](args.receipt, args.observation, expected_sha256=expected)
    _, plan, _, _ = P["registry"]()
    low, high = np.asarray(plan["prior"]["bounds_code"]).T
    if ident["method"] in ("A-original", "A-matched"):
        density = lambda points: np.array([posterior(point) for point in points])
    else:
        # Fixed mesh is only a proposal-fitting surrogate. MH uses the admitted adaptive likelihood.
        _, _, _, _, target = P["bind"](args.observation, ident["id"], ident["cell"], ident["method"],
                                       receipt["contract"]["generation_sha256"])
        from scipy.special import expit
        flow = M["FlowBatch"](target, 24).compile()
        def density(points):
            points = np.asarray(points)
            theta = low + (high-low)*expit(points)
            return np.asarray(flow(theta)) + np.log(high-low).sum() - (
                np.logaddexp(0, points) + np.logaddexp(0,-points)).sum(axis=-1)

    delta = 0.012
    eye = np.eye(10)
    x = np.zeros(10)
    components, volumes, summary = [], [], []
    frequencies = [-2.995, -2.98, -2.95, -2.90, -2.80, -2.65, -2.50, -2.30, -2.05, -1.65, -1.15, -0.75, -0.53]
    tail_logits = logit((np.array(frequencies)-low[9])/(high[9]-low[9]))
    edges = np.r_[tail_logits[0]-1., (tail_logits[:-1]+tail_logits[1:])/2, tail_logits[-1]+1.]
    for grid, width in zip(tail_logits, np.diff(edges), strict=True):
        x[9] = grid
        def search(free):
            z = np.r_[free, grid]
            eps = 1e-4
            v = density(np.concatenate((z[None], z+eps*eye[:9], z-eps*eye[:9])))
            return -v[0], (v[10:]-v[1:10])/(2*eps)
        result = minimize(search, x[:9], jac=True, method="L-BFGS-B",
                          bounds=[(-10,10)]*9, options={"maxiter":100,"ftol":1e-12})
        x = np.r_[result.x,grid]
        i,j = np.triu_indices(10,1)
        a,b = delta*eye[i],delta*eye[j]
        v = density(np.concatenate((x[None],x+delta*eye,x-delta*eye,x+a+b,x+a-b,x-a+b,x-a-b)))
        n = len(i)
        h = np.diag(-(v[1:11]+v[11:21]-2*v[0])/delta**2)
        h[i,j] = h[j,i] = -(v[21:21+n]-v[21+n:21+2*n]-v[21+2*n:21+3*n]+v[21+3*n:])/(4*delta**2)
        e,u = np.linalg.eigh(h[:9,:9])
        inverse = (u/np.maximum(e,.06))@u.T
        slope = np.r_[-inverse@h[:9,9],1.]
        shape = np.pad(inverse,((0,1),(0,1))) + (.55*width)**2*np.outer(slope,slope)
        volume = v[0]+.5*np.linalg.slogdet(inverse)[1]+np.log(width)
        volumes.append(float(volume))
        components.append(dict(center=x.tolist(), shape=shape.tolist(),df=9))
        summary.append(dict(logit_fp=float(grid), optimizer_success=bool(result.success),
                            max_gradient=float(np.max(abs(result.jac))), log_volume=float(volume)))
        print(ident["cell"],ident["method"], summary[-1], flush=True)
    weights = .85*softmax(volumes) + .15/len(components)
    winner = int(np.argmax(volumes))
    shape = np.array(components[winner]["shape"])
    write(args.output, dict(target_receipt_sha256=expected, center=components[winner]["center"],
                            covariance=shape.tolist(), diagnostics=summary,
                            tail_mixture=dict(version=1, weights=weights.tolist(), components=components),
                            local_kernel=dict(version=1, probability=.65, axes=[8,9],
                                              covariance=(.85**2*shape[8:,8:]).tolist())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("observation","receipt","admission","output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    fit(cli.parse_args())
