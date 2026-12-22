"""Projected moments, folded tails and paired center summaries for item 02.6."""

import csv

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def gaussian_mixture_tails(mean, sd, prob, root_limit):
    """Evaluate folded quantiles and survival for a finite normal mixture."""
    if not (np.isfinite(mean).all() and np.all(sd > 0) and np.all(prob >= 0)):
        raise ValueError("Invalid projected mixture")
    np.testing.assert_allclose(prob.sum(), 1., atol=1e-12, rtol=0)

    def sf(x):
        return float(prob @ (ndtr((mean-x)/sd)+ndtr((-mean-x)/sd)))

    q = [brentq(lambda x: sf(x)-level, 0., 12., xtol=1e-13) for level in (.05, .01)]
    if max(abs(sf(x)-level) for x, level in zip(q,(.05,.01),strict=True)) > root_limit:
        raise ValueError("Folded quantile inversion did not meet tolerance")
    return np.array([*q, sf(3.)])


def rank_eight_tails(axes, strengths, directions, lam, root_limit):
    """Enumerate the independent signs of the rotated rank-eight product."""
    delta = (strengths/(2*lam))**.25
    rank = len(delta)
    signs = 2*((np.arange(2**rank)[:,None] >> np.arange(rank)) & 1)-1
    results = []
    for projection in directions @ axes:
        scaled = delta*projection
        mu = np.r_[0., signs @ scaled]
        sd = np.r_[1., np.full(len(signs), np.sqrt(1 - np.dot(scaled,scaled)))]
        prob = np.r_[1-lam, np.full(len(signs),lam/len(signs))]
        results.append(gaussian_mixture_tails(mu,sd,prob,root_limit))
    return np.array(results)


def explicit_tails(weights, projections, H, lam, root_limit):
    """Project the full or retained-source E. Antipodes have equal folded survival."""
    if H == 0:
        output = gaussian_mixture_tails(np.array([0.]),np.array([1.]),np.array([1.]),root_limit)
        return np.broadcast_to(output,(projections.shape[1],3)).copy()
    prob = np.r_[1-lam, lam*weights/H]
    delta = (H/(2*lam))**.25
    rows = []
    for projection in projections.T:
        mu = np.r_[0., delta*projection]
        sd = np.sqrt(1-mu**2)
        rows.append(gaussian_mixture_tails(mu,sd,prob,root_limit))
    return np.array(rows)


def empirical_tails(a,b,gaussian_cov,tail_truth,seed,n):
    """Archive phase draws projected onto the common eight tail directions."""
    g = np.random.default_rng([*seed,1]).normal(size=(n,len(gaussian_cov)))
    draws = g @ np.linalg.cholesky((gaussian_cov+gaussian_cov.T)/2).T
    rng = np.random.default_rng([*seed,2])
    for i in range(0,len(a),2048):
        aj,bj = a[i:i+2048],b[i:i+2048]
        phi = rng.uniform(0.,2*np.pi,(len(aj),n))
        draws += np.cos(phi).T @ aj + np.sin(phi).T @ bj
    thresholds = np.column_stack((tail_truth[:,:2],np.full(len(tail_truth),3.)))
    counts = (np.abs(draws)[:,:,None] > thresholds).sum(axis=0)
    expected = n*np.column_stack((np.full(len(tail_truth),.05),
                                  np.full(len(tail_truth),.01),tail_truth[:,2]))
    return draws, counts, expected


def summary_metrics(panel):
    """Return (name, model index, centerwise loss) triples in a reproducible order.

    Squared moment/tensor errors and absolute tail errors are compared within
    each held-out center before resampling. Own axes use each method's basis.
    """
    n, m = panel["k4"].shape[:2]
    diff_K = panel["K"]-panel["physical_K"][:,None]
    d = np.arange(60)
    i,j = np.triu_indices(60,1)
    d4 = (panel["k4"]-panel["physical_k4"][:,None])**2
    d6 = (panel["k6"]-panel["physical_k6"][:,None])**2
    rows = []
    for k in range(m):
        comparison = [
            ("diag_k4_mse", (diff_K[:,k,d,d]**2).mean(axis=1), (diff_K[:,0,d,d]**2).mean(axis=1)),
            ("mixed_k4_mse", (diff_K[:,k,i,j]**2).mean(axis=1), (diff_K[:,0,i,j]**2).mean(axis=1)),
            ("unseen_k4_mse", d4[:,k,76:].mean(axis=1), d4[:,0,76:].mean(axis=1)),
            ("unseen_k6_mse", d6[:,k,76:].mean(axis=1), d6[:,0,76:].mean(axis=1)),
            ("tensor_error_sq", panel["tensor_error_sq"][:,k], panel["tensor_error_sq"][:,0]),
        ]
        if k >= 3:
            axes = panel["own_indices"][k-3]
            for order, err in ((4,d4),(6,d6)):
                comparison.append((f"own_k{order}_mse", err[:,k,axes].mean(axis=1),
                                   err[:,0,axes].mean(axis=1)))
        for p, name in enumerate(("absolute_q95","absolute_q99","abs_gt_3")):
            dif = np.abs(panel["tails"][:,:,:,p]-panel["physical_tail"][:,None,:,p]).mean(axis=2)
            comparison.append((name+"_mae",dif[:,k],dif[:,0]))
        rows.extend((name,k,loss,base) for name,loss,base in comparison)
    return rows


def report(path, panel, cfg):
    rng = np.random.default_rng(cfg["design"]["streams"]["intervals"])
    n = len(panel["centers"])
    resample = rng.integers(0,n,(cfg["statistics"]["bootstrap_centers"],n))
    with path.open("w",newline="") as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(["model","metric","n_centers","mean_error","error_lo95","error_hi95",
                         "mean_excess_vs_D","excess_lo95","excess_hi95","better","worse","rmse_ratio_vs_D"])
        for name,k,loss,base in summary_metrics(panel):
            deltas = loss-base
            conf = [.025,.975]
            ratio = np.sqrt(loss.mean()/base.mean()) if name.endswith(("_mse","_sq")) else ""
            writer.writerow([panel["models"][k],name,n,loss.mean(),
                             *np.quantile(loss[resample].mean(axis=1),conf),
                             deltas.mean(),*np.quantile(deltas[resample].mean(axis=1),conf),
                             int((deltas<0).sum()),int((deltas>0).sum()),ratio])
