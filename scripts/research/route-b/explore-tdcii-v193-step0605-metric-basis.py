#!/usr/bin/env python3
"""Exploratory post-screen repair of the anchor metric for frozen far axes."""

import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular, svd

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening
from sgwb_diffusion.likelihoods.tdcii_frequency_tree import FrequencyGaussianTree, NonPositiveCoupling


MAIN = Path(__file__).with_name("compare-tdcii-v193-step0605-projected.py")
REGISTERED = Path("configs/research/route-b/v193-step0605/protocol.json")
HISTORY = Path("results/research/route-b/p66-tdcii-lc54/known-answer.npz")
CACHE = Path("/private/tmp/step0604/physical")


def metric_basis(cov, bins, features, width, near, rank, helpers):
    """Fixed far anchor whitening and its dual maps into candidate coordinates."""
    edge = near*features
    basis = {}
    for key in helpers["topology"](0,bins,width):
        begin,middle,end = (k*features for k in key)
        left = slice(begin,middle-edge)
        right = slice(middle+edge,end)
        a = cholesky(cov[left,left],lower=True,check_finite=False)
        b = cholesky(cov[right,right],lower=True,check_finite=False)
        cross = cov[left,right]
        whitened = solve_triangular(a,cross,lower=True,check_finite=False)
        whitened = solve_triangular(b,whitened.T,lower=True,check_finite=False).T
        u,s,vt = svd(whitened,full_matrices=False,check_finite=False)
        keep = min(rank,len(s))
        u,v = u[:,:keep],vt[:keep].T
        basis[key] = (a@u,b@v,
                      solve_triangular(a,u,lower=True,trans="T",check_finite=False),
                      solve_triangular(b,v,lower=True,trans="T",check_finite=False))
    return basis


def make_cross(basis, near):
    def build(matrix, positions, left, right):
        u,v,du,dv = basis[positions]
        m,n = matrix.shape
        k = near
        p = u.shape[1]
        f,g = np.zeros((m,p+2*k)), np.zeros((n,p+2*k))
        edge = np.arange(k)
        f[m-k+edge,edge] = 1
        g[:,:k] = matrix[-k:,:].T
        f[:-k,k:2*k] = matrix[:-k,:k]
        g[edge,k+edge] = 1
        f[:-k,2*k:] = u
        g[k:,2*k:] = v
        core = du.T@(matrix[:-k,k:]@dv)
        q,r = qr(left.white(f),mode="economic",check_finite=False)
        z,s = qr(right.white(g),mode="economic",check_finite=False)
        representation = r[:,:2*k]@s[:,:2*k].T
        representation += (r[:,2*k:]@core)@s[:,2*k:].T
        u,d,vt = svd(representation,full_matrices=False,check_finite=False)
        return q@u,d,z@vt.T
    return build


def evaluate(config, physical, output):
    cfg=json.loads(config.read_text())
    h=runpy.run_path(str(MAIN))
    layout=cfg["layout"]
    low,high=layout["full_fft_bin_inclusive"]
    bins=np.arange(low,high+1)
    w=FixedWindowPrewhitening.from_window(layout["fft_samples"],[bins]*layout["days"])
    dim=layout["full_real_dimension"]
    features=cfg["tree"]["coordinates_per_bin"]
    width=cfg["tree"]["leaf_max_bins"]
    rank=cfg["fixed_basis_comparator"]["cap_rank"]
    index=np.arange(dim).reshape(layout["days"],len(bins),6).transpose(1,0,2).ravel()
    records=[]
    expected={x["file"]:x["sha256"] for x in h["read"](Path(cfg["physical_cache_manifest"]))["matrices"]}
    with np.load(HISTORY,allow_pickle=False) as f:
        y=w.forward(f["G_observations"])[:,index].T
    with np.load(cfg["reference_archive"],allow_pickle=False) as f:
        exact=f["full_stable_reference"]
    scale_assemble=h["equilibrate_day_order"]
    anchor=physical/"anchor.npy"
    if h["sha"](anchor)!=expected["anchor.npy"]:
        raise ValueError("Wrong independent design anchor")
    began=perf_counter()
    _,a=scale_assemble(np.load(anchor,mmap_mode="r",allow_pickle=False),w,index)
    basis=metric_basis(a,len(bins),features,width,2,rank,h)
    print(f"metric alternate basis prepared in {perf_counter()-began:.2f}s",flush=True)
    del a
    builder=make_cross(basis,near=2*features)
    residuals=[]
    for node in (0,19,20,25):
        began=perf_counter()
        filename=f"cov-{node}.npy"
        p=physical/filename
        if h["sha"](p)!=expected[filename]:
            raise ValueError("Unverified physical evaluation covariance")
        s,m=scale_assemble(np.load(p,mmap_mode="r",allow_pickle=False),w,index)
        report=dict(node=node)
        jac=w.logabsdet+(dim//3)*np.log(6.)-np.log(s).sum()
        try:
            tree=FrequencyGaussianTree.factor(m,coordinates_per_bin=features,leaf_width=width,
                                              cross_builder=builder,audit_residual=True)
            error=tree.logpdf(y/s[:,None],jac)-exact[node]
            report.update(eta=float(tree.relative_covariance_error_bound),
                          max_absolute_nat=float(np.abs(error).max()),
                          exact_density_law_accepted=False,passed_contractive=True)
            residuals.append(error)
        except (NonPositiveCoupling,np.linalg.LinAlgError) as exc:
            report.update(error=str(exc),passed_contractive=False)
        report["elapsed_s"]=perf_counter()-began
        records.append(report)
        print(report,flush=True)
    output.write_text(json.dumps(dict(
        exploratory_after_primary_screen=True,
        same_independent_anchor=True,used_for_formal_admission=False,
        near_bins_each_side=2,frozen_far_rank=rank,
        exploratory_panel_prespecified_in_script=[0,19,20,25],
        candidates=records,
        max_subset_pair_error_nat=float(np.ptp(residuals,axis=0).max()) if len(residuals)==4 else None,
        shared_target_ndim=dim,
    ),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--protocol",type=Path,default=REGISTERED)
    parser.add_argument("--physical",type=Path,default=CACHE)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    evaluate(a.protocol,a.physical,a.out)
