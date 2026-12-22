"""Extend the complete and fixed 1% explicit fourth/sixth evidence within 02.8."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_budget_data import PARENT, archive, library, read, registration, require, save, sha


def standardized_moments(transform, amplitudes, directions, blocks, retain_slice):
    """Compute phase contractions without materializing a source×direction bank.

    For whitened displacement r, s=||r||² and m=r·w, displacement
    contributions are -m**4/4 to kappa4 and 16*lambda*delta**6/H
    times m**6/(4*s) to kappa6. The four stored phase vectors merge
    antipodal pairs. Both expressions apply to the same total covariance.
    """
    pull = transform @ directions.T
    second = np.zeros((transform.shape[1], transform.shape[1])) if retain_slice else None
    fourth, weighted_sixth = np.zeros((2,len(directions)))
    masses = []
    for block in blocks:
        v = amplitudes[block.band] * block.vectors
        tr = transform[block.columns]
        s = np.einsum("ij,ij->i", v @ (tr@tr.T), v)
        require(np.all(s > 0), "Nonpositive phase vector norm")
        proj_sq = (v @ pull[block.columns])**2
        proj_fourth = proj_sq*proj_sq
        fourth -= proj_fourth.sum(axis=0)/4
        weighted_sixth += np.einsum("i,ij,ij->j",1/s,proj_fourth,proj_sq)/4
        masses.append(float(np.dot(s,s)/4))
        if retain_slice:
            u = (v@tr)**2
            second -= u.T@u/4
    return np.sum(masses), fourth, weighted_sixth, second


def evaluate_explicit(root, cfg):
    """Rebuild complete E and E1 moments for every registered feature row."""
    start = perf_counter()
    p = archive(root/"physical.npz")
    old = archive(PARENT/"panel.npz")
    ident = read(root/"physical-receipt.json")
    require(sha(root/"physical.npz")==ident["panel_sha256"], "Frozen development panel identity")
    labels = ("E","E1_diagnostic")
    _, _, ids, kernel, basis, _, banks, _, source = library(cfg,p["scale"],old["anchor_selection"])
    require(np.array_equal(ids,p["source_ids"]) and np.array_equal(ids,old["source_ids"]),
            "Explicit source order mismatch")
    bank_seconds=perf_counter()-start
    n, d = p["physical_K"].shape[:2]
    directions = p["white_directions"]
    count = len(directions)
    K=np.empty((n,2,d,d))
    k4=np.empty((n,2,count))
    k6=np.empty_like(k4)
    mass=np.empty((n,2))
    spec=cfg["experiments"]["physical"]
    l, cap=spec["lambda_value"],spec["delta_cap"]
    prev=len(old["theta"])
    sentinels=(8,23,90)
    previous_directions=len(old["white_directions"])
    np.testing.assert_array_equal(directions[:previous_directions], old["white_directions"])
    for i, point in enumerate(p["theta"]):
        C,a,*_=kernel.evaluate(point)
        W=solve_triangular(np.linalg.cholesky(C).T,basis,lower=False)
        for j, source_bank in enumerate(banks[1:]):
            solve_new=i<prev and j==0 and i not in sentinels
            picked=directions[previous_directions:] if solve_new else directions
            h,phase_fourth,phase_sixth,retained_slice=standardized_moments(W,a,picked,source_bank, j==1)
            mass[i,j]=h
            require(h>0 and (h/(2*l))**.25<cap, "Explicit shape outside displacement cap")
            six=16*l*(h/(2*l))**1.5*phase_sixth/h
            if solve_new:
                k4[i,j]=np.r_[old["k4"][i,1], phase_fourth]
                k6[i,j]=np.r_[old["k6"][i,1], six]
            else:
                k4[i,j]=phase_fourth
                k6[i,j]=six
            K[i,j] = p["physical_K"][i] if j==0 else retained_slice
        if (i+1)%32==0 or i+1==n:
            print(f"Explicit moments {i+1}/{n} at {perf_counter()-start:.1f} s",flush=True)
    delta=(mass/(2*l))**.25
    shape_difference=float(np.max(np.abs(delta-p["reference_delta"][:,1:])))
    projection_difference=float(np.max(np.abs(k4[:,0]-p["physical_k4"][:,:count])))
    six_difference=float(np.max(np.abs(k6[:prev,:,:previous_directions]-old["k6"][:prev,1:])))
    known_compressed=float(np.max(np.abs(k4[:prev,1,:previous_directions]-old["k4"][:prev,2])))
    require(max(shape_difference,projection_difference,six_difference,known_compressed) <= 1.e-10,
            "Explicit moments failed the existing projection and archive bound")
    tensor_excess=np.column_stack((-p["tensor_norm_sq"],p["E1_tensor_excess"]))
    dst=root/"explicit.npz"
    np.savez_compressed(dst,K=K,k4=k4,k6=k6,mass=mass,delta=delta,tensor_excess=tensor_excess,
                        explicit_models=np.array(labels),projection_directions=directions)
    receipt=dict(
        sha256=sha(dst), code_sha256=sha(Path(__file__)), physical_panel_sha256=sha(root/"physical.npz"),
        reused_development_rows=prev, broad_development_rows=n-prev, full_E_archive_check_rows=list(sentinels),
        directions=count, source_count=len(ids), absolute_cap=cap,
        maximum_delta=delta.max(axis=0).tolist(), source_sum=source[0], band_gram=source[1],
        source_precompute_seconds=bank_seconds, seconds=perf_counter()-start,
        delta_against_frozen_density_abs=shape_difference,
        E_fourth_against_physical_abs=projection_difference,
        archived_sixth_abs=six_difference, archived_E1_fourth_abs=known_compressed,
        direct_phase_coverage="Full new broad rows and all E1 rows. The first 100 E directions of 110 known 02.7 centers reuse the independently validated archive.",
        reserved_streams_opened=False,
    )
    save(root/"explicit-receipt.json",receipt)
    return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    args=parser.parse_args()
    plan,_=registration()
    print(evaluate_explicit(args.evidence,plan))
