#!/usr/bin/env python3
"""Exercise exact and truncated frequency trees on the registered Gaussian target."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular

from sgwb_diffusion.likelihoods.tdcii_fixed_prewhitening import FixedWindowPrewhitening
from sgwb_diffusion.likelihoods.tdcii_frequency_tree import FrequencyGaussianTree, NonPositiveCoupling


PROTOCOL = Path("configs/research/route-b/v193-step0605/protocol.json")
RESULTS = Path("results/research/route-b")
HISTORICAL = RESULTS/"p66-tdcii-lc54/known-answer.npz"
DEVELOPMENT = RESULTS/"v193-step0604/density-conservation.npz"


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def fingerprint(a):
    return sha256(np.ascontiguousarray(a,dtype="<f8")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def relative(actual, expected):
    length = np.linalg.norm(expected,axis=0)
    err = np.linalg.norm(actual-expected,axis=0)
    return float(np.max(err/np.maximum(length,np.finfo(float).tiny)))


def normalized_adjoint(x, tx, y, tty):
    denom = np.linalg.norm(tx)*np.linalg.norm(y)+np.linalg.norm(x)*np.linalg.norm(tty)
    return float(abs(np.vdot(tx,y)-np.vdot(x,tty))/denom)


def geometry(cfg, observe):
    grid = cfg["layout"]
    bins = np.arange(grid["full_fft_bin_inclusive"][0],grid["full_fft_bin_inclusive"][1]+1)
    days = grid["days"]
    count = grid["full_real_dimension"]
    tree = cfg["tree"]
    check(count == observe.shape[-1] == len(bins)*days*6 and tree["coordinates_per_bin"]==days*6,
          "Registered frequency, day, and packed chart changed")
    permutation = np.arange(count).reshape(days,len(bins),6).transpose(1,0,2).ravel()
    inv = np.argsort(permutation)
    transform = FixedWindowPrewhitening.from_window(grid["fft_samples"],[bins]*days)
    with np.load(cfg["window_archive"],allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["bins"],bins)
        check(ref["fingerprint"].item() == transform.fingerprint,"06.0.4 Hann implementation changed")
        check(ref["fft_samples"].item() == grid["fft_samples"],"FFT length changed")
    return transform, permutation, inv


def window_covariance(transform, raw, permutation):
    c = transform.covariance(raw)[np.ix_(permutation,permutation)]
    symmetry = float(np.linalg.norm(c-c.T)/np.linalg.norm(c))
    c = (c+c.T)*.5
    return c,symmetry


def balance(c):
    diagonal = c.diagonal()
    check(np.isfinite(c).all() and np.all(diagonal>0),"Invalid window covariance diagonal")
    scales = np.sqrt(diagonal)
    return c/scales[:,None]/scales, scales


def exact_parts(c, rhs, logdet_scale, jacobian):
    R = cholesky(c,lower=True,check_finite=False)
    w = solve_triangular(R,rhs,lower=True,check_finite=False)
    csolve = solve_triangular(R,w,lower=True,trans="T",check_finite=False)
    q = np.sum(w*w,axis=0)
    logdet = float(logdet_scale+2*np.log(R.diagonal()).sum())
    score = -.5*(len(c)*np.log(2*np.pi)+logdet+q)+jacobian
    return score,q,logdet,csolve


def build_tree(matrix, config, rank):
    return FrequencyGaussianTree.factor(
        matrix,coordinates_per_bin=config["coordinates_per_bin"],leaf_width=config["leaf_max_bins"],rank=rank)


def white_change(center, matrix):
    left = center.whiten(matrix)
    both = center.whiten(left.T).T
    return (both+both.T)*.5


def stable_full_relative(c0, scales0, window, perm, other, base_raw, y0):
    """Center ratio formed from C(theta)-C(theta0) before coordinate transforms."""
    change = window.covariance(other-base_raw)[np.ix_(perm,perm)]
    by_center = white_change(c0,change/scales0[:,None]/scales0)
    moved = by_center @ y0
    by_center.flat[::len(by_center)+1] += 1.
    lower = cholesky(by_center,lower=True,check_finite=False)
    return -np.log(lower.diagonal()).sum()+.5*np.sum(moved*cho_solve((lower,True),y0),axis=0)


def test_tree(model, matrix, rhs, exact_solution, probes, logscale, y, jacobian):
    before = perf_counter()
    white = model.whiten(rhs)
    whiten_seconds = perf_counter()-before
    before = perf_counter()
    solve = model.solve(rhs)
    solve_seconds = perf_counter()-before
    before = perf_counter()
    represented = model.matvec(solve)
    action_seconds = perf_counter()-before
    q = np.sum(white*white,axis=0)
    logdet = logscale+model.logdet
    absolute = -.5*(len(rhs)*np.log(2*np.pi)+logdet+q)+jacobian
    dual_rhs = model.whiten_adjoint(probes)
    true_covwhite = model.whiten(matrix @ dual_rhs)
    represented_covwhite = model.whiten(model.matvec(dual_rhs))
    r = {
        "quadratic":q,"logdet":float(logdet),"absolute":absolute,
        "solve_relative_residual":relative(represented,rhs),
        "true_solve_relative_residual":relative(matrix@solve,rhs),
        "solution_vs_dense_relative":relative(solve,exact_solution),
        "roundtrip_relative":relative(model.unwhiten(white),rhs),
        "true_white_congruence_relative":relative(true_covwhite,probes),
        "white_congruence_relative":relative(represented_covwhite,probes),
        "whitening_adjoint_relative":normalized_adjoint(rhs[:,0],white[:,0],probes[:,0],dual_rhs[:,0]),
        "inverse_action_agreement_relative":relative(model.matvec(rhs[:,:2]),matrix@rhs[:,:2]),
        "eta_bound":float(model.relative_covariance_error_bound),
        "whiten_s":whiten_seconds,"solve_s":solve_seconds,"matvec_s":action_seconds,
    }
    # Evaluate the public density using the same represented matrix and measure.
    np.testing.assert_allclose(model.logpdf(rhs,log_jacobian=jacobian-.5*logscale),absolute,rtol=0,atol=5e-10)
    if y is not None:
        dev_rhs = y
        w = model.whiten(dev_rhs)
        r["development_gp_absolute"] = -.5*(len(rhs)*np.log(2*np.pi)+logdet+np.sum(w*w,axis=0))+jacobian
    return r


def inputs(protocol, physical):
    cfg = read(protocol)
    for name, expected in cfg["pinned_sha256"].items():
        check(digest(name) == expected,"Frozen input changed: "+name)
    parent = read(Path(cfg["parent_decision"]))
    check(parent["passed"] and parent["eligible_for_06_0_5"]
          and cfg["legacy_sampling"] == parent["legacy_sampling"],"Missing 06.0.4 admission")
    bindings = read(cfg["physical_cache_manifest"])
    with (np.load(HISTORICAL,allow_pickle=False) as f, np.load(cfg["reference_archive"],allow_pickle=False) as raw,
          np.load(DEVELOPMENT,allow_pickle=False) as gp):
        observations = f["G_observations"]
        theta = f["theta"]
        near = f["near"]
        pair_indices = raw["pair_indices"]
        stable = raw["full_stable_reference"]
        detached = gp["new_gp_paired_observations"]
    group = cfg["full_matrix"]
    check(theta.shape == (len(group["parameter_nodes"]),10)
          and observations.shape[0] == group["historical_G_observations"],"Truncated historic denominator")
    paths = [physical/f"cov-{i}.npy" for i in group["parameter_nodes"]]
    for node, (path, registered) in enumerate(zip(paths,bindings["matrices"][1:],strict=True)):
        check(digest(path) == registered["sha256"],f"Unverified dense matrix {path}")
        np.testing.assert_array_equal(theta[node],registered["theta"])
    return cfg, paths, observations, detached, theta, near, pair_indices, stable


def run(protocol, physical, output, rank, full_receipt=None):
    started = perf_counter()
    cfg, paths, obs, development, theta, near, pairs, historical = inputs(protocol,physical)
    if rank is not None:
        check(full_receipt is not None,"Verify full rank before truncation")
        report = read(full_receipt)
        check(report["exact_solver_algebra_passed"] and report["rank"] is None
              and report["protocol_sha256"] == digest(protocol),"Missing the exact recursion receipt")
    win, perm, inv = geometry(cfg,obs)
    wx = win.forward(obs)[:,perm]
    dev = win.forward(development)[:,perm]
    # Stable XYZ packing already includes an integer U on each real 3-vector.
    xyz_jac = (len(perm)//3)*np.log(6.)
    jacobian = win.logabsdet + xyz_jac
    rng = cfg["development_randomness"]
    random = np.random.default_rng(np.random.SeedSequence([rng["root"],rng["roles"]["operator_probes"]]))
    probes = random.standard_normal((len(perm),cfg["full_matrix"]["action_and_whitening_probes"]))
    gp_nodes = cfg["full_matrix"]["development_G_P_control_nodes"]
    rows = []
    reports = []
    center_density = center_raw = center_tree = center_scales = center_whitened = None
    for i, path in enumerate(paths):
        row_start = perf_counter()
        raw = np.load(path,mmap_mode="r",allow_pickle=False)
        c, symmetry = window_covariance(win,raw,perm)
        equilibrated, scale = balance(c)
        del c
        b = wx.T/scale[:,None]
        quotient = float(2*np.log(scale).sum())
        truth_density, truth_quadratic, truth_logdet, reference_solve = exact_parts(equilibrated,b,quotient,jacobian)
        entry = dict(node=i,physical_covariance_sha256=digest(path),window_symmetric_relative=symmetry)
        try:
            begin = perf_counter()
            tree = build_tree(equilibrated,cfg["tree"],rank)
            entry.update(factor_s=perf_counter()-begin, storage_bytes=tree.storage_bytes, tree_nodes=tree.nodes)
            metrics = test_tree(tree,equilibrated,b,reference_solve,probes,quotient,
                                dev.T/scale[:,None] if i in gp_nodes else None,jacobian)
            if rank is None:
                if i==0:
                    center_tree, center_scales, center_raw = tree,scale,raw
                    center_density = metrics["absolute"]
                    center_whitened = tree.whiten(b)
                metrics["centered"] = (stable_full_relative(center_tree,center_scales,win,perm,raw,
                                                            center_raw,center_whitened) if i
                                       else np.zeros(len(obs)))
            metrics.update(exact_absolute=truth_density,exact_quadratic=truth_quadratic,exact_logdet=truth_logdet)
            rows.append(metrics)
            entry["completed"] = True
            print(f"{rank} node {i:02d}: {max(abs(metrics['absolute']-truth_density)):.6g} nat, "
                  f"eta {metrics['eta_bound']:.4g}, {perf_counter()-row_start:.1f}s",flush=True)
        except (NonPositiveCoupling,np.linalg.LinAlgError) as exc:
            if rank is None:
                raise
            rows.append({})
            entry.update(completed=False,error=str(exc),
                         failure_positions=getattr(exc,"frequency_positions",None),
                         failure_rho=getattr(exc,"rho",None))
        reports.append(entry)
    data = {
        "theta":theta,"near":near,"pair_indices":pairs,"observations_sha256":fingerprint(obs),
        "window_logabsdet":win.logabsdet,"xyz_logabsdet":xyz_jac,"permutation":perm,"inverse_permutation":inv,
        "development_nodes":gp_nodes,"development_observations_sha256":fingerprint(development),
    }
    mode = "full" if rank is None else f"rank{rank}"
    fields = {k for row in rows for k in row if k!="development_gp_absolute"}
    check(bool(fields),"No completed covariance factorizations")
    for name in fields:
        example = next(row[name] for row in rows if name in row)
        default = np.full_like(np.asarray(example,dtype=float),np.nan)
        data[f"{mode}_{name}"] = np.stack([row.get(name,default) for row in rows])
    data[f"{mode}_development_gp_absolute"] = np.stack([
        rows[i].get("development_gp_absolute",np.full(2,np.nan)) for i in gp_nodes])
    gate = cfg["error_budget"]
    good = None
    if rank is None:
        data["full_center_absolute"] = center_density
        exact_keys = ("solve_relative_residual","roundtrip_relative","white_congruence_relative",
                      "whitening_adjoint_relative","true_solve_relative_residual","true_white_congruence_relative",
                      "solution_vs_dense_relative","inverse_action_agreement_relative")
        maxima = {name:float(np.max(data["full_"+name])) for name in exact_keys}
        log_offset = center_density + data["full_centered"]
        direct_gap = float(np.max(np.abs(data["full_absolute"]-data["full_exact_absolute"])))
        path_gap = float(np.max(np.abs(log_offset-data["full_absolute"])))
        archived_gap = float(np.max(np.abs(log_offset-historical)))
        good = (max(maxima.values()) <= gate["algebra_relative_max"]
                and max(direct_gap,path_gap,archived_gap) <= gate["full_direct_reference_absolute_nat_max"]
                and not np.any(data["full_eta_bound"]))
    else:
        maxima, direct_gap, path_gap, archived_gap = {},None,None,None
    output.mkdir(parents=True,exist_ok=False)
    artifact = output/"tree-results.npz"
    np.savez_compressed(artifact,**data)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    report = dict(
        rank=rank,protocol_sha256=digest(protocol),runner_sha256=digest(__file__), arrays_sha256=digest(artifact),
        exact_solver_algebra_passed=good, algebra_maxima=maxima,direct_exact_difference_nat_max=direct_gap,
        stable_vs_direct_difference_nat_max=path_gap,strict_archive_absolute_difference_nat_max=archived_gap,
        window_fingerprint=win.fingerprint,completed_num_points=sum(row["completed"] for row in reports),
        runs=reports,no_jitter=True,independent_physical_confirmation_opened=False,legacy_sampling=cfg["legacy_sampling"],
        wall_s=perf_counter()-started,peak_rss_bytes=rss,
    )
    (output/"tree-run.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if rank is None and not good:
        raise ValueError("Full-rank algebra exceeds its acceptance threshold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--physical",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rank",type=int,choices=(24,48,96))
    parser.add_argument("--full-receipt",type=Path)
    args = parser.parse_args()
    run(args.protocol,args.physical,args.out,args.rank,args.full_receipt)
