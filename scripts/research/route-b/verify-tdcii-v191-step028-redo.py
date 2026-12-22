#!/usr/bin/env python3
"""Independently replay the conditional Stage I/II receipt for the 02.8 redo."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
import subprocess

import numpy as np
from scipy.linalg import solve_triangular
from scipy.fft import dct
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from scipy.stats import t as student


DIM = 60
RANKS = (64, 128, 256)
SEALED_STREAMS = (2612691904, 2612691905)
FAMILIES = ("diagonal", "mixed", "projection", "complete_tensor")
SCRIPT_DIR = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-v191-step028-redo.json")
OLD_ROOT = Path("results/research/route-b")
KERNEL = OLD_ROOT/"p66-tdcii-lc57/kernel/kernel.npz"


def load(path):
    return json.loads(Path(path).read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def demand(condition, label):
    if not np.all(condition):
        raise ValueError(label)


def consistent(actual, expected, what):
    np.testing.assert_allclose(actual, expected, rtol=5.e-10, atol=1.e-12, err_msg=what)


def registration(config_path, receipt):
    config = load(config_path)
    revision = receipt["protocol_commit"]
    original = subprocess.check_output(["git", "show", f"{revision}:{config_path.as_posix()}"])
    demand(original == config_path.read_bytes(), "Unfrozen protocol")
    demand(sha256(config_path) == receipt["protocol_sha256"], "Protocol hash mismatch")
    demand(list(config["reserved"]) == list(SEALED_STREAMS), "Reserved seed identifiers changed")
    used = [v for r in config["streams"].values() for v in (r if isinstance(r,list) else [r])]
    demand(len(used)==len(set(used)) and all(u not in SEALED_STREAMS for u in used),
           "Duplicated or reserved namespace in development design")
    demand(config["streams"]["centers"]==config["design"]["streams"]["centers"],
           "Split namespace mismatch")
    demand(receipt["reserved_streams_opened"] is False, "Reserved streams opened in registration")
    demand(receipt["sampling"]==config["sampling"] and all(receipt["sampling"].values()),
           "Sampling must remain paused")
    legacy = load(OLD_ROOT/"v191-step028"/"decision.json")
    demand(not legacy["eligible_for_step029"] and not legacy["held_streams_opened"],
           "Original failed attempt or sealed streams history altered")
    for name, digest in config["previous_sha256"].items():
        demand(sha256(name) == digest, f"Prior artifact changed: {name}")
    return config


def interval(estimate, layer_index, layer_weight, confidence):
    """Center-wise weighted Student development bounds and leave-one sensitivity.

    The prior-stress strata frequently have a single tuning center. Weighted
    Kish size and the total empirical scatter account for cross-layer dispersion
    in this planning estimate. This is distinct from formal 02.9 intervals.
    """
    ids, counts = np.unique(layer_index, return_counts=True)
    weights = layer_weight[ids]
    weights = weights/weights.sum()
    row_weight = np.array([weights[i]/counts[i] for i in np.searchsorted(ids,layer_index)])
    weight_sq = row_weight@row_weight
    n_eff = 1/weight_sq
    center = np.einsum("i,iq->q", row_weight,estimate)
    dispersion = np.einsum("i,iq->q", row_weight,(estimate-center)**2)/(1-weight_sq)
    half = student.ppf(confidence,int(np.floor(n_eff+1.e-12))-1)*np.sqrt(dispersion*weight_sq)
    leaves = []
    for i in range(len(estimate)):
        retain = np.arange(len(estimate)) != i
        ids_i, counts_i = np.unique(layer_index[retain],return_counts=True)
        layer_i = np.searchsorted(ids_i,layer_index[retain])
        weights_i = layer_weight[ids_i][layer_i]/counts_i[layer_i]
        weights_i /= weights_i.sum()
        leaves.append(weights_i@estimate[retain])
    return dict(mean=center.tolist(), upper=(center+half).tolist(),
                leave_one_min=np.min(leaves,axis=0).tolist(),
                leave_one_max=np.max(leaves,axis=0).tolist(),effective_centers=float(n_eff))


def check_primal_dual(gram, b, a, cap, dual, tol):
    """Replay inequality slack, stationarity and complementarity for PSD Gram."""
    slack = cap-a.sum()
    scale = max(float(np.max(np.abs(b))), 1.e-14)
    gradient = gram@a-b+dual
    active = a > np.finfo(float).eps*scale
    demand(dual >= 0., "Negative dual multiplier")
    demand(np.min(a) >= -tol*scale, "Negative feasible strength")
    demand(slack >= -tol, "Primal mixture mass violation")
    return max(float(np.max(np.abs(gradient[active]),initial=0.))/scale,
               float(np.max(-gradient,initial=0.))/scale,
               max(0.,-a.min())/scale, max(0.,-slack)/cap, abs(dual*slack)/(cap*scale))


def fourth_metrics(axes, strength, truth_k, truth_k4, probes, b, truth_norm_sq, scales):
    """Recompute tensor improvement without a large materialized T array."""
    squared = axes**2
    pred_k = -(squared.T*strength) @ squared
    pred_probe = -((probes@axes.T)**4) @ strength
    gram = (axes@axes.T)**4
    t_fit = strength@gram@strength
    cross = strength@b
    t_loss = t_fit-2*cross
    demand(t_loss+truth_norm_sq >= -1.e-12,"Negative full-tensor squared error")
    d = np.diag(pred_k)
    p = np.diag(truth_k)
    ij = np.triu_indices(DIM,1)
    c = pred_k[ij]
    m = truth_k[ij]
    diff = [np.mean(d*(d-2*p)), np.mean(c*(c-2*m)),
            np.mean(pred_probe*(pred_probe-2*truth_k4)), t_loss]
    return np.asarray(diff)/np.asarray(scales)**2, pred_k, pred_probe, t_fit, cross


def direct_mixture(z, axes, weights, delta):
    """Evaluate from a log-sum of two rank-one normal component densities."""
    active = weights > 0
    axes = axes[active]
    # VP damping passes an already damped displacement to the same routine.
    delta = np.broadcast_to(delta,len(weights))[active]
    weights = weights[active]
    demand(np.all((delta >= 0.) & (delta < 1.)), "Invalid Gaussian variances")
    demand(np.sum(weights) <= 1.+1.e-14, "Invalid mixture weights")
    if not len(weights):
        return -.5*(DIM*np.log(2*np.pi)+np.sum(z*z,axis=-1)), -z
    v = 1-delta**2
    p = z@axes.T
    direct_pair = -.5*np.stack(((p-delta)**2,(p+delta)**2),axis=-1)/v[:,None]
    direct_pair += .5*(p**2-np.log(v)-2*np.log(2.))[:,:,None]
    terms = np.column_stack((np.full(len(z),np.log1p(-weights.sum()) if weights.sum()<1. else -np.inf),
                             logsumexp(direct_pair,axis=-1)+np.log(weights)))
    odds = logsumexp(terms,axis=1)
    pair_resp = np.exp(direct_pair-logsumexp(direct_pair,axis=-1,keepdims=True))
    pair_score = p - np.sum(pair_resp*np.stack((p-delta,p+delta),axis=-1),axis=-1)/v
    corr = (np.exp(terms[:,1:]-odds[:,None])*pair_score)@axes
    return -.5*(DIM*np.log(2*np.pi)+np.sum(z*z,axis=-1))+odds, -z+corr


def identity_moment_check(axes, weights, delta, norm_tol=1.e-12):
    """Rebuild normalization and the 60D covariance from component moments."""
    absolute = np.broadcast_to(delta,len(weights))
    mass = weights.sum()
    means = axes*absolute[:,None]
    covariance = np.zeros((DIM,DIM))
    for u, d, p, mean in zip(axes,absolute,weights,means,strict=True):
        pair_cov = np.eye(DIM)-d*d*np.outer(u,u)
        pair_cov += np.outer(mean,mean)
        covariance += p*pair_cov
    covariance += (1-mass)*np.eye(DIM)
    rec = {
        "normalization_error": float(abs(mass+(1-mass)-1)),
        "mean_error": float(np.max(np.abs((weights @ means-weights @ means)/2))),
        "covariance_error": float(np.max(np.abs(covariance-np.eye(DIM))))
    }
    demand(max(rec.values()) <= norm_tol,"Moment identity mismatch")
    return rec


def replay_centers(config, partitions=(0,1)):
    """Recreate only the admitted center streams in canonical order."""
    d = config["design"]
    bounds = np.asarray(d["bounds"])
    centers, layer, partition = [], [], []
    for i,spec in enumerate(d["layers"]):
        size = spec.get("counts",d["counts"])
        low,high = bounds.T.copy()
        base = np.asarray(d["base_quantiles"])
        frac_lo,frac_hi = (np.full(DIMENSION,base[0]),np.full(DIMENSION,base[1]))
        for c,q in spec.get("q_ranges",{}).items():
            frac_lo[int(c)],frac_hi[int(c)] = q
        width = high-low
        ll,rr = low+frac_lo*width,low+frac_hi*width
        for c,rng in spec.get("code_ranges",{}).items():
            ll[int(c)],rr[int(c)] = rng
        offset = 0
        for sp in partitions:
            n = size[sp]
            rng = np.random.Generator(np.random.PCG64([d["streams"]["centers"][sp],i]))
            noise = rng.random((n,DIMENSION))
            theta = ll+noise*(rr-ll)
            if "galactic_side" in spec:
                left,right = d["galactic_step"]
                step = (left+noise[:,4]*(right-left)) * spec["galactic_side"]
                theta[:,4:6] = np.array(d["galactic_anchor"])[4:6]+step[:,None]*np.array(d["galactic_direction"])
            if spec["name"] == "prior_faces":
                ids = np.arange(offset,offset+n) % (2*DIMENSION)
                theta[np.arange(n),ids//2] = bounds[ids//2,ids%2]
            centers.extend(theta)
            layer.extend([i]*n)
            partition.extend([sp]*n)
            offset += n
    return np.asarray(centers),np.asarray(layer),np.asarray(partition)


DIMENSION = 10


def check_centers(cfg, panel):
    """Validate the full Stage I design and strict partition/legacy isolation."""
    theta, layer, partition = panel["theta"],panel["layer"],panel["partition"]
    a,b,c = replay_centers(cfg)
    # Runners can arrange fit followed by tune, while preserving within-split
    # order from the protocol. Identify rows canonically before comparing.
    def ordered(p,l):
        return np.lexsort((np.arange(len(p)),l,p))
    j = ordered(partition,layer)
    k = ordered(c,b)
    np.testing.assert_array_equal(partition[j], c[k])
    np.testing.assert_array_equal(layer[j], b[k])
    consistent(theta[j],a[k],"Registered Stage I centers")
    demand((theta>=np.asarray(cfg["design"]["bounds"])[:,0]) & (theta<=np.asarray(cfg["design"]["bounds"])[:,1]),
           "Stage I coordinates outside support")
    width = np.ptp(cfg["design"]["bounds"],axis=1)
    distance = cKDTree(theta/width).query(theta/width,p=np.inf,k=2)[0][:,1]
    old = [arrays(OLD_ROOT/step/"panel.npz")["theta"] if step=="v191-step027"
           else arrays(OLD_ROOT/step/"physical.npz")["theta"]
           for step in ("v191-step027","v191-step028")]
    cross = cKDTree(np.concatenate(old)/width).query(theta/width,p=np.inf)[0]
    demand(min(distance.min(),cross.min()) > 1.e-10, "Old or new parameter duplication")
    return {
        "fitting_centers":int(np.sum(partition==0)),
        "tuning_centers":int(np.sum(partition==1)),
        "min_distance_to_same_or_prior":float(min(distance.min(),cross.min())),
        "stage1_only":True,
    }


def liveness(decision, root, eligible_rank):
    """Use gate ancestry, stage markers and the absence of later-stage archives."""
    demand(decision["dictionary_selected"]==eligible_rank, "Dictionary disposition differs from replay")
    demand(not decision["formal_step029_executed"] and not decision["formal_step03"],
           "Formal cohort prematurely opened")
    demand(not decision["reserved_streams_opened"], "Reserved RNG used")
    demand(set(decision["sampling"])=={"LC5.9_formal_paused","P6.6.6_original_paused"}
           and all(decision["sampling"].values()), "Sampling restarted")
    if eligible_rank is not None and decision["phase"]=="awaiting_calibration":
        demand(not decision["eligible_for_step029"] and not decision["dual_seed_retest_executed"]
               and decision["screening_sample_lock"] is None,"Stage I went beyond its scope")
    if eligible_rank is None:
        demand(decision["phase"]=="dictionary_failed" and not decision["physical_calibration_executed"]
               and not decision["dual_seed_retest_executed"], "Blocked phases were executed")
        demand(not decision["eligible_for_step029"] and decision["screening_sample_lock"] is None,
               "Failed dictionary must leave independent stage blocked")
        for name in ("training.json","weights","physical-holdout.npz","physical-power.npz",
                     "power.json","mixture.npz","model-weights.npz","post-screen.json","post-screen.npz"):
            demand(not (root/name).exists(), f"Post-screen artifact despite failed dictionary: {name}")
    return bool(decision["eligible_for_step029"])


def check_pursuit(panel):
    """Recompute the exact greedy sequence from the archived target and Gram."""
    if "pursuit_gram" not in panel:
        return {"archived_matching_pursuit":False}
    gram = panel["pursuit_gram"]
    target = panel["pursuit_target"]
    order = panel["pursuit_order"]
    p = len(target)
    demand(gram.shape == (p,p) and len(order)==RANKS[-1] and len(np.unique(order))==len(order),
           "Malformed nested pursuit")
    demand(np.all(np.isfinite(gram)) and np.min(np.diag(gram))>0. and np.min(target)>=0.,
           "Invalid dictionary Gram or target")
    consistent(gram,gram.T,"Greedy Gram symmetry")
    alive = np.ones(p,dtype=bool)
    residual = target.copy()
    diag = np.diag(gram)
    max_gain_error = 0.
    for m, chosen in enumerate(order):
        positive = np.maximum(residual,0.)
        gains = positive*positive/diag
        tied = np.flatnonzero(alive & (gains==gains[alive].max()))
        order_in_tie = np.lexsort((panel["pool_phase_index"][tied],panel["pool_source_index"][tied]))
        winner = int(tied[order_in_tie[0]])
        demand(chosen==winner, f"Greedy nested order changed at {m}")
        step = positive[winner]/diag[winner]
        consistent(step,panel["pursuit_step"][m],"Matching-pursuit step")
        gain_error = abs(panel["pursuit_gain"][m]-gains[winner])
        max_gain_error = max(max_gain_error,float(gain_error))
        alive[winner] = False
        residual -= step*gram[:,winner]
    pred = panel["pool_templates"][order]
    np.testing.assert_array_equal(pred,panel["templates_raw"])
    for key,raw in (("ordered_source","pool_source_index"),("ordered_phase","pool_phase_index")):
        np.testing.assert_array_equal(panel[key], panel[raw][order])
    demand(max_gain_error<=1.e-10,"Incorrect pursuit gain")
    return dict(archived_matching_pursuit=True,replayed_directions=len(order),max_gain_error=max_gain_error)


def fourth_scales(panel, roles, floor):
    """Derive all four scales from the physical fit partition, once per center."""
    fit = panel["partition"]==0
    truth = panel["true_K"][fit]
    ij = np.triu_indices(DIM,1)
    terms = (truth.diagonal(axis1=1,axis2=2)**2,truth[:,ij[0],ij[1]]**2,
             panel["true_k4"][fit,:roles]**2,panel["norm2_true"][fit])
    return np.sqrt([max(float(p.mean()),floor*floor) for p in terms])


def check_oracles(cfg,panel):
    """Check materialized archive dimensions, the objective and true KKT residual."""
    d = cfg["dictionary"]
    tune = panel["partition"]==1
    n = len(tune)
    directions = panel["directions"]
    train_nd = d["projection_roles"]["train"]
    n_dir = train_nd+d["projection_roles"]["tune"]
    demand(directions.shape == (n_dir,DIM),"Registered projection count")
    consistent(np.linalg.norm(directions,axis=1),np.ones(n_dir),"Unit diagnostic directions")
    consistent(np.linalg.norm(panel["templates_raw"],axis=1),np.ones(RANKS[-1]),"Raw template norm")
    pivot = np.argmax(np.abs(panel["templates_raw"]),axis=1)
    demand(panel["templates_raw"][np.arange(RANKS[-1]),pivot]>0,"Canonical antipodal signs")
    template_gram = np.abs(panel["templates_raw"]@panel["templates_raw"].T)
    demand(np.max(template_gram[np.triu_indices(RANKS[-1],1)])<1.-1.e-10,
           "Antipodal duplicate in selection")
    demand(len(set(zip(panel["ordered_source"],panel["ordered_phase"],strict=True)))==RANKS[-1],
           "Duplicate source-phase tag")
    demand(np.all(panel["ordered_source"]>=0) and np.max(panel["ordered_source"])<cfg["observations"]["source_count"]
           and np.all(np.isin(panel["ordered_phase"],range(4))),"Invalid source-phase id")
    demand(panel["axes"].shape==(n,RANKS[-1],DIM),"Whitened atom count")
    demand(panel["gram"].shape==(n,RANKS[-1],RANKS[-1]),"Gram count")
    demand(panel["b"].shape==(n,RANKS[-1]),"Tensor-target count")
    demand(panel["strength"].shape==(n,len(RANKS),RANKS[-1]),"Strength count")
    demand(panel["true_K"].shape==(n,DIM,DIM) and panel["true_k4"].shape==(n,n_dir),
           "Physical moment count")
    demand(np.isfinite(panel["norm2_true"]) & (panel["norm2_true"]>0.),"Physical norm squared")
    demand(np.isfinite(panel["b"]) & (panel["b"]>=0.),"Source-phase target has invalid sign")
    demand(np.isfinite(panel["true_K"]) & (panel["true_K"]<=1.e-13),"Physical fourth slices")
    demand(np.isfinite(panel["true_k4"]) & (panel["true_k4"]<=1.e-13),"Physical projections")
    cap = 2*d["lambda_value"]*d["oracle_delta_limit"]**4
    kkt_tol = d["oracle_relative_kkt"]
    floor = cfg["post_screen"].get("moment_floor",1.e-10)
    scales = fourth_scales(panel,train_nd,floor)
    if "scales" in panel:
        consistent(scales,panel["scales"],"Frozen development tensor scales")
    errs = np.empty((n,len(RANKS),len(FAMILIES)))
    min_eigen = np.empty(n)
    maxima = np.zeros(len(RANKS))
    for i, U in enumerate(panel["axes"]):
        consistent(np.linalg.norm(U,axis=1),np.ones(len(U)),"Whitened unit direction")
        gram = (U@U.T)**4
        consistent(panel["gram"][i],gram,"Exact fourth Gram")
        min_eigen[i] = np.linalg.eigvalsh(gram)[0]
        demand(min_eigen[i]>-1.e-10,"Gram is not positive semidefinite")
        for k, rank in enumerate(RANKS):
            padded = panel["strength"][i,k]
            np.testing.assert_array_equal(padded[rank:],0.)
            a = padded[:rank]
            b = panel["b"][i,:rank]
            demand(np.isfinite(a) & (a>=0.),"Invalid nonnegative strength")
            dual = panel["dual"][i,k]
            observed_kkt = check_primal_dual(gram[:rank,:rank],b,a,cap,dual,kkt_tol)
            maxima[k] = max(maxima[k],observed_kkt)
            consistent(panel["kkt"][i,k],observed_kkt,"Unregularized KKT")
            demand((observed_kkt<=kkt_tol) == (panel["kkt"][i,k]<=kkt_tol),
                   "Oracle KKT pass flag mismatch")
            consistent(panel["mass"][i,k],a.sum(),"Oracle total strength")
            delta = (float(a.sum())/(2*d["lambda_value"]))**.25
            consistent(panel["delta"][i,k],delta,"Shared normal-mixture displacement")
            demand(delta<d["delta_limit"],"Positive Gaussian variance cap")
            sel=slice(train_nd,None) if tune[i] else slice(0,train_nd)
            errs[i,k], k_ref, probe_ref, fitted, cross = fourth_metrics(
                U[:rank],a,panel["true_K"][i],panel["true_k4"][i,sel],directions[sel],
                b,panel["norm2_true"][i],scales)
            if "delta_T" in panel:
                consistent(panel["delta_T"][i,k],fitted-2*cross,"Signed tensor error")
            if "gram_cross" in panel:
                consistent(panel["gram_cross"][i,k],fitted-a@a,"Full Gram off-diagonal contribution")
            consistent(panel["k4"][i,k,sel],probe_ref,"Dictionary fixed projections")
            consistent(panel["residual_norm2"][i,k],
                       max(0.,panel["norm2_true"][i]+fitted-2*cross),"Tensor residual norm")
            if "K" in panel:
                consistent(k_ref,panel["K"][i,k],"Dictionary observed slice")
    consistent(panel["fourth_excess"],errs,"Archived four-way excess")
    return errs, dict(max_relative_kkt=maxima.tolist(),min_gram_eigenvalue=float(min_eigen.min()),
                      independent_scales=scales.tolist(),oracle_cap=float(cap))


def check_white_axes(panel):
    """Recompute how frozen raw atoms move in the finite-window Cholesky chart."""
    f = arrays(KERNEL)
    basis = dct(np.eye(DIM),type=2,norm="ortho",axis=0).T
    scale = panel["scale"]
    old_code = runpy.run_path(str(SCRIPT_DIR/"verify-tdcii-v191-step028.py"))
    largest = 0.
    for i, theta in enumerate(panel["theta"]):
        cov = old_code["independent_covariance"](f,scale,theta)
        low = np.linalg.cholesky(cov)
        row = solve_triangular(low,panel["templates_raw"].T,lower=True).T@basis
        axes = row/np.linalg.norm(row,axis=1,keepdims=True)
        largest = max(largest,float(np.max(np.abs(panel["axes"][i]-axes))))
        consistent(panel["axes"][i],axes,"Frozen directions whitened at current parameter")
    return dict(independent_whitening_max_abs=largest)


def check_projections(cfg,panel):
    """Replay registered fit and tuning projection streams in canonical order."""
    rng = cfg["streams"]["projections"]
    parts = []
    for label,n in ((1,cfg["dictionary"]["projection_roles"]["train"]),
                    (2,cfg["dictionary"]["projection_roles"]["tune"])):
        coordinates = np.random.Generator(np.random.PCG64([rng,label])).standard_normal((n,DIM))
        parts.append(coordinates/np.linalg.norm(coordinates,axis=1,keepdims=True))
    consistent(panel["directions"],np.vstack(parts),"Independent projection streams")


def probe_loglike(config, panel, covariance, origin, point, rank, base, raw_y):
    """Independently form the finite-window mixture from direct normal densities."""
    reg = config["dictionary"]
    upper = reg["delta_limit"]
    mass_cap = 2*reg["lambda_value"]*upper**4
    theta = 2*(point-origin)/np.ptp(config["design"]["bounds"],axis=1)
    i = np.arange(1.,11.)
    k = np.arange(1.,rank+2)
    linear = .025*(theta@np.sin(i[:,None]*k))
    ch = np.arange(1.,33.)
    hidden = np.tanh(.1*(theta@np.cos(i[:,None]*ch)))
    affine = linear+.015*(hidden@np.sin(ch[:,None]*k))
    mass_frac = base.sum()/mass_cap
    idx = np.log(mass_frac)-np.log1p(-mass_frac)+affine[0]
    delta = upper*np.exp(-.25*np.logaddexp(0.,-idx))
    weight = np.log(base/base.sum()+1.e-8)+affine[1:]
    weight = reg["lambda_value"]*np.exp(weight-logsumexp(weight))
    low = np.linalg.cholesky(covariance)
    w = solve_triangular(low,panel["templates_raw"][:rank].T,lower=True).T
    axes = w/np.linalg.norm(w,axis=1,keepdims=True)
    z = solve_triangular(low,raw_y,lower=True)[None]
    loglike, _ = direct_mixture(z,axes,weight,delta)
    return loglike[0]-np.log(np.diag(low)).sum()-np.log(panel["scale"]).sum()


def audit_probe(cfg,panel):
    """Audit historical draw identity, numeric receipt, and fixed-y parameter score."""
    pos = panel["timing_rows"]
    np.testing.assert_array_equal(pos,np.flatnonzero(panel["partition"]==1))
    p = cfg["dictionary"]["timing"]
    n = p["cases"]
    nv = p["score_directions"]
    demand(len(pos)==n and panel["audit_dirs"].shape==(nv,DIMENSION),"Registered timing points")
    demand(panel["timing_ms"].shape==(len(RANKS),n,p["repetitions"],2),"Registered repetitions")
    demand(np.isfinite(panel["timing_ms"]) & (panel["timing_ms"]>0.),"Invalid measured time")
    demand(panel["timing_score"].shape==(len(RANKS),n,nv),"Fixed-y analytic score dimensions")
    demand(panel["timing_fd"].shape==(len(RANKS),n,len(cfg["numeric"]["fd_steps"]),nv),
           "Fixed-y stencil score dimensions")
    for k in ("timing_y","timing_log","timing_score","timing_fd"):
        demand(np.isfinite(panel[k]),f"Nonfinite {k}")
    parent = arrays(OLD_ROOT/"v191-step027/panel.npz")
    history = arrays(OLD_ROOT/"v191-step028/physical.npz")
    np.testing.assert_array_equal(panel["source_ids"],parent["source_ids"])
    np.testing.assert_array_equal(panel["audit_dirs"],parent["directions"])
    np.testing.assert_array_equal(panel["scale"],parent["fixed_scale"])
    demand(len(np.unique(panel["timing_hashes"][:,:5]))==n*5,"Current timing draw collision")
    for idx in (3,4):
        old = set(parent["draw_hashes"][:,:,idx].ravel())|set(history["draw_hashes"][idx])
        demand(not old&set(panel["timing_hashes"][:,idx]),"Prior timing random stream collision")
    exact = runpy.run_path(str(SCRIPT_DIR/"verify-tdcii-v191-step028.py"))["independent_covariance"]
    kernel = arrays(KERNEL)
    bounds = np.asarray(cfg["design"]["bounds"])
    denominator = cfg["numeric"]["fd_steps"][-1]
    worst = 0.
    d_errors = 0.
    checked = 0
    # Replay each archived base density and a parameter direction in each case.
    # The archive has a complete independent two-step comparison for all 13.
    for i, (r,y) in enumerate(zip(pos,panel["timing_y"],strict=True)):
        point = panel["theta"][r]
        direction = panel["audit_dirs"][i % nv]
        use = None
        for offsets,coefficients in (
            ([-2,-1,1,2],[1,-8,8,-1]),
            ([0,1,2,3,4],[-25,48,-36,16,-3]),
            ([0,-1,-2,-3,-4],[25,-48,36,-16,3]),
        ):
            q = point+denominator*np.array(offsets)[:,None]*direction
            if np.all((q>=bounds[:,0]) & (q<=bounds[:,1])):
                use=(q,np.array(coefficients)/(12*denominator))
                break
        center = exact(kernel,panel["scale"],point)
        if use is not None:
            stencils = [exact(kernel,panel["scale"],q) for q in use[0]]
        for j,rank in enumerate(RANKS):
            base = panel["strength"][r,j,:rank]
            v = probe_loglike(cfg,panel,center,point,point,rank,base,y)
            worst = max(worst,float(abs(v-panel["timing_log"][j,i])))
            if use is not None:
                values = np.array([probe_loglike(cfg,panel,c,point,q,rank,base,y)-v
                                   for q,c in zip(use[0],stencils,strict=True)])
                slope = use[1]@values
                d_errors = max(d_errors,float(abs(slope-panel["timing_score"][j,i,i%nv])))
                checked += 1
    demand(worst<=cfg["numeric"]["replay_abs"],"Direct normal density disagrees with timing value")
    demand(d_errors<=cfg["numeric"]["parameter_score_fd_abs"],"Fixed-y derivative replay")
    return dict(independent_probe_logmax_abs=worst,independent_score_max_abs=d_errors,
                independent_score_components=checked)


def audit_gates(cfg,panel,reported,excess,oracle):
    """Recalculate all documented Stage I passes and the minimum prefix."""
    d = cfg["dictionary"]
    gate = d["gate"]
    tune = panel["partition"]==1
    maxima = [gate["max_upper_"+k] for k in ("diag","mixed","projection","tensor")]
    demand([r["rank"] for r in reported["panels"]]==list(RANKS),"Rank results omitted or changed")
    verified=[]
    for k,(rank,report) in enumerate(zip(RANKS,reported["panels"],strict=True)):
        statistics = interval(excess[tune,k],panel["layer"][tune],
                              np.ones(len(cfg["design"]["layers"])),gate["confidence"])
        alternatives = panel["timing_fd"][k]
        derivative = float(np.abs(alternatives-panel["timing_score"][k,:,None]).max())
        variation = float(np.abs(alternatives[:,0]-alternatives[:,1]).max())
        times = np.percentile(panel["timing_ms"][k],95,axis=(0,1))
        results = dict(
            statistics=bool(np.all(np.array(statistics["upper"])<=maxima)
                            and statistics["leave_one_max"][3]<gate["max_leave_one_tensor_mean"]),
            solver=bool(oracle["max_relative_kkt"][k]<=d["oracle_relative_kkt"]),
            amplitude=bool(panel["delta"][:,k].max()<=d["oracle_delta_limit"]+1.e-12),
            closure=bool(panel["closure"].max()<=gate["numerical_closure_limit"]),
            fixed_y_numeric=max(derivative,variation)<=cfg["numeric"]["parameter_score_fd_abs"],
            cost=bool(np.all(times<=d["timing"]["full_p95_ms"])),
        )
        for name in ("mean","upper","effective_centers"):
            consistent(statistics[name],report[name],f"Replayed {name} for {rank}")
        consistent(statistics["leave_one_max"][3],report["leave_one_max_tensor"],"Leave-one replay")
        consistent(times,report["p95_ms"],"Raw call quantile replay")
        consistent(derivative,report["max_derivative_error"],"Derivative replay")
        consistent(variation,report["max_step_difference"],"Step sensitivity replay")
        consistent(-panel["delta_T"][tune,k].sum()/panel["norm2_true"][tune].sum(),
                   report["oracle_tensor_capture"],"Complete tensor capture estimate")
        demand(results==report["gates"],f"Recalculated {rank} gate mismatch")
        consistent(panel["delta"][:,k].max(),report["oracle_delta_max"],"Mass-cap diagnostic")
        consistent(oracle["max_relative_kkt"][k],report["max_kkt"],"Replayed KKT maximum")
        passed = all(results.values())
        demand(passed==report["pass_screen"],f"Recalculated {rank} eligibility")
        verified.append(dict(rank=rank, gates=results, upper=statistics["upper"],
                             p95_ms=times.tolist(), pass_screen=passed))
    selected = next((r["rank"] for r in verified if r["pass_screen"]),None)
    demand(reported["selected_rank"]==selected,"Protocol must select smallest passing prefix")
    return selected,verified


def audit_stage_one(root):
    cfg = registration(CONFIG,load(root/"registration.json"))
    panel = arrays(root/"screen-data.npz")
    decision = load(root/"decision.json")
    screen = load(root/"screen.json")
    demand(screen["screen_panel_sha256"]==sha256(root/"screen-data.npz"),"Screen panel checksum")
    demand(decision["screen_sha256"]==sha256(root/"screen.json"),"Decision screen ancestry checksum")
    demand(screen["source_count"]==cfg["observations"]["source_count"],"Frozen source count")
    for name,digest in screen["code_sha256"].items():
        if (Path(__file__).parent/name).exists():
            demand(sha256(Path(__file__).parent/name)==digest,f"Stage I production artifact changed: {name}")
    demand(screen["reserved_streams_opened"] is False,"Forbidden stream opened")
    demand(all(isinstance(v,(float,int)) and v>0 for v in screen["seconds"].values()),
           "Invalid runtime record")
    centers = check_centers(cfg,panel)
    check_projections(cfg,panel)
    pursuit = check_pursuit(panel)
    errors, oracle = check_oracles(cfg,panel)
    whitening = check_white_axes(panel)
    timing = audit_probe(cfg,panel)
    rank,gates = audit_gates(cfg,panel,screen,errors,oracle)
    subsequent = liveness(decision,root,rank)
    return cfg,decision,dict(passed=True,stage_one_replayed=True,centers=centers,dictionary=pursuit,
                              oracle=oracle,whitening=whitening,timing=timing,rank_gates=gates,
                              selected_rank=rank,eligible_for_step029=subsequent)


def check_physical_retest(root,cfg):
    """Replay split isolation, normalized reference, and all archived oracle contractions."""
    certificate = load(root/"physical-receipt.json")
    path = root/"physical.npz"
    demand(certificate["panel_sha256"]==sha256(path),"Conditional physical panel hash")
    demand(certificate["screen_sha256"]==sha256(root/"screen.json"),"Conditional panel screen ancestry")
    source_threshold=cfg["numeric"]["normalized_moment_abs"]
    demand(certificate["source_sum_absolute"]<=source_threshold and certificate["band_gram_absolute"]<=source_threshold,
           "Conditional source and band closure")
    demand(certificate["unsupported_reference_centers"]==[0,0,0],"Invalid G / E / E1 conditional reference endpoints")
    for name,gap in certificate["closure"].items():
        bound=cfg["dictionary"]["oracle_relative_kkt"] if name=="oracle_kkt" else source_threshold
        demand(np.isfinite(gap) and 0.<=gap<=bound,f"Conditional source/moment closure {name}")
    demand(certificate["dense_g_teacher_replay_absolute"]<=cfg["numeric"]["replay_abs"],"Conditional G teacher replay")
    demand(not certificate["reserved_streams_opened"] and certificate["sampling"]==cfg["sampling"],
           "Conditional panel must use development only")
    p = arrays(path)
    stage = arrays(root/"screen-data.npz")
    rank = certificate["rank"]
    decision = load(root/"screen.json")
    demand(rank==decision["selected_rank"],"Conditional panel must use frozen selected prefix")
    for name in ("source_ids","scale","raw_basis"):
        other = stage["templates_raw"][:rank] if name=="raw_basis" else stage[name]
        np.testing.assert_array_equal(p[name],other)
    theta,layer,split = replay_centers(cfg,(0,1,2))
    primary = p["split"]!=3
    consistent(p["theta"][primary],theta,"Three admitted physical calibration splits")
    np.testing.assert_array_equal(p["layer"][primary],layer)
    np.testing.assert_array_equal(p["split"][primary],split)
    spec = cfg["post_screen"]
    scale = p["scale"]
    controls = p["split"]==3
    widths = np.ptp(cfg["design"]["bounds"],axis=1)
    bounds = np.asarray(cfg["design"]["bounds"])
    power_rng = np.random.Generator(np.random.PCG64(cfg["streams"]["power_centers"]))
    q = power_rng.uniform(*cfg["design"]["base_quantiles"],size=(spec["physical_power_centers"],DIMENSION))
    consistent(p["theta"][controls],bounds[:,0]+q*widths,"Independent physical power centers")
    np.testing.assert_array_equal(p["split"],p["partition"])
    demand(np.all(p["layer"][controls]==-1),"Broad power layer marker")
    counts = np.bincount(p["split"])
    np.testing.assert_array_equal(counts,certificate["center_counts"])
    np.testing.assert_array_equal(counts,[38,24,48,64])
    n_pairs = np.array([spec[k] for k in ("physical_pairs_per_fit_center","physical_pairs_per_tune_center",
                                         "physical_pairs_per_holdout_center","physical_power_pairs")])
    np.testing.assert_array_equal(p["pair_counts"],n_pairs[p["split"]])
    np.testing.assert_array_equal(p["valid"],np.arange(p["valid"].shape[1])[None]<2*p["pair_counts"][:,None])
    row_min = cKDTree(p["theta"]/widths).query(p["theta"]/widths,k=2,p=np.inf)[0][:,1].min()
    demand(row_min>1.e-10,"Physical calibration duplicate parameter")
    parent=arrays(OLD_ROOT/"v191-step027/panel.npz")
    previous=arrays(OLD_ROOT/"v191-step028/physical.npz")
    hist = [
        arrays(OLD_ROOT/"v191-step024/pilot.npz")["theta"],
        parent["theta"],previous["theta"],
    ]
    old_min = cKDTree(np.concatenate(hist)/widths).query(p["theta"]/widths,k=1,p=np.inf)[0].min()
    demand(old_min>1.e-10,"Physical retest parameter found in previous stages")
    for j,distributed in enumerate(p["draw_hashes"]):
        h = set(distributed)
        expected = int(np.sum(p["pair_counts"]))
        demand(len(h)==expected and len(h)==len(distributed),"Physical stream duplication")
        demand(not h&set(previous["draw_hashes"][j].ravel()),"Old 02.8 physical stream overlap")
        if j<5:
            demand(not h&set(parent["draw_hashes"][:,:,j].ravel()),"Old 02.7 physical stream overlap")
            demand(not h&set(stage["timing_hashes"][:,j]),"Stage I/II realization overlap")
    for j,hashes in enumerate(p["observation_hashes"]):
        unique = set(hashes)
        demand(len(unique)==2*int(np.sum(p["pair_counts"])) and len(unique)==len(hashes),"Retest observation duplicate")
        demand(not unique&set(previous["observation_hashes"][j].ravel()),"Retest observation previously used")

    hashval = lambda x: hashlib.sha256(np.ascontiguousarray(x,dtype="<f8")).hexdigest()
    tags = cfg["design"]["component_tags"]
    tag_order = ("acc","oms","sgwb","P_phase","G_coeff")
    streams=cfg["design"]["streams"]["phase_and_noise"]
    n_blob = len(p["source_ids"])
    k = 0
    for i,(split,n_pairs) in enumerate(zip(p["split"],p["pair_counts"],strict=True)):
        center = i+1000 if split==1 else i
        for rep in range(n_pairs):
            for j,tag in enumerate(tag_order):
                # Replay foreground RNG at both ends of every center; replay
                # all 3 stationary streams for every pair regardless.
                if j>=3 and rep not in (0,n_pairs-1):
                    continue
                rng = np.random.Generator(np.random.PCG64([streams[split],int(center),int(rep),tags[tag]]))
                if j<3:
                    draw=rng.standard_normal(DIM)
                elif j==3:
                    draw=rng.uniform(0,2*np.pi,n_blob)
                else:
                    draw=rng.standard_normal((n_blob,2))/np.sqrt(2.)
                demand(hashval(draw)==p["draw_hashes"][j,k+rep],"Archived physical RNG replay differs")
        k+=n_pairs
    hashes = [hashval(y*scale) for y in p["obs"][p["valid"]]]
    np.testing.assert_array_equal(p["observation_hashes"][0],hashes)
    actual = set(p["observation_scaled_hashes"])
    demand(not actual&{hashval(y) for y in stage["timing_y"]},"Stage-I observation reused in Stage II")
    for tag,n in ((3,24),(4,24)):
        random = np.random.Generator(np.random.PCG64([cfg["streams"]["projections"],tag]))
        raw = random.standard_normal((n,DIM))
        consistent(p["white_directions"][p["projection_role"]==tag-1],raw/np.linalg.norm(raw,axis=1,keepdims=True),
                   "Conditional independent projection RNG")
    np.testing.assert_array_equal(p["white_directions"][:40],stage["directions"])
    np.testing.assert_array_equal(p["tail_valid"],p["split"]==2)
    demand(np.isfinite(p["tail_truth"]).all() and np.isfinite(p["reference_tails"]).all(),
           "Invalid tail diagnostics")
    demand(np.isfinite(p["physical_k6"]), "Invalid sixth-order diagnostics")
    reference_valid = p["reference_valid"]
    demand(p["reference_valid"].shape==(len(p["theta"]),3) and np.all(reference_valid[:,0]),
           "Dense G reference validity missing")
    old = runpy.run_path(str(SCRIPT_DIR/"verify-tdcii-v191-step028.py"))
    f = arrays(KERNEL)
    cap = 2*cfg["dictionary"]["lambda_value"]*cfg["dictionary"]["oracle_delta_limit"]**4
    tolerance = cfg["dictionary"]["oracle_relative_kkt"]
    checks = np.zeros(7)
    from tdcii_budget_model import fixed_whitening
    for i,x in enumerate(p["theta"]):
        c = old["independent_covariance"](f,scale,x)
        low = np.linalg.cholesky(c)
        y = p["obs"][i,p["valid"][i]]
        w = solve_triangular(low,y.T,lower=True).T
        z = w @ p["basis"]
        ll = -.5*(np.einsum("ij,ij->i",w,w)+DIM*np.log(2*np.pi))
        ll -= np.log(np.diag(low)).sum()+np.log(scale).sum()
        checks[0] = max(checks[0],np.max(np.abs(c-p["covariance"][i])))
        checks[1] = max(checks[1],np.max(np.abs(z-p["z"][i,p["valid"][i]])))
        zref,zgrad = old["whiten_fixed_observation"](c,p["covariance_tangent"][i],y,p["basis"])
        z_calc,z_grad_calc = fixed_whitening(y,p["covariance"][i],p["covariance_tangent"][i],p["basis"])
        checks[5] = max(checks[5],np.max(np.abs(zgrad-z_grad_calc)),np.max(np.abs(zref-z_calc)))
        inv_low = solve_triangular(low,np.eye(DIM),lower=True)
        precision_y = w@inv_low
        dC = p["covariance_tangent"][i]
        gaussian_score = .5*(np.einsum("ni,kij,nj->nk",precision_y,dC,precision_y)
                              -np.einsum("ij,kji->k",inv_low.T@inv_low,dC))
        checks[6] = max(checks[6],np.max(np.abs(gaussian_score-p["reference_score"][i,0,p["valid"][i]])))
        checks[2] = max(checks[2],np.max(np.abs(ll-p["reference_log"][i,0,p["valid"][i]])))
        weights = p["oracle"][i]
        a = solve_triangular(low,p["raw_basis"].T,lower=True).T @ p["basis"]
        a /= np.linalg.norm(a,axis=1,keepdims=True)
        G = (a@a.T)**4
        consistent(p["oracle_gram"][i],G,"Calibration full Gram")
        frac = weights.sum()/cap
        # Complementarity determines whether the mass cap is binding. Reconstruct
        # the dual from positive coordinates rather than trusting a receipt.
        active = weights>np.finfo(float).eps*np.max(p["physical_b"][i])
        dual = max(0.,float(np.mean((p["physical_b"][i]-G@weights)[active]))) if frac>=1-1.e-9 else 0.
        checks[3] = max(checks[3],check_primal_dual(G,p["physical_b"][i],weights,cap,dual,tolerance))
        checks[4] = max(checks[4],np.linalg.norm(p["physical_K"][i]-p["explicit_K"][i,0],ord=np.inf))
        consistent(p["oracle_delta_T"][i],weights@(G@weights-2*p["physical_b"][i]),"Calibration full tensor difference")
    demand(checks[2]<=cfg["numeric"]["replay_abs"] and checks[3]<=tolerance,
           "Conditional dense likelihood or oracle numerical agreement")
    demand(checks[4]<=10*cfg["numeric"]["normalized_moment_abs"],"Physical and full E fourth slices")
    demand(max(checks[0],checks[1],checks[5],checks[6])<=cfg["numeric"]["replay_abs"],
           "Conditional covariance or whitening numerical agreement")
    demand(np.all((p["oracle_delta"]>=0.) & (p["oracle_delta"]<=cfg["dictionary"]["oracle_delta_limit"]+1.e-12)),
           "Conditional mixture normalization margin")
    return p,dict(centers_by_split=counts.tolist(),prior_parameter_min_distance=float(old_min),
                   covariance_max_abs=float(checks[0]),whitening_max_abs=float(checks[1]),
                   dense_loglike_max_abs=float(checks[2]),oracle_max_relative_kkt=float(checks[3]),
                   whitening_tangent_max_abs=float(checks[5]),gaussian_score_max_abs=float(checks[6]),
                   complete_E_fourth_max_row_l1=float(checks[4]))


def verify_mixture_retest(root,cfg):
    """Replay synthetic calibration law independently of its trained candidates."""
    receipt=load(root/"mixture-receipt.json")
    p = arrays(root/"mixture.npz")
    demand(receipt["panel_sha256"]==sha256(root/"mixture.npz"),"Known mixture hash")
    old = runpy.run_path(str(SCRIPT_DIR/"verify-tdcii-v191-step028.py"))
    compatibility = dict(experiments=dict(mixture=cfg["post_screen"]["mixture_definition"]),streams=cfg["streams"])
    replay = old["audit_mixture"](compatibility,p)
    parent = arrays(OLD_ROOT/"v191-step028/mixture.npz")
    min_distance = cKDTree(parent["q"]).query(p["q"],p=np.inf)[0].min()
    demand(min_distance>1.e-10,"Mixture parameters overlap previous 02.8")
    demand(not set(parent["observation_hashes"]) & set(p["observation_hashes"]),
           "Mixture observations overlap previous 02.8")
    return p,dict(previous_parameter_min_distance=float(min_distance),replay=replay)


def verify_fits(root,cfg):
    seeds=[str(s) for s in cfg["streams"]["initialization"]]
    trained = load(root/"training.json")
    receipts = load(root/"training-replay.json")
    demand(receipts["bitwise_state_and_loss"] and not receipts["held_streams_opened"],"Unfrozen training replay")
    for a, b in (("screen_sha256","screen.json"),("physical_sha256","physical.npz"),("mixture_sha256","mixture.npz")):
        demand(receipts[a]==sha256(root/b),"Training ancestry")
    longest = 0
    matched = 0
    for domain,result in trained.items():
        demand(set(result)=={"L","B","B_noDSM"},"Learning ablation denominator")
        weight_dir = root/"weights"
        anchor = sha256(weight_dir/f"{domain}-anchor.npz")
        observed = [row for method,by_seed in result.items() for row in by_seed.values()]
        for key in ("batch_sha256","perturbations_sha256"):
            demand(len({row[key] for row in observed})==1,f"Paired training control mismatched {key}")
        for seed in seeds:
            group = [result[method][seed] for method in ("B","B_noDSM")]
            demand(group[0]["initial_sha256"]==group[1]["initial_sha256"],"DSM ablations used different initialization")
            for method,summary in ((method,result[method][seed]) for method in result):
                name = f"{domain}-{method}-{seed}.npz"
                demand(sha256(weight_dir/name)==summary["weights_sha256"],"Terminal EMA identity")
                demand(summary["anchor_sha256"]==anchor,"Physical amplitude anchor identity")
                demand(receipts["replay"][name]["state_and_loss_exact"],"Model row missing exact replay")
                state = arrays(weight_dir/name)
                demand(all(np.isfinite(x).all() for x in state.values()),"Terminal EMA nonfinite state")
                demand(summary["updates"]==cfg["post_screen"]["steps"],"Common training budget")
                longest = max(longest,summary["wall_seconds"])
                matched += 1
    return dict(exact_terminal_ema_count=matched,max_fit_wall_seconds=longest,
                training_wall_seconds=receipts["elapsed_seconds"])


def audit_prediction_power(root,cfg,p,m):
    """Validate fitted fourth contractions, held-out mixture and planned risk inputs."""
    observed = arrays(root/"predictions.npz")
    mixture = arrays(root/"mixture-predictions.npz")
    published = load(root/"summary.json")
    registered = cfg["post_screen"]["methods"]
    seeds = cfg["streams"]["initialization"]
    np.testing.assert_array_equal(observed["model_names"],registered)
    np.testing.assert_array_equal(observed["seeds"],seeds)
    np.testing.assert_array_equal(mixture["seeds"],seeds)
    B,D = (registered.index(name) for name in ("B","D"))
    B_m = list(mixture["model_names"]).index("B")
    power = p["split"]==3
    held = m["split"]==2
    scale = load(root/"fit-scales.json")["screening"]
    scales = np.array([scale[k] for k in ("diag","mixed","projection","tensor")])
    demand(np.all(scales>0),"Frozen fit scales")
    numeric = [observed[k] for k in observed if k not in ("model_names","seeds")]
    demand(all(np.isfinite(x).all() for x in numeric),"Nonfinite learned/control prediction")
    masks = (p["split"]==2,power)
    replayed = []
    for method in ("physics_anchor","B","B_noDSM"):
        i = registered.index(method)
        for k,seed in enumerate(seeds):
            maximum_cov_error = 0.
            for center in np.flatnonzero(masks[0]|masks[1]):
                low = np.linalg.cholesky(p["covariance"][center])
                u = solve_triangular(low,p["raw_basis"].T,lower=True).T @ p["basis"]
                u /= np.linalg.norm(u,axis=1,keepdims=True)
                idx = (p["projection_role"]==3) if power[center] else (p["projection_role"]==2)
                strength = observed["strength"][i,k,center]
                delta = observed["delta"][i,k,center]
                lam = cfg["dictionary"]["lambda_value"]
                demand(np.all(strength>=0.) and 0.<=delta<cfg["dictionary"]["delta_limit"],
                       "Trained mixture is bounded and nonnegative")
                consistent(strength.sum(),2*lam*delta**4,"Trained coherent strength")
                if delta>0:
                    weights = strength/(2*delta**4)
                    closure = identity_moment_check(u,weights,delta)
                    maximum_cov_error=max(maximum_cov_error,closure["covariance_error"])
                scores,k4_matrix,k4,full,cross = fourth_metrics(u,strength,p["physical_K"][center],
                       p["physical_k4"][center,idx],p["white_directions"][idx],p["physical_b"][center],
                       p["tensor_norm_sq"][center],scales)
                del k4_matrix
                consistent(scores,observed["fourth_excess"][i,k,center],"Trained fourth tensor and slices")
                consistent(k4,observed["k4"][i,k,center,idx],"Trained projection")
                consistent(full-2*cross,observed["tensor_excess"][i,k,center],"Trained complete tensor")
                v = p["white_directions"][idx]@u.T
                k6 = 8*delta**2 * (v**6@strength)
                consistent(k6,observed["k6"][i,k,center,idx],"Trained sixth projection")
                if method!="physics_anchor":
                    ref = observed["loglike"][D,0,center,p["valid"][center]]
                    y = p["z"][center,p["valid"][center]]
                    if delta>0:
                        dense_w, _ = direct_mixture(y,u,weights,delta)
                        d_null, _ = direct_mixture(y,u,np.zeros(len(u)),delta)
                    else:
                        dense_w = d_null = np.zeros(len(ref))
                    consistent(ref+dense_w-d_null,observed["loglike"][i,k,center,p["valid"][center]],
                               "Trained likelihood direct replay")
            replayed.append(dict(method=method,seed=seed,maximum_covariance_error=maximum_cov_error))
    teacher = p["teacher"][power,1::2,1]
    base = observed["score"][D,0,power,1::2,1]-teacher
    learned = observed["score"][B][:,power][:,:,1::2,1]-teacher[None]
    score = (learned-base[None])*(learned+base[None])
    nll = (observed["loglike"][D,0,power]-observed["loglike"][B][:,power])/DIM
    risk = np.stack((score,nll[...,1::2],nll[...,::2]),axis=-1).transpose(1,2,0,3)
    truth = m["exact_pair"][held]
    np.testing.assert_array_equal(mixture["heldout"],held)
    consistent(mixture["known_exact"],m["exact_pair"],"Known answer ancestry")
    mix = np.mean((mixture["pair"][B_m][:,held]-truth[None])**2,axis=(-2,-1)).transpose(1,2,0)
    zero = np.mean(truth**2,axis=(-2,-1))
    moment = observed["fourth_excess"][B][:,power].transpose(1,0,2)
    inputs = dict(fourth=moment,physical=risk,mixture=mix,zero=zero)
    archive = arrays(root/"power-inputs.npz")
    for name in inputs:
        consistent(archive[name],inputs[name],f"Paired power input {name}")
    for i,j in enumerate(seeds):
        s=published["methods"]["B"][str(j)]
        consistent(s["broad_fourth_mean"],moment[:,i].mean(axis=0),"Reported broad fourth means")
        consistent(s["broad_risk_mean"],risk[:,:,i].mean(axis=(0,1)),"Reported broad risk")
    power_policy = cfg["post_screen"]["power"]
    forecast = load(root/"power.json")
    demand(forecast["development_shape"]=={
        "physical_centers":len(moment),"physical_repeats":risk.shape[1],
        "mixture_centers":len(mix),"mixture_repeats":mix.shape[1]
    },"Development power shape receipt")
    legacy = runpy.run_path(str(SCRIPT_DIR/"verify-tdcii-v191-step028.py"))
    independent = legacy["independently_check_power"](dict(power=power_policy),inputs,forecast)
    from tdcii_step028_power import verify_power_contract
    demand(bool(verify_power_contract(power_policy)["passed"]),"Retained power implementation contract")
    thresholds = power_policy["thresholds"]
    formal = forecast["formal_rules"]
    for a,b in (("original_fourth_4_one_sided_tail","original_alpha"),
                ("expanded_fourth_8_one_sided_tail","expanded_alpha"),
                ("risk_24_one_sided_tail","risk_alpha"),
                ("mixture_max_abs_rmse_nat","mixture_abs"),("mixture_max_rmse_ratio_to_D","mixture_relative")):
        consistent(formal[a],thresholds[b],"Formal power threshold")
    consistent([formal["risk_upper_limits"][k] for k in ("P_ACC_AST_risk","P_excess_nll_per_dim","G_excess_nll_per_dim")],
               [thresholds[k] for k in ("acc_ast","p_nll","g_nll")],"Formal risk guardrails")
    demand(formal["paired_center_index_shared_across_seed_and_family"] and
           formal["both_complete_tensor_uppers_strictly_negative"]
           and formal["bootstrap_resamples"]==power_policy["moment_bootstrap_draws"],"Formal resampling contract")
    cap = min(.1,.7*np.sqrt(zero.mean()))
    model_rmse = np.sqrt(mix.mean(axis=(0,1)))
    consistent(model_rmse,forecast["development_mixture"]["seed_rmse_nat"],"Mixture RMSE")
    consistent(cap,forecast["development_mixture"]["applicable_rmse_ceiling_nat"],"Mixture limit")
    observed_coverage = []
    for family in ("L","E","physics_anchor","B","B_noDSM","E1_diagnostic"):
        idx = registered.index(family)
        for j,seed in enumerate(seeds):
            h = p["split"]==2
            obs = published["methods"][family][str(seed)]
            six = np.sqrt(np.mean((observed["k6"][idx,j,h,40:64]-p["physical_k6"][h,40:64])**2))
            tails = np.mean(np.abs(observed["tails"][idx,j,h]-p["tail_truth"][h]),axis=(0,1))
            consistent(six,obs["heldout_sixth_rmse"],"Sixth order diagnostic denominator")
            consistent(tails,obs["heldout_tail_mae"],"Tail diagnostic denominator")
        observed_coverage.append(family)
    result=dict(physical_candidate_replay=replayed,independent_forecast=independent,
                sixth_and_tail_models=observed_coverage,
                mixture_gate=dict(candidate_rmse=model_rmse.tolist(),ceiling=float(cap),
                                  passed=bool(np.max(model_rmse)<=cap)))
    return inputs,result


def check_attribution(root,cfg,p):
    """Verify amplitude overshoot and shape error using fixed trained strengths."""
    path=root/"amplitude-attribution.npz"
    a = arrays(path)
    out=arrays(root/"predictions.npz")
    document=load(root/"amplitude-attribution.json")
    demand(document["per_center_panel_sha256"]==sha256(path)
           and document["source_panel_sha256"]==sha256(root/"physical.npz")
           and document["checkpoint_receipt_sha256"]==sha256(root/"training.json"),"Attribution hash ancestry")
    demand(not document["held_streams_opened"] and not document["updated_models"],"Attribution changed inputs")
    demand(document["max_matched_cap_oracle_kkt"]<=cfg["dictionary"]["oracle_relative_kkt"],"Attribution oracle KKT")
    cap=2*cfg["dictionary"]["lambda_value"]*cfg["dictionary"]["delta_limit"]**4
    consistent(cap,document["learned_mass_cap"],"Attribution matched cap")
    tolerance = 1.e-12*cap
    demand(document["amplitude_tie_tolerance"]==tolerance,"Amplitude tie tolerance follows cap")
    np.testing.assert_array_equal(a["partition"],p["partition"])
    mask=p["partition"]==3
    n=p["tensor_norm_sq"]
    rows=[]
    for method in ("physics_anchor","B","B_noDSM"):
        j=list(out["model_names"]).index(method)
        seeds=["shared"] if method=="physics_anchor" else out["seeds"]
        for i,name in enumerate(seeds):
            key=f"{method}/{name}/"
            strength=out["strength"][j,i]
            total=strength.sum(axis=1)
            v=strength/total[:,None]
            vb=np.einsum("ij,ij->i",v,p["physical_b"])
            vv=np.einsum("ij,ijk,ik->i",v,p["oracle_gram"],v)
            optimum=np.clip(vb/vv,0.,cap)
            gap=(total-optimum)*(vv*(total+optimum)-2*vb)/n
            consistent(a[key+"learned_mass"],total,"Attribution learned strength against predictions")
            consistent(a[key+"same_shares_best_mass"],optimum,"Attribution analytic radial optimum")
            consistent(a[key+"amplitude_penalty_relative_to_physical_tensor"],gap,"Attribution radial penalty")
            shape=a[key+"share_penalty_relative_to_physical_tensor"]
            complete=a[key+"total_gap_to_matched_cap_oracle_relative_to_physical_tensor"]
            consistent(complete,gap+shape,"Attribution Gram closure")
            target=(total-optimum)>tolerance
            np.testing.assert_array_equal(a[key+"amplitude_overestimate"],target)
            demand(np.all(shape>=-1.e-9) and np.all(gap>=-1.e-9),"Attribution penalty must be nonnegative")
            rows.append(dict(method=method,seed=str(name),broad_overshoot=int(target[mask].sum()),
                             broad_amplitude_gap=float(gap[mask].mean()),
                             broad_shape_gap=float(shape[mask].mean())))
    return rows


def verify_percentile_arithmetic(exact,policy):
    """Independently recover exact-run Wilson and null binomial uncertainty."""
    from scipy.stats import beta,norm

    if exact["phase"]!="exact_paired_percentile":
        demand(not exact["passed"],"Incomplete percentile calibration claimed success")
        return
    n=exact["outer_draws"]
    demand(n==policy["simulation_draws"] and exact["bootstrap_draws_per_trial"]==policy["moment_bootstrap_draws"],
           "Exact percentile budget mismatch")
    endpoint_counts=exact["endpoint_null_counts"]
    null=np.array(exact["null_family_rejections"])
    for j,name in enumerate(("original","expanded","risk")):
        member=np.array(endpoint_counts[name])
        demand(null[j]>=member.max() and null[j]<=member.sum(),"Null family count incompatible with endpoints")
    k=exact["joint_success_count"]
    demand(0<=k<=n and np.all((null>=0)&(null<=n)),"Invalid exact calibration trial count")
    p=k/n
    consistent(p,exact["joint_pass_point"],"Exact bootstrap alternative pass rate")
    alpha=exact["mc_family_alpha"]/4
    demand(alpha==.05/4,"Exact trial uncertainty allocation changed")
    z=norm.isf(alpha)
    vd=z*z/n
    low=(p+vd*.5-z*np.sqrt((p*(1-p)+vd*.25)/n))/(1.+vd)
    upper=np.array([beta.isf(alpha,f+1,n-f) if f<n else 1. for f in null])
    consistent(low,exact["joint_pass_mc_lower"],"Exact bootstrap alternative MC lower")
    consistent(upper,exact["null_family_mc_upper"],"Exact bootstrap null MC upper")
    demand(exact["passed"]==bool(np.max(upper)<=.05 and low>=policy["required_joint_power"]),
           "Exact percentile bound eligibility mismatch")


def verify_conditional_disposition(root,cfg,decision,fit,power):
    """Check all final gates from their archived numeric inputs."""
    verifier_dir=Path(__file__).parent
    for name,digest in decision["code_sha256"].items():
        demand(sha256(verifier_dir/name)==digest,f"Executor artifact changed: {name}")
    demand(decision["phase"]=="complete" and decision["physical_calibration_executed"]
           and decision["dual_seed_retest_executed"],"Conditional disposition incomplete")
    for name,digest in decision["archives_sha256"].items():
        demand(sha256(root/name)==digest,f"Conditional archive changed: {name}")
    t = arrays(root/"timings.npz")
    cfg_cost = cfg["cost"]
    record = load(root/"cost-and-fixed-y.json")
    n = len(cfg["post_screen"]["methods"])
    demand(np.isfinite(t["milliseconds"]) & (t["milliseconds"]>0),"Invalid end-to-end cost")
    demand(t["milliseconds"].shape==(n,2,cfg_cost["call_centers"],2,cfg_cost["repetitions"]),
           "Registered timing shape")
    modes = np.asarray(t["model_names"])
    learned = np.isin(modes,["L","B","B_noDSM"])
    p95 = np.quantile(t["milliseconds"],.95,axis=(2,4))
    cases = t["cases"]
    np.testing.assert_array_equal(cases,np.flatnonzero(arrays(root/"physical.npz")["split"]==1))
    for i,name in enumerate(modes):
        chosen = np.flatnonzero(t["fd_measured"][i])
        expected = (0,6,12,23) if name=="E" else np.arange(len(cases))
        np.testing.assert_array_equal(chosen,expected)
        for j,seed in enumerate(t["seeds"]):
            arm = record["per_arm"][name][str(seed)]
            consistent(p95[i,j],arm["p95_ms"],"Measured candidate quantile")
            demand(arm["fixed_y_fd_centers"]==len(chosen),"Stated finite-difference scope")
            consistent(t["fd_error"][i,j,chosen].max(),arm["max_score_fd_error"],"Reported fixed-y error")
            consistent(t["fd_step_difference"][i,j,chosen].max(),arm["max_score_fd_two_step_difference"],
                       "Reported two-step sensitivity")
    measured_cost = bool(np.all(p95[learned]<=cfg_cost["p95_learned_full_ms"]))
    numerical = bool(max(np.max(t["fd_error"]),np.max(t["fd_step_difference"]))
                     <=cfg["numeric"]["parameter_score_fd_abs"] and
                     np.max(t["replay"])<=cfg["numeric"]["replay_abs"])
    p = arrays(root/"predictions.npz")
    constrained = np.isin(modes,["physics_anchor","B","B_noDSM"])
    numerical &= bool(np.max(p["delta"][constrained])<cfg["numeric"]["cap"]
                      and np.max(p["axis_error"][constrained])<=cfg["numeric"]["normalized_moment_abs"])
    demand(measured_cost==record["passed_cost"] and numerical==record["passed_numerics"],"Cost/numeric recomputation")
    scalar = load(root/"density-and-vp.json")
    scalar_checks = {"max_loglike_error":"replay_abs", "max_pair_error":"likelihood_pair_bias_allowance_nat",
                     "max_fixed_y_parameter_pair_error":"likelihood_pair_bias_allowance_nat",
                     "max_vp_data_score_fd_error":"vp_score_fd_abs", "max_moment_error":"normalized_moment_abs",
                     "max_quadrature_error":"normalized_moment_abs"}
    arms = [b for d in scalar["per_arm"].values() for m in d.values() for b in m.values()]
    demand(len(arms)==16 and scalar["physical_pairs_evaluated"]==scalar["mixture_pairs_evaluated"]==24
           and scalar["vp_signal_coefficients"]==[.15,.55,1.],"Numerical VP denominator")
    maxima = {k:max(b[k] for b in arms) for k in scalar_checks}
    for name,x in maxima.items():
        consistent(x,scalar["maxima"][name],"VP maximum")
    scalar_ok = all(maxima[k]<=cfg["numeric"][v] for k,v in scalar_checks.items())
    demand(scalar_ok==scalar["passed"],"VP numeric eligibility")
    numerical &= scalar_ok
    wall_parts=decision["wall_components_seconds"]
    for label in wall_parts:
        demand(np.isfinite(wall_parts[label]) and wall_parts[label]>=0.,"Invalid wall-time component")
    wall = sum(wall_parts.values())
    consistent(wall,decision["aggregate_wall_seconds"],"Global sequential wall accounting")
    screen = load(root/"screen.json")
    source = load(root/"physical-receipt.json")
    training = load(root/"training.json")
    observed_peak=max([screen["peak_rss_gib"],source["peak_rss_gib"]]+
                      [arm["peak_rss_gib"] for dom in training.values() for group in dom.values()
                       for arm in group.values()])
    demand(decision["peak_rss_gib"]>=observed_peak,"Aggregate RSS falls below constituent activities")
    consistent(wall_parts["dictionary"],screen["seconds"]["total"],"Registered screen elapsed time")
    if "physical" in wall_parts:
        consistent(wall_parts["physical"],source["seconds"]["total"],"Physical generator cost")
    if "training" in wall_parts:
        consistent(wall_parts["training"],fit["training_wall_seconds"],"Training/replay wall time")
    cost = (measured_cost and wall<=cfg_cost["pipeline_wall_seconds"]
            and decision["peak_rss_gib"]<=cfg_cost["peak_rss_gib"]
            and fit["max_fit_wall_seconds"]<=cfg_cost["arm_wall_seconds"])
    forecast = power["independent_forecast"]
    preliminary = dict(numerical=numerical,cost=cost,
                       known_mixture_both_seeds=power["mixture_gate"]["passed"],
                       credible_power=forecast["minimum_eligible_size"] is not None)
    percentile = root/"percentile-validation.json"
    can_nominate = bool(preliminary["numerical"] and preliminary["known_mixture_both_seeds"]
                        and preliminary["credible_power"]
                        and wall-wall_parts.get("percentile_validation",0.)
                        <=cfg_cost["pipeline_wall_seconds"]
                        and measured_cost and decision["peak_rss_gib"]<=cfg_cost["peak_rss_gib"]
                        and fit["max_fit_wall_seconds"]<=cfg_cost["arm_wall_seconds"])
    if can_nominate:
        demand(percentile.exists(),"Positive candidate lacks exact percentile calibration")
        exact = load(percentile)
        demand(exact["physical_centers"]==forecast["minimum_eligible_size"],"Percentile size mismatch")
        verify_percentile_arithmetic(exact,cfg["post_screen"]["power"])
        calibrated = bool(exact["passed"])
        if exact["phase"]=="budget_exhausted":
            demand(exact["completed_outer_draws"]<exact["planned_outer_draws"] and not calibrated,
                   "Budget stop cannot grant admission")
        if calibrated:
            demand(exact["bootstrap_draws_per_trial"]>=16000 and exact["joint_pass_mc_lower"]>=.8
                   and max(exact["null_family_mc_upper"])<=.05,"Failed exact percentile MC bound")
    else:
        demand(not percentile.exists(),"Unpromising candidate advanced to exact percentile")
        calibrated=None
    gates = dict(preliminary,exact_percentile_calibration=calibrated)
    demand(gates==decision["gates"],"Final gates do not match archive")
    demand(decision["eligible_for_step029"]==all(gates.values()),"Final eligibility disagrees with gate")
    demand((decision["screening_sample_lock"] is not None)==all(gates.values()),"Invalid formal sample lock")
    return dict(gates=gates,all_passed=all(gates.values()),p95_learned_ms=float(p95[learned].max()),
                density_and_vp_maxima=maxima,reserved_streams_opened=False)



def audit_source_dictionary(root,cfg):
    """Rebuild raw catalogue candidates and independently contract the phase law."""
    from sgwb_diffusion.physics.foreground import target_band_power
    from tdcii_budget_data import library

    p = arrays(root/"screen-data.npz")
    past = arrays(OLD_ROOT/"v191-step027/panel.npz")
    batches,_,source_ids,_,basis,*_ = library(dict(observation=cfg["observations"]),p["scale"],past["anchor_selection"])
    np.testing.assert_array_equal(source_ids,p["source_ids"])
    previous = runpy.run_path(str(SCRIPT_DIR/"verify-tdcii-v191-step028.py"))
    f = arrays(KERNEL)
    representatives = np.flatnonzero(p["partition"]==0)[cfg["dictionary"]["representative_train_indices"]]

    def coordinates(row):
        x = p["theta"][row]
        band_power = target_band_power(f["band_edges_hz"],x[2:6],f["hubble_si"].item(),
                                      f["reference_frequency_hz"].item(),order=int(f["quadrature_order"]))
        ratio = band_power[f["populated_band_indices"]]/f["uncut_catalogue_power"]
        covariance = previous["independent_covariance"](f,p["scale"],x)
        low = np.linalg.cholesky(covariance)
        chart = solve_triangular(low.T,basis,lower=False)
        return chart,np.sqrt(ratio)

    transforms, amps = map(np.stack,zip(*(coordinates(i) for i in representatives),strict=True))
    precision = transforms @ transforms.transpose(0,2,1)
    mass = p["norm2_true"][representatives]
    pools = [[],[],[]]
    support = np.tile(np.repeat([0,0,1,1,2],6),2)
    offset=0
    for band,cols,cos,sin in batches:
        ids=np.arange(offset,offset+len(cos))
        offset += len(cos)
        cov=precision[:,cols[:,None],cols]
        for phase,local in enumerate((cos,(cos+sin)/np.sqrt(2.),sin,(sin-cos)/np.sqrt(2.))):
            strength = np.sum(((local@cov)*local[None]).sum(-1)**2 * (amps[:,band]**4/mass)[:,None],axis=0)/6
            keep=np.lexsort((ids,-strength))[:cfg["dictionary"]["shortlist_per_support"]]
            x=np.zeros((len(keep),DIM))
            x[:,cols]=local[keep]
            pools[support[cols[0]]].append((strength[keep],ids[keep],np.full(len(keep),phase),x))
    pool=[]
    count = cfg["dictionary"]["shortlist_per_support"]
    for k,source in enumerate(pools):
        strength,labels,phases,geometry=map(np.concatenate,zip(*source,strict=True))
        shortlist=np.lexsort((phases,labels,-strength))[:count]
        pool.append((strength[shortlist],labels[shortlist],phases[shortlist],
                     geometry[shortlist],np.full(count,k)))
    strength,labels,phases,geometry,groups=map(np.concatenate,zip(*pool,strict=True))
    normalized=geometry/np.linalg.norm(geometry,axis=1,keepdims=True)
    for w in normalized:
        w *= np.sign(w[np.argmax(np.abs(w))])
    order = np.lexsort((phases,labels,-strength))
    selected = []
    for k in order:
        if not selected or np.all(np.abs(normalized[selected]@normalized[k])<1.-1.e-10):
            selected.append(k)
    consistent(strength[selected],p["pool_mass_score"],"Independent source phase shortlist weights")
    np.testing.assert_array_equal(labels[selected],p["pool_source_index"])
    np.testing.assert_array_equal(phases[selected],p["pool_phase_index"])
    np.testing.assert_array_equal(groups[selected],p["pool_group"])
    consistent(normalized[selected],p["pool_templates"],"Independent shortlist directions")
    gram = np.zeros_like(p["pursuit_gram"])
    tensor = np.zeros_like(p["pursuit_target"])
    for t,am,n in zip(transforms,amps,mass,strict=True):
        hats = normalized[selected]@t
        hats /= np.linalg.norm(hats,axis=1,keepdims=True)
        gram += (hats@hats.T)**4/n
        pull=t@hats.T
        for band,cols,cos,sin in batches:
            shared=pull[cols]*am[band]
            variance = (cos@shared)**2+(sin@shared)**2
            tensor += .375*np.einsum("ij,ij->j",variance,variance)/n
    consistent(gram/6,p["pursuit_gram"],"Independent shortlist pursuit Gram")
    consistent(tensor/6,p["pursuit_target"],"Independent shortlist pursuit target")
    tested = [int(representatives[0]),int(p["timing_rows"][0]),int(p["timing_rows"][-1])]
    worst=0.
    for i in tested:
        chart,amp = coordinates(i)
        directions = np.vstack((p["directions"],p["axes"][i]))
        pull = chart @ directions.T
        quad = np.zeros(len(directions))
        K = np.zeros((DIM,DIM))
        for band,cols,cos,sin in batches:
            v = chart[cols]*amp[band]
            a,b = cos@v,sin@v
            A,B,AB=a*a,b*b,a*b
            Q = A+B
            K -= .125*(Q.T@Q+2*(A.T@A+B.T@B+2*AB.T@AB))
            pv = pull[cols]*amp[band]
            square = (cos@pv)**2+(sin@pv)**2
            quad -= .375*np.einsum("ij,ij->j",square,square)
        ref=np.r_[p["true_k4"][i],-p["b"][i]]
        consistent(ref,quad,"Independent continuous phase contraction")
        consistent(K,p["true_K"][i],"Independent fourth slice matrix")
        worst=max(worst,float(np.max(np.abs(ref-quad))),float(np.max(np.abs(K-p["true_K"][i]))))
    return dict(pool_atoms=len(selected),physical_source_count=len(source_ids),replayed_pool_representatives=len(mass),
                phase_contraction_checked_rows=tested,phase_tensor_max_abs=worst)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir",type=Path,required=True)
    parser.add_argument("--write-receipt",type=Path)
    parser.add_argument("--stage",choices=("screen","conditional"),default="screen")
    parser.add_argument("--rebuild-sources",action="store_true")
    args = parser.parse_args()
    cfg, decision, receipt = audit_stage_one(args.verify_dir)
    if args.rebuild_sources:
        receipt["source_dictionary"] = audit_source_dictionary(args.verify_dir,cfg)
    if args.stage == "conditional":
        demand(receipt["selected_rank"] is not None,"No passing dictionary")
        demand(decision["phase"]=="complete","The conditional execution receipt is still pending")
        physical, receipt["physical_panel"] = check_physical_retest(args.verify_dir,cfg)
        mixture, receipt["mixture_panel"] = verify_mixture_retest(args.verify_dir,cfg)
        receipt["training"] = verify_fits(args.verify_dir,cfg)
        _,receipt["power"] = audit_prediction_power(args.verify_dir,cfg,physical,mixture)
        receipt["amplitude_attribution"] = check_attribution(args.verify_dir,cfg,physical)
        receipt["final_gate"] = verify_conditional_disposition(args.verify_dir,cfg,decision,receipt["training"],receipt["power"])
    body = json.dumps(receipt,ensure_ascii=False,indent=2)+"\n"
    if args.write_receipt is not None:
        args.write_receipt.write_text(body)
    print(body,end="")


if __name__=="__main__":
    main()
