#!/usr/bin/env python3
"""Independently audit normalized-product likelihoods and projections for 02.8."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.fft import dct
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

DIMENSION = 60
RESERVED = (2612691904, 2612691905)


def demand(condition, label):
    if not np.all(condition):
        raise ValueError(label)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def load_json(path):
    return json.loads(Path(path).read_text())


def binds_git(path, revision):
    captured = subprocess.check_output(["git", "show", f"{revision}:{path}"])
    demand(captured == Path(path).read_bytes(), "Registered protocol differs from frozen Git object")


def weighted_pairs(delta, mixing, projected, tangent=None, projected_tangent=None):
    """Use direct Gaussian component logs and responsibilities to replay the correction.

    Last axis indexes the orthonormal mixture axes, the previous axis indexes
    observations. Displacements are fixed for all observations at one center.
    """
    delta = np.asarray(delta, dtype=float)
    projected = np.asarray(projected, dtype=float)
    demand(np.isfinite(delta) & (delta >= 0) & (delta < 1), "Nonfinite or invalid mixture displacement")
    var = 1 - delta**2
    centers = delta[:, None]*np.array([-1., 1.])
    adjusted = projected[..., None] - centers
    components = -.5*(np.log(var)[:, None]+adjusted**2/var[:, None])
    axis_log = logsumexp(components, axis=-1)-np.log(2.)+.5*projected**2
    block = axis_log.sum(axis=-1)
    overall = block if mixing == 1 else np.logaddexp(np.log1p(-mixing), np.log(mixing)+block)
    if tangent is None:
        return overall
    resp = np.exp(components-logsumexp(components, axis=-1)[..., None])
    p_x = projected - (resp*adjusted).sum(axis=-1)/var
    dvar = -2*delta
    p_delta = (resp*(adjusted*np.array([-1., 1.])/var[:, None]
                     + .5*dvar[:, None]*(adjusted**2/var[:, None]-1)/var[:, None])).sum(axis=-1)
    local_score = np.einsum("nr,nkr->nk", p_x, projected_tangent)
    local_score += p_delta @ tangent.T
    return overall, np.exp(np.log(mixing)+block-overall)[:, None]*local_score


def projected_moments(delta, mixing, axes, projections, true_k4_on_axes):
    """Independently contract all projections and the complete fourth tensor."""
    axes = np.asarray(axes)
    demand(axes.shape[0] == DIMENSION and delta.shape == (axes.shape[1],), "Axis shape")
    np.testing.assert_allclose(axes.T@axes, np.eye(len(delta)), rtol=0, atol=2e-12)
    a = 2*mixing*delta**4
    projected = projections @ axes
    k4 = -np.sum(projected**4*a, axis=-1)
    k6 = 16*mixing*np.sum(projected**6*delta**6, axis=-1)
    # A general Gram contraction makes accidental axis nonorthogonality visible.
    gram4 = (axes.T @ axes)**4
    tensor_excess = a@(gram4@a)+2*a@true_k4_on_axes
    return k4, k6, float(tensor_excess)


def folded_tails(delta, axes, directions, mixing):
    """Integrate folded normal components by CDF in each prescribed direction."""
    r = len(delta)
    indices = np.arange(2**r, dtype=np.uint32)
    signs = (2*((indices[:, None] >> np.arange(r, dtype=np.uint32)) & 1)
             .astype(np.int8) - 1)
    results = []
    for p in directions@axes:
        rates = p*delta
        means = signs.astype(float)@rates
        var = 1-rates@rates
        demand(var > 0, "Nonpositive projected component variance")
        sigma = np.sqrt(var)

        def survival(x):
            folded = ndtr((means-x)/sigma)+ndtr((-means-x)/sigma)
            return 2*(1-mixing)*ndtr(-x) + mixing*folded.mean()

        q95 = brentq(lambda x: survival(x)-.05, 0., 12., xtol=1e-13)
        q99 = brentq(lambda x: survival(x)-.01, 0., 12., xtol=1e-13)
        results.append([q95, q99, survival(3.)])
    return np.asarray(results)


def whiten_fixed_observation(covariance, covariance_dot, observations, basis):
    """Kernel-independent Cholesky tangent in fixed raw observation coordinates."""
    lo = np.linalg.cholesky(covariance)
    z = solve_triangular(lo, observations.T, lower=True).T
    tangents = []
    for derivative in covariance_dot:
        local = solve_triangular(lo, derivative, lower=True)
        local = solve_triangular(lo, local.T, lower=True).T
        S = np.tril(local, -1) + .5*np.diag(np.diag(local))
        tangents.append(-z@S.T@basis)
    return z@basis, np.stack(tangents, axis=1)


def gaussian_axis_ratio(projected, mean, variance, d_projected=None,
                        d_mean=None, d_variance=None):
    """Raw Gaussian-versus-reference ratio in independent learned axes."""
    demand(np.isfinite(variance) & (variance > 0), "Nonpositive affine variance")
    centered = projected - mean
    ratio = .5*(projected**2-centered**2/variance-np.log(variance)).sum(axis=-1)
    if d_projected is None:
        return ratio
    d_data = projected - centered/variance
    d_loc = centered/variance
    d_scale = .5*(centered**2/variance-1)/variance
    deriv = (np.einsum("nr,nkr->nk", d_data, d_projected) +
             d_loc@d_mean.T + d_scale@d_variance.T)
    return ratio, deriv


def mixture_pair_gate(predicted, oracle, reference):
    """Recompute the known-mixture signed near/far RMSE gate for each seed."""
    predicted, oracle, reference = map(np.asarray, (predicted, oracle, reference))
    demand(predicted.shape[1:] == oracle.shape == reference.shape, "Known mixture dimensions")
    demand(np.isfinite(predicted) & np.isfinite(oracle) & np.isfinite(reference),
           "Nonfinite known-mixture pair")
    base = float(np.sqrt(np.mean((reference - oracle)**2)))
    rmse = np.sqrt(np.mean((predicted-oracle[None])**2, axis=tuple(range(1,predicted.ndim))))
    limit = min(.10, .70*base)
    return dict(baseline_rmse_nat=base, limit_nat=limit, seed_rmse_nat=rmse.tolist(),
                passed=(rmse <= limit).tolist())


def independent_covariance(kernel, scale, theta):
    """Rebuild the finite-window reference with the public band-power formula."""
    from sgwb_diffusion.physics.foreground import target_band_power

    kernel = dict(kernel)
    center = np.asarray(theta)
    indices = kernel["populated_band_indices"]
    power = target_band_power(kernel["band_edges_hz"], center[2:6], kernel["hubble_si"].item(),
                              kernel["reference_frequency_hz"].item(), order=int(kernel["quadrature_order"]))
    ratio = power[indices]/kernel["uncut_catalogue_power"]
    foreground = np.tensordot(ratio, kernel["band_covariance"], axes=1)
    f = kernel["freq"]
    x = f/10**center[9]
    spectrum = 10**center[6]*(f/.001)**center[7] + 10**center[8]*x**3*(7/(4+3*x*x))**3.5
    transfer = kernel["transfer"]
    joint = np.einsum("af,fij,bf->aibj", transfer.conj(),
                      spectrum[:,None,None]*kernel["gw"].conj(), transfer, optimize=True)
    sky = joint.real.reshape(DIMENSION, DIMENSION)/(kernel["n"].item()*kernel["dt"].item())
    cov = center[0]**2*kernel["acc"] + center[1]**2*kernel["oms"] + foreground + sky
    return (cov+cov.T)/2/scale[:, None]/scale


def dense_loglike(cov, fixed_scale, observations):
    """Return raw likelihood including the fixed-scale Jacobian."""
    lower = np.linalg.cholesky(cov)
    z = solve_triangular(lower, observations.T, lower=True).T
    loglike = -.5*(DIMENSION*np.log(2*np.pi)+np.sum(z*z, axis=-1))
    loglike -= np.log(np.diag(lower)).sum()+np.log(fixed_scale).sum()
    return loglike, z


def affine_parameters(features, feature_tangents, state):
    """Rebuild the registered zero-mean Gaussian affine L scale."""
    pre = features@state["variance_weight"]+state["variance_bias"]
    a = np.tanh(pre)
    variance = np.exp(.7*a)
    d_var = .7*variance*(1-a*a)*(feature_tangents@state["variance_weight"])
    return variance, d_var


def product_parameters(features, feature_tangents, state, cap):
    """Rebuild the two-branch displacement and its parameter derivative."""
    h = np.tanh(features@state["hidden_in"]+state["hidden_bias"])
    d_h = (feature_tangents@state["hidden_in"])*(1-h*h)
    logits = features@state["linear"]+state["logit_bias"]+h@state["hidden_out"]
    p = np.exp(-np.logaddexp(0., -logits))
    d_pre = feature_tangents@state["linear"]+d_h@state["hidden_out"]
    return cap*p, cap*p*(1-p)*d_pre


def known_mixture_density(projected, features, axis):
    """Fixed-coordinate one-component oracle for held-out mixture pairs."""
    deltas = .72+.24*np.tanh(2*(features@axis))
    comp = np.stack((projected+deltas, projected-deltas), axis=-1)
    var = 1-deltas**2
    ll = -.5*(comp**2/var[..., None]+np.log(var[..., None]))
    return (logsumexp(ll, axis=-1)-np.log(2.)+.5*projected**2)


def audit_projection_families(cfg, p, output, parent, model_weights):
    """Replay fitted density, score, tensor and tails using saved weights."""
    width = np.ptp(cfg["bounds"], axis=1)
    low = np.asarray(cfg["bounds"])[:,0]
    features = 2*(p["theta"]-low)/width - 1
    feature_tangents = 2*parent["directions"]/width
    evaluation_dirs = p["white_directions"]
    dirs = np.vstack((evaluation_dirs,p["training_directions"]))
    chosen = np.array(cfg["experiments"]["physical"]["axes_indices"])
    axes = parent["white_directions"][chosen].T
    np.testing.assert_array_equal(evaluation_dirs[:100], parent["white_directions"])
    np.testing.assert_array_equal(p["axes"], axes)
    np.testing.assert_allclose(axes.T@axes, np.eye(len(chosen)), rtol=0, atol=2e-12)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1., rtol=0, atol=2e-12)
    demand(p["z"].shape == (*p["valid"].shape,DIMENSION), "Physical z shape")
    demand(p["dz"].shape == (*p["valid"].shape,len(feature_tangents),DIMENSION),
           "Physical fixed-y tangent shape")
    demand(p["physical_k4"].shape == p["physical_k6"].shape == (len(features),len(dirs)),
           "Projected truth shape")
    demand(p["physical_K"].shape == (len(features),DIMENSION,DIMENSION),
           "Fourth slice shape")
    np.testing.assert_allclose(np.diagonal(p["physical_K"], axis1=-2, axis2=-1),
                               p["physical_k4"][:,:DIMENSION], rtol=0, atol=2e-12)
    demand(np.isfinite(p["tensor_norm_sq"]) & (p["tensor_norm_sq"] >= 0), "Truth tensor norm")
    tail_indices = parent["tail_roles"]
    tol = cfg["numerical"]["replay_abs"]
    gates = {}
    for method in ("D","E","E1_diagnostic"):
        m = cfg["models"].index(method)
        for field in ("loglike","score","k4","k6","tails","fourth_excess"):
            np.testing.assert_allclose(output[field][m,0], output[field][m,1], atol=tol, rtol=0)
    d = cfg["models"].index("D")
    for key, source in (("loglike","reference_log"),("score","reference_score")):
        np.testing.assert_allclose(output[key][d,0][p["valid"]],p[source][:,0][p["valid"]],atol=tol,rtol=0)
    for j, method in enumerate(cfg["models"]):
        if method in ("D","L"):
            for field in ("k4","k6"):
                np.testing.assert_array_equal(output[field][j],0.)
            np.testing.assert_array_equal(output["fourth_excess"][j],0.)
        if method in ("D","E","E1_diagnostic"):
            continue
        for seed_index, seed in enumerate(cfg["streams"]["initialization"]):
            state = model_weights["physical",method,seed]
            gaps = dict(likelihood=0., parameter_score=0., k4=0., k6=0., tails=0.)
            for i, q in enumerate(features):
                typ = (j,seed_index,i)
                mask = p["valid"][i]
                z = p["z"][i,mask]@axes
                dz = p["dz"][i,mask]@axes
                if method == "L":
                    variance,dv = affine_parameters(q,feature_tangents,state)
                    np.testing.assert_allclose(output["variance"][typ],variance,rtol=0,atol=tol)
                    corr, sc = gaussian_axis_ratio(z,np.zeros(len(variance)),variance,
                                                   dz,np.zeros_like(dv),dv)
                else:
                    delta, ddelta = product_parameters(q,feature_tangents,state,cfg["numerical"]["cap"])
                    np.testing.assert_allclose(output["delta"][typ],delta,rtol=0,atol=tol)
                    mixing = cfg["experiments"]["physical"]["lambda_value"]
                    corr, sc = weighted_pairs(delta,mixing,z,ddelta,dz)
                    k4,k6,_ = projected_moments(delta,mixing,axes,dirs,p["physical_k4"][i,chosen])
                    gaps["k4"] = max(gaps["k4"],float(np.max(np.abs(output["k4"][typ]-k4[:output["k4"].shape[-1]]))))
                    gaps["k6"] = max(gaps["k6"],float(np.max(np.abs(output["k6"][typ]-k6[:output["k6"].shape[-1]]))))
                gaps["likelihood"] = max(gaps["likelihood"],float(np.max(np.abs(
                    p["reference_log"][i,0,mask]+corr-output["loglike"][typ][mask]))))
                gaps["parameter_score"] = max(gaps["parameter_score"],float(np.max(np.abs(
                    p["reference_score"][i,0,mask]+sc-output["score"][typ][mask]))))
                if p["split"][i] == 2:
                    if method == "L":
                        v = 1+(dirs[tail_indices]@axes)**2@(variance-1)
                        unit = np.array([1.9599639845400545,2.5758293035489004])
                        tail = np.column_stack((np.sqrt(v[:,None])*unit,2*ndtr(-3./np.sqrt(v))))
                    else:
                        tail = folded_tails(delta,axes,dirs[tail_indices],mixing)
                    gaps["tails"] = max(gaps["tails"],float(np.max(np.abs(output["tails"][typ]-tail))))
            demand(max(gaps.values()) <= tol, f"Independent likelihood and moment replay differs for {method} {seed}: {gaps}")
            gates[f"{method}-{seed}"] = gaps
    return gates


def check_forecast(config, decision, forecast):
    """Verify that current readiness does not supersede a failed power or risk screen."""
    limits = config["power"]
    requested = forecast["sample_lock"]
    demand(forecast["pass"] == (requested is not None),"Forecast gate flag")
    if requested is not None:
        demand(requested["physical_centers"] in limits["physical_sizes"], "Unregistered physical pilot size")
        demand(requested["physical_repeats_per_law"] == limits["physical_repeats"], "Unregistered physical realizations")
        demand(requested["joint_power_wilson_lower_one_sided95"] >= limits["required_joint_power"], "Power lower bound below target")
        demand(requested["mixture_centers"] >= limits["mixture_min_centers"], "Unregistered known mixture size")
    readiness = bool(decision["eligible_for_step029"])
    if readiness:
        demand(requested is not None, "02.9 cannot open without an exact sample size")
    demand(decision["formal_step03"] is False, "Formal item 03 must stay sealed")
    return readiness


def state_digest(state):
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode("ascii")+b"\0")
        h.update(np.ascontiguousarray(state[name],dtype="<f8").tobytes())
    return h.hexdigest()


def stream_digests(cfg, training_rows, index):
    """Replay append order and numeric representation of matched fit randomness."""
    training = cfg["training"]
    streams = cfg["streams"]
    batches = np.random.Generator(np.random.PCG64(streams["batches"][index]))
    noise = np.random.Generator(np.random.PCG64(streams["perturbations"][index]))
    digest_batch, digest_noise = hashlib.sha256(), hashlib.sha256()
    for _ in range(training["steps"]):
        n = training["batch_size"]
        ix = batches.integers(training_rows, size=n, dtype=np.int64)
        time = noise.uniform(training["schedule"]["time_min"],1.,n)
        innovations = noise.standard_normal((n,DIMENSION))
        digest_batch.update(np.ascontiguousarray(ix,dtype="<i8").tobytes())
        digest_noise.update(np.ascontiguousarray(time,dtype="<f8").tobytes())
        digest_noise.update(np.ascontiguousarray(innovations,dtype="<f8").tobytes())
    return digest_batch.hexdigest(), digest_noise.hexdigest()


def audit_fits(cfg, receipts, model_weights):
    """Require all registered fit receipts and verify losses, weights and draw digests."""
    training = cfg["training"]
    domains = training["fit_domains"]
    init_seeds = cfg["streams"]["initialization"]
    names = ["dsm", "nll", "parameter", "diag", "mixed", "projection", "tensor"]
    demand(len(receipts) == len(domains)*len(init_seeds)*len(training["methods"]),
           "Training receipt full denominator")
    fits = {(r["domain"],r["method"],r["seed"]):r for r in receipts}
    demand(len(fits) == len(receipts), "Repeated fit receipt")
    max_loss_error = 0.
    max_seconds = 0.
    for i, domain in enumerate(domains):
        if domain == "physical":
            expect = (cfg["experiments"]["physical"]["train_centers"] *
                      cfg["experiments"]["physical"]["pairs_per_train_center"])
        else:
            expect = cfg["experiments"]["mixture"]["counts"][0]*cfg["experiments"]["mixture"]["repeats"]
        batch, noise = stream_digests(cfg,expect,i)
        reference_scales = fits[domain,"B",init_seeds[0]]["scales"]
        for seed in init_seeds:
            architecture = fits[domain,"B",seed]
            ablation = fits[domain,"B_noDSM",seed]
            demand(architecture["initial_sha256"] == ablation["initial_sha256"], "B/noDSM initializer drift")
            demand(architecture["parameter_count"] == ablation["parameter_count"], "B/noDSM size drift")
            for arm in training["methods"]:
                key = domain,arm,seed
                result = fits[key]
                demand(result["train_rows"] == expect, f"Training rows for {key}")
                demand(result["updates"] == training["steps"], f"Update budget for {key}")
                demand(result["batch_sha256"] == batch and result["perturbations_sha256"] == noise,
                       f"PCG64 training replay for {key}")
                demand(result["scales"] == reference_scales, f"Paired scales differ for {key}")
                policy = training["loss"].copy()
                if arm == "B_noDSM":
                    policy["dsm"] = 0.
                demand(result["weights"] == policy, f"Loss ablation for {key}")
                demand(result["loss_names"] == ["weighted_total",*names], f"Loss term names for {key}")
                values = np.asarray(result["losses"])
                demand(values.shape == (training["steps"],len(names)+1) and np.isfinite(values).all(),
                       f"Missing fit loss replay for {key}")
                total = values[:,1:] @ [policy[name] for name in names]
                e = float(np.max(np.abs(total-values[:,0])))
                np.testing.assert_allclose(values[:,0],total,atol=1e-10,rtol=1e-13)
                max_loss_error = max(max_loss_error,e)
                state = model_weights[key]
                rank, width = training["rank"], training["hidden"]
                expected_shapes = ({"variance_weight":(10,rank),"variance_bias":(rank,)} if arm == "L"
                                   else {"linear":(10,rank),"logit_bias":(rank,),"hidden_in":(10,width),
                                         "hidden_bias":(width,),"hidden_out":(width,rank)})
                demand({k:v.shape for k,v in state.items()} == expected_shapes, f"Independent architecture {key}")
                demand(result["parameter_count"] == sum(v.size for v in state.values()), f"Model size for {key}")
                demand(result["ema_sha256"] == state_digest(state), f"EMA payload changed for {key}")
                seconds = result["wall_seconds"]
                demand(np.isfinite(seconds) and seconds>0, f"Fit timing for {key}")
                max_seconds = max(max_seconds,seconds)
        demand(fits[domain,"B",init_seeds[0]]["initial_sha256"] != fits[domain,"B",init_seeds[1]]["initial_sha256"],
               f"Seed initialization duplicated for {domain}")
        demand(fits[domain,"B",init_seeds[0]]["ema_sha256"] != fits[domain,"B",init_seeds[1]]["ema_sha256"],
               f"Seed weights duplicated for {domain}")
    return dict(fits=len(fits), weighted_loss_replay_abs=max_loss_error,
                maximum_fit_wall_seconds=max_seconds,
                fit_cost_pass=max_seconds <= cfg["cost"]["arm_wall_seconds"])


def audit_physical_identity(cfg,p,parent):
    """Compare reused IDs, coordinates and observations, replay the new interior centers."""
    physical = cfg["experiments"]["physical"]
    n = len(parent["theta"])
    w = np.ptp(cfg["bounds"],axis=1)
    lo = np.asarray(cfg["bounds"])[:,0]
    quantiles = physical["power_q_interval"]
    expected = np.random.Generator(np.random.PCG64(cfg["streams"]["physical_power_centers"])).uniform(
        *quantiles,(physical["power_centers"],len(lo)))
    expected = lo+expected*w
    demand(len(p["theta"]) == n+len(expected), "Physical panel denominator")
    np.testing.assert_array_equal(p["theta"][:n],parent["theta"])
    np.testing.assert_array_equal(p["split"][:n],parent["split"])
    np.testing.assert_allclose(p["theta"][n:],expected,rtol=1e-14,atol=2e-14)
    np.testing.assert_array_equal(p["split"][n:],3)
    for key in ("tune_centers","holdout_centers"):
        part = 1 if key == "tune_centers" else 2
        use = parent["split"] == part
        demand(use.sum() == physical[key], f"Reused partition size for {key}")
        for name in ("obs","teacher"):
            np.testing.assert_allclose(p[name][:n][use,:4],parent[name][use],rtol=0,atol=0)
    count = p["valid"].sum(axis=1)
    expected_count = np.asarray([2 * (physical["pairs_per_train_center"] if part == 0 else
                                     physical["power_pairs_per_center"] if part == 3 else 2)
                                 for part in p["split"]])
    np.testing.assert_array_equal(count,expected_count)
    np.testing.assert_array_equal(p["valid"],np.arange(p["valid"].shape[1]) < count[:,None])
    if "layer" in p:
        np.testing.assert_array_equal(p["layer"][:n],parent["layer"])
    lo = np.asarray(cfg["bounds"])[:,0]
    hi = np.asarray(cfg["bounds"])[:,1]
    demand(np.isfinite(p["theta"]) & (p["theta"] >= lo) & (p["theta"] <= hi), "Physical priors")
    all_streams = [v for k,payload in cfg["streams"].items() if k != "sealed"
                   for v in (payload if isinstance(payload,list) else [payload])]
    demand(len(set(all_streams)) == len(all_streams) and not set(all_streams)&set(RESERVED),
           "Random stream overlap")
    return dict(centers=len(p["theta"]), observations=int(count.sum()),
                by_partition=np.bincount(p["split"],minlength=4).tolist())


def audit_mixture(cfg, m):
    """Replay every synthetic draw, exact marginal, pairs and latent teacher."""
    design = cfg["experiments"]["mixture"]
    counts = design["counts"]
    n = sum(counts)
    repeat = design["repeats"]
    streams = cfg["streams"]
    q = np.concatenate([np.random.Generator(np.random.PCG64(seed)).uniform(
        *design["q_interval"], size=(sz,10))
        for seed,sz in zip(streams["mixture_centers"],counts,strict=True)])
    np.testing.assert_array_equal(m["q"],q)
    partition = np.repeat(np.arange(len(counts)),counts)
    np.testing.assert_array_equal(m["split"],partition)
    direction = m["q_tangent"][1]
    axis = direction/np.linalg.norm(direction)
    np.testing.assert_allclose(m["axis"],axis,atol=2e-15,rtol=0)
    pair_q = q[:,None,None]+np.asarray(design["offsets"])[None,None,:,None]*m["q_tangent"][None,:3,None]
    np.testing.assert_array_equal(m["pair_q"],pair_q)
    mu = .72+.24*np.tanh(2*q@axis)
    var = 1-mu**2
    signs = []
    z_rows = []
    for sp,seed in enumerate(streams["mixture_realizations"]):
        rng = np.random.Generator(np.random.PCG64(seed))
        sz = counts[sp]
        draws = rng.standard_normal((sz,repeat,DIMENSION))
        sign = rng.integers(0,2,size=(sz,repeat))*2-1
        draws[...,0] = mu[partition==sp,None]*sign+np.sqrt(var[partition==sp,None])*draws[...,0]
        signs.append(sign)
        z_rows.append(draws)
    z = np.concatenate(z_rows)
    sign = np.concatenate(signs)
    np.testing.assert_array_equal(m["sign"],sign)
    np.testing.assert_allclose(m["z"],z,atol=2e-15,rtol=0)
    np.testing.assert_allclose(m["mean"],mu,atol=2e-15,rtol=0)
    dense = -.5*(DIMENSION*np.log(2*np.pi)+np.sum(z*z,axis=-1))
    ratio = known_mixture_density(z[...,0],q[:,None],axis)
    pairs = known_mixture_density(z[...,0,None,None],pair_q[:,None],axis)-ratio[...,None,None]
    np.testing.assert_allclose(m["dense"],dense,atol=2e-12,rtol=0)
    np.testing.assert_allclose(m["exact"],dense+ratio,atol=2e-12,rtol=0)
    np.testing.assert_allclose(m["exact_pair"],pairs,atol=2e-12,rtol=0)
    scores = []
    h = 1e-5
    for sign_d in (-1.,1.):
        qnode = q[:,None,:]+sign_d*h*m["q_tangent"]
        node_mu = .72+.24*np.tanh(2*qnode@axis)
        v = 1-node_mu**2
        error = z[...,0,None]-sign[...,None]*node_mu[:,None,:]
        scores.append(-.5*(error**2/v[:,None]+np.log(v[:,None])))
    numerical = (scores[1]-scores[0])/(2*h)
    max_score_gap = float(np.max(np.abs(numerical-m["score"])))
    np.testing.assert_allclose(m["score"],numerical,atol=2e-6,rtol=0)
    basis = dct(np.eye(DIMENSION),type=2,norm="ortho",axis=0).T
    physical_chart = m["z"]@basis.T
    hashes = [hash_value(row) for row in physical_chart.reshape(-1,DIMENSION)]
    np.testing.assert_array_equal(m["observation_hashes"],hashes)
    demand(len(set(hashes)) == len(hashes),"Known-mixture observational duplicate")
    return dict(centers=n, observations=n*repeat, max_latent_score_fd_abs=max_score_gap,
                max_oracle_pair_difference=float(np.max(np.abs(m["exact_pair"]-pairs))))


def audit_physical_whitening(cfg,p):
    """Reconstruct dense covariance, whitening and fixed-y gradients for every row."""
    raw = load_npz(Path("results/research/route-b/p66-tdcii-lc57/kernel/kernel.npz"))
    np.testing.assert_allclose(p["basis"].T@p["basis"],np.eye(DIMENSION),atol=2e-12,rtol=0)
    rows = range(len(p["theta"]))
    worst = dict(covariance=0., whitening=0., covariance_tangent=0., likelihood=0., score=0.)
    for i in rows:
        covariance = independent_covariance(raw,p["scale"],p["theta"][i])
        compare = lambda a,b: float(np.max(np.abs(a-b)))
        ref = p["covariance"][i]
        y = p["obs"][i,p["valid"][i]]
        err = compare(covariance,ref)/float(np.max(np.abs(ref)))
        worst["covariance"] = max(worst["covariance"],err)
        log,_ = dense_loglike(covariance,p["scale"],y)
        worst["likelihood"] = max(worst["likelihood"],compare(log,p["reference_log"][i,0,p["valid"][i]]))
        dc = p["covariance_tangent"][i]
        z, z_tangent = whiten_fixed_observation(covariance,dc,y,p["basis"])
        worst["whitening"] = max(worst["whitening"],compare(z,p["z"][i,p["valid"][i]]))
        worst["covariance_tangent"] = max(worst["covariance_tangent"],compare(z_tangent,p["dz"][i,p["valid"][i]]))
        root = np.linalg.cholesky(covariance)
        z0 = solve_triangular(root,y.T,lower=True).T
        precision_y = solve_triangular(root.T,z0.T,lower=False).T
        quadratic = np.einsum("ni,kij,nj->nk",precision_y,dc,precision_y)
        offset = np.einsum("ij,kji->k",np.linalg.inv(covariance),dc)
        dense_score = .5*(quadratic-offset)
        worst["score"] = max(worst["score"],compare(dense_score,p["reference_score"][i,0,p["valid"][i]]))
    demand(max(worst.values()) <= cfg["numerical"]["replay_abs"],
           f"Dense independent whitening replay differs: {worst}")
    return worst


def hash_value(value):
    return hashlib.sha256(np.ascontiguousarray(value,dtype="<f8")).hexdigest()


def verify_draw_identity(cfg,p,parent,receipt):
    """The grouped phase/coeff/noise hashes contain only new train/power rows."""
    old_design = load_json(Path("configs/research/route-b/tdcii-v191-step027.json"))["design"]
    tags = old_design["component_tags"]
    families = ("ACC_standard","OMS_standard","SGWB_standard","phase","G_source","stationary",
                "observation","foreground")
    counts = receipt["duplicate_checks"]
    current = dict(zip(families[:6],p["draw_hashes"],strict=True))
    current.update(zip(families[6:],p["observation_hashes"],strict=True))
    for name,values in current.items():
        demand(len(set(values)) == len(values) == counts[name]["new_unique"], f"Repeated {name}")
        demand(counts[name]["overlap"] == 0, f"Historical reuse {name}")
    hashes = [[],[],[],[],[]]
    obs = []
    source_count = len(p["source_ids"])
    np.testing.assert_array_equal(p["source_ids"],parent["source_ids"])
    np.testing.assert_array_equal(p["scale"],parent["fixed_scale"])
    np.testing.assert_array_equal(p["directions"],parent["directions"])
    np.testing.assert_array_equal(p["tail_roles"],parent["tail_roles"])
    for i,partition in enumerate(p["split"]):
        if partition not in (0,3):
            continue
        rows = p["obs"][i,p["valid"][i]]
        namespace = cfg["streams"]["physical_training" if partition == 0 else "physical_power_realizations"]
        obs.extend(hash_value(y*p["scale"]) for y in rows)
        for j in range(len(rows)//2):
            generators = [np.random.Generator(np.random.PCG64([namespace,i,j,tags[k]]))
                          for k in ("acc","oms","sgwb","P_phase","G_coeff")]
            for k in range(3):
                hashes[k].append(hash_value(generators[k].standard_normal(DIMENSION)))
            hashes[3].append(hash_value(generators[3].uniform(0,2*np.pi,source_count)))
            hashes[4].append(hash_value(generators[4].standard_normal((source_count,2))/np.sqrt(2)))
    np.testing.assert_array_equal(p["draw_hashes"][:5],hashes)
    np.testing.assert_array_equal(current["observation"],obs)
    for name,history in (("phase",parent["draw_hashes"][:,:,3]),("G_source",parent["draw_hashes"][:,:,4]),
                         ("stationary",parent["stationary_hash"]),("observation",parent["observation_hash"]),
                         ("foreground",parent["foreground_hash"])):
        demand(not set(current[name]) & set(history.ravel()), f"Reused 02.7 {name}")
    return {name:len(v) for name,v in current.items()}


def verify_fixture(root):
    """Standalone replay of preregistration and numerical/identity inputs."""
    config_path = Path("configs/research/route-b/tdcii-v191-step028.json")
    cfg = load_json(config_path)
    binding = load_json(root/"registration.json")
    demand(sha256(config_path) == binding["protocol_sha256"], "Protocol file hash")
    binds_git(config_path,binding["protocol_commit"])
    demand(binding["reserved_streams_opened"] is False and cfg["streams"]["sealed"] == list(RESERVED),
           "Reserved streams are sealed")
    demand(binding["sampling"] == cfg["sampling"] and all(cfg["sampling"].values()),"Sampling pauses")
    for file,digest in cfg["pinned_sha256"].items():
        demand(sha256(file) == digest,f"Changed registration input {file}")
    physical_receipt = load_json(root/"physical-receipt.json")
    mixture_receipt = load_json(root/"mixture-receipt.json")
    for base, receipt in (("physical",physical_receipt),("mixture",mixture_receipt)):
        demand(sha256(root/f"{base}.npz") == receipt["panel_sha256"], f"New {base} archive hash")
    for name in ("source_sum","band_gram"):
        demand(0 <= physical_receipt[name] <= 1e-10,f"Physical closure {name}")
    old = load_npz(Path("results/research/route-b/v191-step027/panel.npz"))
    p = load_npz(root/"physical.npz")
    m = load_npz(root/"mixture.npz")
    physical = audit_physical_identity(cfg,p,old)
    physical["gaussian_replay"] = audit_physical_whitening(cfg,p)
    physical["new_draw_hashes"] = verify_draw_identity(cfg,p,old,physical_receipt)
    mixture = audit_mixture(cfg,m)
    return cfg,p,m,old,dict(registration=binding,physical=physical,mixture=mixture)


def audit_exact_controls(cfg, p, output, parent, scale, explicit, receipt):
    """Validate exact E and separately marked E1 on the pinned physical panel."""
    n = len(p["theta"])
    n_old = len(parent["theta"])
    k = len(p["white_directions"])
    hold = p["split"] == 2
    np.testing.assert_array_equal(explicit["explicit_models"],["E","E1_diagnostic"])
    np.testing.assert_array_equal(explicit["projection_directions"],p["white_directions"])
    np.testing.assert_allclose(explicit["delta"],p["reference_delta"][:,1:],atol=1e-10,rtol=0)
    np.testing.assert_allclose(explicit["mass"],
                               2*cfg["experiments"]["physical"]["lambda_value"]*explicit["delta"]**4,
                               atol=1e-12,rtol=0)
    demand(np.all(explicit["delta"]<cfg["numerical"]["cap"]),"Explicit amplitude cap")
    demand(np.all(explicit["delta"][:,1]<=explicit["delta"][:,0]),"Compressed mass cannot exceed full")
    np.testing.assert_allclose(explicit["k4"][:,0],p["physical_k4"][:,:k],atol=1e-12,rtol=0)
    np.testing.assert_allclose(explicit["K"][:,0],p["physical_K"],atol=1e-12,rtol=0)
    for name in ("k4","k6"):
        np.testing.assert_allclose(explicit[name][:n_old,:,:100],parent[name][:,1:],atol=1e-12,rtol=0)
    demand(receipt["reserved_streams_opened"] is False,"Explicit generation used a reserved stream")
    truth_columns = np.where(p["split"][:,None] == 3, np.arange(100,k), np.arange(76,100))
    truth_proj = np.take_along_axis(p["physical_k4"],truth_columns,axis=1)
    truth = p["physical_K"]
    i,j = np.triu_indices(DIMENSION,1)
    truth_diag = truth.diagonal(axis1=1,axis2=2)
    for ref,method in enumerate(("D","E","E1_diagnostic")):
        idx = cfg["models"].index(method)
        for seed in (0,1):
            for archive,key in (("loglike","reference_log"),("score","reference_score"),("tails","reference_tails")):
                np.testing.assert_array_equal(output[archive][idx,seed],p[key][:,ref])
            np.testing.assert_array_equal(output["tails"][idx,seed,hold],parent["tails"][parent["split"]==2,ref])
            if method == "D":
                continue
            s = ref-1
            for field in ("k4","k6","tensor_excess"):
                np.testing.assert_array_equal(output[field][idx,seed],explicit[field][:,s])
            a = explicit["K"][:,s].diagonal(axis1=1,axis2=2)
            b = explicit["K"][:,s,i,j]
            proj = np.take_along_axis(explicit["k4"][:,s],truth_columns,axis=1)
            diff = np.column_stack(((a*(a-2*truth_diag)).mean(axis=-1)/scale["diag"]**2,
                                     (b*(b-2*truth[:,i,j])).mean(axis=-1)/scale["mixed"]**2,
                                     (proj*(proj-2*truth_proj)).mean(axis=-1)/scale["projection"]**2,
                                      explicit["tensor_excess"][:,s]/scale["tensor"]**2))
            np.testing.assert_allclose(output["fourth_excess"][idx,seed],diff,atol=2e-11,rtol=1e-12)
            demand(np.isfinite(output["k6"][idx,seed]), "Finite explicit sixth cumulants")
    return dict(exact_and_diagnostic_shapes=[2,n,k],
                maximum_E_delta=float(np.max(p["reference_delta"][:,1])),
                maximum_diagnostic_E1_delta=float(np.max(p["reference_delta"][:,2])))

def audit_normalized_fourth(cfg,p,output,scales):
    """Recompute per-center D-relative loss differences from expected tensor coefficients."""
    dim = len(p["axes"])
    i,j = np.triu_indices(dim,1)
    axes = p["axes"]
    chosen = cfg["experiments"]["physical"]["axes_indices"]
    raw = p["physical_K"]
    reference_diag = np.diagonal(raw,axis1=1,axis2=2)
    mix = cfg["experiments"]["physical"]["lambda_value"]
    cols = np.where(p["split"][:,None] == 3, np.arange(100,124), np.arange(76,100))
    proj_truth = np.take_along_axis(p["physical_k4"],cols,axis=1)
    helm = {}
    for name in ("B","B_noDSM"):
        method = cfg["models"].index(name)
        for jseed,seed in enumerate(cfg["streams"]["initialization"]):
            discrepancy = 0.
            for n,delta in enumerate(output["delta"][method,jseed]):
                S = -(axes**2 * (2*mix*delta**4)) @ (axes**2).T
                S_diag = np.diag(S)
                a = S_diag*(S_diag-2*reference_diag[n])
                b = S[i,j]*(S[i,j]-2*raw[n,i,j])
                _,_,full = projected_moments(delta,mix,axes,p["white_directions"][cols[n]],
                                                p["physical_k4"][n,chosen])
                x = -((p["white_directions"][cols[n]]@axes)**4) @ (2*mix*delta**4)
                c = x*(x-2*proj_truth[n])
                diff = [a.mean()/scales["diag"]**2,b.mean()/scales["mixed"]**2,
                        c.mean()/scales["projection"]**2, full/scales["tensor"]**2]
                archived = output["fourth_excess"][method,jseed,n]
                np.testing.assert_allclose(diff,archived,rtol=1e-10,atol=5e-13)
                np.testing.assert_allclose(full,output["tensor_excess"][method,jseed,n],rtol=1e-10,atol=1e-13)
                discrepancy = max(discrepancy,float(np.max(np.abs(archived-diff))))
            helm[f"{name}-{seed}"] = discrepancy
    return helm


def audit_mixture_predictions(cfg,m,output,weights):
    """Re-evaluate every signed pair difference using independent Gaussian component logs."""
    mix = cfg["experiments"]["mixture"]
    z = m["z"][...,:cfg["training"]["rank"]]
    n = len(z)
    hf = np.empty_like(output["mixture_pair"])
    hf.fill(0.)
    expected = np.isin(cfg["models"],["D","L","B","B_noDSM"])
    np.testing.assert_array_equal(output["mixture_valid"],expected)
    max_diff = 0.
    scale = cfg["numerical"]["replay_abs"]
    for model in ("L","B","B_noDSM"):
        mi = cfg["models"].index(model)
        for j,seed in enumerate(cfg["streams"]["initialization"]):
            state = weights["mixture",model,seed]
            for i in range(n):
                center = m["q"][i]
                new = m["pair_q"][i]

                def eval_at(q):
                    if model == "L":
                        v,_ = affine_parameters(q,m["q_tangent"],state)
                        return gaussian_axis_ratio(z[i],np.zeros_like(v),v)
                    ds,_ = product_parameters(q,m["q_tangent"],state,mix["delta_cap"])
                    return weighted_pairs(ds,mix["lambda_value"],z[i])

                base = eval_at(center)
                chunks = np.array([[eval_at(point)-base for point in row] for row in new])
                hf[mi,j,i] = chunks.transpose(2,0,1)
            diff = float(np.max(np.abs(output["mixture_pair"][mi,j]-hf[mi,j])))
            demand(diff < scale,f"Fixed-y synthetic learned pair replay {model}/{seed}: {diff}")
            max_diff = max(max_diff,diff)
    np.testing.assert_array_equal(output["mixture_pair"][~np.isin(cfg["models"],["L","B","B_noDSM"])],0.)
    which = m["split"]==2
    estimates = {model:mixture_pair_gate(hf[cfg["models"].index(model)][:,which],
                                        m["exact_pair"][which],np.zeros_like(m["exact_pair"][which]))
                 for model in ("L","B","B_noDSM")}
    return dict(pair_replay_abs=max_diff, known_mixture_development=estimates)


def audit_scales(cfg,p,m,result):
    """Recompute every fit weighting scale from only registered training rows."""
    experiment = cfg["experiments"]["scale"]
    floor = experiment["physical_moment_floor"]
    score_floor = experiment["parameter_floor"]
    i,j = np.triu_indices(DIMENSION,1)
    center = p["split"]==0
    obs = np.arange(p["valid"].shape[1])%2 == 1
    physical_score = (p["teacher"]-p["reference_score"][:,0])[center][:,obs,:3]
    K = p["physical_K"][center]
    mixed = np.sqrt(np.mean(K[:,i,j]**2))
    physical = dict(parameter=np.maximum(score_floor,np.sqrt(np.mean(physical_score**2,axis=(0,1)))),
                    diag=max(floor,float(np.sqrt(np.mean(K.diagonal(axis1=1,axis2=2)**2)))),
                    mixed=max(floor,float(mixed)),
                    projection=max(floor,float(np.sqrt(np.mean(p["physical_k4"][center,-16:]**2)))),
                    tensor=max(floor,float(np.sqrt(np.mean(p["tensor_norm_sq"][center])))))
    train = m["split"] == 0
    excess = m["score"][train,:,:3]
    k = -2*m["mean"][train]**4
    mix_proj = k[:,None]*p["training_directions"][None,:,0]**4
    mixture = dict(parameter=np.maximum(score_floor,np.sqrt(np.mean(excess**2,axis=(0,1)))),
                   diag=max(floor,float(np.sqrt(np.mean(k**2)/DIMENSION))),
                   mixed=floor,
                   projection=max(floor,float(np.sqrt(np.mean(mix_proj**2)))),
                   tensor=max(floor,float(np.sqrt(np.mean(k**2)))))
    for block,scale in (("physical",physical),("mixture",mixture)):
        for name, value in scale.items():
            np.testing.assert_allclose(result[block][name],value,rtol=1e-13,atol=1e-15)
    for name in ("diag","mixed","projection","tensor"):
        np.testing.assert_allclose(result["screening"][name],physical[name],rtol=1e-13,atol=1e-15)
    namespace = cfg["streams"]["projections"]
    for a, side, n in ((p["training_directions"],1,16),(p["white_directions"][-24:],2,24)):
        rng = np.random.Generator(np.random.PCG64([namespace,side]))
        expected = rng.standard_normal((n,DIMENSION))
        expected /= np.linalg.norm(expected,axis=1,keepdims=True)
        np.testing.assert_array_equal(a,expected)
    return {name:len(result[name]) for name in ("physical","mixture","screening")}


def read_weights(root,cfg):
    records = load_json(root/"training.json")
    state = {}
    receipts = []
    for domain in cfg["training"]["fit_domains"]:
        for method in cfg["training"]["methods"]:
            for seed in cfg["streams"]["initialization"]:
                weight_file = root/"weights"/f"{domain}-{method}-{seed}.npz"
                r = records[domain][method][str(seed)]
                demand(r["weights_sha256"] == sha256(weight_file),f"Weight file hash for {domain}/{method}/{seed}")
                state[domain,method,seed] = load_npz(weight_file)
                demand(all(np.isfinite(x).all() for x in state[domain,method,seed].values()),"Finite EMA arrays")
                receipts.append(dict(**r,domain=domain,method=method,seed=seed))
    return state,receipts


def verify_comparisons(root,cfg,p,m,parent):
    predictions = load_npz(root/"predictions.npz")
    np.testing.assert_array_equal(predictions["model_names"],cfg["models"])
    np.testing.assert_array_equal(predictions["seeds"],cfg["streams"]["initialization"])
    weights, receipts = read_weights(root,cfg)
    scales = load_json(root/"fit-scales.json")
    explicit = load_npz(root/"explicit.npz")
    explicit_receipt = load_json(root/"explicit-receipt.json")
    demand(sha256(root/"explicit.npz")==explicit_receipt["sha256"] and
           sha256(root/"physical.npz")==explicit_receipt["physical_panel_sha256"],
           "Complete E and compressed diagnostic archive hash")
    return dict(fit_scales=audit_scales(cfg,p,m,scales),
                budget=audit_fits(cfg,receipts,weights),
                normalized_likelihood=audit_projection_families(cfg,p,predictions,parent,weights),
                exact_controls=audit_exact_controls(cfg,p,predictions,parent,scales["screening"],
                                                     explicit,explicit_receipt),
                fourth_excess=audit_normalized_fourth(cfg,p,predictions,scales["screening"]),
                known_mixture=audit_mixture_predictions(cfg,m,predictions,weights))


def audit_power_inputs(cfg,p,m,output,root):
    "Reconstruct paired input arrays independently before checking the power receipt."
    b = cfg["models"].index("B")
    d = cfg["models"].index("D")
    broad = p["split"] == 3
    held = m["split"] == 2
    labels = p["teacher"][broad,1::2,1]
    baseline = output["score"][d,0,broad,1::2,1]-labels
    new = output["score"][b,:,broad,1::2,1] - labels[:,None]
    acc_ast = new**2-baseline[:,None]**2
    nll = (output["loglike"][d,0,broad][:,None]-output["loglike"][b,:,broad])/DIMENSION
    risk = np.stack((acc_ast,nll[...,1::2],nll[...,::2]),axis=-1).transpose(0,2,1,3)
    fourth = output["fourth_excess"][b][:,broad].transpose(1,0,2)
    truth = m["exact_pair"][held]
    mix = np.mean((output["mixture_pair"][b][:,held]-truth[None])**2,axis=(-2,-1)).transpose(1,2,0)
    zero = np.mean(truth**2,axis=(-2,-1))
    expected = dict(fourth=fourth,physical=risk,mixture=mix,zero=zero)
    archive = load_npz(root/"power-inputs.npz")
    for name in expected:
        np.testing.assert_allclose(archive[name],expected[name],rtol=1e-9,atol=5e-11)
    p4 = load_json(root/"power.json")
    rates = p4["formal_rules"]
    expected_risk = cfg["power"]["thresholds"]
    checks = { "original_fourth_4_one_sided_tail":"original_alpha",
               "expanded_fourth_8_one_sided_tail":"expanded_alpha",
               "risk_24_one_sided_tail":"risk_alpha",
               "mixture_max_abs_rmse_nat":"mixture_abs",
               "mixture_max_rmse_ratio_to_D":"mixture_relative"}
    for k,v in checks.items():
        demand(rates[k] == expected_risk[v],f"Formal 02.9 risk mismatch {k}")
    demand(rates["both_complete_tensor_uppers_strictly_negative"] and
           rates["paired_center_index_shared_across_seed_and_family"] and
           rates["bootstrap_resamples"] >= 16000,"Formal fourth-tail requirements")
    gate = p4["development_mixture"]
    np.testing.assert_allclose(gate["seed_rmse_nat"],np.sqrt(mix.mean(axis=(0,1))),rtol=0,atol=2e-14)
    np.testing.assert_allclose(gate["zero_residual_rmse_nat"],np.sqrt(zero.mean()),rtol=0,atol=2e-14)
    np.testing.assert_allclose(gate["applicable_rmse_ceiling_nat"],min(.10,.70*np.sqrt(zero.mean())),
                               rtol=0,atol=2e-14)
    summary = load_json(root/"summary.json")
    cert = summary["tensor_projection_certificate"]
    s = load_json(root/"fit-scales.json")["screening"]["tensor"]
    axes = cfg["experiments"]["physical"]["axes_indices"]
    truth_strength = -p["physical_k4"][broad][:,axes]
    fitted = (2*cfg["experiments"]["physical"]["lambda_value"])*output["delta"][b][:,broad]**4
    error = np.sum((fitted-truth_strength)**2,axis=-1)/(s*s)
    oracle = -np.sum(truth_strength**2,axis=-1)/(s*s)
    demand(cert["total_amplitude_coordinates"] == truth_strength.size,"Amplitude diagnostic denominator")
    np.testing.assert_array_equal(cert["overshoot_amplitude_counts"],(fitted>truth_strength).sum(axis=(1,2)))
    np.testing.assert_array_equal(cert["fitted_centers_worse_than_D"],(fourth[:,:,3]>0).sum(axis=0))
    np.testing.assert_allclose(oracle+error,fourth[:,:,3].T,atol=1e-12,rtol=0)
    np.testing.assert_allclose(cert["oracle_delta_T_mean"],oracle.mean(),atol=1e-12,rtol=0)
    np.testing.assert_allclose(cert["oracle_explained_physical_tensor_fraction"],
                               np.sum(truth_strength**2)/np.sum(p["tensor_norm_sq"][broad]),atol=1e-12,rtol=0)
    np.testing.assert_allclose(cert["fitted_minus_oracle_mean"],error.mean(axis=-1),atol=1e-12,rtol=0)
    return expected,p4


def independently_check_power(cfg, inputs, forecast):
    """Recompute effect gaps and readiness from center-level pilot data and trial counts."""
    from scipy.stats import norm, t

    power = cfg["power"]
    moments = inputs["fourth"].reshape(-1,8)
    physical = inputs["physical"].mean(axis=(1,2))
    mix = inputs["mixture"].mean(axis=1)
    zero = inputs["zero"].mean(axis=1)
    values_by_family = (
        (moments,np.zeros(8),np.tile(power["fourth_bias_allowance"],2)),
        (physical,np.array([.25,.01,.01]),np.asarray(power["physical_bias_allowance"])),
        (np.column_stack((mix-.01, mix-.49*zero[:,None])),np.zeros(4),np.zeros(4)),
    )
    labels = forecast["high_leverage"]
    failed = []
    cursor = 0
    for values,limit,bias in values_by_family:
        n = len(values)
        mu = values.mean(axis=0)
        upper = mu+t.ppf(power["planning_gap_confidence"],n-1)*values.std(axis=0,ddof=1)/np.sqrt(n)+bias
        for value,mean,threshold,allowance in zip(upper,mu,limit,bias,strict=True):
            row = labels[cursor]
            np.testing.assert_allclose([row["development_upper"],row["credible_gap"],row["estimate"]],
                                       [value,threshold-value,mean],atol=1e-12,rtol=0)
            demand(row["numerical_allowance"] == allowance, "Power numerical allowance")
            if value>=threshold:
                failed.append(row["endpoint"])
            cursor += 1
    demand(len(labels)==cursor,"Power endpoint denominator")
    demand(forecast["plausibility"]["blocking_endpoints"] == failed,"Power plausible effect signs")
    planned = forecast["plans"]
    demand([q["physical_centers"] for q in planned] == power["physical_sizes"],"Power size grid")
    best = None
    for q in planned:
        n = q["simulated_trials"]
        k = q["all_joint_passes"]
        demand(n == power["simulation_draws"] and 0 <= k <= n,"Trial count")
        x = k/n
        z = norm.ppf(.95)
        center = x+(z*z)/(2*n)
        spread = z*np.sqrt(x*(1-x)/n+(z*z)/(4*n*n))
        lower = (center-spread)/(1+z*z/n)
        np.testing.assert_allclose([q["joint_power_point"],q["joint_power_wilson_lower_one_sided95"]],
                                   [x,lower],rtol=1e-12,atol=1e-15)
        if (best is None and not failed and forecast["plausibility"]["development_center_and_replicate_minima_pass"]
                and lower >= power["required_joint_power"]):
            best = q["physical_centers"]
    found = forecast["sample_lock"]
    demand((None if found is None else found["physical_centers"]) == best,"Minimum eligible size")
    return dict(blocking_endpoints=failed, minimum_eligible_size=best,
                maximum_joint_power_lower=max(q["joint_power_wilson_lower_one_sided95"] for q in planned))



def audit_cost(cfg,p,root,decision,fit_result):
    "Reconstruct all reported call quantiles and cost cutoffs."
    cost = load_json(root/"cost.json")
    timing = load_npz(root/"timings.npz")
    policy = cfg["cost"]
    expected_timed_files = {"physical.npz","fit-scales.json"} | {
        f"weights/physical-{name}-{seed}.npz" for name in cfg["training"]["methods"]
        for seed in cfg["streams"]["initialization"]
    }
    demand(set(cost["timing_input_sha256"]) == expected_timed_files,"Timed input file denominator")
    for file,digest in cost["timing_input_sha256"].items():
        path = root/file
        demand(sha256(path) == digest, f"Timed input changed {file}")
    parts = decision["measured_wall_components_seconds"]
    demand(all(x > 0 for x in parts.values()),"Pipeline wall duration components")
    np.testing.assert_allclose(decision["total_wall_seconds"],sum(parts.values()),atol=1e-12,rtol=0)
    hold = np.flatnonzero(p["split"]==2)
    cases = hold[np.linspace(0,len(hold)-1,policy["call_centers"],dtype=int)]
    np.testing.assert_array_equal(timing["cases"],cases)
    np.testing.assert_array_equal(timing["model_names"],cfg["models"])
    seeds = cfg["streams"]["initialization"]
    np.testing.assert_array_equal(timing["seeds"],seeds)
    calls = timing["milliseconds"]
    demand(calls.shape == (len(cfg["models"]),len(seeds),len(cases),2,policy["repetitions"]),
           "Incomplete timing matrix")
    demand(np.isfinite(calls) & (calls > 0),"Missing timing sample")
    demand(cost["source_bank_precompute_seconds"] > 0,"Explicit precompute timing missing")
    passed = bool(fit_result["fit_cost_pass"])
    peak_learned = 0.
    for model_index,model in enumerate(cfg["models"]):
        for seed_index,seed in enumerate(seeds):
            by_model = cost["per_method"][model][str(seed)]
            for j,kind in enumerate(("density","score")):
                values = calls[model_index,seed_index,:,j]
                expected = [np.median(values),np.quantile(values,.95)]
                actual = [by_model[kind+"_median_ms"],by_model[kind+"_p95_ms"]]
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
                if model in cfg["training"]["methods"]:
                    peak_learned = max(peak_learned,float(expected[1]))
    passed = (passed and peak_learned <= policy["p95_learned_full_ms"]
              and 0 < decision["peak_rss_gib"] <= policy["peak_rss_gib"]
              and 0 < decision["total_wall_seconds"] <= policy["pipeline_wall_seconds"])
    return dict(cost_pass=bool(passed), largest_learned_full_call_p95_ms=peak_learned)


def audit_final_decision(root,cfg,p,m,preflight,comparisons):
    "Recheck decision inputs, four independent gates and the no-promotion contract."
    decision = load_json(root/"decision.json")
    forecast = load_json(root/"power.json")
    output = load_npz(root/"predictions.npz")
    power_inputs, _ = audit_power_inputs(cfg,p,m,output,root)
    power_audit = independently_check_power(cfg,power_inputs,forecast)
    numeric = load_json(root/"numerical.json")
    demand(preflight["registration"]["protocol_commit"] == decision["protocol_commit"] and
           preflight["registration"]["protocol_sha256"] == decision["protocol_sha256"],
           "Decision protocol mismatch")
    np.testing.assert_array_equal(numeric["steps"],cfg["numerical"]["fd_steps"])
    num_cfg = cfg["numerical"]
    numerical_pass = True
    for domain, block in numeric["rows"].items():
        expected_keys = {f"{method}/{seed}" for method in cfg["training"]["methods"]
                         for seed in cfg["streams"]["initialization"]}
        demand(set(block["models"]) == expected_keys, f"Numerical fit denominator {domain}")
        for label,r in block["models"].items():
            vp = r["vp"]
            numerical_row = (max(r["fixed_y_at_steps"]+[r["fixed_y_step_difference"]]) <= num_cfg["parameter_score_fd_abs"]
                             and max(r["density_replay"],vp["explicit_log"],vp["explicit_score"],vp["torch_replay"]) <= num_cfg["replay_abs"]
                             and vp["finite_difference"] <= num_cfg["vp_score_fd_abs"]
                             and vp["marginal_moments"] <= num_cfg["normalized_moment_abs"])
            demand(r["passed"] == numerical_row, f"Independent numerical gate {domain}/{label}")
            numerical_pass &= numerical_row
    demand(numeric["passed"] == numerical_pass,"Aggregate numerical gate")
    demand(decision["sampling"] == cfg["sampling"] and all(decision["sampling"].values()),
           "Sampling must remain paused")
    for field in ("held_streams_opened","formal_step029_executed","formal_step03","E1_engineering_admission"):
        demand(decision[field] is False, f"Unauthorized stage transition {field}")
    for file,checksum in decision["input_sha256"].items():
        demand(sha256(root/file) == checksum, f"Decision archive hash {file}")
    for file,checksum in decision["code_sha256"].items():
        path = Path(__file__).parent/file
        demand(path.name == file and sha256(path) == checksum,f"Decision implementation hash {file}")
    cost = audit_cost(cfg,p,root,decision,comparisons["budget"])
    known = comparisons["known_mixture"]["known_mixture_development"]["B"]
    gates = dict(numerical=bool(numeric["passed"]),cost=cost["cost_pass"],
                 known_mixture_both_seeds=all(known["passed"]),credible_power=bool(forecast["pass"]))
    demand(decision["gates"]==gates,"Gate adjudication disagrees with independent replay")
    admit = bool(all(gates.values()))
    demand(decision["eligible_for_step029"] is admit and
           decision["candidate_family"] == ("B" if admit else None),
           "Candidate promoted despite blocked gate")
    demand(decision["screening_sample_lock"] == (forecast["sample_lock"] if admit else None),
           "Screen size lock disagrees with power")
    check_forecast(cfg,decision,forecast)
    if not admit:
        demand(decision["frozen_candidate_weight_sha256"] is None,"Unaccepted weights classified as final")
    weight_pairs = {domain:{str(seed):sha256(root/"weights"/f"{domain}-B-{seed}.npz")
                            for seed in cfg["streams"]["initialization"]}
                    for domain in cfg["training"]["fit_domains"]}
    demand(decision["archived_weight_sha256"] == weight_pairs,
           "Archived candidate weight hash mismatch")
    if admit:
        demand(decision["frozen_candidate_weight_sha256"] == weight_pairs,
               "Frozen candidate weight hash mismatch")
    return dict(decision_sha256=sha256(root/"decision.json"),gates=gates,
                eligible_for_step029=admit,cost=cost,power=power_audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir",type=Path,required=True)
    parser.add_argument("--write-receipt",type=Path)
    args = parser.parse_args()
    root = args.verify_dir
    cfg,p,m,old,report = verify_fixture(root)
    report["matched_budget_comparisons"] = verify_comparisons(root,cfg,p,m,old)
    report["decision"] = audit_final_decision(root,cfg,p,m,report,report["matched_budget_comparisons"])
    report["schema"] = "tdcii-v191-02.8-independent-audit-v1"
    result = json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.write_receipt is not None:
        args.write_receipt.write_text(result)
    print(result,end="")


if __name__ == "__main__":
    main()
