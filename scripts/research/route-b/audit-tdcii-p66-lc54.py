#!/usr/bin/env python3
"""Run the registered LC5.4 G known-answer audit from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular

ROOT = Path.cwd()
ROUTE = ROOT/"scripts/research/route-b"
RESULTS = ROOT/"results/research/route-b"
LC5 = runpy.run_path(str(ROUTE/"audit-tdcii-p66-lc5.py"))
DENSE = runpy.run_path(str(ROUTE/"verify-tdcii-p66-lc5-dense.py"))
read, write, digest = [LC5[key] for key in ("read", "write", "digest")]
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc54.json"
PROTOCOL = RESULTS/"p66-tdcii-lc54/protocol.md"
START = perf_counter()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def setup():
    cfg = read(CONFIG)
    for path, sha in cfg["pinned_inputs"].items():
        check(digest(ROOT/path)==sha, f"Changed input {path}")
    prior, registry, registered, forbidden = LC5["setup"]()
    ns = cfg["draws"]["namespace"]
    check(ns not in {*forbidden, prior["reserved"]["namespace"], prior["diagnostic"]["namespace"]},
          "Fresh stream collision")
    check(cfg["p6_long_chains_paused"] and not cfg["draws"]["training_or_locked_test_access"], "Scope")
    center = registered[0]
    lc2 = read(LC5["CONFIG"].with_name("tdcii-p66-lc2.json"))
    truth = np.asarray(registry["truth"])
    bounds = np.asarray(registry["bounds"])
    vectors = []
    points = [center]
    near, far = [], []
    for name in cfg["direction_names"]:
        v = np.zeros(10)
        for axis, endpoint in lc2["directions"][name].items():
            v[int(axis)] = endpoint-truth[int(axis)]
        vectors.append(v)
        near.append([])
        for h in cfg["steps"]:
            near[-1].append([len(points), len(points)+1])
            points.extend((center-h*v, center+h*v))
    for v in vectors:
        far.append([len(points), len(points)+1])
        points.extend(center+offset*v for offset in cfg["far_offsets"])
    edge = center.copy()
    for axis, side in cfg["interior_edge_axes"].items():
        i = int(axis)
        edge[i] += cfg["interior_edge_fraction"]*(bounds[i,int(side=="upper")]-edge[i])
    points.append(edge)
    theta = np.stack(points)
    check(np.all((bounds[:,0]<theta)&(theta<bounds[:,1])), "Noninterior candidate")
    check(len(np.unique(theta,axis=0))==len(theta), "Duplicate candidate")
    check(min(theta[:,9]) < -2.95 < max(theta[:,9]), "Peak-frequency path misses the registered cut")
    return cfg, prior, registry, theta, np.asarray(near), np.asarray(far), np.asarray(vectors)


def receipt(out, name, cfg, **values):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
    elapsed = perf_counter()-START
    check(rss<=cfg["budget"]["rss_gib"]*1024**3 and elapsed<=cfg["budget"]["seconds_per_stage"], "Budget")
    result = dict(config_sha256=digest(CONFIG), protocol_sha256=digest(PROTOCOL),
          runner_sha256=digest(Path(__file__)), wall_seconds=elapsed, rss_bytes=rss,
          python=sys.version.split()[0], numpy=np.__version__, **values)
    payload = json.dumps(result,indent=2,allow_nan=False,default=lambda scalar: scalar.item())
    temporary = out/f".{name}.json.tmp"
    temporary.write_text(payload+"\n")
    temporary.rename(out/f"{name}.json")


def physical(out, cfg, prior, theta):
    prior["diagnostic"] = {k:cfg["draws"][k] for k in ("namespace","count")}
    LC5["physical"](out,prior,theta)
    native = read(out/"generator.json")
    with np.load(out/"diagnostic.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["theta"],theta)
        draw_hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in f["states"][0]]
    historic = read(RESULTS/"p66-tdcii-lc5/generator.json")
    check(not set(draw_hashes)&set(historic["realization_value_hashes"]), "Repeated physical draw")
    check(max(native["checks"].values())<=cfg["thresholds"]["component_moment_relative"], "Projector")
    receipt(out,"physical",cfg,theta=theta.tolist(),g_value_sha256=draw_hashes,
            generator_receipt_sha256=digest(out/"generator.json"),
            archive_sha256=native["states_sha256"], dense_sha256=native["dense_sha256"])


def original_blocks(theta, study, target):
    from sgwb_diffusion.data.route_b_features import fft_real_covariance
    from sgwb_diffusion.likelihoods.gaussian import covariance_xyz
    from sgwb_diffusion.likelihoods.tdcii_null_basis import channel_congruence

    fixture, cache = study["reference_inputs"]()
    with np.load(fixture,allow_pickle=False) as f, np.load(cache,allow_pickle=False) as c:
        names = ("response","acc_transfer","oms_transfer")
        tables = [channel_congruence(f[f"table_{k}"]) for k in names]
        freq, h0 = f["frequency"],c["hubble_si"].item()
    cov = covariance_xyz(freq,theta,*tables,h0)
    return fft_real_covariance(np.broadcast_to(cov,(2,*cov.shape)),target.ref.fft_psd_factor)


def bind_targets(registry):
    import jax

    jax.config.update("jax_enable_x64",True)
    study = runpy.run_path(str(ROUTE/"prepare-tdcii-p66.py"))
    targets = []
    for index in range(2):
        key = "G-B-linear"+("-seed2" if index else "")
        binding = registry["bindings"][key]
        old = binding["contract"]
        actual,_,_,_,target = study["bind"](LC5["LC3"]["ARCHIVE"]/"observation",
            registry["protocol"]["observation_id"],"G","B-linear",old["generation_sha256"],index)
        check(actual==old and digest(ROOT/binding["receipt_path"])==binding["receipt_sha256"],
              "Frozen seed/white/solver identity")
        targets.append(target)
    return study, targets


def raw_fft(y):
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    blocks = y.reshape(2,395,6)
    return (blocks[...,:3]-1j*blocks[...,3:])@np.linalg.inv(XYZ_BASIS).T


def model_projection(out, cfg, registry, theta):
    """Propagate moments of the same full affine model to the five-bin marginal."""
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings
    study, targets = bind_targets(registry)
    positions = np.asarray(cfg["coordinates"]["projection"])
    sign = np.tile([1,1,1,-1,-1,-1],2*len(positions))
    settings = [FlowSettings(**registry["solver"][mode]) for mode in ("strict_comparison","strict")]
    means, covariances, blocks = [], [], []
    for i,t in enumerate(theta):
        base = targets[0].ref.prepare(t,targets[0].schedule,whitening=targets[0].white).gaussian
        blocks.append([original_blocks(t,study,targets[0]),targets[0].ref.conditioned_covariance(t)])
        rows = [[LC5["LC3"]["raw_projection_moments"](target,base,t,positions,setting)
                 for target in targets] for setting in settings]
        means.append([[value[0]*sign for value in tol] for tol in rows])
        covariances.append([[value[1]*sign[:,None]*sign for value in tol] for tol in rows])
        print(f"Migration model moments {i+1}/{len(theta)} at {perf_counter()-START:.1f}s",flush=True)
    path = out/"models.npz"
    np.savez_compressed(path,theta=theta,blocks=blocks,mean=means,cov=covariances)
    receipt(out,"models",cfg,archive_sha256=digest(path),seed_ids=cfg["seeds"])


def migration(out, cfg, registry, theta, data, models):
    """Score the frozen P-trained fields on the identical full and projected G draws."""
    from sgwb_diffusion.likelihoods.probability_flow import FlowSettings

    stage = read(data/"physical.json")
    check(digest(data/"diagnostic.npz")==stage["archive_sha256"],"Draw hash")
    with np.load(data/"diagnostic.npz",allow_pickle=False) as f:
        observations = f["states"][0]
        np.testing.assert_array_equal(theta,f["theta"])
    check(digest(models/"models.npz")==read(models/"models.json")["archive_sha256"],"Projection archive")
    with np.load(models/"models.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(theta,f["theta"])
        means,covs,blocks = [f[k] for k in ("mean","cov","blocks")]
    study, targets = bind_targets(registry)
    ids = np.arange(4740).reshape(2,395,6)[:,cfg["coordinates"]["projection"]].ravel()
    n = cfg["draws"]["migration_full_draws"]
    targets_full = [[study["S"]["Target"](raw_fft(y), target.ref,target.schedule,
        target.white,target.params,target.model,target.weights,registry["solver"]) for y in observations[:n]]
        for target in targets]
    for seed in targets_full:
        for i,target in enumerate(seed):
            scale = np.sqrt(blocks[0,1].diagonal(axis1=-2,axis2=-1))
            packed_error = (target.raw_conditioned-observations[i].reshape(2,395,6))/scale
            check(np.max(np.abs(packed_error))<1e-8,"Full target coordinate rebind")
    settings = [FlowSettings(**registry["solver"][mode]) for mode in ("strict_comparison","strict")]
    likelihoods, projected, nfe = [], [], []
    for i,t in enumerate(theta):
        small, large, evaluation_counts = [], [], []
        for j,setting in enumerate(settings):
            rows, full, counts = [], [], []
            for seed,target_set in enumerate(targets_full):
                quad, norm = LC5["density_parts"](observations[:,ids],means[i,j,seed],covs[i,j,seed])
                rows.append(quad+norm-0.5*len(ids)*np.log(2*np.pi)+20*np.log(6))
                vals = [target.evaluate(t,setting) for target in target_set]
                full.append([value.log_b for value in vals])
                counts.append([value.nfe for value in vals])
            small.append(rows)
            large.append(full)
            evaluation_counts.append(counts)
        projected.append(small)
        likelihoods.append(large)
        nfe.append(evaluation_counts)
        print(f"Migration G evaluations {i+1}/{len(theta)} at {perf_counter()-START:.1f}s",flush=True)
    archive = out/"migration.npz"
    np.savez_compressed(archive,theta=theta, blocks=blocks, full=likelihoods, projected=projected, nfe=nfe)
    receipt(out,"migration",cfg,archive_sha256=digest(archive),physical_sha256=digest(data/"physical.json"),
            seed_ids=cfg["seeds"],
            bindings=[registry["bindings"][key]["contract"]["weights"] for key in ("G-B-linear","G-B-linear-seed2")],
            projection_receipt_sha256=digest(models/"models.json"),
            solver_order=["strict_comparison","strict"], full_draw_indices=list(range(n)))


def congruence(matrix, l0, scale):
    c = matrix / scale[:,None] / scale
    left = solve_triangular(l0,c,lower=True,check_finite=False)
    return solve_triangular(l0,left.T,lower=True,check_finite=False).T


def projected(cov, ids):
    return cov if len(cov)==len(ids) else cov[np.ix_(ids,ids)]


def finite(likelihood, near, steps):
    h = np.asarray(steps)[None,:,None]
    a = likelihood[near[:,:,0]]
    b = likelihood[near[:,:,1]]
    return (b-a)/(2*h), ((b-likelihood[0])+(a-likelihood[0]))/h**2


def covariance_derivatives(matrices, ids, l0, scale, near, steps, y0):
    """Evaluate the Gaussian covariance-derivative score and curvature at t0."""
    scores, curves = [], []
    for pairs in near:
        d1, d2 = [], []
        for (a,b),h in zip(pairs,steps,strict=True):
            plus = projected(matrices[b],ids)
            minus = projected(matrices[a],ids)
            center = projected(matrices[0],ids)
            one = congruence((plus-minus)/(2*h),l0,scale)
            two = congruence(((plus-center)+(minus-center))/h**2,l0,scale)
            d1.append((one+one.T)*0.5)
            d2.append((two+two.T)*0.5)
        first = (4*d1[-1]-d1[-2])/3
        second = (4*d2[-1]-d2[-2])/3
        first_y = first @ y0
        scores.append((np.sum(y0*first_y,axis=0)-np.trace(first))*0.5)
        curves.append((np.sum(y0*(second@y0),axis=0)-2*np.sum(first_y**2,axis=0)
                      +np.sum(first*first)-np.trace(second))*0.5)
    return np.stack(scores),np.stack(curves)


def zero_control(y, log_factor, schedule, registry):
    """Exercise the integration API and its density identity at a white Gaussian."""
    from sgwb_diffusion.likelihoods.probability_flow import (
        FlowSettings, integrate_probability_flow, standard_normal_logpdf)
    from sgwb_diffusion.models.residual_score import ScoreEvaluation, zero_residual

    def score(x,time):
        residual = zero_residual(x,time)
        return ScoreEvaluation(-x+residual.score,-x.size+residual.divergence)

    modes = ["candidate_fast","strict","strict_comparison","terminal_095"]
    density, states, div, integral, nfe = [], [], [], [], []
    for mode in modes:
        terminal = 0.95 if mode=="terminal_095" else 1.0
        key = "strict_comparison" if mode=="terminal_095" else mode
        settings = FlowSettings(terminal_time=terminal,**registry["solver"][key])
        paths = [integrate_probability_flow(v,score,schedule,standard_normal_logpdf,settings,
                                            check_integral_identity=True) for v in y]
        density.append([path.model_logpdf+log_factor for path in paths])
        states.append(max(float(np.max(np.abs(path.terminal_state-v))) for path,v in zip(paths,y,strict=True)))
        div.append(max(abs(path.divergence_integral) for path in paths))
        integral.append(max(abs(path.integral_identity_logpdf-path.model_logpdf) for path in paths))
        nfe.append([path.nfe for path in paths])
    return np.asarray(density), states, div, integral, nfe


def pair_errors(values, exact, selection=None):
    e = values-exact
    if selection is None:
        a,b = np.triu_indices(len(e),1)
    else:
        a,b = selection
    return e[a]-e[b]


def approx_metrics(values, exact, near, far, cfg, allowed):
    n = values.shape[-1]
    reference = exact[:,:n]
    diff = values-reference
    local_mask = np.unique(np.r_[0,near.ravel()])
    distant = np.unique(np.r_[far.ravel(),len(values)-1])
    where_far = np.triu_indices(len(values),1)
    is_far = np.isin(where_far[0],distant)|np.isin(where_far[1],distant)
    far_pairs = tuple(a[is_far] for a in where_far)
    local_pair = pair_errors(values[local_mask],reference[local_mask])
    far_pair = pair_errors(values,reference,far_pairs)
    ratio = pair_errors(values,reference)
    score, curve = finite(values,near,cfg["steps"])
    ref_score, ref_curve = finite(reference,near,cfg["steps"])
    s_err = score[:,-1]-ref_score[:,-1]
    c_err = (curve[:,-1]-ref_curve[:,-1])/np.maximum(1,np.abs(ref_curve[:,-1]))
    rmse = lambda x: float(np.sqrt(np.mean(x**2)))
    score_rmse = [rmse(a) for a in s_err]
    curve_rmse = [rmse(a) for a in c_err]
    t = cfg["thresholds"]
    metrics = dict(draw_count=n, absolute_value_rmse_nat=rmse(diff),
                   absolute_value_max_nat=float(np.max(np.abs(diff))),
                   all_pair_rmse_nat=rmse(ratio), local_pair_rmse_nat=rmse(local_pair),
                   far_pair_rmse_nat=rmse(far_pair), local_pair_max_nat=float(np.max(np.abs(local_pair))),
                   far_pair_max_nat=float(np.max(np.abs(far_pair))),
                   directional_error_rmse_nat_per_u=score_rmse,
                   curvature_scaled_rmse=curve_rmse)
    metrics["gates"] = dict(related_G_pair_rmse=metrics["all_pair_rmse_nat"]<=allowed,
         local_pair_max=metrics["local_pair_max_nat"]<=t["near_pair_max_nat"],
         far_pair_max=metrics["far_pair_max_nat"]<=t["far_pair_max_nat"],
         directional=max(score_rmse)<=t["approx_direction_rmse_nat_per_u"],
         curvature=max(curve_rmse)<=t["approx_curvature_scaled_rmse"])
    metrics["passed"] = all(metrics["gates"].values())
    return metrics


def numerical_metrics(reference, zero, details, analytic_s, analytic_c, near, cfg, stats):
    t = cfg["thresholds"]
    s, c = finite(reference,near,cfg["steps"])
    s_error = np.abs(s[:,-1]-analytic_s)
    zscore, zcurve = finite(zero[2],near,cfg["steps"])
    zero_s_error = float(np.max(np.abs(zscore-s[:,:,:zero.shape[-1]])))
    zero_c_error = float(np.max(np.abs(zcurve-c[:,:,:zero.shape[-1]])))
    c_error = np.abs(c[:,-1]-analytic_c)
    denom = np.maximum(1,np.abs(c[:,-1]))
    s_diff = np.abs(s[:,:-1]-s[:,-1:,:])
    c_diff = np.abs(c[:,:-1]-c[:,-1:,:])/denom[:,None]
    err = zero-reference[None,:,:zero.shape[-1]]
    per_mode = np.ptp(err,axis=1).max(axis=1)
    # Direct solver and terminal differences use the same G observations.
    variants = zero[[0,1,3]]-zero[2]
    spans = np.ptp(variants,axis=1).max(axis=1)
    ode = np.max(np.abs(finite(zero[1],near,cfg["steps"])[0]-finite(zero[2],near,cfg["steps"])[0]))
    result = dict(absolute_zero_error_nat=float(np.abs(err).max()),zero_pair_error_span_nat=per_mode.tolist(),
                  production_strict_terminal_span_nat=spans.tolist(),zero_ode_score_error=float(ode),
                  zero_vs_reference_direction_max=zero_s_error,zero_vs_reference_curvature_max=zero_c_error,
                  recorded_max_terminal_state_error=max(details["state"]),
                  recorded_max_divergence_integral=max(details["div"]),
                  recorded_max_integral_identity_error=max(details["integral"]),
                  reference_factorization_error_nat=max(stats["factorization"]),
                  reference_congruence_asymmetry=max(stats["asymmetry"]),
                  reference_solve_residual=max(stats["solve"]),
                  score_convergence_max_h_and_half=np.max(s_diff,axis=(0,2)).tolist(),
                  curvature_scaled_convergence_max_h_and_half=np.max(c_diff,axis=(0,2)).tolist(),
                  score_analytic_max=float(s_error.max()),curvature_analytic_max=float(c_error.max()),
                  curvature_analytic_excess_max=float(np.max(c_error-t["curvature_identity_relative"]*np.abs(analytic_c))))
    result["gates"] = dict(
        zero_identity=result["absolute_zero_error_nat"]<=t["zero_absolute_nat"] and
                      max(result[k] for k in ("recorded_max_terminal_state_error","recorded_max_divergence_integral",
                                               "recorded_max_integral_identity_error"))<=t["zero_state_abs"],
        numerical_density=max(stats["factorization"])<=t["reference_factorization_nat"] and
                      max(*stats["asymmetry"],*stats["solve"])<=t["center_whitened_reconstruction"],
        production_strict_terminal=spans[0]<=t["production_pair_span_nat"] and
                   spans[1]<t["strict_pair_span_nat"] and spans[2]<t["terminal_pair_span_nat"],
        score=max(ode,zero_s_error)<=t["ode_score_nat_per_u"] and s_error.max()<=t["step_score_nat_per_u"] and
              s_diff.max()<=t["step_score_nat_per_u"],
        curvature=zero_c_error<=t["curvature_identity_absolute_nat_per_u2"] and c_diff.max()<=t["curvature_step_scaled_max"] and
                  result["curvature_analytic_excess_max"]<=t["curvature_identity_absolute_nat_per_u2"])
    result["passed"] = all(result["gates"].values())
    return result


def verify(out, cfg, registry, theta, near, far, vectors, phys, migr):
    from sgwb_diffusion.models.vp import VPSchedule

    prereq = read(phys/"physical.json")
    paths = [phys/f"cov-{i}.npy" for i in range(len(theta))]
    check([DENSE["digest"](p) for p in paths]==prereq["dense_sha256"],"Covariance fingerprints")
    data_path = phys/"diagnostic.npz"
    migration_path = migr/"migration.npz"
    staged = read(migr/"migration.json")
    check(digest(data_path)==prereq["archive_sha256"] and
          digest(migration_path)==staged["archive_sha256"] and
          digest(phys/"physical.json")==staged["physical_sha256"],"Staged inputs")
    with np.load(data_path,allow_pickle=False) as q:
        g = q["states"][0]
        np.testing.assert_array_equal(q["theta"],theta)
    with np.load(migration_path,allow_pickle=False) as q:
        blocks,full,small = (q[key] for key in ("blocks","full","projected"))
        np.testing.assert_array_equal(q["theta"],theta)
    matrices = [np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]
    old = RESULTS/"p66-tdcii-lc5"
    old_file = np.load(old/"dense-stable-loglike.npz",allow_pickle=False)
    old_obs = np.load(old/"diagnostic.npz",allow_pickle=False)
    old_y = old_obs["states"][0]
    old_stencil = old_obs["theta"]
    overlap = [int(np.argmin(np.max(np.abs(old_stencil-t),axis=1))) for t in theta]
    overlap = [(i,j) for i,j in enumerate(overlap) if np.allclose(theta[i],old_stencil[j],rtol=0,atol=1e-13)]
    check(len(overlap)==13,"LC5.3 overlap")
    masses = {}
    diagnostics = { "theta":theta, "near":near, "far":far, "directions":vectors,
                    "G_observations":g }
    projections = {"full":np.arange(395),"marginal":np.asarray(cfg["coordinates"]["projection"])}
    plan = runpy.run_path(str(ROUTE/"run-tdcii-p6-gp-sampler.py"))
    schedule = VPSchedule(**read(plan["HANDOFF"])["vp_schedule"])
    for domain,bins in projections.items():
        start = perf_counter()
        ids = np.arange(4740).reshape(2,395,6)[:,bins].ravel()
        y = g[...,ids]
        # The center is a fixed numerical conditioning map for the dense answer.
        l0,scale,_ = LC5["factor"](projected(matrices[0],ids))
        y0 = solve_triangular(l0,y.T/scale[:,None],lower=True)
        n = cfg["draws"]["flow_draws"]
        jac = 4*len(bins)*np.log(6)
        constant = jac - np.log(scale*l0.diagonal()).sum()-0.5*len(ids)*np.log(2*np.pi)
        likelihood, zero_results = [], []
        details = dict(state=[],div=[],integral=[],nfe=[])
        stats = dict(factorization=[],asymmetry=[],solve=[],diag=[],
                     candidate_whitening_roundtrip=[],lc53_overlap=[])
        values = {}
        failures = {}
        overlap_errors = []
        for i,matrix in enumerate(matrices):
            matrix = projected(matrix,ids)
            exact, err, asym, solve, diag = DENSE["dense_stable"]((l0,scale),y0,matrix,constant)
            likelihood.append(exact)
            for key,x in (("factorization",err),("asymmetry",asym),("solve",solve),("diag",diag)):
                stats[key].append(x)
            li,si,ci = LC5["factor"](matrix)
            z = solve_triangular(li,y[:n].T/si[:,None],lower=True)
            reconstruction = (li@z)*si[:,None]
            stats["candidate_whitening_roundtrip"].append(float(np.max(np.abs(reconstruction-y[:n].T)/si[:,None])))
            log_factor = jac-np.log(li.diagonal()*si).sum()
            zero, state, div, integ, nfe = zero_control(z.T,log_factor,schedule,registry)
            zero_results.append(zero)
            for k,item in (("state",state),("div",div),("integral",integ),("nfe",nfe)):
                details[k].append(item)
            for label in cfg["candidates"]:
                try:
                    if label in ("original","matched"):
                        b = blocks[i, int(label=="matched")][:,bins].reshape(-1,6,6)
                        val = LC5["approx_density"]("A_matched",y,matrix,b,len(bins))
                    elif label in ("within_day_dense","proper_dense"):
                        mode = "same_day_dense" if label=="within_day_dense" else label
                        val = LC5["approx_density"](mode,y,matrix,None,len(bins))
                    else:
                        # Preserve original bin distances for the noncontiguous marginal.
                        # For the full grid the inherited banded Cholesky is faster.
                        radius = int(label.split("_")[1])
                        if domain=="full":
                            val = LC5["approx_density"]("frequency_banded_with_cross_day",y,matrix,None,len(bins),radius)
                        else:
                            index = np.tile(np.repeat(bins,6),2)
                            reduced = matrix * (np.abs(index[:,None]-index)<=radius)
                            quad,norm = LC5["density_parts"](y,np.zeros(len(ids)),reduced)
                            val = quad+norm-0.5*len(ids)*np.log(2*np.pi)
                    check(np.isfinite(val).all(),"Nonfinite candidate density")
                    values.setdefault(label,[]).append(val+jac)
                except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:
                    failures.setdefault(label,[]).append(dict(point=i,message=str(e)))
            if domain=="full" and i in dict(overlap):
                old_coord = solve_triangular(l0,old_y.T/scale[:,None],lower=True)
                old_ll = DENSE["dense_stable"]((l0,scale),old_coord,matrix,constant)[0]
                mismatch = old_ll-old_file["w395_s0_dense"][dict(overlap)[i],0]
                overlap_errors.append(mismatch)
                stats["lc53_overlap"].append(float(np.max(np.abs(mismatch))))
            print(f"{domain} known answer {i+1}/{len(theta)}, {perf_counter()-START:.1f}s",flush=True)
        reference = np.stack(likelihood)
        zero = np.moveaxis(zero_results,1,0)
        sa,ca = covariance_derivatives(matrices,ids,l0,scale,near,cfg["steps"],y0)
        nz = dict(details,state=np.ravel(details["state"]).tolist(),div=np.ravel(details["div"]).tolist(),
                  integral=np.ravel(details["integral"]).tolist())
        num = numerical_metrics(reference,zero,nz,sa,ca,near,cfg,stats)
        t = cfg["thresholds"]
        stats["lc53_overlap_pair_span_nat"] = float(np.ptp(overlap_errors,axis=0).max()) if overlap_errors else None
        overlap_ok = not overlap_errors or stats["lc53_overlap_pair_span_nat"]<t["strict_pair_span_nat"]
        reconstruction_ok = max(stats["candidate_whitening_roundtrip"])<=t["center_whitened_reconstruction"]
        num["gates"].update(lc53_overlap=overlap_ok,whitening_roundtrip=reconstruction_ok)
        num["passed"] = all(num["gates"].values())
        all_values = {k:np.stack(v) for k,v in values.items() if k not in failures}
        baseline = all_values["matched"]
        e0 = float(np.sqrt(np.mean(pair_errors(baseline,reference)**2)))
        allowed = min(t["correlated_rmse_cap_nat"],t["correlated_fraction_of_a_matched"]*e0)
        candidates = {label:approx_metrics(value,reference,near,far,cfg,allowed)
                      for label,value in all_values.items()}
        migration_report = {}
        migrated = full if domain=="full" else small
        for k,seed in enumerate(cfg["seeds"]):
            strict,medium = migrated[:,0,k],migrated[:,1,k]
            subset = reference[:,:strict.shape[-1]]
            migration_limit = min(t["correlated_rmse_cap_nat"],t["correlated_fraction_of_a_matched"]*
                                  np.sqrt(np.mean(pair_errors(baseline[:,:strict.shape[-1]],subset)**2)))
            cell = approx_metrics(strict,reference,near,far,cfg,migration_limit)
            delta = medium-strict
            stability = finite(delta,near,cfg["steps"])[0]
            mid_score,mid_curve = finite(strict,near,cfg["steps"])
            curvature_drift = finite(delta,near,cfg["steps"])[1]
            cell.update(strict_ode_pair_span_nat=float(np.ptp(delta,axis=0).max()),
                        strict_ode_direction_max_nat_per_u=float(np.abs(stability).max()),
                        strict_ode_scaled_curvature_max=float(np.max(np.abs(curvature_drift)/
                                                            np.maximum(1,np.abs(mid_curve)))),
                        score_step_max_nat_per_u=float(np.max(np.abs(mid_score[:,:-1]-mid_score[:,-1:]))),
                        curvature_step_scaled_max=float(np.max(np.abs(mid_curve[:,:-1]-mid_curve[:,-1:])/
                                                            np.maximum(1,np.abs(mid_curve[:,-1:])))),
                        G_pair_rmse_limit_nat=float(migration_limit))
            migration_report[str(seed)] = cell
            diagnostics[f"{domain}_migration_{seed}"] = migrated[:,:,k]
        masses[domain] = dict(coordinates=len(ids), obs_count=len(g), flow_subset=n,
            G_pair_rmse_limit_nat=allowed, reference=num, stats=stats, zero_nfe=details["nfe"],
            candidates=candidates, failed_covariance=failures, migration=migration_report,
            wall_seconds=perf_counter()-start)
        diagnostics.update({f"{domain}_reference":reference,f"{domain}_zero":zero,
                            f"{domain}_analytic_direction":sa,f"{domain}_analytic_curvature":ca})
        diagnostics.update({f"{domain}_{key}":value for key,value in all_values.items()})
    old_file.close()
    old_obs.close()
    archived = RESULTS/"p66-tdcii-lc2"
    historical = runpy.run_path(str(ROUTE/"verify-tdcii-p66-lc2.py"))["verify_zero_training"](archived)
    check(historical["limit"]==cfg["thresholds"]["zero_training_score_rmse"],"Trained zero limit")
    archive = out/"known-answer.npz"
    np.savez_compressed(archive,**diagnostics)
    receipt(out,"verification",cfg,archive_sha256=digest(archive),exact_passed=all(
             v["reference"]["passed"] for v in masses.values()),historical_trained_zero=historical,
             threshold_source="v1.8 plus preregistered LC5.4 local/curvature tolerances",
             scoped_results=masses,physical_receipt_sha256=digest(phys/"physical.json"),
             migration_receipt_sha256=digest(migr/"migration.json"),sampling_paused=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("physical","models","migration","verify"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--physical",type=Path)
    parser.add_argument("--migration",type=Path)
    parser.add_argument("--models",type=Path)
    args = parser.parse_args()
    cfg, prior, registry, theta, near, far, vectors = setup()
    args.out.mkdir(parents=True)
    if args.stage=="physical":
        physical(args.out,cfg,prior,theta)
    elif args.stage=="models":
        model_projection(args.out,cfg,registry,theta)
    elif args.stage=="migration":
        migration(args.out,cfg,registry,theta,args.physical,args.models)
    else:
        verify(args.out,cfg,registry,theta,near,far,vectors,args.physical,args.migration)


if __name__=="__main__":
    main()
