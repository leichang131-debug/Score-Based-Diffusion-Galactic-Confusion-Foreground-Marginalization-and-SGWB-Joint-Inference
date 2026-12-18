#!/usr/bin/env python3
"""V1.9 item 02 source closure and independent-center fourth-cumulant audit."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

from sgwb_diffusion.likelihoods.joint_score import covariance_factor, whiten_rows
from sgwb_diffusion.physics.foreground import frequency_band_indices, target_band_power
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.physics.tdcii_population import source_phases

ROOT = Path("results/research/route-b")
SCRIPT = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-v19-step02.json")
STAGE01 = runpy.run_path(str(SCRIPT / "verify-tdcii-v19-step01.py"))
KERNEL = ROOT / "p66-tdcii-lc57/kernel/kernel.npz"
check, read, digest, pack = [STAGE01[k] for k in ("check","read","digest","pack")]
DIM = 60
UPPER = np.triu_indices(DIM, 1)
DIAG = np.arange(DIM)


def input_checks(cfg):
    for name, sha in cfg["pinned_sha256"].items():
        check(digest(Path(name)) == sha, f"changed registration input: {name}")
    step1 = read(ROOT / "v19-step01/verification.json")
    check(step1["status"] == "passed" and cfg["sampling"] == step1["sampling"]
          and all(cfg["sampling"].values()), "step 01 handoff")
    revision = subprocess.check_output(
        ["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    check(subprocess.check_output(["git","show",f"{revision}:{CONFIG}"]) == CONFIG.read_bytes(),
          "registration must be committed")
    return step1, revision


def coefficient_batches(ctx, kernel, positions):
    """Rebuild zero-phase cosine/sine coefficients on the exact registered bins."""
    from Triangle.TDIFly import TDIFlyGB

    _, _, layout, _, driver, orbit, _, rows, _, engine, pilot, _, _ = ctx
    bins = layout["rfft_bin_indices"][positions]
    count, nf, dt = (layout[key] for key in ("raw_samples_per_segment", "fft_samples", "cadence_s"))
    crop = (count-nf)//2
    bands = frequency_band_indices(rows[:,1],kernel["band_edges_hz"])
    carriers = np.rint(rows[:,1]*nf*dt).astype(int)
    h = engine["half_period_harmonics"]
    harmonics = np.arange(-h,h+1)
    generators = [TDIFlyGB(orbit,xyz2_p_strings(),
                            driver.time_tcb_s[d*count+crop:d*count+crop+nf],
                            Nsparse=engine["envelope_samples"],drop_points=pilot["waveform_drop_points"])
                  for d in range(2)]
    band_index = {int(b):i for i,b in enumerate(kernel["populated_band_indices"])}
    columns = np.arange(DIM).reshape(2,len(bins),6)
    for carrier, ix, subset in STAGE01["batches"](rows,carriers,bands,engine["batch_size"],False):
        active = np.flatnonzero(np.abs(bins-carrier) <= engine["radius_bins"])
        if not len(active):
            continue
        theta = tdifly_parameters(subset)
        branches = []
        for gen in generators:
            envelope = complex_envelope(gen(theta,domain="frequency"),gen,subset[:,1],harmonics)
            branches.append(windowed_branches(envelope,subset[:,1],bins[active][None],harmonics,nf,dt))
        a,b = (np.stack(side,axis=1) for side in zip(*branches,strict=True))
        yield band_index[bands[ix[0]]], ix, columns[:,active].ravel(), a,b


def weights(kernel, theta):
    power = target_band_power(kernel["band_edges_hz"],theta[2:6],kernel["hubble_si"].item(),
                              kernel["reference_frequency_hz"].item(),order=kernel["quadrature_order"].item())
    return np.sqrt(power[kernel["populated_band_indices"]]/kernel["uncut_catalogue_power"])


def relative(actual, target):
    return float(np.max(np.abs(actual-target))/np.max(np.abs(target)))


def moments(a,b):
    aa, bb, ab = a*a, b*b, a*b
    v = .5*(aa+bb)
    k = -.5*(v.T@v)-.25*(aa.T@aa+bb.T@bb+2*(ab.T@ab))
    return k,-1.5*(v*v).sum(0),v.sum(0)


def projected(a,b,directions):
    v = .5*((a@directions.T)**2+(b@directions.T)**2)
    return -1.5*(v*v).sum(0)


def exact_quadrature(a,b):
    """Independently integrate each source over eight equally spaced phases."""
    phi = np.arange(8)*np.pi/4
    x = a[:,None,:]*np.cos(phi)[None,:,None]+b[:,None,:]*np.sin(phi)[None,:,None]
    centered = x-x.mean(axis=1,keepdims=True)
    cov = np.einsum("hni,hnj->hij",centered,centered)/len(phi)
    sq = centered**2
    fourth = np.einsum("hni,hnj->hij",sq,sq)/len(phi)
    v = np.diagonal(cov,axis1=1,axis2=2)
    cumulant = fourth-v[:,:,None]*v[:,None,:]-2*cov**2
    return float(np.abs(x.mean(axis=1)).max()),cumulant.sum(0)


def library(ctx,kernel,positions,step1,e):
    """Accumulate independent source Gram and rebuild the original P foreground sums."""
    cfg01 = read(STAGE01["PROTOCOL"])
    source_bank = Path(read(STAGE01["FRESH"])["convergence_archive_path"])
    check(digest(source_bank) == read(STAGE01["FRESH"])["convergence_archive_sha256"],
          "source archive identity")
    with np.load(source_bank,allow_pickle=False) as z:
        ids = z["recommended_guarded_row_ids"]
    src = step1["source_and_phase"]
    array_hash = STAGE01["array_hash"]
    check(array_hash(ids,"<i8") == src["guarded_ordered_source_ids_sha256"],"catalogue order")
    rng = cfg01["randomness"]
    phase = np.stack([source_phases(ids,rng["namespaces"]["step_01_identity"],
                                    rng["component_tags"]["P_phase"],rep) for rep in rng["pair_indices"]])
    check([array_hash(p) for p in phase] == src["P_phase_sha256_by_pair"],"keyed epoch phase replay")
    z = np.exp(1j*phase)
    gram = np.zeros_like(kernel["band_covariance"])
    summation = np.zeros((len(z),DIM))
    ws = weights(kernel,ctx[6])
    batches = []
    touched = []
    for band,ix,cols,plus,minus in coefficient_batches(ctx,kernel,positions):
        co,si = [pack(x).reshape(len(ix),-1) for x in (plus+minus,1j*(plus-minus))]
        gram[band][np.ix_(cols,cols)] += (co.T@co+si.T@si)*.5
        # Complex amplitude replay is independent of the moment expansion.
        q = z[:,ix]*ws[band]
        val = pack((q@plus.reshape(len(ix),-1)+q.conj()@minus.reshape(len(ix),-1))
                   .reshape(len(z),2,-1,3)).reshape(len(z),-1)
        summation[:,cols] += val
        batches.append((band,cols,co,si))
        touched.extend(ix.tolist())
    check(len(touched) == len(set(touched)) == src["projected_unique_source_count"],"source coverage")
    check(array_hash(ids[np.sort(touched)],"<i8") == src["projected_support_ordered_ids_sha256"],
          "source ID union")
    with np.load(ROOT/"v19-step01/observations.npz",allow_pickle=False) as a:
        idx = step1["real_projection_indices"]
        observed = a["full_foreground"][1][:,idx].reshape(len(z),2,5,6)
    err = STAGE01["peak_relative"](summation.reshape(len(z),2,5,6),observed)
    check(float(err.max()) <= e["source_sum_peak_relative"],"source sum differs from frozen step01")
    cov_error = relative(gram,kernel["band_covariance"])
    check(cov_error <= e["band_covariance_peak_relative"],"source covariance differs from exact cache")
    return batches,gram,float(err.max()),cov_error


def centers(curves,batches,gram,kernel,reference,basis,directions,e):
    all_k, all_w, all_v = [],[],[]
    diagnostic = np.zeros(6)
    for theta in curves:
        w = weights(kernel,theta)
        c = reference(theta)
        factor = covariance_factor(c)
        whiten = whiten_rows(np.eye(DIM),factor)@basis
        # Replace only the DWD contribution of the independent dense covariance.
        physical = c + np.einsum("b,bij->ij",w*w,gram-kernel["band_covariance"])
        covariance_error = np.max(np.abs(whiten.T@physical@whiten-np.eye(DIM)))
        diag_marginal = np.diag(whiten.T@np.einsum("b,bij->ij",w*w,gram)@whiten)
        k_all,k_diagonal,variance,k_w = np.zeros((DIM,DIM)),np.zeros(DIM),np.zeros(DIM),np.zeros(len(directions))
        p_mean,p_quad = exact_quadrature(*[
            a[:e["phase_quadrature_source_rows_per_first_supported_block"]] @
            (whiten[batches[0][1]]*w[batches[0][0]]) for a in batches[0][2:]
        ])
        a0,b0 = (a[:e["phase_quadrature_source_rows_per_first_supported_block"]] @
                 (whiten[batches[0][1]]*w[batches[0][0]]) for a in batches[0][2:])
        qerr = np.abs(p_quad-moments(a0,b0)[0]).max()
        for band,ix,co,si in batches:
            t = whiten[ix]*w[band]
            a,b = co@t,si@t
            k,diag,var = moments(a,b)
            k_all += k
            k_diagonal += diag
            variance += var
            k_w += projected(a,b,directions)
        errs = [covariance_error, np.abs(variance-diag_marginal).max(),
                np.abs(np.diag(k_all)-k_diagonal).max(),p_mean,qerr, float(np.abs(k_all-k_all.T).max())]
        diagnostic = np.maximum(diagnostic,errs)
        check(np.isfinite(k_all).all() and (k_all<=0).all() and (k_w<=0).all(),
              "finite negative physical cumulants")
        check((variance >= 0).all() and variance.max()<=1+e["white_covariance_abs"],
              "source share of whitened variance")
        all_k.append(k_all)
        all_v.append(variance)
        all_w.append(k_w)
    check(diagnostic[0] <= e["white_covariance_abs"] and diagnostic[1] <= e["white_covariance_abs"],
          "full covariance / independent variance closure")
    check(max(diagnostic[2],diagnostic[5]) <= e["diagonal_formula_abs"],"two fourth-moment formulas")
    check(diagnostic[3] <= e["white_mean_abs"] and diagnostic[4] <= e["phase_quadrature_abs"],
          "eight-angle mean / fourth-moment checks")
    return np.asarray(all_k), np.asarray(all_w), np.asarray(all_v), diagnostic.tolist()


def model_entries(curves,cfg,directions):
    bounds = np.asarray(cfg["design"]["bounds_code"])
    q = 2*(curves-bounds[:,0])/np.diff(bounds,axis=1).ravel()-1
    lam = cfg["model"]["lambda"]
    seeds = cfg["model"]["seeds"]
    fit = read(ROOT/"p66-tdcii-lc57-repair/fits/fits.json")
    diag = []
    for seed in seeds:
        p = Path(cfg["model"]["physical_weights"][str(seed)])
        receipt, = (job for job in fit["jobs"] if job["arm"]=="moment-hybrid"
                    and job["domain"]=="physical" and job["seed"]==seed)
        check(digest(p)==receipt["saves"]["20000"]["sha256"],"official EMA identity")
        with np.load(p,allow_pickle=False) as f:
            h = np.tanh(q@f["ema_encoder"]+f["ema_bias"])@f["ema_head"]+f["ema_offset"]
        delta = .97*expit(h)
        within = 1-delta**2
        check(np.all(within>0) and np.array_equal(within+delta**2,np.ones_like(within)),
              "normalized, moment-matched mixture")
        diag.append(-2*lam*delta**4)
    rows = np.stack(diag,axis=1)
    full = np.zeros((len(curves),len(seeds),DIM,DIM))
    full[:,:,DIAG[:8],DIAG[:8]] = rows
    # Orthogonal projections of independent symmetric mixture components.
    extra = rows @ directions[:,:8].T**4
    return full,extra


def dev_controls(dev_k,dev_extra,batches,kernel,reference,basis,curves,directions,cfg):
    """Compare rank-eight amplitude and rotated moment parametrizations for development only."""
    lam = cfg["model"]["lambda"]
    target = dev_k.mean(axis=0)
    slots = np.arange(8)
    amplitude_only = np.diag(np.clip(np.diag(target),-2*lam*.97**4,0)* (DIAG<8))
    # Choose a deterministic exploratory rotation from the development-only mixed matrix.
    _, u = np.linalg.eigh(target)
    u = u[:,slots]
    rotated_goal = []
    for theta in curves:
        transform = (whiten_rows(np.eye(DIM),covariance_factor(reference(theta)))@basis)@u
        w = weights(kernel,theta)
        v_goal = np.zeros(len(slots))
        for band,idx,co,si in batches:
            t = transform[idx]*w[band]
            a,b = co@t,si@t
            v_goal -= 1.5*np.sum((.5*(a*a+b*b))**2,axis=0)
        rotated_goal.append(v_goal)
    rotation_delta = np.clip(np.mean(rotated_goal,axis=0),-2*lam*.97**4,0)
    rotated = ((u*u)*rotation_delta)@(u*u).T
    out = {}
    for name,mat,alt in [
        ("zero",np.zeros_like(target),np.zeros(len(directions))),
        ("amplitude_rank8",amplitude_only,(directions**4)@np.diag(amplitude_only)),
        ("rotated_rank8",rotated,((directions@u)**4)@rotation_delta),
    ]:
        diff = mat - dev_k
        out[name] = dict(diagonal_rmse=float(np.sqrt(np.mean(diff[:,DIAG,DIAG]**2))),
                         mixed_rmse=float(np.sqrt(np.mean(diff[:,UPPER[0],UPPER[1]]**2))),
                         direction_rmse=float(np.sqrt(np.mean((alt-dev_extra)**2))))
    return out


def decide(data,cfg):
    physical = data["physical_eval"]
    model = data["model_eval"]
    dev = data["physical_dev"]
    scales = np.maximum(1e-10, np.sqrt(np.array([
        np.mean(dev[:,DIAG,DIAG]**2),np.mean(dev[:,UPPER[0],UPPER[1]]**2)])))
    check(physical.shape==(len(cfg["design"]["evaluation_centers"]),DIM,DIM)
          and model.shape==(len(physical),2,DIM,DIM),"test data shape")
    delta = []
    for ix,(j,k) in enumerate(((DIAG,DIAG),UPPER)):
        a,b = physical[:,j,k],model[:,:,j,k]
        delta.append(np.mean(((b-a[:,None,:])/scales[ix])**2-(a[:,None,:]/scales[ix])**2,axis=-1))
    diffs = np.stack(delta,axis=-1)
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [cfg["design"]["streams"]["evaluation"],cfg["design"]["tags"]["center_bootstrap"]])))
    n = len(diffs)
    draws = rng.integers(n,size=(cfg["metric"]["n_bootstrap"],n))
    boot = diffs[draws].mean(axis=1)
    upper = np.quantile(boot,1-.05/4,axis=0)
    estimate = diffs.mean(axis=0)
    out = []
    for i,seed in enumerate(cfg["model"]["seeds"]):
        for j,label in enumerate(("diagonal","mixed")):
            ax = (DIAG,DIAG) if j == 0 else UPPER
            a = physical[:,ax[0],ax[1]]
            b = model[:,i,ax[0],ax[1]]
            out.append(dict(seed=seed,metric=label,mean=float(estimate[i,j]),
                            raw_rmse_B=float(np.sqrt(np.mean((b-a)**2))),
                            raw_rmse_G=float(np.sqrt(np.mean(a*a))),
                            simultaneous_upper_95=float(upper[i,j]),
                            positive_center_count=int(np.sum(diffs[:,i,j]>0)),
                            passes=bool(upper[i,j]<=0)))
    cov = data["physical_extra_eval"]
    extra = data["model_extra_eval"]
    return dict(scales=scales.tolist(), tests=out,
                all_four_pass=bool(np.all(upper<=0)),
                physical_improvement=bool(np.all(upper<=0) and np.any(upper<0)),
                independent_projection_raw_rmse={
                    "G":float(np.sqrt(np.mean(cov**2))),
                    **{str(s):float(np.sqrt(np.mean((extra[:,i]-cov)**2)))
                       for i,s in enumerate(cfg["model"]["seeds"])}
                })


def guards(cfg):
    path = ROOT/"p66-tdcii-lc57-shrink/screen-decision.json"
    previous = read(path)
    active = previous["result"]["primary"]
    check(active["lambda_value"]==cfg["model"]["lambda"] and
          previous["weights"]["physical"]==cfg["model"]["physical_weights"] and
          active["passed"] and all(active["gates"].values()), "historical candidate identity and guards")
    metrics = active["metrics"]
    bounds = {"risk":.25,"P_nll":.01,"G_nll":.01}
    values = {k:metrics[k]["adjusted_upper"] for k in bounds}
    check(all(values[k]<=bounds[k] for k in bounds), "historical risk/NLL bounds")
    threshold = min(.1,.7*previous["synthetic_zero_pair_rmse"])
    check(previous["synthetic_pair_gate"]==threshold, "historical mixture rule")
    mixture = {str(seed):active["mixture"][str(seed)]["rmse"] for seed in cfg["model"]["seeds"]}
    check(all(v<=threshold for v in mixture.values()), "historical known mixture")
    return dict(status="archived checks for the identical frozen candidate",
                source=str(path),adjusted_upper=values,limits=bounds,
                mixture_pair_gate=threshold,mixture_rmse=mixture)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--develop-to",type=Path)
    group.add_argument("--evaluate-to",type=Path)
    group.add_argument("--verify",type=Path)
    parser.add_argument("--development",type=Path)
    args=parser.parse_args()
    start=perf_counter()
    cfg=read(CONFIG)
    step1,registration=input_checks(cfg)
    if args.verify:
        r=read(args.verify/"verification.json")
        p=args.verify/"cumulants.npz"
        check(digest(p)==r["cumulants_sha256"] and digest(CONFIG)==r["protocol_sha256"]
              and digest(Path(__file__))==r["runner_sha256"],"receipt hashes")
        check(registration==r["protocol_commit"] and r["sampling"]==cfg["sampling"],"receipt registration")
        check((args.verify/"development.json").read_bytes() == subprocess.check_output(
            ["git","show",f"{r['development_commit']}:{ROOT/'v19-step02/development.json'}"]),
            "committed development record")
        check(r["historical_guards"] == guards(cfg), "historical guards changed")
        with np.load(p,allow_pickle=False) as a:
            check(decide(dict(a),cfg)==r["comparison"],"bootstrap replay")
            np.testing.assert_array_equal(a["evaluation_centers"],cfg["design"]["evaluation_centers"])
            np.testing.assert_array_equal(a["directions"],cfg["coordinates"]["independent_directions"])
        check(r["formal_step_03_admitted"] == r["comparison"]["all_four_pass"], "gate decision")
        print("PASS archived fourth-cumulant comparison and disposition")
        return
    e=cfg["engineering"]
    check(os.environ.get("OPENBLAS_NUM_THREADS")==str(e["threads"]) and
          os.environ.get("OMP_NUM_THREADS")==str(e["threads"]), "thread budget")
    r=runpy.run_path(str(SCRIPT/"run-tdcii-p66-lc57.py"))
    basis=r["bases"]()
    directions=np.asarray(cfg["coordinates"]["independent_directions"])
    np.testing.assert_allclose(basis.T@basis,np.eye(DIM),rtol=0,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(directions,axis=1),np.ones(len(directions)),atol=1e-12)
    ctx=runpy.run_path(str(SCRIPT/"run-tdcii-p6-pn.py"))["load_context"](point_index=1)
    with np.load(KERNEL,allow_pickle=False) as z:
        kernel=dict(z)
    reference=r["covariance_kernel"](kernel)
    positions=np.array(read(STAGE01["PROTOCOL"])["observation"]["positions"])
    batches,gram,sum_error,gram_error=library(ctx,kernel,positions,step1,e)
    print("PASS prior observation sum and finite-window source covariance",flush=True)
    out=args.develop_to or args.evaluate_to
    out.mkdir(exist_ok=False)
    dataset=out/"cumulants.npz"
    if args.develop_to:
        theta=np.asarray(cfg["design"]["development_centers"])
        k,k_proj,variance,closure=centers(theta,batches,gram,kernel,reference,basis,directions,e)
        controls=dev_controls(k,k_proj,batches,kernel,reference,basis,theta,directions,cfg)
        np.savez_compressed(dataset,physical_dev=k,physical_extra_dev=k_proj,source_variance_dev=variance,
                            dev_centers=theta,directions=directions)
        receipt=dict(protocol_commit=registration, data_sha256=digest(dataset),
                     development_controls=controls, closure=closure, sum_error=sum_error,gram_error=gram_error,
                     error_scales=np.maximum(1e-10,np.sqrt([
                         np.mean(k[:,DIAG,DIAG]**2),np.mean(k[:,UPPER[0],UPPER[1]]**2)])).tolist())
        (out/"development.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print("PASS development controls and scales",flush=True)
        return
    check(args.development is not None,"frozen development record required")
    dev=read(args.development/"development.json")
    frozen_path = ROOT/"v19-step02/development.json"
    frozen_commit = subprocess.check_output(
        ["git","log","-1","--format=%H","--",str(frozen_path)],text=True).strip()
    committed = subprocess.check_output(["git","show",f"{frozen_commit}:{frozen_path}"])
    check(committed==(args.development/"development.json").read_bytes(),
          "development scales must be committed before independent evaluation")
    devdata=args.development/"cumulants.npz"
    check(dev["protocol_commit"]==registration and digest(devdata)==dev["data_sha256"],
          "development data must precede evaluation")
    with np.load(devdata,allow_pickle=False) as a:
        data=dict(a)
    theta=np.asarray(cfg["design"]["evaluation_centers"])
    k,k_proj,variance,closure=centers(theta,batches,gram,kernel,reference,basis,directions,e)
    model,extra=model_entries(theta,cfg,directions)
    data.update(physical_eval=k,physical_extra_eval=k_proj,source_variance_eval=variance,
                model_eval=model,model_extra_eval=extra,evaluation_centers=theta)
    decision=decide(data,cfg)
    check(decision["scales"]==dev["error_scales"],"development scales changed")
    same_candidate=guards(cfg)
    np.savez_compressed(dataset,**data)
    elapsed=perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    check(elapsed<=e["wall_seconds"] and rss<=e["rss_gib"]*1024**3,"resource budget")
    receipt=dict(protocol_commit=registration, protocol_sha256=digest(CONFIG),
                 runner_sha256=digest(Path(__file__)),cumulants_sha256=digest(dataset),
                 physical_identity_passed=True,sum_error=sum_error,band_covariance_relative_error=gram_error,
                 closure=dict(zip(("white_covariance","source_variance","diagonal_match","phase_mean",
                                   "phase_quadrature_cumulant","cumulant_symmetry"),closure,strict=True)),
                 development=dev,development_commit=frozen_commit,comparison=decision,sampling=cfg["sampling"],historical_guards=same_candidate,
                 formal_step_03_admitted=decision["all_four_pass"],
                 resources=dict(seconds=elapsed,peak_rss_bytes=rss,numpy=np.__version__,python=sys.version.split()[0]))
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt["comparison"],indent=2))


if __name__=="__main__":
    main()
