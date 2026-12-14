#!/usr/bin/env python3
"""Run the registered LC5.5 mixture, physical label and isolation checks."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp, expit

ROOT = Path.cwd()
HERE = Path(__file__).resolve()
ROUTE = ROOT/"scripts/research/route-b"
RESULTS = ROOT/"results/research/route-b"
CONFIG = ROOT/"configs/research/route-b/tdcii-p66-lc55.json"
PROTOCOL = RESULTS/"p66-tdcii-lc55/protocol.md"
LC5 = runpy.run_path(str(ROUTE/"audit-tdcii-p66-lc5.py"))
L54 = runpy.run_path(str(ROUTE/"audit-tdcii-p66-lc54.py"))
read, digest = LC5["read"], LC5["digest"]

# Allow the runner to be developed in scratch before its in-repo publication.
source = HERE.with_name("joint_score.py")
if not source.is_file():
    source = ROOT/"src/sgwb_diffusion/likelihoods/joint_score.py"
spec = importlib.util.spec_from_file_location("lc55_joint_score", source)
JOINT = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = JOINT
spec.loader.exec_module(JOINT)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def registered():
    cfg=read(CONFIG)
    for name,sha in cfg["artifacts"].items():
        check(digest(ROOT/name)==sha,f"Changed registered input {name}")
    ref=read(RESULTS/"p66-tdcii-lc54/replay.json")
    check(ref["verified"] and ref["exact_after_refinement"],"LC5.4 reference not accepted")
    prior,_,_,forbidden=LC5["setup"]()
    namespace=cfg["physical"]["namespace"]
    lc54=read(L54["CONFIG"])
    check(namespace not in {*forbidden, prior["reserved"]["namespace"], prior["diagnostic"]["namespace"],
                            lc54["draws"]["namespace"]},"Random stream collision")
    check(cfg["sampling_paused"] and not cfg["locked_data_access"] and not cfg["training_weights_updated"],"Scope")
    return cfg


def max_abs(a):
    return float(np.max(np.abs(a)))


def sym(a):
    return (a+a.T)*.5


def receipt(path, cfg, start, **payload):
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    elapsed=perf_counter()-start
    check(rss<=cfg["budget"]["rss_gib"]*2**30 and elapsed<=cfg["budget"]["seconds_per_stage"],"Runtime budget")
    record=dict(config_sha256=digest(CONFIG), protocol_sha256=digest(PROTOCOL), runner_sha256=digest(HERE),
                label_kernel_sha256=digest(source), machine=platform.platform(), python=sys.version.split()[0],
                numpy=np.__version__,scipy=scipy.__version__,rss_bytes=rss,wall_seconds=elapsed,**payload)
    path.write_text(json.dumps(record,indent=2,allow_nan=False,default=lambda s:s.item())+"\n")


def mixture(out,cfg):
    import jax
    import jax.numpy as jnp
    from sgwb_diffusion.likelihoods.probability_flow import (
        integrate_probability_flow, standard_normal_logpdf, FlowSettings)
    from sgwb_diffusion.models.residual_score import ScoreEvaluation
    from sgwb_diffusion.models.vp import VPSchedule

    start=perf_counter()
    jax.config.update("jax_enable_x64",True)
    m=cfg["mixture"]
    # All three pathways are nonconstant in at least one code coordinate.
    base_mean=np.array([[-1.3,.2],[.2,-.8],[1.5,.75]])
    slope=np.array([[[.65,-.13],[.21,.05]],[[-.2,.33],[.09,.45]],[[.4,.36],[-.18,.2]]])
    logits0=np.array([-.2,.5,-.4])
    slopes=np.array([[.4,-.2],[.5,.3],[-.6,.4]])
    rho=np.array([.22,-.17,.13])
    dc=np.array([[.3,-.1],[-.12,.24]])
    vb=np.array([[-.25,.16],[.19,-.21],[.28,.38]])
    weights=np.array([1.,.6])
    x=np.asarray(m["known_x"])
    directions=np.asarray(m["direction"])
    schedule=VPSchedule(.1,20.)
    derivative_errors=[]
    arrays={}
    losses=[]
    flow_errors=[]
    for i,theta in enumerate(np.asarray(m["centers"])):
        def parameters(t):
            logits=logits0+slopes@t
            logp=logits-logsumexp(logits)
            means=base_mean+np.einsum("kjp,p->kj",slope,t)
            diag=np.exp(vb+t@dc.T)
            cov=np.array([np.diag(d)+np.array([[0,r],[r,0]]) for d,r in zip(diag,rho,strict=True)])
            return logp,means,cov,diag

        def log_joint(t):
            lp,means,cov,_=parameters(t)
            return np.stack([lp[k]-.5*(np.sum((x-mean)*np.linalg.solve(c,(x-mean).T).T,axis=1)
                                  +np.linalg.slogdet(c)[1]+x.shape[1]*np.log(2*np.pi))
                             for k,(mean,c) in enumerate(zip(means,cov,strict=True))],axis=1)

        lp,means,cov,diag=parameters(theta)
        score_prior=slopes-np.exp(lp)@slopes
        jac=[]
        for k in range(len(lp)):
            factor=JOINT.covariance_factor(cov[k])
            e=JOINT.whiten_rows(x-means[k],factor)
            derivative=JOINT.whiten_rows(slope[k].T,factor)
            changes=np.stack([JOINT.whiten_covariance(np.diag(diag[k]*dc[:,j]),*factor)
                              for j in range(len(theta))])
            jac.append(JOINT.whitened_joint_score(e,np.broadcast_to(derivative,(len(x),*derivative.shape)),
                                                 changes,score_prior[k]))
        jac=np.stack(jac,axis=1)
        lj=log_joint(theta)
        lm=logsumexp(lj,axis=1)
        prob=np.exp(lj-lm[:,None])
        teacher=jac@directions.T
        conditional=np.einsum("nk,nkv->nv",prob,teacher)
        condvar=np.einsum("nk,nkv->nv",prob,(teacher-conditional[:,None])**2)
        jd,md=[],[]
        for h in m["fd_h"]:
            lo,hi=zip(*[(log_joint(theta-h*v),log_joint(theta+h*v)) for v in directions],strict=True)
            jd.append((np.stack(hi,axis=-1)-np.stack(lo,axis=-1))/(2*h))
            md.append((logsumexp(np.stack(hi,axis=-1),axis=1)-
                       logsumexp(np.stack(lo,axis=-1),axis=1))/(2*h))
        # Independent differentiation of the normalized mixture density.
        def jax_log_joint(t, observations):
            l=jax.nn.log_softmax(jnp.asarray(logits0)+jnp.asarray(slopes)@t)
            uu=jnp.asarray(base_mean)+jnp.einsum("kjp,p->kj",jnp.asarray(slope),t)
            diag=jnp.exp(jnp.asarray(vb)+jnp.asarray(dc)@t)
            off=jnp.asarray(rho)
            cc=jnp.stack((jnp.stack((diag[:,0],off),axis=1),
                          jnp.stack((off,diag[:,1]),axis=1)),axis=1)
            e=observations[:,None,:]-uu[None,:,:]
            solved=jnp.linalg.solve(cc[None],e[...,None])[...,0]
            return l-.5*(jnp.sum(e*solved,axis=-1)+jnp.linalg.slogdet(cc)[1]+2*jnp.log(2*jnp.pi))

        independent=jax.jacfwd(lambda t: jax.scipy.special.logsumexp(jax_log_joint(t,jnp.asarray(x)),axis=1))(theta)
        # Normalized stationary-whitened Gaussian student. Variance depends on
        # both physical conditions and trainable weights, so the Jacobian matters.
        basis=np.array([[.25,-.11],[-.15,.19]])
        mean_basis=np.array([[.35,-.15],[.25,.35]])
        design=np.array([[1.,.1],[-.2,.9]])
        initial=np.asarray(m["student_weight"])
        z_weight=np.array([[.28,-.12],[.31,.09]])
        def student(t, w, obs):
            log_scales=basis@t + (z_weight@t)*w[0] + w[1]
            mean=mean_basis@t + w[2]*(design@t)
            u=(obs-mean)*jnp.exp(-log_scales)
            return -.5*jnp.sum(u**2+2*log_scales+jnp.log(2*jnp.pi),axis=-1)

        def directions_at(w):
            return jax.jacfwd(lambda t: student(t,w,jnp.asarray(x)))(theta) @ directions.T

        def joint_risk(w, labels):
            pred=directions_at(w)
            return JOINT.supervision_loss(jnp.broadcast_to(pred[:,None,:],labels.shape),
                                          labels, len(lp)*prob[...,None]*weights)

        # Independent NumPy score and mixed derivative for the Gaussian student.
        def manual(w):
            q=basis+z_weight*w[0]
            mean_coord=mean_basis+w[2]*design
            u_log=q@theta+w[1]
            e=x-mean_coord@theta
            inverse=np.exp(-2*u_log)
            score=(e*inverse)@mean_coord+((e**2)*inverse-1)@q
            terms=[]
            for dlog,dmean,dq,dm in (
                (z_weight@theta,np.zeros(2),z_weight,np.zeros_like(mean_basis)),
                (np.ones(2),np.zeros(2),np.zeros_like(basis),np.zeros_like(mean_basis)),
                (np.zeros(2),design@theta,np.zeros_like(basis),design),
            ):
                xi=-2*inverse*dlog
                term=(-dmean*inverse+e*xi)@mean_coord+(e*inverse)@dm
                term+=(-2*e*dmean*inverse+e**2*xi)@q+(e**2*inverse-1)@dq
                terms.append(term@directions.T)
            return score@directions.T,np.stack(terms,axis=-1)

        prediction,tangent=manual(initial)
        difference=prediction-conditional
        expected_risk=np.einsum("nk,nkv->nv",prob,(prediction[:,None]-teacher)**2)
        direct_gradient=2*np.einsum("nv,nvw,v->w",difference,tangent,weights)/len(x)
        grad=np.asarray(jax.grad(joint_risk,argnums=0)(initial,teacher))
        teacher_grad=np.asarray(jax.grad(joint_risk,argnums=1)(initial,teacher))
        g_fd=[]
        for h in m["fd_h"]:
            g_fd.append([(joint_risk(initial+h*e,teacher)-joint_risk(initial-h*e,teacher))/(2*h)
                         for e in np.eye(len(initial))])
        richardson=(4*np.asarray(g_fd[1])-np.asarray(g_fd[0]))/3
        predicted_loss=float(joint_risk(initial,teacher))
        # Cross-check that the student's analytic density is the zero-velocity
        # VP endpoint plus the candidate-dependent whitening Jacobian.
        vs=basis@theta+(z_weight@theta)*initial[0]+initial[1]
        mu=mean_basis@theta+initial[2]*(design@theta)
        def reference_field(state,time):
            return ScoreEvaluation(-state,-state.size)
        integrated=[integrate_probability_flow((y-mu)*np.exp(-vs),reference_field,schedule,
                    standard_normal_logpdf,FlowSettings(rtol=1e-11)).model_logpdf-vs.sum() for y in x]
        flow_errors.append(max_abs(integrated-np.asarray(student(theta,initial,x))))
        derivative_errors.append(dict(
             joint_component_fd_max=max(max_abs(v-teacher) for v in jd),
             mixture_marginal_fd_max=max(max_abs(v-conditional) for v in md),
             fisher_autodiff_error_max=max_abs(np.asarray(independent)@directions.T-conditional),
             probability_normalization_error=max_abs(prob.sum(axis=1)-1.),
             conditional_risk_identity_max=max_abs(expected_risk-difference**2-condvar),
             scalar_loss_identity_error=abs(predicted_loss-float(np.mean(expected_risk@weights))),
             gradient_manual_error=max_abs(grad-direct_gradient),
             gradient_central_fd_max=max(max_abs(v-grad) for v in g_fd),
             gradient_richardson_fd_error=max_abs(richardson-grad),
             stopped_teacher_gradient_max=max_abs(teacher_grad),
             latent_omission_delta=max_abs(np.einsum("nk,kv->nv",prob,score_prior@directions.T))))
        arrays.update({f"posterior_{i}":prob,f"joint_label_{i}":teacher,
                       f"conditional_{i}":conditional,f"conditional_variance_{i}":condvar,
                       f"conditional_risk_{i}":expected_risk,f"student_{i}":prediction,
                       f"weight_jacobian_{i}":tangent,f"grad_manual_{i}":direct_gradient,f"grad_ad_{i}":grad,f"grad_fd_{i}":np.asarray(g_fd),
                       f"marginal_ad_{i}":np.asarray(independent)@directions.T,
                       f"marginal_fd_{i}":np.asarray(md),f"joint_fd_{i}":np.asarray(jd)})
        losses.append(predicted_loss)
    t=cfg["tolerances"]
    gates={
        "complete_label_fd":max(r["joint_component_fd_max"] for r in derivative_errors)<=t["mixture_joint_fd"],
        "marginal_fd":max(r["mixture_marginal_fd_max"] for r in derivative_errors)<=t["mixture_marginal_fd"],
        "fisher_identity":max(r["fisher_autodiff_error_max"] for r in derivative_errors)<=t["fisher_identity_abs"],
        "conditional_risk":max(max(r["conditional_risk_identity_max"],r["scalar_loss_identity_error"])
                               for r in derivative_errors)<=t["conditional_risk_abs"],
        "loss_gradient":max(max(r["gradient_manual_error"],r["gradient_richardson_fd_error"])
                            for r in derivative_errors)<=t["loss_gradient_abs"],
        "latent_negative_control":min(r["latent_omission_delta"] for r in derivative_errors)>1e-3,
        "detached_labels":max(r["stopped_teacher_gradient_max"] for r in derivative_errors)==0.,
        "student_pf_normalization":max(flow_errors)<=t["fisher_identity_abs"],
    }
    archive=out/"mixture.npz"
    np.savez_compressed(archive,**arrays,weights=weights)
    receipt(out/"mixture.json",cfg,start,gates=gates,passed=all(gates.values()),checks=derivative_errors,
            gradient_refinement_sha256=digest(PROTOCOL.with_name("gradient-refinement.json")),
            archive_sha256=digest(archive),jax=jax.__version__,loss=losses,pf_density_errors=flow_errors)
    check(all(gates.values()),f"Mixture gate failed: {gates}")


def phase_responses(ctx, cache, cfg):
    """Fixed catalogue responses by band. Phase vectors never leave this routine."""
    from Triangle.TDIFly import TDIFlyGB
    from sgwb_diffusion.physics.foreground import frequency_band_indices
    from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
    from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
    from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters

    _,_,layout,freq,driver,orbit,_,rows,_,engine,pilot,_,_=ctx
    bins=layout["rfft_bin_indices"]
    nfft,dt,count=layout["fft_samples"],layout["cadence_s"],layout["raw_samples_per_segment"]
    crop=(count-nfft)//2
    bands=cache["populated_band_indices"]
    labels=frequency_band_indices(rows[:,1],cache["band_edges_hz"])
    nearest=np.rint(rows[:,1]*nfft*dt).astype(int)
    order=np.lexsort((labels,nearest))
    keys=np.column_stack((nearest[order],labels[order]))
    groups=np.split(order,np.flatnonzero(np.any(np.diff(keys,axis=0),axis=1))+1)
    rng=LC5["LC3"]["rng"]
    scope=cfg["physical"]
    streams=[rng(scope["namespace"],0,scope["phase_tag"],i) for i in range(scope["count"])]
    day_indices=np.arange(12*len(freq)).reshape(2,len(freq),6)
    response=np.zeros((len(bands),scope["count"],day_indices.size))
    moment=np.zeros((len(bands),day_indices.size,day_indices.size))
    harmonic=np.arange(-engine["half_period_harmonics"],engine["half_period_harmonics"]+1)
    generators=[TDIFlyGB(orbit,xyz2_p_strings(),driver.time_tcb_s[d*count+crop:d*count+crop+nfft],
                         Nsparse=engine["envelope_samples"],drop_points=pilot["waveform_drop_points"])
                for d in range(2)]
    band_map={int(x):j for j,x in enumerate(bands)}
    for group in groups:
        local=bins[np.abs(bins-nearest[group[0]])<=engine["radius_bins"]]
        if not len(local):
            continue
        indices=day_indices[:,local-bins[0]].ravel()
        b=band_map[labels[group[0]]]
        for begin in range(0,len(group),engine["batch_size"]):
            sub=rows[group[begin:begin+engine["batch_size"]]]
            params=tdifly_parameters(sub)
            branches=[windowed_branches(complex_envelope(gen(params,domain="frequency"),gen,
                       sub[:,1],harmonic),sub[:,1],local[None],harmonic,nfft,dt) for gen in generators]
            a,z=(np.stack(parts,axis=1) for parts in zip(*branches,strict=True))
            c,s=(LC5["pack"](v).reshape(len(sub),-1) for v in (a+z,1j*(a-z)))
            moment[b][np.ix_(indices,indices)]+=(c.T@c+s.T@s)*.5
            phase=np.array([stream.uniform(0,2*np.pi,len(sub)) for stream in streams])
            response[b][:,indices]+=np.cos(phase)@c + np.sin(phase)@s
    return response,moment


def foreground_weights(cache, theta):
    """Weights and analytic derivatives in the four DWD code coordinates."""
    from sgwb_diffusion.physics.foreground import target_band_power

    edges=cache["band_edges_hz"]
    bands=cache["populated_band_indices"]
    h0=cache["hubble_si"].item()
    ref=cache["reference_frequency_hz"].item()
    power=target_band_power(edges,np.asarray(theta)[2:6],h0,ref)[bands]
    x,q=np.polynomial.legendre.leggauss(int(cache["quadrature_order"]))
    le=np.log(edges)
    width=np.diff(le)/2
    lf=le[:-1,None]+width[:,None]*(1+x)
    lx=lf-np.log(ref)
    a,b,c,d=theta[2:6]
    sigmoid=expit(np.log(10.)*c+d*lx)
    factors=np.stack((np.full_like(lx,np.log(10.)),lx,-np.log(10.)*sigmoid,-lx*sigmoid))
    integrand=np.exp(a*np.log(10.)+b*lx-np.logaddexp(0.,c*np.log(10.)+d*lx)-2*lf)
    inner=np.sum(factors*integrand*q,axis=-1)*width*3*h0**2/(4*np.pi**2)
    weight=np.sqrt(power/cache["uncut_catalogue_power"])
    return weight, (.5*weight*inner[:,bands]/power)


def stationary_setup(ctx):
    from sgwb_diffusion.likelihoods.gaussian import spectrum_components
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS
    from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity,snapshot_xyz_tables
    from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection
    from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

    _,_,layout,freq,driver,orbit,_,_,_,_,_,pair,hubble=ctx
    n,dt=len(driver.time_tcb_s),driver.cadence_s
    f=np.fft.rfftfreq(n,dt)[1:-1]
    pop=len(freq)
    order=np.arange(pop*12).reshape(2,2,pop,3).transpose(1,2,0,3).ravel()
    signs=np.tile([1,1,1,-1,-1,-1],pop*2)
    transfer=np.fft.rfft(real_fft_projection(layout,np.arange(pop)),axis=-1)[:,1:-1].copy()
    p=pair["sky_quadrature"]
    nodes,weights=np.polynomial.legendre.leggauss(p["latitude_nodes"])
    sky=[(2*np.pi*i/p["longitude_nodes"],np.arcsin(x),w/(2*p["longitude_nodes"]))
         for i in range(p["longitude_nodes"]) for x,w in zip(nodes,weights)]
    response=snapshot_xyz_tables(midpoint_sensitivity(orbit,driver.time_tcb_s[0],n*dt),f,sky)

    def psds(t):
        _,ast,sw=spectrum_components(f,t)
        return np.stack([response["acc_transfer"]*(t[0]*1e-15)**2,
                         response["oms_transfer"]*(t[1]*1e-12)**2,
                         sgwb_xyz_psd(f,ast,response["response"],hubble),
                         sgwb_xyz_psd(f,sw,response["response"],hubble)])

    def project(psd, bins=None):
        psd=XYZ_BASIS @ psd @ XYZ_BASIS.T
        if bins is None:
            cov=LC5["project_stationary"](transfer,psd,n,dt)
            return sym(cov[np.ix_(order,order)]*signs[:,None]*signs)
        ids=np.arange(pop*12).reshape(2,pop,6)[:,bins].ravel()
        rows=order[ids[::3]]//3
        tf=transfer[rows]*signs[ids[::3],None]
        return sym(LC5["project_stationary"](tf,psd,n,dt))

    return psds,project,f


def noise_derivatives(psds, f, theta):
    """ACC, OMS, AST amplitude/index and SW amplitude/peak derivatives."""
    ln10=np.log(10.)
    u=(f/10.**theta[9])**2
    peak=-ln10*(3-21*u/(4+3*u))
    return [2*psds[0]/theta[0],2*psds[1]/theta[1],ln10*psds[2],
            np.log(f/.001)[:,None,None]*psds[2],ln10*psds[3],peak[:,None,None]*psds[3]]


def normalized_change(shift, residual, center_logdet):
    """Evaluate candidate conditional log density from whitened residual and covariance."""
    shifted=sym(shift).copy()
    shifted.flat[::len(shifted)+1]+=1.
    lower=cholesky(shifted,lower=True,check_finite=False)
    u=solve_triangular(lower,residual.T,lower=True,check_finite=False)
    return center_logdet-np.log(lower.diagonal()).sum()-.5*np.sum(u*u,axis=0)


def covariance_reference_receipt(g, observations, previous, keep):
    # At the LC5.4 center evaluate its already witnessed raw G observations
    # with the fresh total reference; this is independent of the P labels.
    factor=JOINT.covariance_factor(g)
    real=JOINT.whiten_rows(observations,factor)
    density=4*(len(keep)//12)*np.log(6)-np.log(factor[0].diagonal()*factor[1]).sum()
    density-=.5*(len(keep)*np.log(2*np.pi)+np.sum(real*real,axis=-1))
    return max_abs(density-previous),factor


def parameter_paths(theta, vectors):
    return [np.eye(len(theta))[i] for i in range(len(theta))]+list(vectors)


def physical(out,cfg,mixture_path):
    from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
    from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
    from sgwb_diffusion.physics.tdcii_finite_window import complex_to_real
    from sgwb_diffusion.likelihoods.tdcii_null_basis import XYZ_BASIS

    stage=read(mixture_path)
    check(stage["passed"] and stage["config_sha256"]==digest(CONFIG) and
          stage["archive_sha256"]==digest(mixture_path.with_name("mixture.npz")),"Mixture receipt")
    start=perf_counter()
    module=runpy.run_path(str(ROUTE/"run-tdcii-p6-pn.py"))
    ctx=module["load_context"](point_index=1)
    _,_,layout,frequency,driver,_,_,rows,_,_,_,_,_=ctx
    _,_,_,grid,_,_,vectors=L54["setup"]()
    theta=grid[0]
    scope=cfg["physical"]
    check(len(rows)==218547 and len(frequency)==395,"Reference coordinates and catalogue")
    cache_path=RESULTS.parent/"route-a/p3-tdcii-correlated/finite-window-cache.npz"
    check(digest(cache_path)==read(cache_path.with_name("cache-build.json"))["cache"]["sha256"],"P3 cache")
    with np.load(cache_path,allow_pickle=False) as f:
        cache=dict(f)
    mark=perf_counter()
    phase_bands,band_cov=phase_responses(ctx,cache,cfg)
    source_seconds=perf_counter()-mark
    print(f"Phase responses and band moments for {len(rows)} sources in {source_seconds:.1f}s",flush=True)
    weight,dw=foreground_weights(cache,theta)
    foreground=np.einsum("b,bnd->nd",weight,phase_bands)
    fg_derivatives=np.einsum("pb,bnd->npd",dw,phase_bands)
    psds,project,freq=stationary_setup(ctx)
    center_psd=psds(theta)
    n,dt=len(driver.time_tcb_s),driver.cadence_s
    noise=np.zeros_like(foreground)
    draw_seconds=perf_counter()
    rng=LC5["LC3"]["rng"]
    for k,tag in enumerate(("ACC","OMS","AST","SW")):
        for i in range(len(noise)):
            row=draw_stationary_xyz(rng(scope["namespace"],0,scope["noise_tags"][tag],i),center_psd[k],n,dt)
            noise[i]+=LC5["pack"](tdcii_spectra(row.reshape(2,-1,3),layout).fft_xyz).ravel()
    y=foreground+noise
    draw_seconds=perf_counter()-draw_seconds
    mark=perf_counter()
    full=np.arange(y.shape[-1])
    bins=np.asarray(read(LC5["CONFIG"])["probes"])
    projected_ids=full.reshape(2,395,6)[:,bins].ravel()
    # Reproduce the independently archived DWD component on the five LC3 frequencies.
    order=np.arange(60).reshape(2,2,5,3).transpose(1,2,0,3).ravel()
    sign=np.tile([1,1,1,-1,-1,-1],10)
    transform=np.kron(np.eye(20),XYZ_BASIS)[order]*sign[:,None]
    known=transform @ complex_to_real(cache["galactic_left"],cache["galactic_pseudo"]) @ transform.T
    component_rel=LC5["relative_peak"](band_cov[:,projected_ids[:,None],projected_ids],known)
    total_psd=center_psd.sum(axis=0)
    derivatives=noise_derivatives(center_psd,freq,theta)
    dc_psd={axis:value for axis,value in zip((0,1,6,7,8,9),derivatives,strict=True)}
    conditional=project(total_psd)
    total=conditional+np.einsum("b,bij->ij",weight**2,band_cov)
    covariance_seconds=perf_counter()-mark
    with np.load(RESULTS/"p66-tdcii-lc54/known-answer.npz",allow_pickle=False) as f:
        old_y=f["G_observations"]
        np.testing.assert_array_equal(f["theta"][0],theta)
    with np.load(RESULTS/"p66-tdcii-lc54/curvature.npz",allow_pickle=False) as f:
        targets={k:f[f"{k}_stable_reference"][0] for k in ("full","marginal")}
    result={}
    samples={"observation":y}
    final_scores=None
    for domain,ids in (("full",full),("marginal",projected_ids)):
        mark=perf_counter()
        d=len(ids)
        band=band_cov if domain=="full" else band_cov[:,ids[:,None],ids]
        cn=conditional if domain=="full" else conditional[np.ix_(ids,ids)]
        cg=total if domain=="full" else total[np.ix_(ids,ids)]
        factor=JOINT.covariance_factor(cn)
        g_gap,g_factor=covariance_reference_receipt(cg,old_y[:,ids],targets[domain],ids)
        residual=JOINT.whiten_rows((y-foreground)[:,ids],factor)
        g_state=JOINT.whiten_rows(y[:,ids],g_factor)
        selected_bins=None if domain=="full" else bins
        paths=list(vectors) if domain=="full" else parameter_paths(theta,vectors)
        tlabels=cfg["physical"]["directions"]
        g_labels=[]
        actual=[]
        analytic_gaussian=[]
        whitened_noise=[]
        derivative_weights=[]
        f_derivative=fg_derivatives[:,:,ids]
        num_diff=[]
        record=[]
        computation=[]
        # Each path changes all registered coordinates together. The 60D
        # marginal also evaluates each of the ten individual axes.
        for j,v in enumerate(paths):
            instant=perf_counter()
            wd=v[2:6]@dw
            derivative_weights.append(wd)
            dm=np.einsum("p,npd->nd",v[2:6],f_derivative)
            dm_white=JOINT.whiten_rows(dm,factor)
            psd_derivative=sum(v[axis]*psd for axis,psd in dc_psd.items())
            cov_derivative=project(psd_derivative,selected_bins) if np.any(psd_derivative) else np.zeros_like(cn)
            nd=sym(JOINT.whiten_covariance(cov_derivative,*factor))
            joint=JOINT.whitened_joint_score(residual,dm_white[:,None,:],nd[None])[:,0]
            whitened_noise.append(nd)
            G_derivative=cov_derivative+np.einsum("b,bij->ij",2*weight*wd,band)
            gd=sym(JOINT.whiten_covariance(G_derivative,*g_factor))
            g_ref=JOINT.whitened_joint_score(g_state,np.zeros((len(y),1,d)),gd[None])[:,0]
            analytic_gaussian.append(.5*np.sum(gd*gd))
            actual.append(joint)
            g_labels.append(g_ref)
            computation.append(perf_counter()-instant)
            # Fixed data and fixed phases. Recompute the weights at BOTH
            # endpoints. Project the stationary PSD difference before solving.
            estimates=[]
            for h in scope["code_steps"]:
                likelihood=[]
                for sign_h in (-h,h):
                    current=theta+sign_h*v
                    weight_c=foreground_weights(cache,current)[0]
                    change=np.einsum("b,bnd->nd",weight_c-weight,phase_bands[:,:scope["nfinite_draws"],ids])
                    difference=psds(current).sum(axis=0)-total_psd
                    shape_change=project(difference,selected_bins) if np.any(difference) else np.zeros_like(cn)
                    offset=sym(JOINT.whiten_covariance(shape_change,*factor))
                    candidate_e=residual[:scope["nfinite_draws"]]-JOINT.whiten_rows(change,factor)
                    likelihood.append(normalized_change(offset,candidate_e,0.))
                estimates.append((likelihood[1]-likelihood[0])/(2*h))
            refined=(4*estimates[1]-estimates[0])/3
            num_diff.append(estimates)
            record.append(dict(raw_step=max_abs(estimates[1]-estimates[0]),
                               error=max_abs(refined-joint[:scope["nfinite_draws"]])))
            print(f"{domain} label direction {j+1}/{len(paths)}",flush=True)
        actual=np.asarray(actual).T
        reference_values=np.asarray(g_labels).T
        derivative_weights=np.asarray(derivative_weights)
        # For uniform independent phases, E[dg_i dg_j^T] = sum_b dw_i dw_j C_b.
        # Compute the per-band trace in one dense matrix at a time.
        trace=[]
        for cb in band:
            trace.append(float(np.trace(JOINT.whiten_covariance(cb,*factor))))
        flat=np.asarray(whitened_noise).reshape(len(paths),-1)
        expected=.5*(flat@flat.T)+(derivative_weights*np.asarray(trace))@derivative_weights.T
        variance=np.var(actual,axis=0,ddof=1)
        empirical=np.cov(actual,rowvar=False)
        analytic=expected.diagonal()
        risk=(actual-reference_values)**2
        nobs=len(y)
        chi=np.sum(residual**2,axis=1)
        relative=max_abs((variance-analytic)/analytic)
        derivative_limit=cfg["tolerances"]["physical_fd_abs_nat_per_u"]
        axis_limit=cfg["tolerances"]["physical_axis_fd_abs_nat_per_code"]
        nc=np.sqrt(np.diag(expected))
        snr=np.abs(actual.mean(axis=0))/(nc/np.sqrt(nobs))
        jac=np.diag(np.r_[1e-15,1e-12,np.ones(8)])
        if domain=="marginal":
            # Re-evaluate transposed physical gradients with a sign/scale map
            # using the actual kernel, not just identical algebra on labels.
            scale_vector=np.geomspace(.7,2.3,d)*np.where(np.arange(d)%2,1.,-1.)
            covariance=cn*scale_vector[:,None]*scale_vector
            re_factor=JOINT.covariance_factor(covariance)
            changed=JOINT.whiten_rows((y-foreground)[:,ids]*scale_vector,re_factor)
            latent=np.pad(f_derivative,((0,0),(2,4),(0,0)))
            dm2=JOINT.whiten_rows(latent*scale_vector,re_factor)
            cov2=[]
            for axis in range(10):
                orig=project(dc_psd[axis],bins) if axis in dc_psd else np.zeros_like(cn)
                cov2.append(JOINT.whiten_covariance(orig*scale_vector[:,None]*scale_vector,*re_factor))
            r1=JOINT.whitened_joint_score(changed,dm2,np.asarray(cov2))
            change_error=max_abs(r1-actual[:,:10])
            directional_closure=max_abs(actual[:,:10]@vectors.T-actual[:,10:])
            si=np.linalg.solve(jac,actual[:,:10].T).T
            physical_axes_error=max_abs(si@jac-actual[:,:10])
        else:
            change_error=0.
            directional_closure=0.
            physical_axes_error=0.
        t=cfg["tolerances"]
        gates=dict(score_fd=bool(max(r["error"] for r in record[-3:])<=derivative_limit),
                   coordinate_fd=bool(domain=="full" or max(r["error"] for r in record[:10])<=axis_limit),
                   G_anchor=bool(g_gap<=t["g_replay_center_abs_nat"]),
                   sampling_moments=bool(relative<=t["fisher_empirical_relative_diag"] and
                       max(snr)<=t["score_mean_standard_error_max"] and
                       abs(chi.mean()-d)/np.sqrt(2*d/nobs)<=t["chi2_mean_sigmas"]),
                   units=bool(max(change_error,directional_closure,physical_axes_error)<=t["coordinate_invariance_abs"]))
        result[domain]=dict(gates=gates,passed=all(gates.values()),coordinates=d,draws=nobs,G_reference_center_abs_nat=g_gap,
                            diff=record, score_sd=np.sqrt(variance).tolist(),
                            fisher_sd=nc.tolist(), score_mean_sigma_max=float(max(snr)),
                            samples_chi2_mean=float(chi.mean()), empirical_variance_relative_max=relative,
                            integrated_conditional_variance_upper_estimate=risk.mean(axis=0).tolist(),
                            integrated_conditional_variance_upper_mcse=(risk.std(axis=0,ddof=1)/np.sqrt(nobs)).tolist(),
                            coordinate_invariance_abs=change_error, direction_closure_abs=directional_closure,
                            physical_norm_roundtrip_abs=physical_axes_error,
                            per_direction_online_label_seconds=computation, total_seconds=perf_counter()-mark)
        samples.update({f"{domain}_scores":actual,f"{domain}_G_predictor":reference_values,
                        f"{domain}_expected_fisher":expected,f"{domain}_empirical_fisher":empirical,
                        f"{domain}_G_analytic_fisher_diagonal":np.asarray(analytic_gaussian),
                        f"{domain}_finite":np.asarray(num_diff),f"{domain}_chi2":chi})
        if domain=="full":
            final_scores=actual.copy()
        else:
            archive=out/"model-inputs.npz"
            # Evaluation-side transform fixture for the independently repacked
            # 60D likelihood audit. Contains no latent or generation metadata.
            np.savez_compressed(archive,factor=g_factor[0],scale=g_factor[1],positions=ids)
    np.savez_compressed(out/"observations.npz",observation=y)
    np.savez_compressed(out/"teacher-diagnostic.npz",directions=final_scores,
                        observation_sha256=[JOINT.row_hash(row) for row in y],role=np.asarray("diagnostic"))
    np.savez_compressed(out/"physical-label-audit.npz",**{k:v for k,v in samples.items() if k!="observation"},
                        vectors=vectors)
    names=("observations.npz","teacher-diagnostic.npz","physical-label-audit.npz","model-inputs.npz")
    receipt(out/"physical.json",cfg,start,coordinate_order="packed Re(U XYZ), -Im(U XYZ), then day/bin/feature",
            passed=all(d["passed"] for d in result.values()) and component_rel<=cfg["tolerances"]["component_overlap_rel"],
            results=result,DWD_projection_relative=component_rel, catalogue_rows=len(rows),
            mixture_receipt_sha256=digest(mixture_path), archived_G_receipt_sha256=digest(RESULTS/"p66-tdcii-lc54/replay.json"),
            source_seconds=source_seconds,stationary_noise_realizations_seconds=draw_seconds,
            dense_covariance_setup_seconds=covariance_seconds,
            accelerator="CPU",gpu_peak_memory_measured=False,
            artifact_sha256={name:digest(out/name) for name in names})


def isolation(out,cfg,physical_path):
    import jax
    import jax.numpy as jnp
    from sgwb_diffusion.models.vp import VPSchedule

    start=perf_counter()
    physical_record=read(physical_path/"physical.json")
    for k,h in physical_record["artifact_sha256"].items():
        check(digest(physical_path/k)==h,k)
    obs=JOINT.InferenceObservation.load(physical_path/"observations.npz")
    teacher_path=physical_path/"teacher-diagnostic.npz"
    labels=JOINT.TeacherBatch.load(teacher_path,obs,purpose="diagnostic")
    test_data=out/"test-fixtures"
    test_data.mkdir()
    with np.load(physical_path/"model-inputs.npz",allow_pickle=False) as f:
        positions=f["positions"]
        factor=(f["factor"],f["scale"])
    selected=JOINT.InferenceObservation(obs.values[:,positions])
    # Use an explicit inference candidate distinct from the simulation center.
    _,_,_,points,_,_,_=L54["setup"]()
    candidate=points[-1]
    schedule=VPSchedule(.1,20.)
    time=.17
    noise=np.random.default_rng(813535).standard_normal(selected.values.shape)
    values=selected.model_inputs(factor,candidate,time,noise,schedule)
    keys=[JOINT.row_hash(row) for row in obs.values]
    tests={}
    def refusal(name,fn):
        try:
            fn()
        except (ValueError,PermissionError):
            tests[name]=True
        else:
            tests[name]=False

    np.savez(test_data/"leak.npz",observation=obs.values[:2],phase=np.array([.2,.7]),
             injected_truth=points[0],phase_keys=np.array([0,1]))
    refusal("packed_phase_or_truth_rejected",lambda:JOINT.InferenceObservation.load(test_data/"leak.npz"))
    refusal("teacher_file_rejected_as_observation",lambda:JOINT.InferenceObservation.load(teacher_path))
    refusal("diagnostic_teacher_rejected_in_training",lambda:JOINT.TeacherBatch.load(teacher_path,obs))
    refusal("teacher_rejected_in_inference",lambda:JOINT.TeacherBatch.load(teacher_path,obs,purpose="inference"))
    np.savez(test_data/"reordered.npz",directions=labels.directions[::-1],
             observation_sha256=keys[::-1],role=np.asarray("diagnostic"))
    refusal("ordered_join_enforced",lambda:JOINT.TeacherBatch.load(test_data/"reordered.npz",obs,purpose="diagnostic"))
    np.savez(test_data/"nan.npz",observation=np.array([[np.nan,1.]]))
    refusal("nonfinite_observation_rejected",lambda:JOINT.InferenceObservation.load(test_data/"nan.npz"))
    # Actual inference behind a file-read trap. Only the observation archive is permitted.
    original=np.load
    reads=[]
    def restricted(path,*args,**kwargs):
        reads.append(Path(path).name)
        if Path(path)!=physical_path/"observations.npz":
            raise PermissionError("Inference has access to observations only")
        return original(path,*args,**kwargs)
    np.load=restricted
    try:
        clean=JOINT.InferenceObservation.load(physical_path/"observations.npz")
        repeated=JOINT.InferenceObservation(clean.values[:,positions]).model_inputs(
            factor,candidate,time,noise,schedule)
    finally:
        np.load=original
    tests["loader_reads_only_observation"]=reads==["observations.npz"]
    tests["explicit_candidate_and_no_phase_model_input"]=(len(repeated)==3 and
         np.array_equal(repeated[0],values[0]) and repeated[1]==time and
         np.array_equal(repeated[2],candidate) and not np.array_equal(repeated[2],points[0]))
    jax.config.update("jax_enable_x64",True)
    frozen=jnp.asarray(labels.directions)
    detached=jax.grad(lambda t:JOINT.supervision_loss(frozen+.25,t,jnp.ones(3)))(frozen)
    tests["physical_labels_detached"]=bool(np.max(np.abs(detached))==0.)
    tests["diagnostic_join_labels_finite"]=bool(frozen.shape==(256,3) and np.isfinite(frozen).all())
    receipt(out/"phase-isolation.json",cfg,start,tests=tests,passed=all(tests.values()),reads=reads,
            model_inputs=["whitened_noised_observation","diffusion_time","explicit_candidate"],
            physical_receipt_sha256=digest(physical_path/"physical.json"), observation_order_checked=True)
    check(all(tests.values()),f"Isolation gate failed: {tests}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("mixture","physical","isolation"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mixture-receipt",type=Path)
    parser.add_argument("--physical",type=Path)
    args=parser.parse_args()
    cfg=registered()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.stage=="mixture":
        mixture(args.out,cfg)
    elif args.stage=="physical":
        physical(args.out,cfg,args.mixture_receipt)
    else:
        isolation(args.out,cfg,args.physical)


if __name__=="__main__":
    main()
