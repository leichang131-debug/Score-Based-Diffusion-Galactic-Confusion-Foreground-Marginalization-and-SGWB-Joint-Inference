#!/usr/bin/env python3
"""Independently replay development A with frozen TDC II model and data identities."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import runpy
import sys
import subprocess
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.spatial import cKDTree
from scipy.special import expit, log_softmax, logsumexp
from scipy.stats import beta


SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/tdcii-v191-step028-risk-calibration.json")
PARENT_CFG = CONFIG.with_name("tdcii-v191-step028-redo.json")
EVIDENCE = Path("results/research/route-b")
PARENT = EVIDENCE/"v191-step028-redo"
KERNEL = EVIDENCE/"p66-tdcii-lc57/kernel/kernel.npz"
DIMENSION = 60


def read(path):
    return json.loads(Path(path).read_text())


def archive(path):
    with np.load(path, allow_pickle=False) as files:
        return dict(files)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def numeric_bytes_hash(data):
    return hashlib.sha256(np.ascontiguousarray(data, dtype="<f8").tobytes()).hexdigest()


def require(condition, reason):
    if not np.all(condition):
        raise ValueError(reason)


def consistent(actual, expected, reason, tolerance=1.e-10):
    np.testing.assert_allclose(actual,expected,rtol=1.e-10,atol=tolerance,err_msg=reason)


def registration(config):
    cfg=read(config)
    commit=subprocess.check_output(["git","log","-1","--format=%H","--",str(config)],
                                  text=True).strip()
    require(subprocess.check_output(["git","show",f"{commit}:{config}"])==config.read_bytes(),
            "Development protocol must come from a committed configuration")
    streams=cfg["streams"]
    require(set(streams)=={"A","B","formal_02_9"},"Separate development and formal namespaces")
    current=[int(key) for group in streams.values() for key in group.values()]
    old=read(PARENT_CFG)
    old_keys=[value for key in old["streams"].values() for value in (key if isinstance(key,list) else [key])]
    reserved=old.get("reserved",[2612691904,2612691905])
    require(len(current)==len(set(current)) and not set(current)&(set(old_keys)|set(reserved)),
            "Development namespace collision")
    return cfg,commit,old


def physical_design(cfg, old, parent):
    keys=cfg["streams"]["A"]
    experiment=cfg["physical"]
    bounds=np.asarray(old["design"]["bounds"])
    width=np.ptp(bounds,axis=1)
    q_min,q_max=old["design"]["base_quantiles"]
    pool=np.random.Generator(np.random.PCG64(keys["broad_centers"]))
    broad=bounds[:,0]+pool.uniform(q_min,q_max,size=(experiment["broad_centers"],10))*width
    position=np.flatnonzero(parent["partition"]==3)[experiment["target_broad_index"]]
    target=parent["theta"][position]
    nearby=np.random.Generator(np.random.PCG64(keys["neighbor_centers"]))
    radius=experiment["neighbor_radius_prior_fraction"]
    q_target=(target-bounds[:,0])/width
    offsets=nearby.uniform(np.maximum(q_min,q_target-radius),np.minimum(q_max,q_target+radius),
                           size=(experiment["neighbor_centers"],10))
    neighbors=bounds[:,0]+offsets*width
    return broad,target[None],neighbors,position


def gaussian_score(observation,covariance,tangent):
    lower=np.linalg.cholesky(covariance)
    precision=cho_solve((lower,True),np.eye(DIMENSION))
    p=observation@precision
    score=.5*(np.einsum("ni,ij,nj->n",p,tangent,p)-np.sum(precision*tangent))
    return score,lower


def frozen_shape(features,tangent,anchor,state,opt):
    h=np.tanh(features@state["hidden_in"]+state["hidden_bias"])
    residual=np.tanh(features@state["residual_linear"]+state["residual_bias"]+h@state["hidden_out"])
    x=anchor["anchor_bias"]+features@anchor["anchor_linear"]+features**2@anchor["anchor_square"]
    x+=opt["residual_logit_limit"]*residual
    dx=tangent@anchor["anchor_linear"]+2*features*tangent@anchor["anchor_square"]
    dh=(tangent@state["hidden_in"])*(1-h*h)
    dx+=opt["residual_logit_limit"]*(1-residual**2)*(tangent@state["residual_linear"]+dh@state["hidden_out"])
    log_weight=log_softmax(x[1:])
    w=np.exp(log_weight)
    p=expit(x[0])
    delta=np.nextafter(opt["cap"],0.)*p**.25
    return delta,delta*(1-p)*dx[0]/4,w,dx[1:]-w@dx[1:]


def direct_positive(z,z_d,axes,axes_d,shape,mass):
    """Evaluate each signed Normal explicitly and differentiate its log density."""
    delta,delta_d,weights,weights_log_d=shape
    v=1-delta**2
    dv=-2*delta*delta_d
    along=z@axes.T
    along_d=z_d@axes.T+z@axes_d.T
    difference=along[:,:,None]-delta*np.array([1.,-1.])
    difference_d=along_d[:,:,None]-delta_d*np.array([1.,-1.])
    logits=(np.log(mass*weights/2.)-.5*np.log(v))[None,:,None]
    log_pairs=logits-.5*(difference**2/v-along[:,:,None]**2)
    log_reference=np.full(len(z),np.log1p(-mass))
    ratio=logsumexp(np.column_stack((log_reference,log_pairs.reshape(len(z),-1))),axis=1)
    gradient=(weights_log_d[None,:,None]-.5*dv/v-difference*difference_d/v
              +.5*difference**2*dv/v**2+(along*along_d)[:,:,None])
    score=np.einsum("nij,nij->n",np.exp(log_pairs-ratio[:,None,None]),gradient)
    return ratio,score,2*mass*delta**4*weights


def raw_reference(center,kernel,scale,direction,prior):
    """Build D and the latent P background plus analytic ACC–AST directional dC."""
    from sgwb_diffusion.physics.foreground import target_band_power

    covariance=prior["independent_covariance"](kernel,scale,center)
    bands=kernel["populated_band_indices"]
    powers=target_band_power(kernel["band_edges_hz"],center[2:6],kernel["hubble_si"].item(),
            kernel["reference_frequency_hz"].item(),order=int(kernel["quadrature_order"]))
    foreground=np.tensordot(powers[bands]/kernel["uncut_catalogue_power"],kernel["band_covariance"],axes=1)
    f=kernel["freq"]
    spectra=np.log(10.)*direction[6]*10**center[6]*(f/.001)**center[7]
    transfer=kernel["transfer"]
    joint=np.einsum("af,fij,bf->aibj",transfer.conj(),
                    spectra[:,None,None]*kernel["gw"].conj(),transfer,optimize=True)
    ast=joint.real.reshape(DIMENSION,DIMENSION)/(kernel["n"].item()*kernel["dt"].item())
    dot=2*center[0]*direction[0]*kernel["acc"]+ast
    dot=(dot+dot.T)/2/scale[:,None]/scale
    fg=(foreground+foreground.T)/2/scale[:,None]/scale
    return covariance,fg,dot


def model_replay(data,parent,old,config):
    pri=runpy.run_path(str(SCRIPTS/"verify-tdcii-v191-step028.py"))
    red=runpy.run_path(str(SCRIPTS/"verify-tdcii-v191-step028-redo.py"))
    opt={"cap":old["dictionary"]["delta_limit"],
         "residual_logit_limit":old["post_screen"]["residual_logit_limit"]}
    mass=old["dictionary"]["lambda_value"]
    seeds=old["streams"]["initialization"]
    std=read(PARENT/"fit-scales.json")["screening"]
    scales=[std[x] for x in ("diag","mixed","projection","tensor")]
    states=[archive(PARENT/"weights"/f"physical-B-{seed}.npz") for seed in seeds]
    anchor=archive(PARENT/"weights/physical-anchor.npz")
    kernel=archive(KERNEL)
    basis,raw,scale=(parent[key] for key in ("basis","raw_basis","scale"))
    direction=np.asarray(data["direction"]).reshape(10)
    expected=parent["directions"][1]
    consistent(direction,expected,"Frozen ACC–AST direction",1.e-14)
    np.testing.assert_array_equal(np.flatnonzero(direction),[0,6])
    np.testing.assert_array_equal(data["seeds"],seeds)
    np.testing.assert_array_equal(data["source_ids"],parent["source_ids"])
    y=data["obs"]
    m,r=y.shape[:2]
    require(y.shape==(m,r,2,DIMENSION),"Pair coordinates")
    widths=np.ptp(old["design"]["bounds"],axis=1)
    tangent=2*direction/widths
    names=("dense_loglike","dense_score","teacher","candidate_loglike","candidate_score","fourth")
    maxima=dict.fromkeys(names,0.)

    def check(key,left,right):
        require(np.shape(left)==np.shape(right),f"Unexpected axes for {key}")
        gap=float(np.max(np.abs(np.asarray(left)-right)))
        maxima[key]=max(maxima[key],gap)

    for i,center in enumerate(data["theta"]):
        covariance,foreground,derivative=raw_reference(center,kernel,scale,direction,pri)
        for label,calculated in (("covariance",covariance),("foreground_covariance",foreground),
                                  ("covariance_tangent",derivative)):
            consistent(data[label][i],calculated,f"Independent matrix {label}",
                       config["physical"]["covariance_tolerance"])
        original=y[i].reshape(2*r,DIMENSION)
        dense,lower=gaussian_score(original,covariance,derivative)
        z0=solve_triangular(lower,original.T,lower=True).T
        ell=-.5*(DIMENSION*np.log(2*np.pi)+np.sum(z0*z0,axis=1))
        ell-=np.log(np.diag(lower)).sum()+np.log(scale).sum()
        background, _=gaussian_score(data["stationary"][i],covariance-foreground,derivative)
        target=np.column_stack((dense[::2],background))
        check("dense_loglike",ell.reshape(r,2),data["base_loglike"][i])
        check("dense_score",dense.reshape(r,2),data["base_score"][i])
        check("teacher",target,data["teacher"][i])
        state_rows=np.vstack((original,raw))
        z,tans=pri["whiten_fixed_observation"](covariance,derivative[None],state_rows,basis)
        z,zdirs=np.split(z,[2*r])
        dz,dudot=np.split(tans[:,0],[2*r])
        norms=np.linalg.norm(zdirs,axis=1)
        axes=zdirs/norms[:,None]
        d_axes=(dudot-axes*(axes*dudot).sum(axis=1)[:,None])/norms[:,None]
        feature=2*(center-np.asarray(old["design"]["bounds"])[:,0])/widths-1
        for j,state in enumerate(states):
            shape=frozen_shape(feature,tangent,anchor,state,opt)
            ratio,residual,strength=direct_positive(z,dz,axes,d_axes,shape,mass)
            check("candidate_loglike",(ell+ratio).reshape(r,2),data["candidate_loglike"][i,:,:,j])
            check("candidate_score",(dense+residual).reshape(r,2),data["candidate_score"][i,:,:,j])
            if all(k in data for k in ("physical_K","physical_k4","physical_b","tensor_norm_sq")):
                truth_k,truth_k4,b,total=(data[k][i] for k in
                    ("physical_K","physical_k4","physical_b","tensor_norm_sq"))
                result,*_=red["fourth_metrics"](axes,strength,truth_k,truth_k4,data["projection_directions"],
                                                b,total,scales)
                check("fourth",result,data["fourth"][i,j])
    exp=config["physical"]
    require(max(maxima.values())<=exp["numerical_replay_tolerance"],
            f"Independent frozen numerical replay failed {maxima}")
    return maxima


def validate_physical(root,cfg,old,protocol_sha256):
    physical=cfg["physical"]
    parent=archive(PARENT/"physical.npz")
    broad,target,around,position=physical_design(cfg,old,parent)
    cfg_names=("broad_pairs","target_pairs","neighbor_pairs")
    files=("physical.npz","special-target.npz","special-neighbors.npz")
    cohorts=tuple(archive(root/file) for file in files)
    widths=np.ptp(old["design"]["bounds"],axis=1)
    hist_paths=(PARENT/"physical.npz",EVIDENCE/"v191-step028/physical.npz",
                EVIDENCE/"v191-step027/panel.npz",EVIDENCE/"v191-step024/pilot.npz")
    history=[archive(path) for path in hist_paths]
    p_history=np.concatenate([previous["theta"] for previous in history])
    distance=cKDTree(p_history/widths).query(np.vstack((broad,around))/widths,p=np.inf)[0].min()
    require(distance>physical["near_duplicate_prior_fraction"],"An earlier physical center was reused")
    joined=np.vstack((broad,target,around))/widths
    internal=cKDTree(joined).query(joined,k=2,p=np.inf)[0][:,1].min()
    require(internal>physical["near_duplicate_prior_fraction"],"New centers are duplicated")
    tags=old["design"]["component_tags"]
    order=("acc","oms","sgwb","P_phase","G_coeff")
    lookups=cfg["streams"]["A"]
    seen=[set() for _ in range(6)]
    past=[set(a.ravel()) for a in parent["draw_hashes"]]
    for j in range(6):
        past[j].update(history[1]["draw_hashes"][j].ravel())
        if j<5:
            past[j].update(history[2]["draw_hashes"][:,:,j].ravel())
    old_tune=archive(PARENT/"screen-data.npz")["timing_hashes"]
    for j in range(6):
        past[j].update(old_tune[:,j])
    review=[]
    all_obs=set()
    previous_obs=set(parent["observation_scaled_hashes"])
    raw_history=set(parent["observation_hashes"][0])|set(history[1]["observation_hashes"][0])
    all_raw_hashes=set()
    projection=np.random.Generator(np.random.PCG64(lookups["projection"])).standard_normal(
        (physical["independent_projections"],DIMENSION))
    projection/=np.linalg.norm(projection,axis=1)[:,None]
    raw_limits=physical["numerical_replay_tolerance"]
    for data,theta,name,filename in zip(cohorts,(broad,target,around),cfg_names,files,strict=True):
        consistent(data["theta"],theta,f"Registered theta for {filename}")
        consistent(data["projection_directions"],projection,"Independent development projection RNG")
        np.testing.assert_array_equal(data["scale"],parent["scale"])
        np.testing.assert_array_equal(data["basis"],parent["basis"])
        require(data["covariance_closure"]<=physical["covariance_tolerance"],"Measured covariance closure")
        require(data["minimum_conditional_eigenvalue"]>0,"Deficient latent teacher covariance")
        require(data["teacher_replay_error"]<=raw_limits,"Dense G teacher replay")
        require(data["tensor_closure"]<=old["numeric"]["normalized_moment_abs"],"Fourth tensor closure")
        observed_scaled=np.asarray([[numeric_bytes_hash(y) for y in center.reshape(-1,DIMENSION)]
                                   for center in data["obs"]])
        np.testing.assert_array_equal(observed_scaled,data["observation_scaled_hashes"])
        current_obs=set(observed_scaled.ravel())
        require(len(current_obs)==observed_scaled.size and not current_obs&previous_obs and
                not current_obs&all_obs,"Observation hash collision")
        all_obs.update(current_obs)
        observed_raw=np.asarray([[numeric_bytes_hash(y*parent["scale"]) for y in center.reshape(-1,DIMENSION)]
                                for center in data["obs"]])
        np.testing.assert_array_equal(observed_raw,data["observation_hashes"])
        raw_set=set(observed_raw.ravel())
        require(not raw_set&raw_history and not raw_set&all_raw_hashes and len(raw_set)==observed_raw.size,
                "Unscaled observation hash collision")
        all_raw_hashes.update(raw_set)
        if name!="broad_pairs":
            score=np.concatenate((data["base_score"][...,None],data["candidate_score"]),axis=-1)
            error=float(np.max(abs(data["fixed_y_derivatives"]-score[:,None])))
            require(error<=physical["numerical_score_tolerance"],"Special fixed-y derivative error")
            consistent(data["score_decomposition"].sum(-1),
                       data["candidate_score"]-data["base_score"][...,None],
                       "Special learned-score decomposition",raw_limits)
        size=physical[name]
        n=len(theta)
        shape=(n,size)
        require(data["draw_hashes"].shape==(*shape,6),"Paired component hash axes")
        require(data["teacher"].shape==data["base_score"].shape==data["base_loglike"].shape==(*shape,2),
                "Paired dense score and teacher axes")
        require(data["candidate_score"].shape==data["candidate_loglike"].shape==(*shape,2,2),
                "Paired candidate and seed axes")
        require(data["physical"].shape==(*shape,2,3) and data["fourth"].shape==(n,2,4),
                "Paired risk and fourth axes")
        for j in range(6):
            draw=set(data["draw_hashes"][...,j].ravel())
            require(len(draw)==n*size and not draw&past[j] and not draw&seen[j],
                    f"{filename} RNG duplicate for component {j}")
            seen[j].update(draw)
        # Replay all three small instrument channels. Replay the large latent
        # phase and coefficient streams at both endpoints of every center.
        nsource=len(data["source_ids"])
        for i in range(n):
            for r in range(size):
                require(numeric_bytes_hash(data["stationary"][i,r])==data["draw_hashes"][i,r,5],
                        "Stationary realized draw hash mismatch")
                for j,tag in enumerate(order):
                    if j>=3 and r not in (0,size-1):
                        continue
                    rng=np.random.Generator(np.random.PCG64([lookups[name],i,r,tags[tag]]))
                    if j<3:
                        draw=rng.standard_normal(DIMENSION)
                    elif j==3:
                        draw=rng.uniform(0,2*np.pi,nsource)
                    else:
                        draw=rng.standard_normal((nsource,2))/np.sqrt(2.)
                    require(numeric_bytes_hash(draw)==data["draw_hashes"][i,r,j],
                            f"{filename} RNG replay failed at {i},{r},{tag}")
        d=data["base_score"][:,:,1,None]
        b=data["candidate_score"][:,:,1]
        t=data["teacher"][:,:,1,None]
        nll=(data["base_loglike"][...,None]-data["candidate_loglike"])/DIMENSION
        risk=np.stack(((b-d)*(b+d-2*t),nll[:,:,1],nll[:,:,0]),axis=-1)
        consistent(risk,data["physical"],f"Paired physical risk ancestry for {filename}",1.e-11)
        require(nsource==physical["source_count"],"Frozen source catalogue denominator")
        review.append(dict(file=filename,centers=n,paired_per_center=size,source_count=nsource,
              draw_hashes_replayed=n*(3*size+4),direct_model_max_abs=model_replay(data,parent,old,cfg),
              sha256=sha(root/filename)))
    receipt=read(root/"physical-receipt.json")
    require(receipt["center_counts"]==[len(broad),1,len(around)],"Physical receipt denominators")
    require(receipt["protocol_sha256"]==protocol_sha256,"Physical protocol ancestry")
    require(receipt["source_count"]==len(parent["source_ids"]),"Physical receipt source catalogue count")
    id_hash=hashlib.sha256(np.ascontiguousarray(parent["source_ids"],dtype="<i8").tobytes()).hexdigest()
    require(receipt["ordered_source_sha256"]==id_hash,"Ordered source identity")
    for key in ("reserved_streams_opened","development_B_generated","formal_029_generated","step03_generated"):
        require(receipt[key] is False,f"{key} is reserved")
    for file,digest in receipt["artifacts_sha256"].items():
        require(sha(root/file)==digest,f"Physical checksum mismatch {file}")
    special=read(root/"special-receipt.json")
    require(special["used_in_broad_mean"] is False,"Targeted centers cannot enter the broad mean")
    locked=archive(PARENT/"power-inputs.npz")["physical"][physical["target_broad_index"],:,:,0]
    old_summary=special["original"]
    consistent(old_summary["double_seed_risk"],locked.mean(axis=0),"Original target risk center")
    require(old_summary["dominant_replicate_zero_based"]==int(locked.mean(axis=1).argmax()),
            "Original target observation index")
    for name,panel in (("fresh_same_center",cohorts[1]),("fresh_neighbors",cohorts[2])):
        raw=panel["physical"][...,0]
        stats=special[name]
        consistent(stats["mean_by_seed"],raw.mean(axis=1),"Special panel seed means")
        consistent(stats["mean_by_center"],raw.mean(axis=(1,2)),"Special panel pooled means")
    return dict(cohorts=review,historical_nearest_prior_fraction=float(distance),
                new_nearest_prior_fraction=float(internal),target_parent_row=int(position),
                exclusive_development_a=True)


def trial_replay(root,cfg,p,old_mix,n):
    """Replay two outer trials with direct indexed means in lieu of count matrices."""
    dim=8
    raw=cfg["statistics"]
    ns=cfg["streams"]["A"]["comparison"]
    M=raw["bootstrap_draws"]
    seeds=[np.random.default_rng([ns,n,tag]) for tag in range(1,6)]
    center_rng,inner_rng,block_rng,null_rng,mixture_rng=seeds
    shape=archive(root/f"comparison-n{n}.npz")
    physical=p["physical"].mean(axis=2)
    fourth=p["fourth"].reshape(len(physical),dim)
    risk_center=physical.mean(axis=(0,1))
    tensor_center=fourth.mean(axis=0)
    cutoff=np.asarray(raw["risk_margins"])
    tol_r=np.asarray(raw["risk_allowance"])
    tol_f=np.asarray(raw["fourth_allowance"]*2)
    mixture_rule=raw["mixture_rule"]
    old=np.concatenate((old_mix["mixture"]-mixture_rule["abs_rmse"]**2,
                old_mix["mixture"]-mixture_rule["ratio"]**2*old_mix["zero"][...,None]),axis=-1)
    mixture_center=old.mean(axis=(0,1))
    n_m=max(mixture_rule["min_centers"],-(-n//mixture_rule["divisor"]))
    stress=raw["stress_parameters"]
    pc,pr,cond=(stress[v] for v in
                ("center_probability","realization_probability","combined_conditional_probability"))
    original=[0,1,4,5]
    full=[3,7]
    weaker=1-raw["weak_alt_gap_fraction"]
    for trial in range(2):
        cid=center_rng.integers(len(physical),size=n,dtype=np.uint16)
        block=block_rng.integers(2,size=n,dtype=np.uint16)
        mid=mixture_rng.integers(len(old),size=n_m,dtype=np.uint16)
        mid_inner=mixture_rng.integers(old.shape[1],size=(n_m,mixture_rule["repeats"]),dtype=np.uint16)
        mix_obs=old[mid[:,None],mid_inner].mean(axis=(0,1))
        z=null_rng.random(n)<pc
        u=null_rng.random((n,max(raw["repeats"])))
        ctr=stress["center_size"]*(z-pc)
        tensor=fourth[cid]
        ins=[inner_rng.integers(n,size=(min(256,M-i),n),dtype=np.uint16)
             for i in range(0,M,256)]
        t_boot=np.vstack([tensor[ind].mean(axis=1) for ind in ins])
        t4=np.quantile(t_boot[:,original],1-raw["fourth_original_alpha"],axis=0)+tol_f[original]
        t8=np.quantile(t_boot,1-raw["fourth_expanded_alpha"],axis=0)+tol_f
        e8=t8<=tensor_center
        e8[full]=t8[full]<tensor_center[full]
        null1=bool(np.any(t4<=tensor_center[original]))
        null2=bool(np.any(e8))
        for ir,r in enumerate(raw["repeats"]):
            if r==32:
                row=physical[cid[:,None],block[:,None]*32+np.arange(32)].mean(axis=1)
            else:
                row=physical[cid].mean(axis=1)
            rep=stress["realization_size"]*(np.mean(u[:,:r]<pr,axis=1)-pr)
            cr=stress["realization_size"]*(z*np.mean(u[:,:r]<cond,axis=1)-pc*cond)
            for ic,shift in enumerate((np.zeros(n),ctr,rep,ctr+cr)):
                current=row.copy()
                current[:,0]+=shift
                rs,sd=[],[]
                for ind in ins:
                    values=current[ind]
                    rs.append(values.mean(axis=1))
                    sd.append(values.std(axis=1,ddof=1))
                rs,boot_std=np.vstack(rs),np.vstack(sd)
                obs_mean=current.mean(axis=0)
                obs_std=current.std(axis=0,ddof=1)
                upper=np.quantile(rs,1-raw["risk_alpha"],axis=0)
                with np.errstate(divide="ignore",invalid="ignore"):
                    t_score=(rs-obs_mean)*np.sqrt(n)/boot_std
                t_risk=obs_mean-np.quantile(t_score,raw["risk_alpha"],axis=0)*obs_std/np.sqrt(n)
                for j,risk_upper in enumerate((upper,t_risk)):
                    final=risk_upper+tol_r
                    endpoint=final<=risk_center
                    np.testing.assert_array_equal(endpoint,shape["risk_endpoint_events"][ir,j,trial,ic])
                    np.testing.assert_array_equal([null1,null2,endpoint.any()],shape["null_events"][ir,j,trial,ic])
                    if ic==0:
                        for a,w in enumerate((0.,weaker)):
                            m4=t4-w*tensor_center[original]
                            m8=t8-w*tensor_center
                            risk=final+w*(cutoff-risk_center)
                            success=np.all(m4<=0)&np.all(m8<=0)&np.all(m8[full]<0)&np.all(risk<=cutoff)
                            success &= np.all(mix_obs-w*mixture_center<=0)
                            require(shape["joint_power"][ir,j,trial,a]==success,
                                    "Independent paired alternative replay")
    return dict(centers=n,outer_trials=2,inner_draws=M,
                repeat_options=raw["repeats"],interval_methods=raw["methods"],
                stress_scenarios=raw["null_scenarios"],explicit_indexed_means=True)


def recompute_design(root,cfg,p):
    report=read(root/"design.json")
    rule=cfg["statistics"]
    N,R,methods=rule["centers"],rule["repeats"],rule["methods"]
    num=rule["outer_draws"]
    mc_a=rule["mc_alpha"]/(len(N)*len(R)*len(methods)*14)
    consistent(report["mc_alpha_each"],mc_a,"Exact design-wise MC multiplicity",1.e-15)
    require(report["mc_claims"]==len(N)*len(R)*len(methods)*14,
            "One MC statement per conditional family or joint power")
    require(report["null_scenarios"]==rule["null_scenarios"],"Unregistered stress scenarios")
    require(report["endpoint_groups"]==["fourth_original","fourth_expanded","physical_risk"],
            "Physical and moment test family order")
    require(report["input_centers"]==len(p["theta"]) and report["input_repeats"]==p["obs"].shape[1],
            "Design pool denominator")
    require(report["step029_admitted"] is False and report["all_reserved_streams_sealed"] is True,
           "Development A cannot admit formal 02.9")
    source_hash=sha(root/"physical.npz")
    require(report["pilot_sha256"]==source_hash,"Design panel hash")
    mix_lib=Path(cfg["previous_redo"])/"power-inputs.npz"
    mixture_hash=sha(mix_lib)
    require(report["reused_mixture_pilot_sha256"]==mixture_hash,"Frozen mixture hash")
    old=archive(mix_lib)
    mix=rule["mixture_rule"]
    contrast=np.concatenate((old["mixture"]-mix["abs_rmse"]**2,
                            old["mixture"]-mix["ratio"]**2*old["zero"][...,None]),axis=-1)
    paired=np.column_stack((p["fourth"].reshape(-1,8),p["physical"].mean(axis=(1,2))))
    numerical=np.array(rule["fourth_allowance"]*2+rule["risk_allowance"])
    n=len(p["theta"])
    max_loo=((paired.sum(axis=0)-paired)/(n-1)).max(axis=0)+numerical
    mu_mix=contrast.mean(axis=1)
    mix_loo=((mu_mix.sum(axis=0)-mu_mix)/(len(mu_mix)-1)).max(axis=0)
    margin=np.r_[np.zeros(8),rule["risk_margins"]]
    leverage=bool(np.all(max_loo<margin) and np.all(mix_loo<0.))
    consistent(report["leverage"]["leave_one_upper"],max_loo,"Physical leverage rules")
    consistent(report["leverage"]["mixture_leave_one_upper"],mix_loo,"Mixture leverage rules")
    require(report["leverage"]["all_leave_one_means_below_margins"] is leverage,"Leave-one diagnostic")

    rows=list(report["rows"])
    keys=[(r["n"],r["r"],r["method"]) for r in rows]
    require(keys==[(n,r,m) for n in N for r in R for m in methods],"Complete registered design grid")
    receipt_records=[]
    for n in N:
        path=root/f"comparison-n{n}.npz"
        meta=read(root/f"comparison-n{n}.json")
        require(meta==report["runs"][str(n)] and meta["chunk_sha256"]==sha(path),
                "Comparison chunk ancestry")
        require(meta["pilot_sha256"]==source_hash and meta["mixture_sha256"]==mixture_hash and
                meta["n"]==n and meta["stream"]==cfg["streams"]["A"]["comparison"],
                "Comparison chunk frozen inputs")
        event=archive(path)
        shapes=dict(null_events=(2,2,num,4,3),risk_endpoint_events=(2,2,num,4,3),
                    joint_power=(2,2,num,2),invalid_studentization=(2,4,3))
        for name,shape in shapes.items():
            require(event[name].shape==shape,f"Incorrect comparison trial axes for {name}")
        null=event["null_events"]
        endpoints=event["risk_endpoint_events"]
        efforts=event["joint_power"]
        failed=event["invalid_studentization"]
        require(np.all((failed>=0)&(failed<=num)),"Incorrect studentization trial counts")
        require([null.dtype,endpoints.dtype,efforts.dtype]==[bool]*3,
                "Endpoint trials must be archived as boolean events")
        np.testing.assert_array_equal(null[...,2],endpoints.any(axis=-1))
        for ir,r in enumerate(R):
            for jm,method in enumerate(methods):
                row=rows[keys.index((n,r,method))]
                f=null[ir,jm].sum(axis=0)
                s=efforts[ir,jm].sum(axis=0)
                e=endpoints[ir,jm].sum(axis=0)
                upper=np.where(f<num,beta.isf(mc_a,f+1,num-f),1.)
                lower=np.where(s>0,beta.ppf(mc_a,s,num-s+1),0.)
                require(row["cost_pairs"]==n*r and n*r<=cfg["cost"]["physical_pairs_max"],
                        "Comparison cost budget")
                require(row["empirical_extrapolation_past_pool"] is bool(n>len(p["theta"])),
                        "Empirical size extrapolation not identified")
                np.testing.assert_array_equal(row["null_counts"],f)
                np.testing.assert_array_equal(row["risk_endpoint_null_counts"],e)
                np.testing.assert_array_equal(row["joint_counts"],s)
                consistent(row["null_upper"],upper,"Exact Clopper–Pearson conditional upper",1.e-14)
                consistent(row["joint_lower"],lower,"Exact Clopper–Pearson conditional power",1.e-14)
                invalid=bool(method=="bootstrap_t" and np.any(failed[ir]>0))
                if method=="bootstrap_t":
                    np.testing.assert_array_equal(row["invalid_studentization"],failed[ir])
                else:
                    require(row["invalid_studentization"] is None,"Percentile has no studentization")
                gate=(not invalid and float(upper.max())<=rule["family_false_pass_max"]
                      and float(lower.min())>=rule["joint_power_min"])
                require(row["eligible"] is gate,"Development candidate gate")
                receipt_records.append(dict(n=n,r=r,method=method,
                              largest_null_upper=float(upper.max()),lowest_power_lower=float(lower.min()),
                              eligible=gate))
    candidates=sorted([x for x in receipt_records if x["eligible"]],
                      key=lambda a:(a["n"]*a["r"],methods.index(a["method"]),-a["n"]))
    if not candidates:
        choice=None
    else:
        a=candidates[0]
        n,r,method=a["n"],a["r"],a["method"]
        choice=dict(n=n,r=r,method=method,cost_pairs=n*r,mixture_centers=max(mix["min_centers"],
                    -(-n//mix["divisor"])))
    require(report["selection"]==choice,"Selection order or nomination")
    return dict(rows=receipt_records,independent_mc_alpha=mc_a,nomination=choice,
                exact_trial_probes=[trial_replay(root,cfg,p,old,n) for n in N],development_only=True)


def check_stage_identity(root,cfg):
    for path,wanted in cfg["pinned_sha256"].items():
        require(sha(path)==wanted,f"Frozen evidence ancestry {path}")
    require(cfg["phase_policy"]["allow_generation"]==["A"],"Only development A may draw")
    for name in ("B","formal_02_9","03","development-b","formal-02.9"):
        require(not (root/name).exists(),f"Reserved phase artifact found {name}")


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,default=CONFIG)
    p.add_argument("--write-receipt",type=Path)
    p.add_argument("--physical-only",action="store_true")
    return p.parse_args()


def main():
    args=parse_args()
    start=perf_counter()
    cfg,commit,old=registration(args.config)
    check_stage_identity(args.verify_dir,cfg)
    registered=read(args.verify_dir/"registration.json")
    require(registered["protocol_commit"]==commit and registered["protocol_sha256"]==sha(args.config)
            and registered["active_stream"]=="A" and registered["downstream_streams_opened"] is False,
            "Development A receipt ancestry")
    physical=validate_physical(args.verify_dir,cfg,old,sha(args.config))
    design=None if args.physical_only else recompute_design(args.verify_dir,cfg,archive(args.verify_dir/"physical.npz"))
    verified=("registration.json","physical.npz","physical-receipt.json","physical-chunk-receipt.json",
              "special-target.npz","special-neighbors.npz","special-receipt.json")
    if design is not None:
        verified+=("design.json",)
        verified+=tuple(f"comparison-n{n}.{ext}" for n in cfg["statistics"]["centers"] for ext in ("json","npz"))
    result=dict(passed=True,registration_commit=commit,protocol_sha256=sha(args.config),physical=physical,
                design=design,sealed_stage_flags=cfg["phase_policy"]["sampling"],
                eligible_for_development_B=bool(design and design["nomination"]),
                formal_02_9_admitted=False,reserved_item_03_sealed=True,
                verified_file_sha256={name:sha(args.verify_dir/name) for name in verified},
                verifier_sha256=sha(Path(__file__)),
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                             (2**30 if sys.platform=="darwin" else 2**20),
                elapsed_seconds=perf_counter()-start)
    output=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.write_receipt:
        args.write_receipt.write_text(output)
    print(output,end="")


if __name__=="__main__":
    main()
