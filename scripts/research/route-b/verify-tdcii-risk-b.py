#!/usr/bin/env python3
"""Independently verify the held-out development B risk calibration."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit, log_softmax, logsumexp
from scipy.stats import beta

C = Path("configs/research/route-b")
S = Path("scripts/research/route-b")
R = Path("results/research/route-b")
A = R/"v191-step028-risk-calibration"
REDO = R/"v191-step028-redo"
CONFIG = C/"tdcii-v191-step028-risk-development-b.json"
DIM = 60


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def array(path, *names):
    with np.load(path, allow_pickle=False) as f:
        return {name:f[name] for name in (names or f.files)}


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def close(actual,expected,message,atol=1e-10):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=atol,err_msg=message)


def numeric_hash(row):
    return hashlib.sha256(np.ascontiguousarray(row,dtype="<f8")).hexdigest()


def duplicate(a,b=None):
    as_set = set(a.ravel())
    return len(as_set)!=a.size or (b is not None and bool(as_set & b))


def registration(path):
    cfg = read(path)
    commit = subprocess.check_output(["git","log","-1","--format=%H","--",str(path)],text=True).strip()
    require(bool(commit),"Development B must be committed before verification")
    require(subprocess.check_output(["git","show",f"{commit}:{path}"])==path.read_bytes(),
            "Development B protocol differs from committed bytes")
    ancestry=subprocess.run(["git","merge-base","--is-ancestor",commit,"refs/remotes/origin/main"],
                            stdout=subprocess.DEVNULL,check=False)
    require(ancestry.returncode==0,"Protocol is absent from tracked GitHub main")
    nomination=read(A/"development-b-nomination.json")
    require(nomination["design"]==dict(n=512,r=32,method="percentile",cost_pairs=16384,mixture_centers=64),
            "Unexpected nomination")
    for relative,digest in nomination["evidence_sha256"].items():
        require(sha(A/relative)==digest,f"Development A evidence changed {relative}")
    for path,digest in nomination["frozen_inputs_sha256"].items():
        require(sha(path)==digest,f"Frozen model input changed {path}")
    contract=read(C/"tdcii-v191-step028-risk-calibration.json")
    namespaces={key:set(value.values()) for key,value in contract["streams"].items()}
    require(len(set.union(*namespaces.values()))==sum(map(len,namespaces.values())),
            "Phase RNG overlaps")
    require(not set.union(*namespaces.values()) & set(contract["phase_policy"]["reserved_item_03_and_later"]),
            "Item 03 RNG overlaps")
    require(cfg["design"]==nomination["design"] and cfg["streams"]==contract["streams"]["B"]
            and cfg["nomination_sha256"]==sha(A/"development-b-nomination.json"),
            "Immutable Development B nomination")
    require(cfg["sealed_streams"]==dict(formal_02_9=contract["streams"]["formal_02_9"],
                    item_03_and_later=contract["phase_policy"]["reserved_item_03_and_later"]),
            "Frozen future namespaces")
    require(cfg["phase_policy"]["allow_generation"]==["B"] and
            cfg["phase_policy"]["sampling"]==nomination["sampling"] and all(nomination["sampling"].values())
            and not nomination["formal_02_9_executed"],"Frozen posterior flags")
    for name,digest in cfg["pinned_sha256"].items():
        require(sha(name)==digest,f"Frozen ancestry changed {name}")
    return cfg,commit,contract,nomination


def _check_ancestry(root,kind,digest):
    receipt=read(root/f"{kind}-receipt.json")
    require(receipt["panel_sha256"]==sha(root/f"{kind}.npz"),f"{kind} payload changed")
    require(receipt["protocol_sha256"]==digest,f"{kind} protocol identity")
    for name,h in receipt.get("artifacts_sha256",{}).items():
        require(sha(root/name)==h,f"{kind} committed artifact changed {name}")
    return receipt


def verify_physical(root,cfg,contract,digest):
    prior=read(C/"tdcii-v191-step028-redo.json")
    path=root/"physical.npz"
    m=array(path)
    ka=contract["physical"]
    stream=contract["streams"]["B"]
    n,r=512,32
    bounds=np.asarray(prior["design"]["bounds"])
    widths=np.ptp(bounds,axis=1)
    expected=bounds[:,0]+widths*np.random.Generator(np.random.PCG64(stream["broad_centers"])).uniform(
        *ka["prior_fraction_interval"],size=(n,10))
    np.testing.assert_array_equal(m["theta"],expected)
    angles=np.random.Generator(np.random.PCG64(stream["projection"])).standard_normal((24,DIM))
    close(angles/np.linalg.norm(angles,axis=1)[:,None],m["projection_directions"],
          "Independently seeded fourth projections",1e-14)
    require(m["physical"].shape==(n,r,2,3) and m["fourth"].shape==(n,2,4),"Registered observed risk dimensions")
    require(m["draw_hashes"].shape==(n,r,6) and m["obs"].shape==(n,r,2,DIM),"Latent and observed dimensions")
    require(m["teacher"].shape==m["base_score"].shape==m["base_loglike"].shape==(n,r,2),
            "Registered dense score shapes")
    require(m["candidate_score"].shape==m["candidate_loglike"].shape==(n,r,2,2),"Registered seed shapes")
    require(all(np.isfinite(value).all() for value in m.values() if value.dtype.kind in "fc"),
            "Finite production evidence")
    require(m["covariance_closure"]<=ka["covariance_tolerance"],"Matrix closure")
    require(m["minimum_conditional_eigenvalue"]>0,"Conditional covariance")
    require(m["teacher_replay_error"]<=ka["numerical_replay_tolerance"],"Dense G teacher")
    require(m["tensor_closure"]<=prior["numeric"]["normalized_moment_abs"],"Fourth tensor")
    past_paths=(A/"physical.npz",A/"special-target.npz",A/"special-neighbors.npz",
                REDO/"physical.npz",R/"v191-step028/physical.npz",R/"v191-step027/panel.npz",
                R/"v191-step024/pilot.npz")
    history=[]
    for history_path in past_paths:
        with np.load(history_path,allow_pickle=False) as panel:
            keys=set(panel.files)
            history.append({key:panel[key] for key in (
                "theta","draw_hashes","observation_scaled_hashes","observation_hashes",
                "foreground_hashes","stationary_hashes") if key in keys})
    parent=array(REDO/"physical.npz","basis","raw_basis","scale","directions","source_ids")
    nearest=float(cKDTree(np.concatenate([h["theta"] for h in history])/widths).query(
        expected/widths,p=np.inf)[0].min())
    internal=float(cKDTree(expected/widths).query(expected/widths,k=2,p=np.inf)[0][:,1].min())
    require(min(nearest,internal)>ka["near_duplicate_prior_fraction"],"New centers overlap")
    np.testing.assert_array_equal(parent["scale"],m["scale"])
    observation_hashes=np.asarray([[numeric_hash(y) for y in row.reshape(-1,DIM)] for row in m["obs"]])
    raw_hashes=np.asarray([[numeric_hash(y*parent["scale"]) for y in row.reshape(-1,DIM)] for row in m["obs"]])
    stationary_hashes=np.asarray([[numeric_hash(y) for y in row] for row in m["stationary"]])
    np.testing.assert_array_equal(m["observation_scaled_hashes"],observation_hashes)
    np.testing.assert_array_equal(m["observation_hashes"],raw_hashes)
    np.testing.assert_array_equal(m["draw_hashes"][:,:,5],stationary_hashes)
    old_scaled=set().union(*(set(h["observation_scaled_hashes"].ravel()) for h in history if "observation_scaled_hashes" in h))
    old_raw=set().union(*(set(h["observation_hashes"].ravel()) for h in history if "observation_hashes" in h))
    require(not duplicate(observation_hashes,old_scaled) and not duplicate(raw_hashes,old_raw),
            "An observation was reused")
    for key in ("foreground_hashes","stationary_hashes"):
        old_extra=set().union(*(set(h[key].ravel()) for h in history if key in h))
        require(not duplicate(m[key],old_extra),f"Component replay overlap {key}")
    old_timing=array(REDO/"screen-data.npz","timing_hashes")["timing_hashes"]
    for j in range(6):
        known=set(old_timing[:,j])
        for i,h in enumerate(history[:-1]):
            if i<3:
                known.update(h["draw_hashes"][...,j].ravel())
            elif i<5:
                known.update(h["draw_hashes"][j].ravel())
            elif j<5:
                known.update(h["draw_hashes"][...,j].ravel())
        require(not duplicate(m["draw_hashes"][...,j],known),f"Duplicated draw component {j}")
    require(not duplicate(m["draw_hashes"][...,:3]),"Instrument/SGWB cross-component reuse")
    tags=ka["source_and_component_tags"]
    nsource=len(m["source_ids"])
    require(nsource==126308,"Changed registered source count")
    for i in range(n):
        for rep in range(r):
            for j,name in enumerate(("acc","oms","sgwb","P_phase","G_coeff")):
                if j>=3 and rep not in (0,r-1):
                    continue
                gen=np.random.Generator(np.random.PCG64([stream["broad_pairs"],i,rep,tags[name]]))
                if j<3:
                    draw=gen.standard_normal(DIM)
                elif j==3:
                    draw=gen.uniform(0,2*np.pi,nsource)
                else:
                    draw=gen.standard_normal((nsource,2))/np.sqrt(2.)
                require(numeric_hash(draw)==m["draw_hashes"][i,rep,j],
                        f"Latent stream differs at center {i}, pair {rep}, component {name}")
    d=m["base_score"][:,:,1,None]
    b=m["candidate_score"][:,:,1]
    t=m["teacher"][:,:,1,None]
    nll=(m["base_loglike"][...,None]-m["candidate_loglike"])/DIM
    risk=np.stack(((b-d)*(b+d-2*t),nll[:,:,1],nll[:,:,0]),axis=-1)
    close(risk,m["physical"],"Observation-level risk reduction",1e-11)
    verification=runpy.run_path(str(S/"verify-tdcii-risk-development.py"))
    delta=verification["model_replay"](m,parent,prior,contract)
    receipt=_check_ancestry(root,"physical",digest)
    require(receipt["center_counts"]==[512] and receipt["pairs_per_center"]==[32],"Physical receipt shape")
    require(receipt["development_B_generated"] is True and
            all(receipt[k] is False for k in ("formal_029_generated","step03_generated","reserved_streams_opened")),
            "Physical receipt phase flags")
    require(receipt["physical_engine_sha256"]==sha(S/"tdcii_risk_physical.py") and
            receipt["pilot_A_panel_sha256"]==sha(A/"physical.npz"),"B exact models and A physical ancestry")
    expected_engine=Path(__file__).with_name("tdcii_risk_b_physical.py")
    require(receipt["code_sha256"]==sha(expected_engine),"Frozen B implementation identity")
    for key,result in receipt["duplicate_checks"].items():
        require(result["overlap"]==0,f"Receipt duplication {key}")
    fd_size=cfg["physical"]["fd_audit_centers"]
    audit_rows=np.linspace(0,n-1,fd_size,dtype=int)
    np.testing.assert_array_equal(m["fd_center_index"],audit_rows)
    np.testing.assert_array_equal(m["fd_steps"],prior["numeric"]["fd_steps"])
    require(m["fd_score"].shape==(fd_size,2,r,2,3),"Dual-step fixed-y check denominator")
    analytic=np.concatenate((m["base_score"][audit_rows,...,None],m["candidate_score"][audit_rows]),axis=-1)
    errors=np.max(abs(m["fd_score"]-analytic[:,None]),axis=(0,2,3,4))
    close(errors,m["fd_max_abs_by_step"],"Fixed-y audit computed errors",1e-13)
    require(np.all(errors<=ka["numerical_score_tolerance"]),"Fixed-y derivative tolerance")
    fd_rec=receipt["fixed_y_derivative_audit"]
    np.testing.assert_array_equal(fd_rec["centers"],audit_rows)
    np.testing.assert_array_equal(fd_rec["steps"],m["fd_steps"])
    close(fd_rec["max_abs_error_by_step"],errors,"Fixed-y derivative receipt")
    chunks=read(root/"physical-chunk-receipt.json")
    require(chunks["protocol_sha256"]==digest and chunks["code_sha256"]==receipt["code_sha256"],
            "Physical chunk identity")
    indices=[row["index"] for row in chunks["chunks"]]
    require(indices==list(range(n)),"Full physical chunk sequence")
    require(all(row["seed"]==stream["broad_pairs"] and row["pairs"]==r and
                np.isfinite(row["seconds"]) and row["seconds"]>0 and len(row["sha256"])==64
                for row in chunks["chunks"]),"Physical chunk pairing, digest and timing")
    require(len({row["sha256"] for row in chunks["chunks"]})==n,"Repeated chunk integrity digest")
    return m,dict(centers=n,pairs_per_center=r,pairs=n*r,source_count=nsource,
                  matches_direct_model_max_abs=delta,near_prior=nearest,near_internal=internal,
                  latent_hashes_replayed=n*(3*r+4)+n*r,scaled_and_raw_observation_hashes_replayed=4*n*r,
                  fixed_y_centers_verified=fd_size,fixed_y_max_abs_each_step=errors.tolist())


def mix_log_ratio(z,q,anchor,state,opt):
    """Signed univariate Gaussian factors in the mixture's frozen white chart."""
    hidden=np.tanh(q@state["hidden_in"]+state["hidden_bias"])
    signal=state["residual_bias"]+q@state["residual_linear"]+hidden@state["hidden_out"]
    features=(anchor["anchor_bias"]+q@anchor["anchor_linear"]+q**2@anchor["anchor_square"]
              +opt["residual_logit_limit"]*np.tanh(signal))
    delta=np.nextafter(opt["cap"],0.)*expit(features[:,0])**.25
    weights=log_softmax(features[:,1:],axis=1)
    axes=np.asarray(opt["axes"],dtype=int)
    vari=(1-delta**2)[:,None,None,None]
    along=z[:,:,axes,None]
    shifts=delta[:,None,None,None]*np.array([1.,-1.])
    signed=weights[:,None,:,None]-np.log(2.)-.5*np.log(vari)-.5*((along-shifts)**2/vari-along**2)
    mass=opt["mass"]
    factor=logsumexp(signed,axis=(-2,-1))
    return factor if mass==1. else np.logaddexp(np.log1p(-mass),np.log(mass)+factor)


def true_log_ratio(x,delta):
    var=1-delta**2
    lp=(-.5*((x[...,None]-delta[...,None]*np.array([1.,-1.]))**2/var[...,None]))
    return logsumexp(lp,axis=-1)-np.log(2)-.5*np.log(var)+.5*x*x


def verify_mixture(root,contract,digest):
    old=read(C/"tdcii-v191-step028-redo.json")
    m=array(root/"mixture.npz")
    ref=array(REDO/"mixture.npz","q","q_tangent","axis","observation_hashes","z")
    policy=old["post_screen"]["mixture_definition"]
    stream=contract["streams"]["B"]
    q=np.random.Generator(np.random.PCG64(stream["mixture_centers"])).uniform(*policy["q_interval"],(64,10))
    rng=np.random.Generator(np.random.PCG64(stream["mixture_realizations"]))
    z0=rng.standard_normal((64,16,DIM))
    sign=2*rng.integers(0,2,size=(64,16))-1
    np.testing.assert_array_equal(m["q"],q)
    np.testing.assert_array_equal(m["sign"],sign)
    close(m["axis"],ref["axis"],"Frozen calibration mixture direction",1e-14)
    offsets=np.asarray(policy["offsets"])
    pair_q=q[:,None,None,:]+ref["q_tangent"][None,:3,None,:]*offsets[None,None,:,None]
    close(m["pair_q"],pair_q,"Frozen fixed-observation displacements",1e-14)
    mean=.72+.24*np.tanh(2*(q@ref["axis"]))
    z0[:,:,0]=mean[:,None]*sign+np.sqrt(1-mean[:,None]**2)*z0[:,:,0]
    close(z0,m["z"],"Independent mixture observation replay",1e-14)
    pair_mean=.72+.24*np.tanh(2*(pair_q@ref["axis"]))
    exact=true_log_ratio(z0[:,:,0],mean[:,None])
    pair=true_log_ratio(z0[:,:,0,None,None],pair_mean[:,None])-exact[:,:,None,None]
    close(m["exact_pair"],pair,"Independent true likelihood pair",1e-12)
    nearest=float(cKDTree(ref["q"]).query(q,p=np.inf)[0].min())
    within=float(cKDTree(q).query(q,k=2,p=np.inf)[0][:,1].min())
    require(min(within,nearest)>1e-10,"Repeated same-moment mixture parameter")
    independent_hashes=np.array([numeric_hash(y) for y in z0.reshape(-1,DIM)])
    earlier=array(R/"v191-step028/mixture.npz","q","z","observation_hashes")
    ref_hashes=set(numeric_hash(y) for y in np.concatenate((ref["z"],earlier["z"]),axis=0).reshape(-1,DIM))
    require(not duplicate(independent_hashes,ref_hashes),"Shared frozen white mixture observation")
    require(not duplicate(m["observation_hashes"],set(ref["observation_hashes"])|set(earlier["observation_hashes"])),
            "Shared known mixture raw hash")
    basis=array(REDO/"physical.npz","basis")["basis"]
    normalized_raw=m["z"]@basis.T
    raw_hashes=np.array([numeric_hash(y) for y in normalized_raw.reshape(-1,DIM)])
    np.testing.assert_array_equal(raw_hashes,m["observation_hashes"])
    earlier_nearest=float(cKDTree(earlier["q"]).query(q,p=np.inf)[0].min())
    require(earlier_nearest>1e-10,"Repeated earlier mixture center")
    opt=dict(cap=policy["delta_cap"],axes=policy["axes_indices"],mass=policy["lambda_value"],
              residual_logit_limit=old["post_screen"]["residual_logit_limit"])
    weights=REDO/"weights"
    anchor=array(weights/"mixture-anchor.npz")
    diff=[]
    for seed in old["streams"]["initialization"]:
        state=array(weights/f"mixture-B-{seed}.npz")
        center=mix_log_ratio(z0,q,anchor,state,opt)
        pred=np.empty_like(pair)
        for a in range(pair.shape[2]):
            for b in range(pair.shape[3]):
                pred[...,a,b]=mix_log_ratio(z0,pair_q[:,a,b],anchor,state,opt)-center
        diff.append(pred)
    predicted=np.stack(diff,axis=2)
    close(m["candidate_pair"],predicted.transpose(2,0,1,3,4),"Both frozen B mixture predictions",2e-12)
    err=((predicted-pair[:,:,None])**2).mean(axis=(-2,-1))
    zero=(pair**2).mean(axis=(-2,-1))
    close(m["mixture"],err,"Fresh paired B squared errors",2e-12)
    close(m["zero"],zero,"Fresh zero-correction squared errors",2e-12)
    receipt=_check_ancestry(root,"mixture",digest)
    e=np.sqrt(err.mean(axis=(0,1)))
    e0=float(np.sqrt(zero.mean()))
    limit=min(.1,.7*e0)
    for name,d in receipt["frozen_weights_sha256"].items():
        require(sha(name)==d,f"Changed mixture weight {name}")
    require(receipt["active_stream"]=="B" and not receipt["reserves_opened"] and
            receipt["centers"]==64 and receipt["repeats"]==16,"Registered mixture cohort and phase")
    close(receipt["rmse_nat"],e,"Mixture receipt RMSE")
    close(receipt["zero_rmse_nat"],e0,"Mixture baseline receipt")
    close(receipt["limit_nat"],limit,"Mixture threshold receipt")
    require(bool(np.all(e<=limit))==receipt["passed"],"Mixture receipt decision")
    return m,dict(centers=64,repeats=16,rmse=e.tolist(),baseline_rmse=e0,
                  acceptance_limit=limit,pass_mixture_gate=bool(np.all(e<=limit)),
                  min_prior_q_distance=min(nearest,earlier_nearest),observation_hashes_replayed=len(raw_hashes))


def direct_means(rows,rng,iterations):
    """Independent explicit row-index reads, rather than counted matrix weights."""
    book=hashlib.sha256()
    bank=np.empty((iterations,rows.shape[1]))
    # Start with the same 256-index call as the registered NumPy generator.
    for start in range(0,iterations,256):
        count=min(256,iterations-start)
        ids=rng.integers(len(rows),size=(count,len(rows)),dtype=np.uint16)
        book.update(ids.astype("<u2",copy=False).tobytes())
        # Keep peak resident memory independent of total bootstrap count.
        for lo in range(0,count,16):
            hi=min(lo+16,count)
            bank[start+lo:start+hi]=rows[ids[lo:hi]].mean(axis=1)
    return bank,book.hexdigest()


def interval(bounds,stats):
    four_index=np.array([0,1,4,5])
    pad=np.tile(stats["fourth_allowance"],2)
    f4=np.quantile(bounds[:,four_index],1-stats["fourth_original_alpha"],axis=0,
                   method="linear")+pad[four_index]
    f8=np.quantile(bounds[:,:8],1-stats["fourth_expanded_alpha"],axis=0,
                   method="linear")+pad
    risk=np.quantile(bounds[:,8:],1-stats["risk_alpha"],axis=0,method="linear")
    up=np.column_stack((risk[:4],np.tile(risk[4:],(4,1))))+stats["risk_allowance"]
    return f4,f8,up


def gates(f4,f8,up,threshold):
    return bool(np.all(f4<=0.) and np.all(f8<=0.) and np.all(f8[[3,7]]<0.)
                and np.all(up<=threshold))


def stress_rows(rng,n,r,parameters):
    p=parameters["center_probability"]
    q=parameters["realization_probability"]
    j=parameters["combined_conditional_probability"]
    c=parameters["center_size"]
    a=parameters["realization_size"]
    selected=(rng.uniform(0.,1.,n)<p)
    uniforms=rng.uniform(0.,1.,(n,r))
    class_shift=c*(selected.astype(float)-p)
    realization=a*(np.count_nonzero(uniforms<q,axis=1)/r-q)
    aggregate=class_shift+a*(selected*np.count_nonzero(uniforms<j,axis=1)/r-p*j)
    return np.array([np.zeros(n),class_shift,realization,aggregate]).T


def independent_trial(cfg,physical,fourth,mixture,block):
    streams=cfg["streams"]
    stats=cfg["statistics"]
    n,r=cfg["design"]["n"],cfg["design"]["r"]
    nm,rm=cfg["design"]["mixture_centers"],stats["mixture_rule"]["repeats"]
    rng=lambda tag: np.random.Generator(np.random.PCG64([streams["confirmation"],block,tag]))
    idx=rng(1).integers(n,size=n,dtype=np.uint16)
    mix_gen=rng(3)
    m_idx=mix_gen.integers(nm,size=nm,dtype=np.uint16)
    r_idx=mix_gen.integers(rm,size=(nm,rm),dtype=np.uint16)
    errors=mixture[m_idx[:,None],r_idx].mean(axis=(0,1))
    perturbation=stress_rows(np.random.Generator(np.random.PCG64([streams["stress"],block,1])),
                             n,r,stats["stress_parameters"])
    current=physical[idx]
    rows=np.column_stack((fourth[idx],current[:,0,None]+perturbation,current[:,1:]))
    bootstrap,_=direct_means(rows,rng(2),stats["bootstrap_draws"])
    f4,f8,upper=interval(bootstrap,stats)
    empirical4=fourth.mean(axis=0)
    empirical4_new=empirical4[[0,1,4,5]]
    empirical_risk=physical.mean(axis=0)
    false8=f8<=empirical4
    false8[[3,7]]=f8[[3,7]]<empirical4[[3,7]]
    endpoint=upper<=empirical_risk
    null=np.column_stack((np.repeat(np.any(f4<=empirical4_new),4),
                          np.repeat(np.any(false8),4),endpoint.any(axis=1)))
    fraction=1-stats["weak_alt_gap_fraction"]
    threshold=np.asarray(stats["risk_margins"])
    weak_up=upper[0]+fraction*(threshold-empirical_risk)
    passes=[
        gates(f4,f8,upper[0],threshold) and np.all(errors<=0),
        gates(f4-fraction*empirical4_new,f8-fraction*empirical4,weak_up,threshold)
        and np.all(errors-fraction*mixture.mean(axis=(0,1))<=0),
    ]
    return null,endpoint,np.asarray(passes)



def replay_outer_hashes(cfg,block,trial_count):
    """Recreate every outer center, mixture and stress draw from the locked blocks."""
    streams=cfg["streams"]
    stats=cfg["statistics"]
    n,r=cfg["design"]["n"],cfg["design"]["r"]
    nm,rm=cfg["design"]["mixture_centers"],stats["mixture_rule"]["repeats"]
    ctr=np.random.Generator(np.random.PCG64([streams["confirmation"],block,1]))
    mix=np.random.Generator(np.random.PCG64([streams["confirmation"],block,3]))
    tail=np.random.Generator(np.random.PCG64([streams["stress"],block,1]))
    center_hash,mix_hash,tail_hash=(hashlib.sha256() for _ in range(3))
    for _ in range(trial_count):
        center_hash.update(ctr.integers(n,size=n,dtype=np.uint16).astype("<u2",copy=False).tobytes())
        mix_hash.update(mix.integers(nm,size=nm,dtype=np.uint16).astype("<u2",copy=False).tobytes())
        mix_hash.update(mix.integers(rm,size=(nm,rm),dtype=np.uint16).astype("<u2",copy=False).tobytes())
        event=tail.uniform(0.,1.,n)<stats["stress_parameters"]["center_probability"]
        uniforms=tail.uniform(0.,1.,(n,r))
        tail_hash.update(event.tobytes())
        tail_hash.update(uniforms.astype("<f8",copy=False).tobytes())
    return dict(center_index_sha256=center_hash.hexdigest(),mixture_index_sha256=mix_hash.hexdigest(),
                stress_draw_sha256=tail_hash.hexdigest())

def verify_calibration(root,cfg,physical,mixture,digest):
    name="calibration.json"
    receipt=read(root/name)
    trials_file=root/"calibration-trials.npz"
    blocks_file=root/"calibration-block-receipt.json"
    require(sha(trials_file)==receipt["calibration_trials_sha256"],"Trial archive digest")
    require(sha(blocks_file)==receipt["block_receipt_sha256"],"Trial-by-block receipt digest")
    require(receipt["protocol_sha256"]==digest,"Calibration protocol identity")
    require(receipt["design"]==cfg["design"] and receipt["stage"]=="development_B","Calibration design")
    stats=cfg["statistics"]
    n,r=cfg["design"]["n"],cfg["design"]["r"]
    den=stats["outer_draws"]
    draws=stats["bootstrap_draws"]
    block_len=stats["trial_block_size"]
    nblocks=den//block_len
    events=array(trials_file)
    book=read(blocks_file)
    require(book["event_archive_sha256"]==sha(trials_file),"Calibration block book aggregate")
    identity=book["identity"]
    require(identity==receipt["identity"] and identity["protocol_sha256"]==digest,"Block registration")
    require(identity["cohort_sha256"]=={k:sha(root/k) for k in ("physical.npz","mixture.npz")},
            "Block cohort identity")
    require(identity["bootstrap_draws"]==draws and identity["n_blocks"]==nblocks and
            identity["block_size"]==block_len,"Block denominators")
    require(identity["script_sha256"]==sha(Path(__file__).with_name("tdcii_risk_b_statistics.py"))
            and identity["shared_math_sha256"]==sha(S/"tdcii_risk_design.py"),"Frozen calibration implementation identity")
    blocks=book["blocks"]
    require(len(blocks)==nblocks,"Block count")
    require(not receipt["formal_02_9_stream_opened"] and not receipt["item_03_stream_opened"],
            "Blocked phases preserved")
    require(receipt["null_scenarios"]==stats["null_scenarios"],"Frozen null scenarios")
    require(receipt["endpoint_groups"]==["fourth_original","fourth_expanded","physical_risk"],
            "Fixed family order")
    require(receipt["alternatives"]==["observed_gap","half_gap"],"Frozen alternatives")
    require(receipt["finite_registered_trials"]==den and receipt["bootstrap_repeats"]==draws,
            "Full registered Monte Carlo denominator")
    require(events["null_events"].shape==events["risk_endpoint_events"].shape==(den,4,3),
            "All outer null events")
    require(events["joint_power"].shape==(den,2),"All outer alternative events")
    for key in ("null_events","risk_endpoint_events","joint_power"):
        require(events[key].dtype==np.bool_,"Expected boolean inference record")
    np.testing.assert_array_equal(events["global_trial_index"],np.arange(den))
    np.testing.assert_array_equal(events["null_events"][:,:,2],events["risk_endpoint_events"].any(axis=-1))
    np.testing.assert_array_equal(events["null_events"][:,:,:2],
                                  np.repeat(events["null_events"][:,:1,:2],4,axis=1))
    block_hash_keys=("center_index_sha256","common_bootstrap_index_sha256",
                     "mixture_index_sha256","stress_draw_sha256")
    for block_index,rec in enumerate(blocks):
        require(rec["block"]==block_index and rec["outer_trials"]==block_len and rec["identity"]==identity,
                "Block order or identity")
        for key in block_hash_keys:
            require(len(rec[key])==64,"Substream block hash")
        for key,expected in replay_outer_hashes(cfg,block_index,block_len).items():
            require(rec[key]==expected,f"Registered outer {key} differs at block {block_index}")
        span=slice(block_index*block_len,(block_index+1)*block_len)
        segment=io.BytesIO()
        np.savez_compressed(segment,**{key:events[key][span] for key in
                            ("null_events","risk_endpoint_events","joint_power")})
        require(hashlib.sha256(segment.getbuffer()).hexdigest()==rec["npz_sha256"],
                "Published trial arrays differ from completed checkpoint block")
    for key in block_hash_keys:
        require(len({rec[key] for rec in blocks})==len(blocks),"A calibration substream was reused")
    cp_alpha=stats["mc_alpha"]/stats["mc_claims"]
    require(stats["mc_claims"]==14 and receipt["simultaneous_mc_claims"]==14,"Nominal claims")
    close(receipt["mc_alpha_each"],cp_alpha,"Clopper–Pearson multiplicity",atol=1e-15)
    false=events["null_events"].sum(axis=0)
    power=events["joint_power"].sum(axis=0)
    np.testing.assert_array_equal(receipt["null_counts"],false)
    np.testing.assert_array_equal(receipt["risk_endpoint_null_counts"],events["risk_endpoint_events"].sum(axis=0))
    np.testing.assert_array_equal(receipt["joint_counts"],power)
    uppers=np.where(false<den,beta.isf(cp_alpha,false+1,den-false),1.)
    lowers=np.where(power>0,beta.ppf(cp_alpha,power,den-power+1),0.)
    close(uppers,receipt["null_upper"],"All exact one-sided null uppers",5e-14)
    close(lowers,receipt["joint_lower"],"Both exact one-sided power lowers",5e-14)
    fourth=physical["fourth"].reshape(n,8)
    risk=physical["physical"].mean(axis=(1,2))
    rule=stats["mixture_rule"]
    error=mixture["mixture"]
    baseline=mixture["zero"]
    contrast=np.concatenate((error-rule["abs_rmse"]**2,
                             error-rule["ratio"]**2*baseline[:,:,None]),axis=2)
    sentinels=(0,nblocks//2,nblocks-1)
    for i in sentinels:
        null_hits,endpoints,joint=independent_trial(cfg,risk,fourth,contrast,i)
        slot=i*block_len
        np.testing.assert_array_equal(null_hits,events["null_events"][slot])
        np.testing.assert_array_equal(endpoints,events["risk_endpoint_events"][slot])
        np.testing.assert_array_equal(joint,events["joint_power"][slot])
    frame=np.column_stack((fourth,np.repeat(risk[:,0,None],4,axis=1),risk[:,1:]))
    gen=np.random.Generator(np.random.PCG64([cfg["streams"]["confirmation"],nblocks,2]))
    direct,hashes=direct_means(frame,gen,draws)
    direct4,direct8,all_risk=interval(direct,stats)
    direct_risk=all_risk[0]
    observed=receipt["direct_screen"]
    require(observed["common_bootstrap_index_sha256"]==hashes,"Direct cohort bootstrap index stream")
    for array_name,json_name,wanted in (
        ("direct_fourth_original_upper","original_fourth_upper",direct4),
        ("direct_fourth_expanded_upper","expanded_fourth_upper",direct8),
        ("direct_risk_upper","physical_risk_upper",direct_risk),
    ):
        close(wanted,events[array_name],"Independent direct cohort bound in each family",1e-11)
        close(wanted,observed[json_name],"Observed receipt bound",1e-11)
    rmse=np.sqrt(error.mean(axis=(0,1)))
    d_rmse=float(np.sqrt(baseline.mean()))
    mix_limit=min(rule["abs_rmse"],rule["ratio"]*d_rmse)
    close(rmse,observed["mixture_rmse_by_seed"],"Direct B seed RMSE")
    close(d_rmse,observed["mixture_zero_rmse"],"Direct D RMSE")
    close(mix_limit,observed["mixture_rmse_ceiling"],"Direct known-law RMSE threshold")
    close(fourth.mean(0).reshape(2,4),observed["mean_fourth"],"Observed fourth centers")
    close(risk.mean(0),observed["mean_physical_risk"],"Observed paired risk centers")
    direct_gates=dict(
        fourth_original=bool(np.all(direct4<=0)),
        fourth_expanded=bool(np.all(direct8<=0) and np.all(direct8[[3,7]]<0)),
        physical_risk=bool(np.all(direct_risk<=stats["risk_margins"])),
        mixture_two_seeds=bool(np.all(rmse<=mix_limit)),
    )
    require(direct_gates==observed["gates"] and all(direct_gates.values())==observed["passed"],
            "Recomputed direct cohort decision")
    elapsed=sum(rec["seconds"] for rec in blocks)
    close(elapsed,receipt["block_compute_seconds"],"Registered calibration cost",1e-8)
    conditions=dict(null_false_pass=bool(np.all(uppers<=stats["family_false_pass_max"])),
                    joint_power=bool(np.all(lowers>=stats["joint_power_min"])),
                    direct_screen=all(direct_gates.values()),
                    calibration_runtime=bool(elapsed<=stats["max_seconds"]))
    require(conditions==receipt["gates"] and all(conditions.values())==receipt["passed_statistical_validation"],
            "Independent calibration outcome")
    return dict(passed=all(conditions.values()), gates=conditions, observed_direct_gates=direct_gates,
                null_upper=uppers.tolist(),joint_lower=lowers.tolist(),outer_draws=den,
                bootstrap_draws=draws,ordinary_percentile=True,all_outer_block_index_hashes_verified=True,
                independent_direct_replay_bootstrap_repeats=draws,independently_replayed_trial_indices=[
                    j*block_len for j in sentinels],worst_false_pass_upper=float(uppers.max()),
                weakest_joint_power_lower=float(lowers.min()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir",type=Path,required=True)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--write-receipt",type=Path)
    parser.add_argument("--physical-only",action="store_true")
    arg=parser.parse_args()
    start=perf_counter()
    digest=sha(arg.config)
    cfg,commit,contract,nomination=registration(arg.config)
    root=arg.verify_dir
    record=read(root/"registration.json")
    require(record["protocol_sha256"]==digest and record["protocol_commit"]==commit and record["active_stream"]=="B",
            "Local evidence registration")
    for after in ("formal_02_9","formal-02.9","03","step03"):
        require(not (root/after).exists(),f"Follow-up data found {after}")
    require(not record["formal_02_9_stream_opened"] and not record["reserved_item_03_opened"],
            "Local future-phase flags")
    require(record["sampling"]==nomination["sampling"],"Local sampler pause flags")
    m,pinfo=verify_physical(root,cfg,contract,digest)
    files=("registration.json","physical.npz","physical-receipt.json")
    if (root/"physical-chunk-receipt.json").exists():
        files+=("physical-chunk-receipt.json",)
    if arg.physical_only:
        minfo,cinfo=None,None
    else:
        mixture,minfo=verify_mixture(root,contract,digest)
        cinfo=verify_calibration(root,cfg,m,mixture,digest)
        files+=("mixture.npz","mixture-receipt.json","calibration.json",
                "calibration-trials.npz","calibration-block-receipt.json")
    result=dict(passed=True,protocol_commit=commit,protocol_sha256=digest,
                independent_admission=bool(cinfo and cinfo["passed"] and minfo["pass_mixture_gate"]),
                physical=pinfo,mixture=minfo,calibration=cinfo,
                verifier_sha256=sha(Path(__file__)),verified_file_sha256={name:sha(root/name) for name in files},
                sampling=nomination["sampling"],formal_02_9_generated=False,item_03_generated=False,
                peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20),
                elapsed_seconds=perf_counter()-start)
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if arg.write_receipt:
        final=arg.write_receipt
        tmp=final.with_name("."+final.name+".tmp")
        tmp.write_text(text)
        tmp.replace(final)
    print(text,end="")


if __name__=="__main__":
    main()
