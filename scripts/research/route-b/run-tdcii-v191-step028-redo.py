#!/usr/bin/env python3
"""Execute the sequential 02.8 normalized-dictionary development protocol."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import logsumexp, expit, logit
from scipy.spatial import cKDTree
from scipy.stats import t as student

from tdcii_budget_data import C, R, S, archive, library, read, save, sha, require, aunit
from tdcii_domain_design import (
    _bounds, _coordinate_ranges, _counts, _face_ids, _galactic_line, stencil,
)
from tdcii_domain_pairs import paired_observations, prior_identity_hashes
from tdcii_explicit_density import log_ratio, ratio_derivatives

CONFIG=C/"tdcii-v191-step028-redo.json"
OLD=R/"v191-step028"
PARENT=R/"v191-step027"
SCALE_COLUMNS=("diag","mixed","projection","tensor")
DIM=60


def registration():
    cfg=read(CONFIG)
    revision=subprocess.check_output(["git","log","-1","--format=%H","--",str(CONFIG)],text=True).strip()
    require(subprocess.check_output(["git","show",f"{revision}:{CONFIG}"])==CONFIG.read_bytes(),
            "Frozen configuration must be committed")
    for path,digest in cfg["previous_sha256"].items():
        require(sha(path)==digest,f"Changed pinned input {path}")
    earlier=read(OLD/"decision.json")
    require(not earlier["eligible_for_step029"] and not earlier["held_streams_opened"],"Previous disposition")
    require(cfg["sampling"]==earlier["sampling"] and all(cfg["sampling"].values()),"Sampler pauses")
    streams=[n for m in cfg["streams"].values() for n in (m if isinstance(m,list) else [m])]
    require(len(set(streams))==len(streams) and not set(streams)&set(cfg["reserved"]),
            "Only distinct, open development namespaces")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        require(os.environ.get(key)=="1","Registered single CPU thread")
    return cfg,revision


def development_centers(cfg, partitions):
    design=cfg["design"]
    bounds=_bounds(design["bounds"])
    rows=[]
    for layer,spec in enumerate(design["layers"]):
        limits=_coordinate_ranges(spec,bounds)
        galaxy=_galactic_line(spec,design,bounds)
        counts=_counts(spec,design)
        for split in partitions:
            count=counts[split]
            rng=np.random.default_rng([design["streams"]["centers"][split],layer])
            u=rng.random((count,10))
            theta=limits[:,0]+u*np.ptp(limits,axis=1)
            if galaxy is not None:
                anchor,axis=galaxy
                lo,hi=design["galactic_step"]
                theta[:,4:6]=anchor+(lo+(hi-lo)*u[:,4:5])*axis
            if spec["name"]=="prior_faces":
                face=_face_ids(sum(counts[:split]),count)
                theta[np.arange(count),face//2]=bounds[face//2,face%2]
            require(np.all(theta>=bounds[:,0]) and np.all(theta<=bounds[:,1]),"Code prior support")
            rows.append((theta,np.full(count,layer),np.full(count,split)))
    return tuple(np.concatenate(x) for x in zip(*rows,strict=True))


def duplicate_theta(points,cfg):
    prior=runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    given=(R/"v191-step027/panel.npz",OLD/"physical.npz",R/"v191-step024/pilot.npz")
    _,_,report=prior["parameter_history"](read(C/"tdcii-v191-step027.json"),points)
    widths=np.ptp(cfg["design"]["bounds"],axis=1)
    checks={str(p):float(cKDTree(archive(p)["theta"]/widths).query(points/widths,p=np.inf)[0].min())
            for p in given}
    require(min(checks.values())>1e-10,"Parameter overlap")
    return dict(**report,closer_archives=checks)


def geometry(kernel,basis,theta,directions=None):
    cov,amp,dc,dlog=kernel.evaluate(theta,directions)
    chol=np.linalg.cholesky(cov)
    transform=solve_triangular(chol.T,basis,lower=False)
    return cov,amp,dc,dlog,chol,transform


def caps(rank):
    """Deterministic smooth coefficients for the cost probe; no RNG."""
    i=np.arange(1.,11.)[:,None]
    k=np.arange(1.,rank+2)[None,:]
    linear=.025*np.sin(i*k)
    hidden=.1*np.cos(i*np.arange(1.,33.)[None,:])
    out=.015*np.sin(np.arange(1.,33.)[:,None]*k)
    return linear,hidden,out


def probe_head(theta,origin,bounds,coefficients,base,directions,limit,lam):
    """One bounded total and a simplex, centered on that observation's oracle."""
    linear,hidden,out=coefficients
    widths=np.ptp(bounds,axis=1)
    x=2*(theta-origin)/widths
    a=np.tanh(x@hidden)
    offset=x@linear+a@out
    cap=2*lam*limit**4
    mass=base.sum()
    require(0<mass<cap,"Timing oracle mass interior to implementation cap")
    prob0=(base/mass+1e-8)/(1+len(base)*1e-8)
    p=expit(logit(mass/cap)+offset[0])
    delta=limit*p**.25
    logits=np.log(prob0)+offset[1:]
    weight_log=logits-logsumexp(logits)
    if directions is None:
        return delta,weight_log,None,None
    dlogit=(2*directions/widths)@(linear+(hidden*(1-a*a))@out)
    return delta,weight_log,.25*delta*(1-p)*dlogit[:,0],dlogit[:,1:]-(
        dlogit[:,1:]@np.exp(weight_log))[:,None]


def full_probe(kernel,theta,y,templates,base,origin,bounds,coefficients,
               limit,lam,log_scale,directions=None):
    cov,_,dc,_=kernel.evaluate(theta,directions)
    chol=np.linalg.cholesky(cov)
    qy=cho_solve((chol,True),y,check_finite=False)
    qr=cho_solve((chol,True),templates.T,check_finite=False)
    norm=np.sqrt(np.sum(templates.T*qr,axis=0))
    dot=templates@qy/norm
    delta,weight_log,ddelta,dlogweight=probe_head(
        theta,origin,bounds,coefficients,base,directions,limit,lam)
    comp=np.log(lam)+weight_log+log_ratio(dot,delta)
    ratio=np.logaddexp(np.log1p(-lam),logsumexp(comp))
    dense=-.5*y@qy-np.log(np.diag(chol)).sum()-log_scale-DIM/2*np.log(2*np.pi)
    if directions is None:
        return dense+ratio
    precision=cho_solve((chol,True),np.eye(DIM),check_finite=False)
    d_dense=.5*(np.einsum("i,vij,j->v",qy,dc,qy)-np.einsum("ij,vji->v",precision,dc))
    unit=qr/norm
    d_dot=-np.einsum("ik,vij,j->vk",unit,dc,qy)+.5*dot*np.einsum("ik,vij,jk->vk",unit,dc,unit)
    dx,dd=ratio_derivatives(dot,delta)
    d_score=d_dense+(dlogweight+d_dot*dx+ddelta[:,None]*dd)@np.exp(comp-ratio)
    return dense+ratio,d_score


def tune_weights(layer):
    ids, inverse, count=np.unique(layer,return_inverse=True,return_counts=True)
    return (1/len(ids))/count[inverse]


def weighted_columns(values,layer,confidence):
    weights=tune_weights(layer)
    mean=weights@values
    w2=weights@weights
    variance=weights@((values-mean)**2)/(1-w2)
    se=np.sqrt(w2*variance)
    df=int(np.floor(1/w2))-1
    upper=mean+student.ppf(confidence,df)*se
    leave=np.array([tune_weights(np.delete(layer,i))@np.delete(values[:,3],i)
                    for i in range(len(layer))])
    return dict(mean=mean.tolist(), upper=upper.tolist(), degrees_of_freedom=df,
                effective_centers=float(1/w2), leave_one_max_tensor=float(leave.max()))


def fourth_error(K,k4,dT,truth,true4,scale):
    d=np.diag(K); td=np.diag(truth)
    i,j=np.triu_indices(DIM,1)
    term=lambda model,target: np.mean(model*(model-2*target))
    return np.array([term(d,td),term(K[i,j],truth[i,j]),term(k4,true4),dT])/scale**2


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)


def compare_timing(cfg,theta,y,templates,strength,kernel,directions,scale):
    reg=cfg["dictionary"]; timing=reg["timing"]
    bounds=np.array(cfg["design"]["bounds"]); log_scale=np.log(scale).sum()
    stats=[]
    for rank,coefficients in zip(reg["ranks"],[caps(r) for r in reg["ranks"]],strict=True):
        durations=np.empty((len(theta),timing["repetitions"],2))
        model_log=np.empty(len(theta))
        model_score=np.empty((len(theta),len(directions)))
        fd=np.empty((len(theta),2,len(directions)))
        for i,(point,obs) in enumerate(zip(theta,y,strict=True)):
            def call(at, score=False):
                return full_probe(kernel,at,obs,templates[:rank],strength[i,len(stats),:rank],point,
                                  bounds,coefficients,reg["delta_limit"],reg["lambda_value"],log_scale,
                                  directions if score else None)
            model_log[i],model_score[i]=call(point,True)
            require(abs(call(point)-model_log[i])<1e-9,"Same endpoint log likelihood")
            for j in range(timing["repetitions"]):
                for mode in range(2):
                    before=perf_counter()
                    call(point,bool(mode))
                    durations[i,j,mode]=(perf_counter()-before)*1000.
            for step,h in enumerate(cfg["numeric"]["fd_steps"]):
                for d,direction in enumerate(directions):
                    offsets,coef,form=stencil(point,direction,h,bounds)
                    require(form!="unavailable","No in-prior stencil")
                    fd[i,step,d]=coef@np.array([call(point+o*h*direction)-model_log[i] for o in offsets])
        stats.append((durations,model_log,model_score,fd))
        print(f"Dictionary {rank}: cost and fixed-y derivative checked.",flush=True)
    return tuple(np.stack([s[i] for s in stats]) for i in range(4))


def screen(root,cfg,revision):
    from tdcii_dictionary_basis import select_dictionary, oracle_screen
    start=perf_counter()
    root.mkdir(parents=True,exist_ok=False)
    save(root/"registration.json",dict(protocol_commit=revision,protocol_sha256=sha(CONFIG),
                   reserved_streams_opened=False, sampling=cfg["sampling"]))
    theta,layer,partition=development_centers(cfg,(0,1))
    covered=[dict(layer_id=i,split_id=j,centers=int(np.sum((layer==i)&(partition==j))))
             for i in range(len(cfg["design"]["layers"])) for j in (0,1)]
    require(np.array_equal(np.bincount(partition),[38,24]),"First two registered partitions")
    distances=duplicate_theta(theta,cfg)
    prior=archive(PARENT/"panel.npz")
    scale=prior["fixed_scale"]
    reg=cfg["dictionary"]
    begin=perf_counter()
    batches,gram,ids,kernel,basis,_,_,caches,source=library(
                                  dict(observation=cfg["observations"]),scale,prior["anchor_selection"])
    library_seconds=perf_counter()-begin
    require(np.array_equal(ids,prior["source_ids"]),"Source ordering changed")
    print(f"Rebuilt 126,308 projected source responses in {library_seconds:.1f}s.",flush=True)
    geoms=[geometry(kernel,basis,x) for x in theta]
    indices=np.flatnonzero(partition==0)[reg["representative_train_indices"]]
    begin=perf_counter()
    dictionary=select_dictionary(batches,np.stack([geoms[i][-1] for i in indices]),
                   np.stack([geoms[i][1] for i in indices]),caches,
                   sizes=tuple(reg["ranks"]),top_per_group=reg["shortlist_per_support"])
    selection_seconds=perf_counter()-begin
    templates = dictionary["templates"]
    require(templates.shape==(256,DIM),"Exact nested dictionary length")
    print(f"Frozen nested dictionary (64/128/256) selected in {selection_seconds:.1f}s.",flush=True)
    rng=cfg["streams"]["projections"]
    angles=[aunit(np.random.default_rng([rng,tag]).standard_normal((n,DIM))) for tag,n in ((1,16),(2,24))]
    combined=np.vstack(angles)
    cap=2*reg["lambda_value"]*reg["oracle_delta_limit"]**4
    labels=[]
    begin=perf_counter()
    for i,(_,amp,_,_,_,tw) in enumerate(geoms):
        labels.append(oracle_screen(caches,tw,amp,templates,combined,tuple(reg["ranks"]),cap))
        if (i+1)%10==0:
            print(f"Full tensor oracle {i+1}/{len(theta)}.",flush=True)
    oracle_seconds=perf_counter()-begin
    rows={name:np.stack([row[name] for row in labels]) for name in labels[0]}
    train=partition==0
    td=rows["true_K"]
    diag=np.diagonal(td[train],axis1=1,axis2=2)
    i,j=np.triu_indices(DIM,1)
    scales=np.maximum(1e-10, np.sqrt(np.array([
        np.mean(diag**2),np.mean(td[train][:,i,j]**2),
        np.mean(rows["true_k4"][train,:16]**2),np.mean(rows["norm2_true"][train])])))
    fourth=[]
    for i,label in enumerate(labels):
        cols=slice(0,16) if train[i] else slice(16,40)
        fourth.append([fourth_error(K,k[cols],d,label["true_K"],label["true_k4"][cols],scales)
                       for K,k,d in zip(label["K"],label["k4"],label["delta_T"],strict=True)])
    fourth=np.asarray(fourth)
    # Supply physically independent timing observations through the same G/P generator.
    raw=archive(R/"p66-tdcii-lc57/kernel/kernel.npz")
    inst=[raw[name]/scale[:,None]/scale for name in ("acc","oms")]
    timing_rows=np.flatnonzero(~train)
    audit_dirs=prior["directions"]
    dc_only=audit_dirs[:3]
    gen_cfg=dict(design=copy.deepcopy(cfg["design"]),evaluation=read(C/"tdcii-v191-step027.json")["evaluation"])
    gen_cfg["design"]["replicates"]=1
    ys=[]; hashes=[]
    begin=perf_counter()
    for i in timing_rows:
        point=theta[i]
        c,amp,dc,dl=kernel.evaluate(point,dc_only)
        pair=paired_observations(batches,gram,ids,c,amp,dc,dl,*inst,point,dc_only,gen_cfg,int(i),1)
        ys.append(pair["y"][1])
        hashes.append(pair["hashes"][0])
    timing_y=np.stack(ys)
    timing_hashes=np.stack(hashes)
    require(len(np.unique(timing_hashes[:,:5]))==len(timing_rows)*5,"Distinct timing draws")
    previous=archive(OLD/"physical.npz")
    historical=prior_identity_hashes(ids)
    for j in (3,4):
        hist=historical["phase" if j==3 else "G_source"]
        compatible=set(prior["draw_hashes"][:,:,j].ravel())|set(previous["draw_hashes"][j])|hist
        require(not set(timing_hashes[:,j])&compatible,"Historical random phase or source coefficient overlap")
    milliseconds,logs,scores,fd=compare_timing(cfg,theta[timing_rows],timing_y,templates,
                     rows["strength"][timing_rows],kernel,audit_dirs,scale)
    timing_seconds=perf_counter()-begin
    products=[]
    criteria=reg["gate"]
    limits=[criteria["max_upper_"+k] for k in SCALE_COLUMNS]
    for j,rank in enumerate(reg["ranks"]):
        metrics=weighted_columns(fourth[timing_rows,j],layer[timing_rows],criteria["confidence"])
        derivative=float(np.max(np.abs(fd[j]-scores[j,:,None])))
        revision=float(np.max(np.abs(fd[j,:,0]-fd[j,:,1])))
        p95=np.quantile(milliseconds[j],.95,axis=(0,1))
        gates=dict(statistics=bool(np.all(np.asarray(metrics["upper"])<=limits)
                                    and metrics["leave_one_max_tensor"]<criteria["max_leave_one_tensor_mean"]),
                   solver=bool(np.max(rows["kkt"][:,j])<=reg["oracle_relative_kkt"]),
                   amplitude=bool(np.max(rows["delta"][:,j])<=reg["oracle_delta_limit"]+1e-12),
                   closure=bool(np.max(rows["closure"])<=criteria["numerical_closure_limit"]),
                   fixed_y_numeric=bool(max(derivative,revision)<=cfg["numeric"]["parameter_score_fd_abs"]),
                   cost=bool(np.all(p95<=reg["timing"]["full_p95_ms"])))
        products.append(dict(rank=rank, **metrics, gates=gates, pass_screen=all(gates.values()),
                p95_ms=p95.tolist(), max_derivative_error=derivative,max_step_difference=revision,
                oracle_tensor_capture=float(-rows["delta_T"][timing_rows,j].sum()/rows["norm2_true"][timing_rows].sum()),
                oracle_delta_max=float(rows["delta"][:,j].max()),
                max_kkt=float(rows["kkt"][:,j].max())))
    selected=next((r["rank"] for r in products if r["pass_screen"]),None)
    extra={name:dictionary[name] for name in dictionary if name.startswith(("pursuit_","pool_"))}
    np.savez_compressed(root/"screen-data.npz",**rows,**extra,theta=theta,layer=layer,partition=partition,
             templates_raw=templates, ordered_source=dictionary["source_index"],ordered_phase=dictionary["phase_index"],
             directions=combined, source_ids=ids, scale=scale, fourth_excess=fourth,
             scales=scales, audit_dirs=audit_dirs, timing_rows=timing_rows, timing_y=timing_y,
             timing_hashes=timing_hashes,timing_ms=milliseconds,timing_log=logs,timing_score=scores,timing_fd=fd)
    save(root/"screen.json",dict(selected_rank=selected, panels=products,
            code_sha256={name:sha(Path(__file__).parent/name) for name in (
                            Path(__file__).name,"tdcii_dictionary_basis.py")},
            screen_panel_sha256=sha(root/"screen-data.npz"), distances=distances,
            coverage=[row for row in covered if row["split_id"]<2],
            source_sum=source[0], band_gram=source[1],source_count=len(ids),
            seconds=dict(source_rebuild=library_seconds,dictionary=selection_seconds,
                         oracle=oracle_seconds,timed_calls_including_probe_generation=timing_seconds,
                         total=perf_counter()-start),
            peak_rss_gib=peak(),host=platform.platform(),
            reserved_streams_opened=False))
    screen_decision=dict(dictionary_selected=selected, screen_completed=True,
                         physical_calibration_executed=False, dual_seed_retest_executed=False,
                         eligible_for_step029=False, screening_sample_lock=None,
                         formal_step029_executed=False, formal_step03=False,
                         reserved_streams_opened=False,
                         phase="dictionary_failed" if selected is None else "awaiting_calibration",
                         screen_sha256=sha(root/"screen.json"), sampling=cfg["sampling"])
    save(root/"decision.json",screen_decision)
    print(json.dumps(dict(selected=selected,panels=products),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("screen","calibrate"))
    parser.add_argument("--out",type=Path,required=True)
    arg=parser.parse_args()
    cfg,revision=registration()
    if arg.stage=="screen":
        screen(arg.out,cfg,revision)
    else:
        from tdcii_dictionary_retest import retest
        retest(arg.out,cfg)


if __name__=="__main__":
    main()
