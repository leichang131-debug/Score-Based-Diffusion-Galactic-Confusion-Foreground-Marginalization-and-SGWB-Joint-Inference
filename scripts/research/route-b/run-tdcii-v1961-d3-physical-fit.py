#!/usr/bin/env python3
"""Fit preregistered D3 amplitude heads and evaluate the two held roles."""
import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter, process_time

import numpy as np
import torch

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from tdcii_v1961_d3_feasible import known_answer, solve_bound
from tdcii_v1961_d3_tensor import feasible_gap, label_arrays, load_center, require, tensor_comparison, up

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v1961-d3-physical-fit/protocol.json")
WORK = Path("results/research/route-b/v1961-d3-physical-fit")
ADMISSION = WORK.with_name("v1961-d3-admission")
FRAMES = WORK.with_name("v193-step064") / "frames.npz"
LEGACY = SCRIPTS / "train-tdcii-v193-step064-grouped.py"


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def execution(plan):
    paths = (PLAN, SCRIPTS / Path(__file__).name, SCRIPTS / "tdcii_v1961_d3_feasible.py",
             SCRIPTS / "tdcii_v1961_d3_tensor.py", SCRIPTS / "prepare-tdcii-v1961-d3-physical.py")
    return {"schema":"tdcii-v1961-d3-fit-execution-lock-v1","protocol_sha256":sha(PLAN),
            "files_sha256":{str(path):sha(path) for path in paths},"held":plan["held"]}


def inputs():
    plan=read(PLAN)
    require((WORK/"protocol.sha256").read_text().split()==[sha(PLAN),str(PLAN)],"D3 protocol changed")
    for path,digest in plan["provenance"].items():
        require(sha(path)==digest,f"Frozen input changed: {path}")
    require(read(ADMISSION/"closeout.json")["may_start_d3_physical_fit"],"D3 admission is incomplete")
    rows=read(ADMISSION/"registry.json")["centers"]
    for role,ids in plan["role_centers"].items():
        require(len(ids)==13 and ids==[r["id"] for r in rows if r["role"]==role],"Changed role registry")
    with np.load(FRAMES,allow_pickle=False) as archive:
        axis,overlap=archive["f395-0__axis"],archive["f395-0__overlap"]
    require(axis.shape==(2,128,4740) and overlap.shape==(2,128,256),"Inherited basis changed")
    return plan,{r["id"]:r for r in rows},axis,overlap


def panel(plan,rows,role):
    folder=WORK/"panel"
    receipts=read(ADMISSION/"axes/formal-axis-audit.json")["centers"]
    prepared=read(folder/f"{role}-preparation.json")
    for name in plan["role_centers"][role]:
        row=rows[name]
        receipt,values=(folder/f"{name}.{ext}" for ext in ("json","npz"))
        axis=ADMISSION/"axes"/f"{name}-axes.npz"
        require(sha(axis)==receipts[name]["axis_file_sha256"],f"Admitted axis payload {name} changed")
        sidecar=read(receipt)
        require(row["role"]==role and sidecar["center"]==row and sidecar["npz_sha256"]==sha(values)
                and sidecar["closed"] and prepared["centers_sha256"][name]==sha(receipt),
                f"Different source panel or role: {name}")
        with np.load(values,allow_pickle=False) as archive:
            extra={k:archive[k] for k in (("active_GP","H") if role=="fit" else archive.files)}
        require(extra["active_GP"].shape==(2,16,256) and np.isfinite(extra["active_GP"]).all()
                and np.isfinite(extra["H"]) and 0<float(extra["H"]),f"Invalid physical panel {name}")
        extra["custody"]={"panel_receipt_sha256":sha(receipt),"panel_sha256":sha(values),"axes_sha256":sha(axis)}
        yield row,load_center(axis),extra


def feasible(pack):
    b,radius=label_arrays(pack)
    return solve_bound(pack["gram"],pack["gram_radius"],b,radius)


def init_bias(plan,bounds):
    probability=np.mean([[r["pi_group0"],1-r["pi_group0"]] for r in bounds],axis=0)
    mass=np.mean([r["m"] for r in bounds],axis=0).reshape(2,128)
    lo,hi=plan["training"]["initial_delta_clip"]
    require(np.all(probability>0),"Fit-only initializer lost one probability group")
    delta=np.clip((mass/probability[:,None])**.25,lo,hi)
    unit=(delta.ravel()/np.nextafter(plan["model"]["delta_cap"],0.))**4
    return np.r_[np.log(probability),np.log(unit)-np.log1p(-unit)]


def axis_weights(labels,radius,count):
    midpoint=np.median(labels,axis=0)
    weak=np.argsort(midpoint,kind="stable")[:count]
    mask=np.ones(len(midpoint),dtype=bool)
    mask[weak]=False
    u=radius.max(axis=0)
    weights=np.zeros_like(midpoint)
    for idx in (weak,np.flatnonzero(mask)):
        b2=midpoint[idx]**2
        scale=np.maximum.reduce([b2,u[idx]**2,np.full_like(b2,max(1e-12,b2.mean()))])
        weights[idx]=.5/(len(idx)*scale)
    return weak,weights


def bounded_train(engine,plan,arm,arrays,initial,schedule,weighting):
    tv=engine["torch_value"]
    q,observations,labels,traces,gram,overlaps,position=arrays
    cfg=plan["training"]
    optim=cfg["optimizer"]
    model=engine["Head"](initial)
    parameters=tuple(model.parameters())
    optimizer=torch.optim.Adam(parameters,lr=optim["lr"],betas=tuple(optim["betas"]),eps=optim["eps"],foreach=False)
    ema={k:v.detach().clone() for k,v in model.named_parameters()}
    ledger=[]
    coeffs=tv([cfg["base_loss"][label] for label in engine["LOSS_LABELS"]])
    cap=float(np.nextafter(plan["model"]["delta_cap"],0.))
    lam=plan["model"]["lambda"]
    indices,times,alphas,sigmas,noise=schedule
    loop,cpu=perf_counter(),process_time()
    for i,batch in enumerate(indices):
        optimizer.zero_grad(set_to_none=True)
        centers=position[batch]
        a,s,e=(tv(x[i]) for x in (alphas,sigmas,noise))
        loss=engine["grouped_losses"](model,q,observations[batch],centers,labels,traces,gram,overlaps,
                                      cap,lam,a,s,e,overlaps.shape[-1])
        weighted=coeffs*loss
        normal=float(np.linalg.norm(engine["gradient_vector"](weighted.sum(),model)))
        sum_norm=math.fsum(float(np.linalg.norm(engine["gradient_vector"](v,model))) for v in weighted)
        delta,lp=engine["evaluate_distribution"](model(q[centers]),(2,128),cap)
        masses=(2*lam*lp.exp()[...,None]*delta**4).flatten(1)
        axis_loss=((masses@gram-labels[centers].flatten(1))**2*weighting).sum(1).mean()
        aux_norm=float(np.linalg.norm(engine["gradient_vector"](axis_loss,model)))
        coefficient=0.
        if arm=="candidate":
            coefficient=1. if aux_norm==0. else min(1.,.25*sum_norm/aux_norm)
            if coefficient*aux_norm>.25*sum_norm:
                coefficient=math.nextafter(coefficient,0.)
        total=weighted.sum()+coefficient*axis_loss
        ratio=0. if sum_norm==0. else coefficient*aux_norm/sum_norm
        total.backward()
        gradient=math.sqrt(math.fsum(float((p.grad**2).sum()) for p in parameters))
        require(torch.isfinite(total).item() and np.isfinite(gradient) and gradient<=cfg["gradient_absolute_cap"]
                and ratio<=cfg["aux_gradient_ratio_cap"],f"Numeric or auxiliary gradient cap failed on step {i+1}")
        optimizer.step()
        with torch.no_grad():
            for key,value in model.named_parameters():
                ema[key].lerp_(value,1.-optim["ema_decay"])
        require(all(torch.isfinite(p).all() for p in parameters),f"Nonfinite head after update {i+1}")
        ledger.append([*loss.detach().numpy(),float(axis_loss.detach()),float(total.detach()),normal,
                       sum_norm,aux_norm,coefficient,ratio,gradient])
    state={k:v.numpy().copy() for k,v in ema.items()}
    return state,np.asarray(ledger),{"wall_seconds":perf_counter()-loop,"cpu_seconds":process_time()-cpu,
         "updates":len(indices),"batch_sha256":engine["hash_arrays"](indices),
         "vp_sha256":engine["hash_arrays"](times,alphas,sigmas,noise),
         "initial_state_sha256":engine["hash_arrays"](*initial.values()),
         "updates_per_center":np.bincount(position[indices].ravel(),minlength=len(q)).tolist()}


def save_npz(path,**values):
    with path.open("xb") as stream:
        np.savez_compressed(stream,**values)
    return {"file":str(path.relative_to(WORK)),"sha256":sha(path)}


def fit(plan,registry,axis,overlap,engine):
    begin=utc()
    values=list(panel(plan,registry,"fit"))
    theta=np.asarray([r["theta"] for r,_,_ in values])
    b,u=(np.asarray(a) for a in zip(*(label_arrays(p) for _,p,_ in values),strict=True))
    traces=np.array([float(extra["H"]) for _,_,extra in values])
    target=np.concatenate([extra["active_GP"][1] for _,_,extra in values])
    gram=values[0][1]["gram"]
    require(all(np.array_equal(x["gram"],gram) for _,x,_ in values),"Axis Gram differs by center")
    proofs=[feasible(p) for _,p,_ in values]
    bias=init_bias(plan,proofs)
    weak,weights=axis_weights(b,u,plan["training"]["weak_axis_count"])
    positions=np.repeat(np.arange(len(theta)),plan["training"]["draws_per_center"])
    features=engine["features"](theta,np.asarray(plan["prior_bounds"]))
    arrays=tuple(engine["torch_value"](z) for z in (features,target,b.reshape(-1,2,128),traces,gram,overlap))
    lock={"schema":"tdcii-v1961-d3-fit-input-v1","protocol_sha256":sha(PLAN),"role":"fit",
          "fit_centers":[r["id"] for r,_,_ in values],"fit_panel_custody":{r["id"]:a["custody"] for r,_,a in values},
          "weak_axes":weak.tolist(),"axis_loss_weights":weights.tolist(),"fitting_draws":208,"first_update_after_utc":utc()}
    write(WORK/"fit-input.json",lock)
    models,records={},{}
    model_dir=WORK/"models"
    model_dir.mkdir(exist_ok=False)
    for seed in plan["model"]["seeds"]:
        initial=engine["initial_head"](seed,plan["model"]["width"],258,bias)
        path=engine["schedule"](seed,plan["training"],len(target),overlap.shape[-1],len(theta))
        for arm in plan["training"]["arms"]:
            key=f"{arm}_{seed}"
            state,trajectory,timing=bounded_train(engine,plan,arm,(*arrays,positions),initial,path,
                                                   engine["torch_value"](weights))
            models[key]=save_npz(model_dir/f"{key}.npz",**state,axis_shape=np.asarray(axis.shape))
            records[key]={**timing,"trajectory":save_npz(model_dir/f"{key}-training.npz",trajectory=trajectory)}
            print(f"{key} trained {timing['updates']} updates",flush=True)
    write(WORK/"fit.json",{"schema":"tdcii-v1961-d3-fit-v1","role":"fit","protocol_sha256":sha(PLAN),
          "execution_lock_sha256":sha(WORK/"execution-lock.json"),"fit_input_sha256":sha(WORK/"fit-input.json"),
          "started_utc":begin,"completed_utc":utc(),"weak_axes":weak.tolist(),"fit_centers":lock["fit_centers"],
          "model_states":models,"records":records,"paired_updates":4*plan["training"]["updates"],
          "trajectory_columns":[*engine["LOSS_LABELS"],"axis_loss","total_loss","base_gradient_norm",
                                "sum_base_norms","aux_gradient_norm","aux_coefficient","aux_ratio","total_gradient_norm"],
          "feasible_fit_bounds":dict(zip(lock["fit_centers"],proofs,strict=True)),"held":plan["held"]})


def weak_risk(pack,mass,weak,floor):
    b,br=label_arrays(pack)
    g,gr=pack["gram"],pack["gram_radius"]
    residual=(g@mass-b)[weak]
    span=up((gr@mass+br+up((g@mass+b)*(4*len(b)+20)*2.**-53))[weak])
    lo=np.nextafter(residual-span,-np.inf)
    hi=np.nextafter(residual+span,np.inf)
    b_low=np.maximum(np.nextafter(b[weak]-br[weak],-np.inf),0.)
    b_hi=up(b[weak]+br[weak])
    dlow=max(floor,float(np.nextafter(math.fsum(np.nextafter(b_low**2,-np.inf)),-np.inf)))
    dup=max(floor,float(up(math.fsum(up(b_hi**2)))))
    result={}
    for name,p,low,high in (("excess",residual,lo,hi),("undershoot",-residual,-hi,-lo)):
        lower=float(np.nextafter(math.fsum(np.nextafter(np.maximum(low,0.)**2,-np.inf))/dup,-np.inf))
        upper=float(up(math.fsum(up(np.maximum(high,0.)**2))/dlow))
        point=float(np.dot(np.maximum(p,0.),np.maximum(p,0.))/max(floor,b[weak]@b[weak]))
        result[name]={"point":point,"interval":[max(0.,lower),upper]}
    return result


def evaluate_one(plan,theta,pack,extra,axes,overlap,weak,state,proof,engine):
    delta,lp,_,_=engine["group_head"](theta,state,np.asarray(plan["prior_bounds"]),plan["model"]["delta_cap"])
    pi=np.exp(lp)
    require(np.all(delta>0) and np.all(delta<plan["model"]["delta_cap"]) and abs(pi.sum()-1.)<=1e-10,
            "Density lost strict support or normalization")
    mass=(2*plan["model"]["lambda"]*pi[:,None]*delta**4).ravel()
    full=tensor_comparison(pack,mass,pi[0])
    grouped=GroupedNormalization(axes,delta,pi,plan["model"]["lambda"])
    require(np.max(np.abs(grouped.fourth_atoms()[1]+mass))<=2e-13,"Grouped atom export differs")
    projected=np.einsum("lnu,gru->lngr",extra["active_GP"],overlap).reshape(32,2,128)
    with torch.no_grad():
        out,_=engine["grouped_axis_torch"](engine["torch_value"](projected),engine["torch_value"](delta[None]),
                                           engine["torch_value"](lp[None]),plan["model"]["lambda"])
    metrics={"tensor":full,"gap_to_feasible":feasible_gap(full,proof),
             "weak":weak_risk(pack,mass,weak,plan["weak_risk"]["denominator_floor"]),
             "H_model":float(mass.sum()),"H_target":float(extra["H"]),
             "G_P_nll_diff_nat_per_union_coordinate":(-out.numpy().reshape(2,16).mean(axis=1)/256).tolist()}
    if "probe_truth" in extra:
        target=extra["probe_truth"]
        residual=extra["probe_gram"]@mass-target
        optimum=extra["probe_gram"]@np.asarray(proof["m"])-target
        denom=max(float(target@target),1e-12)
        metrics["independent_probe"]={"relative_squared_error":float(residual@residual)/denom,
            "oracle_relative_squared_error":float(optimum@optimum)/denom,
            "delta_vs_D":float(residual@residual-target@target),"residual":residual.tolist()}
    return {"mass":mass.tolist(),"delta":delta.tolist(),"group_weights":pi.tolist(),"metrics":metrics}


def seed_metrics(rows,plan):
    result={}
    pressures=set(plan["pressure_layers"])
    weak_limit=plan["weak_risk"]
    for seed in plan["model"]["seeds"]:
        baseline,candidate=(f"{a}_{seed}" for a in ("baseline","candidate"))
        stats={}
        for name,subset in (("all",rows),("pressure",[r for r in rows if r["layer"] in pressures])):
            agg={}
            for arm in (candidate,baseline):
                parts=[r["models"][arm]["metrics"] for r in subset]
                intervals=[v["tensor"]["delta_interval"] for v in parts]
                agg[arm]={"n":len(parts),"full_tensor_delta_mean_interval":[
                    math.nextafter(math.fsum(x[0] for x in intervals)/len(parts),-math.inf),
                    math.nextafter(math.fsum(x[1] for x in intervals)/len(parts),math.inf)],
                    "gap_mean_lower":math.fsum(v["gap_to_feasible"][0] for v in parts)/len(parts)}
            stats[name]=agg
        for metric in ("excess","undershoot"):
            base_values=[r["models"][baseline]["metrics"]["weak"][metric] for r in rows]
            candidate_values=[r["models"][candidate]["metrics"]["weak"][metric] for r in rows]
            lo=math.fsum(x["interval"][0] for x in base_values)/len(rows)
            hi=math.fsum(x["interval"][1] for x in candidate_values)/len(rows)
            cap=lo+max(weak_limit["absolute_noninferiority"],weak_limit["relative_noninferiority"]*lo)
            stats[metric]={"baseline_mean_lower":lo,"candidate_mean_upper":hi,"limit":cap,"passed":hi<=cap,
                           "baseline_point_mean":math.fsum(x["point"] for x in base_values)/len(rows),
                           "candidate_point_mean":math.fsum(x["point"] for x in candidate_values)/len(rows)}
        stats["passed"]=(stats["excess"]["passed"] and stats["undershoot"]["passed"]
                         and all(stats[s][candidate]["full_tensor_delta_mean_interval"][1]<0 for s in ("all","pressure")))
        result[str(seed)]=stats
    return result


def read_states(fit_receipt):
    models={}
    for key,info in fit_receipt["model_states"].items():
        path=WORK/info["file"]
        require(sha(path)==info["sha256"],"Fitted model checkpoint changed")
        with np.load(path,allow_pickle=False) as archive:
            models[key]={k:archive[k] for k in archive.files}
    return models


def evaluate(plan,registry,axis,overlap,engine,role):
    fit_note=read(WORK/"fit.json")
    require(fit_note["protocol_sha256"]==sha(PLAN) and fit_note["role"]=="fit","Fit receipt not frozen")
    prefix="selection" if role=="selection" else "independent-retest"
    fit_sha=sha(WORK/"fit.json")
    lockfile=WORK/"selection-lock.json"
    opening_lock=None
    if role=="independent_retest":
        frozen=read(lockfile)
        require(frozen["fit_sha256"]==fit_sha and frozen["selection_sha256"]==sha(WORK/"selection.json")
                and frozen["model_states"]==fit_note["model_states"],"Independent retest requires immutable selection")
        opening_lock=sha(lockfile)
    models=read_states(fit_note)
    weak=np.asarray(fit_note["weak_axes"])
    records=[]
    began,previous=utc(),perf_counter()
    for row,pack,extra in panel(plan,registry,role):
        proof=feasible(pack)
        predictions={key:evaluate_one(plan,np.asarray(row["theta"]),pack,extra,axis,overlap,weak,state,proof,engine)
                     for key,state in models.items()}
        records.append({**{k:row[k] for k in ("id","role","layer","theta")},
                        "models":predictions,"feasible":proof,"custody":extra["custody"]})
        print(role,row["id"],flush=True)
    summary=seed_metrics(records,plan)
    result={"schema":"tdcii-v1961-d3-role-evaluation-v1","role":role,"protocol_sha256":sha(PLAN),
            "fit_sha256":fit_sha,"selection_lock_sha256":opening_lock,"began_utc":began,"completed_utc":utc(),
            "wall_seconds":perf_counter()-previous,"centers":records,"summary":summary,"held":plan["held"],
            "passed":all(v["passed"] for v in summary.values())}
    evidence=WORK/f"{prefix}.json"
    write(evidence,result)
    if role=="selection":
        write(lockfile,{"schema":"tdcii-v1961-d3-selection-lock-v1","protocol_sha256":sha(PLAN),
                        "selection_sha256":sha(evidence),"fit_sha256":fit_sha,"model_states":fit_note["model_states"],
                        "candidate_selection_passed":result["passed"],"promotion":result["passed"],
                        "independent_diagnostic_always_registered":True,"locked_utc":utc(),"held":plan["held"]})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("freeze","fit","selection","independent_retest"))
    stage=ap.parse_args().stage
    plan,registry,axis,overlap=inputs()
    lock=WORK/"execution-lock.json"
    if stage=="freeze":
        write(lock,execution(plan))
        return
    require(read(lock)==execution(plan),"Training code or protocol differs from the execution lock")
    outputs={"fit":"fit-input.json","selection":"selection.json","independent_retest":"independent-retest.json"}
    require(not (WORK/outputs[stage]).exists(),"Refusing to rerun a registered stage")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    engine=runpy.run_path(str(LEGACY))
    if stage=="fit":
        print(json.dumps(known_answer()),flush=True)
        fit(plan,registry,axis,overlap,engine)
    else:
        evaluate(plan,registry,axis,overlap,engine,stage)


if __name__=="__main__":
    main()
