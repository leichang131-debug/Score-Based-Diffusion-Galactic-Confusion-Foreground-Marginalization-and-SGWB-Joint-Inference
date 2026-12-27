#!/usr/bin/env python3
"""Compare grouped physical models and same-structure score ablation on the frozen panel."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, log_softmax
import torch

from sgwb_diffusion.models.vp import VPSchedule
try:
    from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import grouped_axis_torch
except ModuleNotFoundError as error:
    if error.name != "sgwb_diffusion.likelihoods.tdcii_grouped_normalized":
        raise
    from tdcii_grouped_normalized import grouped_axis_torch


PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
ARMS = ("D","L","E_group","B","B_noDSM")
LOSS_LABELS = ("tensor","double_trace","clean_nll","dsm")


def read(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def hash_arrays(*items):
    h=sha256()
    for field in items:
        value=np.ascontiguousarray(field)
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def rng(*keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(keys)))


def torch_value(array):
    return torch.as_tensor(array,dtype=torch.float64)


def features(theta,bounds):
    return 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1


def group_head(theta,state,bounds,delta_cap,directions=None):
    """NumPy deployment head with derivatives in registered physical directions."""
    cap=np.nextafter(float(delta_cap),0.)
    params=np.asarray(theta,dtype=float)
    box=np.asarray(bounds,dtype=float)
    q=features(params,box)
    hidden=np.tanh(q@state["hidden_in"]+state["hidden_bias"])
    out=state["output_bias"]+hidden@state["hidden_out"]
    groups,rank = (np.asarray(state["axis"]).shape[:2] if "axis" in state else state["axis_shape"][:2])
    logits=out[:groups]
    p=expit(out[groups:].reshape(groups,rank))
    delta=cap*p**.25
    lp=log_softmax(logits)
    tangents=np.eye(len(params)) if directions is None else np.atleast_2d(directions)
    dh=((2*tangents/np.ptp(box,axis=1))@state["hidden_in"])*(1-hidden**2)
    derivative=dh@state["hidden_out"]
    dlog=derivative[:,:groups]-np.sum(derivative[:,:groups]*np.exp(lp),axis=1,keepdims=True)
    dd=.25*derivative[:,groups:].reshape(len(tangents),groups,rank)*delta*(1.-p)
    return delta,lp,dd,dlog


class Head(torch.nn.Module):
    def __init__(self,initial):
        super().__init__()
        for key,value in initial.items():
            self.register_parameter(key,torch.nn.Parameter(torch_value(value).clone()))

    def forward(self,q):
        return self.output_bias+torch.tanh(q@self.hidden_in+self.hidden_bias)@self.hidden_out

    def arrays(self):
        return {key:parameter.detach().numpy().copy() for key,parameter in self.named_parameters()}


def initial_head(seed,width,out_shape,bias):
    study_rng=rng(seed,1)
    return {
        "hidden_in":study_rng.normal(0.,.05,(10,width)),"hidden_bias":study_rng.normal(0.,.01,width),
        "hidden_out":study_rng.normal(0.,.01,(width,out_shape)),"output_bias":np.asarray(bias,dtype=float),
    }


def evaluate_distribution(logits,shape,cap):
    groups,rank=shape
    delta=cap*torch.sigmoid(logits[...,groups:].reshape(len(logits),groups,rank)).pow(.25)
    return delta,torch.log_softmax(logits[...,:groups],dim=-1)


def linear_ratio(x, logvar):
    var=torch.exp(logvar)
    discrepancy=1.-1./var
    value=.5*(x*x*discrepancy-logvar).sum(dim=-1)
    return value,x*discrepancy


def prep(panel,cfg,window):
    boxes=np.asarray(cfg["prior_bounds"],dtype=float)
    with np.load(panel/"frames.npz",allow_pickle=False) as archive:
        axis,union,overlap=(archive[window+"__"+name] for name in ("axis","union","overlap"))
    plan=read(panel/"panel-receipt.json")
    flat=axis.reshape(-1,axis.shape[-1])
    gram=(flat@flat.T)**4
    obs,truth,traces,theta=[],[],[],[]
    for row in plan["centers"]:
        target=panel/row["file"]
        require(digest(target)==row["sha256"],"Shared realization changed before fitting")
        with np.load(target,allow_pickle=False) as values:
            obs.append(values[window+"__active_GP"])
            truth.append(values[window+"__b"])
            traces.append(float(values[window+"__H"]))
        theta.append(row["theta"])
    theta=np.array(theta)
    fits=[i for i,x in enumerate(plan["centers"]) if x["role"]=="fit"]
    valid=[i for i,x in enumerate(plan["centers"]) if x["role"]=="validation"]
    return (theta,features(theta,boxes),obs,np.stack(truth),np.array(traces),
            axis,union,overlap,gram,np.asarray(fits),np.asarray(valid),plan)


def schedule(seed,train,rows,dim,nfit):
    schedule=VPSchedule(train["vp"]["beta_start"],train["vp"]["beta_end"])
    batch_rng,noise_rng=rng(seed,2),rng(seed,3)
    batches,times,alphas,sigmas,noises=[],[],[],[],[]
    for step in range(train["updates"]):
        batch=batch_rng.integers(rows,size=train["batch_size"],dtype=np.int64)
        require(batch.max()//train["draws_per_center"]<nfit,"Unexpected held-out training index")
        time=noise_rng.uniform(train["vp"]["t_min"],1.,len(batch))
        coeff=[schedule.coefficients(t) for t in time]
        noises.append(noise_rng.standard_normal((len(batch),dim)))
        batches.append(batch)
        times.append(time)
        alphas.append([x.alpha for x in coeff])
        sigmas.append(np.sqrt([x.noise_variance for x in coeff]))
    return tuple(np.asarray(x) for x in (batches,times,alphas,sigmas,noises))


def grouped_losses(head,q,p,center,truth,H,gram,overlap,cap,lam,alpha,sigma,eps,dim):
    delta,lp=evaluate_distribution(head(q[center]),overlap.shape[:2],cap)
    a=(2*lam*torch.exp(lp)[...,None]*delta**4).flatten(1)
    b=truth[center].flatten(1)
    h=H[center]
    tensor=(((a@gram)*a-2*a*b).sum(dim=1)/torch.clamp((b*b).sum(dim=1),min=1e-12)).mean()
    trace=((a.sum(dim=1)-h).square()/torch.clamp(h.square(),min=1e-12)).mean()
    axis=torch.einsum("nd,grd->ngr",p,overlap)
    lr,_=grouped_axis_torch(axis,delta,lp,lam)
    noise=alpha[:,None]*p+sigma[:,None]*eps
    noisy_axis=torch.einsum("nd,grd->ngr",noise,overlap)
    _,state_active=grouped_axis_torch(noisy_axis,delta,lp,lam,alpha)
    state=torch.einsum("ngr,grd->nd",state_active,overlap)
    dsm=(eps+sigma[:,None]*(state-noise)).square().mean()
    return torch.stack((tensor,trace,-lr.mean()/dim,dsm))


def linear_loss(head,q,p,center,overlap,dim):
    logvar=.5*torch.tanh(head(q[center]))
    lr,_=linear_ratio(p@overlap[0].T,logvar)
    return -.05*lr.mean()/dim+.2*torch.expm1(logvar).square().mean()


def gradient_vector(loss,head,*,retain=True):
    values=torch.autograd.grad(loss,tuple(head.parameters()),retain_graph=retain)
    return torch.cat([x.flatten() for x in values]).detach().numpy()


def loss_diagnostics(losses,head,weights):
    base=gradient_vector(weights[:3]@losses[:3],head)
    dsm=gradient_vector(losses[3],head)
    norms=[float(np.linalg.norm(v)) for v in (base,dsm)]
    denom=np.prod(norms)
    cosine=float(np.dot(base,dsm)/denom) if denom>0 else None
    return {"base_gradient_norm":norms[0],"dsm_gradient_norm":norms[1],"base_vs_dsm_gradient_cosine":cosine}


def fit(method,seed,cfg,fields,shared,initial):
    begin=perf_counter()
    q,fit_p,b,H,gram,overlap,center_index = fields
    train=cfg["training"]
    options=train["optimizer"]
    model=Head(initial)
    start=model.arrays()
    optimizer=torch.optim.Adam(model.parameters(),lr=options["lr"],betas=tuple(options["betas"]),
                               eps=options["eps"],foreach=False)
    ema={k:v.detach().clone() for k,v in model.named_parameters()}
    rank,dimension=overlap.shape[1:]
    batch_idx,times,alphas,sigmas,noises=shared
    weights=torch_value([train["loss"][label] for label in LOSS_LABELS])
    if method=="E_group":
        weights[2:]=0.
    if method=="B_noDSM":
        weights[3]=0.
    lam=cfg["models"]["lambda"]
    cap=np.nextafter(float(cfg["models"]["delta_cap"]),0.)
    rows=[]
    diagnostic={}
    for step,index in enumerate(batch_idx):
        batch=fit_p[index]
        ids=center_index[index]
        alpha,sigma,eps=(torch_value(a[step]) for a in (alphas,sigmas,noises))
        optimizer.zero_grad(set_to_none=True)
        if method=="L":
            losses=linear_loss(model,q,batch,ids,overlap,dimension).reshape(1)
            loss=losses[0]
        else:
            losses=grouped_losses(model,q,batch,ids,b,H,gram,overlap,cap,lam,alpha,sigma,eps,dimension)
            loss=weights@losses
            if step in (0,len(batch_idx)-1):
                diagnostic[str(step+1)]=loss_diagnostics(losses,model,weights)
        require(torch.isfinite(loss),"Nonfinite frozen training loss")
        loss.backward()
        grad=np.sqrt(sum(float((p.grad**2).sum()) for p in model.parameters()))
        optimizer.step()
        with torch.no_grad():
            for key,field in model.named_parameters():
                ema[key].lerp_(field,1-options["ema_decay"])
        rows.append([float(loss.detach()),float(grad),*losses.detach().tolist()])
    out={k:v.numpy().copy() for k,v in ema.items()}
    difference=np.sqrt(sum(np.linalg.norm(v-start[k])**2 for k,v in out.items()))
    traces=np.array(rows)
    return out,traces,{
        "initial_state_sha256":hash_arrays(*start.values()),"ema_state_sha256":hash_arrays(*out.values()),
        "shared_batch_sha256":hash_arrays(batch_idx),"shared_vp_sha256":hash_arrays(times,alphas,sigmas,noises),
        "effective_parameter_update_norm":float(difference),"parameters":sum(x.size for x in start.values()),
        "cost":{"wall_seconds":perf_counter()-begin,"updates":len(batch_idx),
                "batch_size":batch_idx.shape[1],"matched_optimizer_examples":int(batch_idx.size),
                "effective_unique_fit_rows":len(np.unique(batch_idx))},
        "loss_coefficients":dict(zip(LOSS_LABELS,weights.tolist(),strict=True)) if method!="L" else {"clean_nll":.05,"variance_penalty":.2},
        "gradient_diagnostics":diagnostic,
    }


def metrics(method,summary,state,cfg,b,H,obs,overlap,gram):
    if method=="D":
        delta_H=0.
        tensor_model=0.
        tensor_overlap=0.
        ratios=np.zeros(obs.shape[:2])
        correction_score=np.zeros(obs.shape)
        covariance_error=0.
        mean_error=0.
    elif method=="L":
        with torch.no_grad():
            log_variance=.5*torch.tanh(torch_value(summary))
            x=torch_value(obs)@overlap[0].T
            lr,score=linear_ratio(x,log_variance)
        ratios=lr.numpy()
        correction_score=(score@overlap[0]).numpy()
        covariance_error=float(torch.linalg.vector_norm(torch.expm1(log_variance)))
        mean_error=0.
        delta_H,tensor_model,tensor_overlap=0.,0.,0.
    else:
        with torch.no_grad():
            d,logw=evaluate_distribution(torch_value(summary)[None],overlap.shape[:2],
                                        np.nextafter(float(cfg["models"]["delta_cap"]),0.))
            axis_ys=torch.einsum("lnd,grd->lngr",torch_value(obs),overlap)
            lr,c=grouped_axis_torch(axis_ys.flatten(0,1),d,logw,cfg["models"]["lambda"])
            ratios=lr.numpy().reshape(obs.shape[:2])
            correction_score=(torch.einsum("ngr,grd->nd",c,overlap).numpy().reshape(obs.shape))
        d,prob=d.numpy()[0],np.exp(logw.numpy()[0])
        a=2*cfg["models"]["lambda"]*prob[:,None]*d**4
        delta_H=float(a.sum())
        tensor_model=float(a.ravel()@gram@a.ravel())
        tensor_overlap=float(np.sum(a*b))
        variance=(1-d**2)+d**2
        covariance_error=float(np.max(np.abs(variance-1.)))
        mean_error=float(np.max(np.abs(.5*d+.5*(-d))))
    diff=tensor_model-2*tensor_overlap
    require(np.isfinite(ratios).all() and np.isfinite(correction_score).all(),"Candidate returned nonfinite densities")
    return {
        "H_model":delta_H,"H_target":float(H),"H_relative_abs_error":float(abs(delta_H-H)/H),
        "tensor_model_frobenius_squared":tensor_model,"tensor_model_target_contraction":tensor_overlap,
        "tensor_squared_error_diff_vs_D":diff,
        "tensor_squared_error_diff_normalized_by_registered_axis_target":diff/max(float(np.sum(b*b)),1e-12),
        "G_nll_diff_nat_per_dimension":float(-ratios[0].mean()/int(state["axis_shape"][-1])),
        "P_nll_diff_nat_per_dimension":float(-ratios[1].mean()/int(state["axis_shape"][-1])),
        "log_ratio_nat":ratios.tolist(),"mean_score_correction_norms_by_law":np.linalg.norm(correction_score,axis=-1).mean(axis=1).tolist(),
        "identity_covariance_of_group_component_max_abs":covariance_error,
        "identity_mean_of_group_component_max_abs":mean_error,
    }


def experiment(protocol,panel,out):
    begin=perf_counter()
    cfg=read(protocol)
    train=cfg["training"]
    model_cfg=cfg["models"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=False)
    results={}
    witness={}
    for window in cfg["windows"]:
        key=window["id"]
        theta,q,obs,b,H,axis,union,overlap,gram,fit_ix,va,plan=prep(panel,cfg,key)
        require(plan["protocol_sha256"]==digest(protocol) and plan["frame_sha256"]==digest(panel/"frames.npz") and plan["passed"],"Frozen data panel mismatch")
        require(len(fit_ix)==len(va)==5 and cfg["centers"][0]["role"]=="basis_anchor","Shared cohort changed")
        witness.update({key+"__active_GP":np.stack(obs[1:]),key+"__b":b,key+"__H":H})
        witness.update(theta=theta,fit_ids=fit_ix,val_ids=va)
        fit_p=np.concatenate([obs[i][1] for i in fit_ix],axis=0)
        center_index=np.repeat(fit_ix,train["draws_per_center"])
        fields=(*[torch_value(x) for x in (q,fit_p,b,H,gram,overlap)],center_index)
        shape=axis.shape[:2]
        count=int(np.prod(shape))+shape[0]
        init_lo,init_hi=model_cfg["initial_delta_clip"]
        proposed=np.clip((b[fit_ix].mean(axis=0)/(2*model_cfg["lambda"]))**.25,init_lo,init_hi)
        p=(proposed.ravel()/np.nextafter(model_cfg["delta_cap"],0.))**4
        bias=np.r_[np.zeros(shape[0]),np.log(p)-np.log1p(-p)]
        baseline={"axis_shape":np.array(axis.shape)}
        record={
            "dimension":axis.shape[-1],"active_dimensions":len(union),"fit_centers":fit_ix.tolist(),
            "validation_centers":va.tolist(),"basis_anchor":0,
            "analytical_full_domain_tensor_delta":"||K_B||_F^2 - 2<K_B,K_P>; exact Gram and all-source contractions, independent of unknown ||K_P||_F.",
            "control_D":{plan["centers"][i]["id"]:metrics("D",None,baseline,cfg,b[i],H[i],obs[i],fields[5],gram) for i in va},
            "runs":{},
        }
        traces={}
        for seed in train["seeds"]:
            init=initial_head(seed,model_cfg["head_hidden_width"],count,bias)
            vp=schedule(seed,train,len(fit_p),len(union),len(fit_ix))
            slots={}
            for arm in ARMS[1:]:
                source=initial_head(seed,model_cfg["head_hidden_width"],shape[1],np.zeros(shape[1])) if arm=="L" else init
                learned,diag,row=fit(arm,seed,cfg,fields,vp,source)
                state={**learned,"axis_shape":np.array(axis.shape),"bounds":np.asarray(cfg["prior_bounds"]),"lam":np.array(model_cfg["lambda"]),
                       "delta_cap":np.array(model_cfg["delta_cap"]),"method":np.array(arm),"seed":np.array(seed),
                       "frame_sha256":np.array(plan["frame_sha256"]),"window":np.array(key)}
                model_path=out/f"model-{key}-{arm}-{seed}.npz"
                np.savez_compressed(model_path,**state)
                logged_head=Head(learned)
                with torch.no_grad():
                    learned_logits=logged_head(fields[0]).detach().numpy()
                scores={}
                for i in va:
                    name=plan["centers"][i]["id"]
                    scores[name]=metrics(arm,learned_logits[i],state,cfg,b[i],H[i],obs[i],fields[5],gram)
                delta=[x["tensor_squared_error_diff_vs_D"] for x in scores.values()]
                slots[arm]={**row,"model_file":model_path.name,"model_sha256":digest(model_path),
                            "validation":scores,"mean_validation_tensor_diff_vs_D":float(np.mean(delta))}
                traces[f"{seed}__{arm}__training_trace"]=diag
                print(f"{key} seed {seed} {arm}: exact mean tensor delta={np.mean(delta):.7g}, cost {row['cost']['wall_seconds']:.2f}s",flush=True)
            matched=[slots[arm] for arm in ("E_group","B","B_noDSM")]
            require(all(len({x[field] for x in matched})==1 for field in
                        ("initial_state_sha256","shared_batch_sha256","shared_vp_sha256")),
                        "The E/B/noDSM arms do not share frozen inputs")
            require(all(x["cost"]["updates"]==train["updates"] for x in slots.values()),
                    "Optimizer update budget mismatch")
            dB=np.array([x["log_ratio_nat"] for x in slots["B"]["validation"].values()])
            dN=np.array([x["log_ratio_nat"] for x in slots["B_noDSM"]["validation"].values()])
            record["runs"][str(seed)]={
                "arms":slots,"B_minus_noDSM_fixed_GP_logratio_rms":float(np.sqrt(np.mean((dB-dN)**2))),
                "shared_budget_passed":True,
            }
        trace_file=out/f"training-{key}.npz"
        np.savez_compressed(trace_file,**traces)
        record["trace_file"]=trace_file.name
        record["trace_sha256"]=digest(trace_file)
        record["trace_columns"]=["weighted_total","gradient_norm",*LOSS_LABELS]
        record["linear_trace_columns"]=["weighted_total","gradient_norm","linear_objective"]
        results[key]=record
    np.savez_compressed(out/"training-witness.npz",**witness)
    (out/"training-receipt.json").write_text(json.dumps({
        "protocol_sha256":digest(protocol),"panel_receipt_sha256":digest(panel/"panel-receipt.json"),
        "frame_file_sha256":digest(panel/"frames.npz"),"runner_sha256":digest(Path(__file__)),
        "windows":results,"updates":train["updates"],"seeds":train["seeds"],
        "compact_training_witness_sha256":digest(out/"training-witness.npz"),
        "split_contract":"Frames from historical anchor; optimize five fit centers only; report separate independent validation center and phase streams.",
        "dsm_contract":"Projected union-whitened t-VP score uses exact analytic grouped density, active-subspace dimension normalization. Omitted orthogonal term is constant across arms.",
        "selection_opportunities":0,"held_out_physical_confirmation_opened":False,"legacy_sampling":cfg["legacy_sampling"],
        "wall_seconds":perf_counter()-begin,
    },indent=2,allow_nan=False)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    experiment(args.protocol,args.panel,args.out)


if __name__=="__main__":
    main()
