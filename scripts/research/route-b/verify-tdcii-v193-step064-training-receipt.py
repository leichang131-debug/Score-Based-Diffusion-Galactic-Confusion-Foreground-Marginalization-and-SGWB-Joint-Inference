#!/usr/bin/env python3
"""Replay grouped training-arm checkpoints and held-out full-tensor contrasts in NumPy."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp


PROTOCOL = Path("configs/research/route-b/v193-step064/protocol.json")
ARMS = ("L","E_group","B","B_noDSM")
GROUPED = ARMS[1:]
LOSS = ("tensor","double_trace","clean_nll","dsm")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def array(path):
    with np.load(path,allow_pickle=False) as src:
        return dict(src)


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def gate(values,goal,tol=1e-10):
    np.testing.assert_allclose(values,goal,atol=tol,rtol=tol)


def hash_arrays(values):
    h=sha256()
    for field in values:
        value=np.ascontiguousarray(field)
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def reconstruct_initial(seed,width,arm,b_fit,cap,lam,init_clip):
    groups,rank = b_fit.shape[-2:]
    generator = np.random.default_rng(np.random.SeedSequence([seed,1]))
    hidden_in = generator.normal(0.,.05,(10,width))
    hidden_bias = generator.normal(0.,.01,width)
    if arm=="L":
        length = rank
        output_bias=np.zeros(rank)
    else:
        length=groups+groups*rank
        preliminary = np.clip((b_fit.mean(axis=0)/(2*lam))**.25,*init_clip)
        p=(preliminary.flatten()/cap)**4
        output_bias=np.r_[np.zeros(groups),np.log(p)-np.log1p(-p)]
    hidden_out=generator.normal(0.,.01,(width,length))
    return hidden_in,hidden_bias,hidden_out,output_bias


def parse_head(state,theta,groups,rank,scaled):
    raw_box=state["bounds"]
    q=2*(theta-raw_box[:,0])/np.ptp(raw_box,axis=1)-1
    logits=np.tanh(q@state["hidden_in"]+state["hidden_bias"])@state["hidden_out"]+state["output_bias"]
    if scaled=="L":
        return .5*np.tanh(logits),None
    cap=np.nextafter(float(state["delta_cap"]),0.)
    raw=logits[:groups]
    weights=np.exp(raw-logsumexp(raw))
    delta=cap*expit(logits[groups:]).reshape(groups,rank)**.25
    return delta,weights


def positive_density(obs,axes,delta,weights,lam):
    v=1-delta*delta
    x=np.einsum("lnd,grd->lngr",obs,axes)
    pos=-.5*((x-delta)**2/v + np.log(v))-np.log(2.)
    neg=-.5*((x+delta)**2/v + np.log(v))-np.log(2.)
    alt=(np.logaddexp(pos,neg)+x*x*.5).sum(axis=-1)+np.log(weights)
    q=np.logaddexp(np.log1p(-lam),np.log(lam)+logsumexp(alt,axis=-1))
    return q


def replay_case(state,theta,obs,axis,overlap,b,H,arm,cfg):
    groups,rank,_=axis.shape
    delta,pi=parse_head(state,theta,groups,rank,arm)
    if arm=="L":
        x=obs@overlap[0].T
        ratios=.5*(x*x*(1.-np.exp(-delta))-delta).sum(axis=-1)
        return 0.,0.,0.,ratios
    lam=float(state["lam"])
    require(lam==cfg["models"]["lambda"] and float(state["delta_cap"])==cfg["models"]["delta_cap"]
            and np.all(delta>0) and np.all(delta<cfg["models"]["delta_cap"]) and abs(pi.sum()-1)<1e-14,
            "Invalid normalized group parameter")
    a=(2.*lam*pi[:,None]*delta**4).ravel()
    directions=axis.reshape(len(a),-1)
    tensor_norm = float(np.sum((directions@directions.T)**4*np.outer(a,a)))
    # b contains each full physical K_P contraction in one model direction. These
    # contractions traverse every source and therefore need no d^4 materialization.
    target_overlap = float(np.dot(a,b.ravel()))
    ratios = positive_density(obs,overlap,delta,pi,lam)
    return a.sum(),tensor_norm,target_overlap,ratios


def audit(protocol,panel,training):
    cfg=read(protocol)
    plan=read(panel/"panel-receipt.json")
    orig=read(training/"training-receipt.json")
    framepath=panel/"frames.npz"
    witnesspath=training/"training-witness.npz"
    require(digest(protocol)==plan["protocol_sha256"]==orig["protocol_sha256"]
            and digest(panel/"panel-receipt.json")==orig["panel_receipt_sha256"]
            and digest(framepath)==plan["frame_sha256"]==orig["frame_file_sha256"]
            and digest(witnesspath)==orig["compact_training_witness_sha256"],
            "Numerical training archive changed")
    require(plan["passed"] and orig["selection_opportunities"]==0 and not orig["held_out_physical_confirmation_opened"]
            and orig["legacy_sampling"]==cfg["legacy_sampling"],"Training scope or tuning changed")
    theta=np.asarray([x["theta"] for x in cfg["centers"]])
    fitted=np.array([i for i,r in enumerate(cfg["centers"]) if r["role"]=="fit"])
    validation=np.array([i for i,r in enumerate(cfg["centers"]) if r["role"]=="validation"])
    require(len(fitted)==5 and len(validation)==5 and np.array_equal(np.intersect1d(fitted,validation),[]),
            "Frozen independent fit/validation split changed")
    observed = array(witnesspath)
    require(np.array_equal(observed["theta"],theta) and np.array_equal(observed["fit_ids"],fitted)
            and np.array_equal(observed["val_ids"],validation),"Held-out data witness moved")
    frames = array(framepath)
    outputs={}
    maxima = {"tensor_statistic_abs":0., "fixed_GP_logratio_abs_nat":0., "loss_trace_abs":0.}
    pressure = np.array([cfg["centers"][i]["stratum"]!="interior-in-band" for i in validation])
    require(np.count_nonzero(pressure)==4,"Changed registered pressure-center denominator")
    for window in cfg["windows"]:
        label=window["id"]
        report=orig["windows"][label]
        axis,union,overlap=(frames[label+"__"+k] for k in ("axis","union","overlap"))
        groups,rank,dimension=axis.shape
        require((groups,rank,dimension)==(cfg["models"]["groups"],window["rank"],window["dimension"]),
                "Wrong registered window/rank")
        gate(axis@axis.transpose(0,2,1),np.broadcast_to(np.eye(rank),(groups,rank,rank)))
        gate(union@union.T,np.eye(len(union)))
        gate(overlap@union,axis)
        H=observed[label+"__H"]
        contractions=observed[label+"__b"]
        for h,b,registered in zip(H,contractions,plan["centers"],strict=True):
            gate(h,registered["windows"][label]["H"])
            require(np.min(b)>=0 and np.max(b)<=h+1e-10,"Unphysical positive contractions")
        obs=observed[label+"__active_GP"]
        report_path=training/report["trace_file"]
        require(digest(report_path)==report["trace_sha256"],"Optimizer trace changed")
        traces=array(report_path)
        outputs[label]={}
        for seed in cfg["training"]["seeds"]:
            records=report["runs"][str(seed)]
            companions=records["arms"]
            require(set(companions)==set(ARMS) and records["shared_budget_passed"],"Incomplete paired training arms")
            for tag in ("initial_state_sha256","shared_batch_sha256","shared_vp_sha256"):
                require(len({companions[x][tag] for x in GROUPED})==1,f"Unpaired ablation {tag}")
            recs={}
            saved_logratio={}
            for arm in ARMS:
                record=companions[arm]
                file=training/record["model_file"]
                require(digest(file)==record["model_sha256"],"Changed EMA")
                state=array(file)
                require(state["frame_sha256"].item()==digest(framepath) and state["method"].item()==arm and
                        int(state["seed"])==seed,"Checkpoint group metadata changed")
                parameters=[state[k] for k in ("hidden_in","hidden_bias","hidden_out","output_bias")]
                require(hash_arrays(parameters)==record["ema_state_sha256"],"Checkpoint does not match EMA")
                initial=reconstruct_initial(seed,cfg["models"]["head_hidden_width"],arm,contractions[fitted],
                    np.nextafter(cfg["models"]["delta_cap"],0.),cfg["models"]["lambda"],
                    cfg["models"]["initial_delta_clip"])
                require(hash_arrays(initial)==record["initial_state_sha256"],"Registered start does not replay")
                cost=record["cost"]
                updates=cfg["training"]["updates"]
                require(cost["updates"]==updates and cost["batch_size"]==cfg["training"]["batch_size"]
                        and cost["matched_optimizer_examples"]==updates*cost["batch_size"],
                        "Ablation budget changed")
                trace=traces[f"{seed}__{arm}__training_trace"]
                expected=cfg["training"]["loss"].copy()
                if arm=="E_group":
                    expected["clean_nll"]=expected["dsm"]=0.
                if arm=="B_noDSM":
                    expected["dsm"]=0.
                if arm in GROUPED:
                    require(expected==record["loss_coefficients"] and trace.shape==(updates,6),
                            "Loss coefficients differ")
                    objective=trace[:,2:]@np.asarray([expected[k] for k in LOSS])
                    gate(trace[:,0],objective)
                    maxima["loss_trace_abs"] = max(maxima["loss_trace_abs"],float(np.max(np.abs(trace[:,0]-objective))))
                else:
                    require(trace.shape==(updates,3),"Linear control updated different budget")
                    gate(trace[:,0],trace[:,2])
                require(np.isfinite(trace).all() and np.min(trace[:,1])>=0.,"Invalid training gradients")
                gate(record["effective_parameter_update_norm"],
                     np.sqrt(sum(np.linalg.norm(x-y)**2 for x,y in zip(parameters,initial,strict=True))))
                deltas=[]
                recorded_finite={}
                for i in validation:
                    center=cfg["centers"][i]["id"]
                    wanted=record["validation"][center]
                    model_h,model_norm,overlap_p,ratio=replay_case(
                        state,theta[i],obs[i-1],axis,overlap,contractions[i],H[i],arm,cfg)
                    delta=model_norm-2.*overlap_p
                    recovered=(model_h,model_norm,overlap_p,delta)
                    reported=(wanted["H_model"],wanted["tensor_model_frobenius_squared"],
                              wanted["tensor_model_target_contraction"],wanted["tensor_squared_error_diff_vs_D"])
                    gate(recovered,reported)
                    maxima["tensor_statistic_abs"]=max(maxima["tensor_statistic_abs"],
                                                       float(np.max(np.abs(np.subtract(recovered,reported)))))
                    gate(ratio,wanted["log_ratio_nat"])
                    maxima["fixed_GP_logratio_abs_nat"]=max(maxima["fixed_GP_logratio_abs_nat"],
                                                            float(np.max(np.abs(ratio-wanted["log_ratio_nat"]))))
                    gate(np.mean(-ratio,axis=1)/dimension,
                         (wanted["G_nll_diff_nat_per_dimension"],wanted["P_nll_diff_nat_per_dimension"]))
                    deltas.append(delta)
                    recorded_finite[center]=ratio
                gate(record["mean_validation_tensor_diff_vs_D"],np.mean(deltas))
                saved_logratio[arm]=list(recorded_finite.values())
                recs[arm]={"unordered_fourth_tensor_delta_by_validation_center":deltas,
                            "mean_tensor_delta_vs_D":float(np.mean(deltas)),
                            "full_fourth_tensor_delta_by_validation_center":dict(zip(
                                [cfg["centers"][i]["id"] for i in validation],deltas,strict=True)),
                            "row_improvements_strict":int(np.count_nonzero(np.asarray(deltas)<0.)),
                            "pressure_four_mean_tensor_delta_vs_D":float(np.mean(np.asarray(deltas)[pressure])),
                            "all_five_improved":bool(np.max(deltas)<0.)}
            different=np.asarray(saved_logratio["B"])-np.asarray(saved_logratio["B_noDSM"])
            rms=float(np.sqrt(np.mean(different**2)))
            gate(rms,records["B_minus_noDSM_fixed_GP_logratio_rms"])
            outputs[label][str(seed)]={"arms":recs,"B_minus_noDSM_fixed_GP_logratio_rms":rms}
    b_means=[row["arms"]["B"]["mean_tensor_delta_vs_D"] for seeds in outputs.values() for row in seeds.values()]
    pressure_means={
        str(seed):float(np.mean([table[str(seed)]["arms"]["B"]["pressure_four_mean_tensor_delta_vs_D"]
                                 for table in outputs.values()]))
        for seed in cfg["training"]["seeds"]
    }
    all_windows_vs_d = max(b_means)<0.
    return {"passed":True,"protocol_sha256":digest(protocol),"verifier_sha256":digest(Path(__file__)),
            "maximum_abs_replay_differences":maxima,
            "B_window_seed_mean_scientific_failures":int(np.count_nonzero(np.asarray(b_means)>=0)),
            "B_pressure_aggregate_means_by_seed":pressure_means,
            "B_pressure_aggregate_improves_vs_D_both_seeds":max(pressure_means.values())<0,
            "pressure_aggregate_definition":"Equal means across the three windows and four non-interior validation strata per seed.",
            "training_receipt_sha256":digest(training/"training-receipt.json"),
            "window_count":len(outputs),"validation_count":len(validation),
            "B_improves_mean_exact_tensor_delta_at_all_windows_for_both_seeds":bool(all_windows_vs_d),
            "training_comparison":outputs}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--training",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opts=parser.parse_args()
    result=audit(opts.protocol,opts.panel,opts.training)
    with opts.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
