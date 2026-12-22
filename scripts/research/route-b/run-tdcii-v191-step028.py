#!/usr/bin/env python3
"""Execute the frozen matched-budget 02.8 development trial and its power pilot."""

import argparse
import os
from pathlib import Path
import platform
import resource
import runpy
import sys
from time import perf_counter

import numpy as np
from scipy.special import ndtr, ndtri
import torch

from tdcii_axis_diagnostics import rank_eight_tails
from tdcii_budget_data import (
    CONFIG, PARENT, S, archive, generate, library, read, registration, require, save, sha,
)
from tdcii_budget_fit import fit, fit_scales
from tdcii_budget_model import (
    full_tensor_excess, moments, numpy_displacement, numpy_evaluate, numpy_gaussian, numpy_ratio,
    fixed_whitening,
)
from tdcii_step028_power import screening_plan

DIM = 60
LAWS = ("physical", "mixture")


def feature_chart(theta,bounds):
    bounds=np.asarray(bounds)
    return 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1


def centers_for_training(p,bounds):
    centers=np.flatnonzero(p["split"]==0)
    i,j=np.where((p["split"]==0)[:,None]&p["valid"]&(np.arange(p["valid"].shape[1])%2==1))
    dq=2*p["directions"][:3]/np.ptp(bounds,axis=1)
    return dict(features=feature_chart(p["theta"][i],bounds), feature_tangents=dq,
                z=p["z"][i,j],z_tangent=p["dz"][i,j,:3],
                score_residual_target=p["teacher"][i,j,:3]-p["reference_score"][i,0,j,:3],
                physical_K=p["physical_K"][i],physical_k4=p["physical_k4"][i,-16:],
                physical_own_k4=p["physical_k4"][i,68:76],
                center=i), p["tensor_norm_sq"][centers]


def mixture_for_training(p, training_dirs):
    i = np.flatnonzero(p["split"]==0)
    repeat=p["z"].shape[1]
    j=np.repeat(i,repeat)
    k=-2*p["mean"][j]**4
    K=np.zeros((len(j),DIM,DIM))
    K[:,0,0]=k
    own=K.diagonal(axis1=1,axis2=2)[:,:8].copy()
    return dict(features=p["q"][j],feature_tangents=p["q_tangent"][:3],
                z=p["z"][i].reshape(-1,DIM),z_tangent=np.zeros((len(j),3,DIM)),
                score_residual_target=p["score"][i,:,:3].reshape(-1,3),
                physical_K=K,physical_k4=k[:,None]*training_dirs[:,0]**4,physical_own_k4=own,
                center=j), 4*p["mean"][i]**8


def train(root,cfg):
    p,m=(archive(root/f"{k}.npz") for k in LAWS)
    start=perf_counter()
    directions=p["training_directions"]
    train_model, tensors=centers_for_training(p,cfg["bounds"])
    train_mix, tensor_mix=mixture_for_training(m,directions)
    rules=cfg["experiments"]["scale"]
    datasets=(train_model,train_mix)
    axes=(p["axes"],np.eye(DIM)[:,:8])
    config=cfg["training"]
    result={}
    measures={domain:fit_scales(data,rules["parameter_floor"],rules["physical_moment_floor"],norms)
              for domain,data,norms in zip(LAWS,datasets,(tensors,tensor_mix),strict=True)}
    measures["screening"]={k:measures["physical"][k] for k in ("diag","mixed","projection","tensor")}
    save(root/"fit-scales.json",measures)
    (root/"weights").mkdir(exist_ok=False)
    for i,domain in enumerate(LAWS):
        start_domain=perf_counter()
        d=cfg["experiments"][domain]
        setup={**config, **config["schedule"],"delta_cap":d["delta_cap"],"lambda_value":d["lambda_value"],
               "initial_delta":d["initial_delta"], "batch_key":cfg["streams"]["batches"][i],
               "noise_key":cfg["streams"]["perturbations"][i]}
        result[domain]={}
        for method in config["methods"]:
            result[domain][method]={}
            for seed in cfg["streams"]["initialization"]:
                model, receipt=fit(setup,method,seed,datasets[i],axes[i],directions,config["loss"],measures[domain])
                dest=root/"weights"/f"{domain}-{method}-{seed}.npz"
                np.savez_compressed(dest,**model.state_arrays())
                receipt["weights_sha256"]=sha(dest)
                result[domain][method][str(seed)]=receipt
                print(f"{domain} {method} {seed} trained in {receipt['wall_seconds']:.3f}s",flush=True)
        samples=[r for method in result[domain].values() for r in method.values()]
        require(all(len({r[k] for r in samples})==1 for k in ("batch_sha256","perturbations_sha256")),
                "Paired optimizer and noise draws")
        require(all(result[domain]["B"][str(seed)]["initial_sha256"]==
                    result[domain]["B_noDSM"][str(seed)]["initial_sha256"]
                    for seed in cfg["streams"]["initialization"]), "Paired nonlinear initialization")
        print(f"{domain} six matched fit arms took {perf_counter()-start_domain:.2f}s",flush=True)
    save(root/"training.json",result)
    return dict(total_seconds=perf_counter()-start, data_resolved_before_fitting=True, selected_checkpoint_update=600)


def learned(p, q, dq, axes, state, cfg):
    mask=p["valid"]
    i,j=np.nonzero(mask)
    ratio,gradient=numpy_evaluate(p["z"][i,j],q[i],axes,state,cfg["lambda_value"],cfg["delta_cap"],
                                 p["dz"][i,j],np.broadcast_to(dq,(len(i),*dq.shape)))
    loglike=np.zeros(mask.shape)
    score=np.zeros_like(p["teacher"])
    loglike[i,j]=p["reference_log"][i,0,j]+ratio
    score[i,j]=p["reference_score"][i,0,j]+gradient
    return loglike,score


def normalized_fourth(K,k4,tensor,p,scales):
    """The held projection family switches to the independently predeclared power directions."""
    truth=p["physical_K"]
    i,j=np.triu_indices(DIM,1)
    diag=np.arange(DIM)
    delta_K=(K-truth)**2-truth**2
    cols=np.where(p["split"][:,None]==3, np.arange(100,124), np.arange(76,100))
    truth_p=np.take_along_axis(p["physical_k4"],cols,axis=1)
    predicted=np.take_along_axis(k4,cols,axis=1)
    a=((predicted-truth_p)**2-truth_p**2).mean(axis=1)/scales["projection"]**2
    return np.column_stack((delta_K[:,diag,diag].mean(axis=1)/scales["diag"]**2,
                            delta_K[:,i,j].mean(axis=1)/scales["mixed"]**2,
                            a,tensor/scales["tensor"]**2))


def gaussian_tail(variance, axes, directions):
    var=1+(directions@axes)**2@(variance-1)
    return np.column_stack((np.sqrt(var[:,None])*ndtri([.975,.995]),2*ndtr(-3/np.sqrt(var))))


def evaluation(root,cfg):
    p,m=(archive(root/f"{k}.npz") for k in LAWS)
    scales=read(root/"fit-scales.json")["screening"]
    methods=cfg["models"]
    seeds=cfg["streams"]["initialization"]
    shape=(len(methods),len(seeds),len(p["theta"]))
    n,nr=p["valid"].shape
    white=p["white_directions"]
    shape_fields=dict(loglike=(nr,),score=(nr,13),k4=(len(white),),k6=(len(white),),
                      tails=(8,3),delta=(8,),variance=(8,),fourth_excess=(4,),tensor_excess=())
    result={k:np.zeros(shape+extra) for k,extra in shape_fields.items()}
    result["variance"].fill(1.)
    hold=p["split"]==2
    spectral=cfg["experiments"]["physical"]
    mix_cfg=cfg["experiments"]["mixture"]
    q=feature_chart(p["theta"],cfg["bounds"])
    dq=2*p["directions"]/np.ptp(cfg["bounds"],axis=1)
    axes=p["axes"]
    tail_axes=white[p["tail_roles"]]
    mix=np.zeros((len(methods),len(seeds),*m["exact_pair"].shape))
    mix_valid=np.isin(methods,["D","L","B","B_noDSM"])
    explicit=archive(root/"explicit.npz")
    for k,method in enumerate(methods):
        for j,seed in enumerate(seeds):
            dest=(k,j)
            if method in ("D","E","E1_diagnostic"):
                index=("D","E","E1_diagnostic").index(method)
                result["loglike"][dest]=p["reference_log"][:,index]
                result["score"][dest]=p["reference_score"][:,index]
                result["tails"][dest]=p["reference_tails"][:,index]
                if method!="D":
                    target=index-1
                    for field in ("k4","k6","tensor_excess"):
                        result[field][dest]=explicit[field][:,target]
                    result["fourth_excess"][dest]=normalized_fourth(
                        explicit["K"][:,target],result["k4"][dest],result["tensor_excess"][dest],p,scales)
                continue
            state=archive(root/"weights"/f"physical-{method}-{seed}.npz")
            result["loglike"][dest],result["score"][dest]=learned(p,q,dq,axes,state,spectral)
            if method=="L":
                variance,_=numpy_gaussian(q,state)
                result["variance"][dest]=variance
                result["tails"][dest][hold]=[gaussian_tail(v,axes,tail_axes) for v in variance[hold]]
            else:
                delta,_=numpy_displacement(q,state,spectral["delta_cap"])
                result["delta"][dest]=delta
                K,k4,k6=moments(delta,axes,white,spectral["lambda_value"])
                result["k4"][dest]=k4
                result["k6"][dest]=k6
                tensor=full_tensor_excess(delta,p["physical_k4"][:,spectral["axes_indices"]],spectral["lambda_value"])
                result["tensor_excess"][dest]=tensor
                result["fourth_excess"][dest]=normalized_fourth(K,k4,tensor,p,scales)
                result["tails"][dest][hold]=[
                    rank_eight_tails(axes,2*spectral["lambda_value"]*a**4,tail_axes,
                                     spectral["lambda_value"],1e-10) for a in delta[hold]
                ]
            state=archive(root/"weights"/f"mixture-{method}-{seed}.npz")
            mz=m["z"]
            c,r,_=mz.shape
            synthetic_axes=np.eye(DIM)[:,:8]
            v0,_=numpy_evaluate(mz.reshape(-1,DIM),np.repeat(m["q"],r,axis=0),
                                synthetic_axes,state,mix_cfg["lambda_value"],mix_cfg["delta_cap"])
            for direction in range(m["pair_q"].shape[1]):
                for offset in range(m["pair_q"].shape[2]):
                    v,_=numpy_evaluate(mz.reshape(-1,DIM),np.repeat(m["pair_q"][:,direction,offset],r,axis=0),
                                       synthetic_axes,state,mix_cfg["lambda_value"],mix_cfg["delta_cap"])
                    mix[k,j,:,:,direction,offset]=(v-v0).reshape(c,r)
    require(all(np.isfinite(v).all() for v in result.values()),"Nonfinite 02.8 predictions")
    np.savez_compressed(root/"predictions.npz", **result, model_names=methods, seeds=seeds,
                        mixture_pair=mix, mixture_valid=mix_valid)
    return p,m,result,mix


def risk_rows(p,result,methods):
    """Per-realization estimates shared by the model comparisons and power planning."""
    comparison=result["score"]-p["teacher"]
    j=methods.index("D")
    d=comparison[j,0]
    loss=(comparison-d)*(comparison+d)
    relative_nll=(result["loglike"][j,0]-result["loglike"])/DIM
    return np.stack((loss[...,1::2,1],relative_nll[...,1::2],relative_nll[...,0::2]),axis=-1)


def cost_inputs(root):
    names=["physical.npz", "fit-scales.json", *(str(p.relative_to(root))
           for p in sorted((root/"weights").glob("physical-*.npz")))]
    return {name:sha(root/name) for name in names}


def cost_study(root,cfg,p):
    start=perf_counter()
    ref=archive(PARENT/"panel.npz")
    _,_,_,kernel,basis,_,banks,_,_=library(cfg,p["scale"],ref["anchor_selection"])
    source_seconds=perf_counter()-start
    run27=runpy.run_path(str(S/"run-tdcii-v191-step027.py"))
    explicit_cls=run27["ExplicitDensity"]
    methods=cfg["models"]; seeds=cfg["streams"]["initialization"]
    scope=np.flatnonzero(p["split"]==2)
    cases=scope[np.linspace(0,len(scope)-1,cfg["cost"]["call_centers"],dtype=int)]
    repeats=cfg["cost"]["repetitions"]
    dq=2*p["directions"]/np.ptp(cfg["bounds"],axis=1)
    params=cfg["experiments"]["physical"]
    conversion=np.log(p["scale"]).sum()
    receipts={}
    cost=np.zeros((len(methods),len(seeds),len(cases),2,repeats))
    for k,method in enumerate(methods):
        for j,seed in enumerate(seeds):
            if j and method in ("D","E","E1_diagnostic"):
                cost[k,j]=cost[k,0]
                continue
            state=archive(root/"weights"/f"physical-{method}-{seed}.npz") if method in cfg["training"]["methods"] else None
            for ix,i in enumerate(cases):
                theta,y=p["theta"][i],p["obs"][i,1:2]
                q=feature_chart(theta,cfg["bounds"])[None]
                index={"D":0,"E":1,"E1_diagnostic":2}.get(method,0)
                for is_score in (0,1):
                    def full():
                        ev=kernel.evaluate(theta,p["directions"] if is_score else None)
                        cov,amp,dc,da=ev
                        engine=explicit_cls(cov,dc,banks[index],amp,da,conversion,
                                            params["lambda_value"],params["delta_cap"])
                        density, deriv=engine.evaluate(y)
                        if state is not None:
                            if is_score:
                                z,dz=fixed_whitening(y,cov,dc,basis)
                                ll,dd=numpy_evaluate(z,q,p["axes"],state,params["lambda_value"],
                                                     params["delta_cap"],dz,dq[None])
                                deriv=deriv+dd
                            else:
                                z=np.linalg.solve(np.linalg.cholesky(cov),y.T).T@basis
                                ll,_=numpy_evaluate(z,q,p["axes"],state,params["lambda_value"],params["delta_cap"])
                            density=density+ll
                        return density, deriv
                    full()
                    for rep in range(repeats):
                        t=perf_counter()
                        density, deriv=full()
                        cost[k,j,ix,is_score,rep]=(perf_counter()-t)*1000
                        require(np.isfinite(density),"Timed likelihood")
                        if is_score:
                            require(np.isfinite(deriv),"Timed fixed-y score")
    for k,method in enumerate(methods):
        receipts[method]={str(seed):dict(
            density_median_ms=float(np.median(cost[k,j,:,0])),
            density_p95_ms=float(np.quantile(cost[k,j,:,0],.95)),
            score_median_ms=float(np.median(cost[k,j,:,1])),
            score_p95_ms=float(np.quantile(cost[k,j,:,1],.95)))
            for j,seed in enumerate(seeds)}
    np.savez_compressed(root/"timings.npz", milliseconds=cost,cases=cases,model_names=methods,seeds=seeds)
    return dict(timing_input_sha256=cost_inputs(root),source_bank_precompute_seconds=source_seconds,
                timing_wall_seconds=perf_counter()-start,
                repetitions=repeats,full_calls_per_arm_density=len(cases)*repeats,
                columns=["density","density_and_score"], per_method=receipts)


def paired_development_summary(p,m,out,mix,cfg,tensor_scale):
    names=cfg["models"]
    valid=p["valid"]
    risk=risk_rows(p,out,names)
    replica=valid[:,::2]
    past=p["split"]==2
    power=p["split"]==3
    sums=replica.sum(axis=1)
    mean=(risk*replica[None,None,:,:,None]).sum(axis=-2)/sums[None,None,:,None]
    heldout_design=read(Path("configs/research/route-b/tdcii-v191-step027.json"))["design"]["layers"]
    parts={}
    for k,method in enumerate(names):
        parts[method]={}
        for j,seed in enumerate(cfg["streams"]["initialization"]):
            row=dict(
                broad_power_risk_means=mean[k,j,power].mean(axis=0).tolist(),
                holdout_risk_design_weighted=np.sum([
                    heldout_design[i]["weight"]*mean[k,j,past & (p["layer"]==i)].mean(axis=0)
                    for i in range(len(heldout_design))],axis=0).tolist(),
                broad_fourth_excess_mean=out["fourth_excess"][k,j,power].mean(axis=0).tolist(),
                broad_fourth_excess_max=out["fourth_excess"][k,j,power].max(axis=0).tolist(),
                holdout_tensor_excess_mean=float(out["tensor_excess"][k,j,past].mean()),
                holdout_k6_rmse=float(np.sqrt(np.mean((out["k6"][k,j,past,76:100]-
                                                      p["physical_k6"][past,76:100])**2))),
                holdout_tail_mae=np.abs(out["tails"][k,j,past]-p["tail_truth"][past]).mean(axis=(0,1)).tolist(),
            )
            if method in {"D","L","B","B_noDSM"}:
                d=m["split"]==2
                pair=(mix[k,j,d]-m["exact_pair"][d])**2
                row["mixture_pair_rmse"]=float(np.sqrt(pair.mean()))
                row["mixture_near_far_rmse"]=np.sqrt(pair[:,:,:,[1,2]].mean()).item(),np.sqrt(pair[:,:,:,[0,3]].mean()).item()
            parts[method][str(seed)]=row
    contrast={}
    b=names.index("B")
    for name in ("D","L","E","B_noDSM"):
        k=names.index(name)
        q=out["fourth_excess"][b]-out["fourth_excess"][k]
        t=mean[b]-mean[k]
        contrast[name]={"fourth_excess_b_minus_control_broad":q[:,power].mean(axis=1).tolist(),
                        "risk_b_minus_control_broad":t[:,power].mean(axis=1).tolist(),
                        "risk_b_minus_control_stress":t[:,past].mean(axis=1).tolist()}
    # Complete tensor projection certificate for the frozen orthonormal rank-eight axes.
    # An oracle can set each strength to -κ4_P(u), so Δ_T = ||a-b||²-||b||².
    true_strength=-p["physical_k4"][power][:,cfg["experiments"]["physical"]["axes_indices"]]
    lambda_value=cfg["experiments"]["physical"]["lambda_value"]
    strength=2*lambda_value*out["delta"][b][:,power]**4
    oracle=-(true_strength**2).sum(axis=1)/tensor_scale**2
    amplitude_gap=((strength-true_strength)**2).sum(axis=-1)/tensor_scale**2
    np.testing.assert_allclose(oracle+amplitude_gap,out["fourth_excess"][b][:,power,3],atol=1e-12,rtol=0)
    certificate=dict(
        oracle_delta_T_mean=float(oracle.mean()),
        oracle_explained_physical_tensor_fraction=float(
            np.sum(true_strength**2)/np.sum(p["tensor_norm_sq"][power])),
        overshoot_amplitude_counts=(strength>true_strength).sum(axis=(1,2)).tolist(),
        total_amplitude_coordinates=int(true_strength.size),
        fitted_minus_oracle_mean=amplitude_gap.mean(axis=1).tolist(),
        fitted_centers_worse_than_D=(out["fourth_excess"][b][:,power,3]>0).sum(axis=1).tolist(),
        source="Within the chosen orthonormal axes, unconstrained per-center oracle amplitude. This diagnostic does not choose a candidate."
    )
    g=m["split"]==2
    known_errors=(mix[b][:,g]-m["exact_pair"][g][None])**2
    zero=(m["exact_pair"][g]**2).mean(axis=(-1,-2))
    four=out["fourth_excess"][b][:,power].transpose(1,0,2)
    rr=risk[b][:,power].transpose(1,2,0,3)
    pair=known_errors.mean(axis=(-1,-2)).transpose(1,2,0)
    require(four.shape==(64,2,4) and rr.shape==(64,16,2,3),"Fixed power sample shapes")
    return dict(methods=parts, contrasts=contrast, tensor_projection_certificate=certificate,
                scope={"power_centers":int(power.sum()),"stress_and_interior_development_holdout":int(past.sum()),
                       "risk_order":["ACC-AST P risk","P excess NLL/60","G excess NLL/60"],
                       "fourth_order":["diag","mixed","projection","tensor"],
                       "fourth_audit_directions":"02.7 holdout 76:100; 02.8 power 100:124",
                       "tails":"02.7 holdout 48 x eight fixed roles"}), (four,rr,pair,zero)


def rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)


def evaluate_and_decide(root,cfg, reuse_cost=False):
    from tdcii_budget_numerics import verify_numerics
    from tdcii_step028_power import verify_power_contract

    start=perf_counter()
    p,m,out,mix=evaluation(root,cfg)
    tensor_scale=read(root/"fit-scales.json")["screening"]["tensor"]
    summary, inputs=paired_development_summary(p,m,out,mix,cfg,tensor_scale)
    save(root/"summary.json",summary)
    np.savez_compressed(root/"power-inputs.npz",fourth=inputs[0],physical=inputs[1],
                        mixture=inputs[2],zero=inputs[3])
    save(root/"power-checks.json",verify_power_contract(cfg["power"]))
    forecast=screening_plan(*inputs,cfg["power"])
    save(root/"power.json",forecast)
    print("Development power",forecast["plausibility"],flush=True)
    numeric=verify_numerics(root,cfg)
    save(root/"numerical.json",numeric)
    if reuse_cost:
        time=read(root/"cost.json")
        require(time["timing_input_sha256"]==cost_inputs(root),"Previously measured timing input changed")
    else:
        time=cost_study(root,cfg,p)
        save(root/"cost.json",time)
    training=read(root/"training.json")
    f=cfg["cost"]
    cost_ok=all(
        training[domain][method][str(seed)]["wall_seconds"] <= f["arm_wall_seconds"]
        for domain in LAWS for method in cfg["training"]["methods"] for seed in cfg["streams"]["initialization"]
    )
    for method in cfg["training"]["methods"]:
        cost_ok=cost_ok and all(v["density_p95_ms"]<=f["p95_learned_full_ms"]
                               and v["score_p95_ms"]<=f["p95_learned_full_ms"]
                                for v in time["per_method"][method].values())
    parts={
        "physical_inputs":read(root/"physical-receipt.json")["seconds"],
        "mixture_inputs":read(root/"mixture-receipt.json")["seconds"],
        "explicit_moments":read(root/"explicit-receipt.json")["seconds"],
        "fit_active":sum(row["wall_seconds"] for d in training.values() for model in d.values() for row in model.values()),
        "assessment":perf_counter()-start+(time["timing_wall_seconds"] if reuse_cost else 0.),
    }
    wall=sum(parts.values())
    rss=rss_gib()
    resource_ok=cost_ok and rss<=f["peak_rss_gib"] and wall<=f["pipeline_wall_seconds"]
    mixture=forecast["development_mixture"]
    mix_ok=all(v<=mixture["applicable_rmse_ceiling_nat"] for v in mixture["seed_rmse_nat"])
    accepted=bool(resource_ok and numeric["passed"] and mix_ok and forecast["pass"])
    weight_records={
        domain:{str(seed):training[domain]["B"][str(seed)]["weights_sha256"]
                for seed in cfg["streams"]["initialization"]} for domain in LAWS}
    commit=read(root/"registration.json")["protocol_commit"]
    save(root/"decision.json",dict(
        schema="tdcii-v191-02.8-development-decision-v1",protocol_commit=commit,
        protocol_sha256=sha(CONFIG),candidate_family="B" if accepted else None,
        evaluated_family="B",eligible_for_step029=accepted,
        screening_sample_lock=forecast["sample_lock"] if accepted else None,
        gates=dict(numerical=bool(numeric["passed"]),cost=bool(resource_ok),
                   known_mixture_both_seeds=bool(mix_ok),credible_power=bool(forecast["pass"])),
        archived_weight_sha256=weight_records,
        frozen_candidate_weight_sha256=weight_records if accepted else None,
        held_streams_opened=False, formal_step029_executed=False, formal_step03=False,
        E1_engineering_admission=False,
        scope="Two-day equal-arm 60-dimensional development. No posterior claims.",
        sampling=cfg["sampling"],
        total_wall_seconds=wall, measured_wall_components_seconds=parts,
        peak_rss_gib=rss,platform=platform.platform(),
        torch_version=torch.__version__,python_version=sys.version.split()[0],numpy_version=np.__version__,
        input_sha256={k:sha(root/k) for k in (
          "registration.json","physical.npz","mixture.npz","training.json","fit-scales.json",
          "explicit.npz","explicit-receipt.json","physical-receipt.json","mixture-receipt.json",
          "predictions.npz","power-inputs.npz","power-checks.json","power.json",
          "numerical.json","timings.npz","cost.json","summary.json")},
        code_sha256={name:sha(Path(__file__).parent/name) for name in (
            Path(__file__).name, "tdcii_budget_data.py","tdcii_budget_fit.py","tdcii_budget_model.py",
            "tdcii_budget_numerics.py","tdcii_budget_explicit.py","tdcii_step028_power.py")},
    ))
    print(f"02.9 admitted: {accepted}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("generate","train","assess"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--reuse-cost",action="store_true",
                        help="Reassemble assessment with bound, previously recorded timings")

    args=parser.parse_args()
    cfg,commit=registration()
    threads=cfg["training"]["thread_count"]
    require(all(os.environ.get(key)==str(threads) for key in (
        "OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")),"Frozen thread count")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
    torch.use_deterministic_algorithms(True)
    if args.stage=="generate":
        generate(args.out,cfg,commit)
    else:
        require(read(args.out/"registration.json")["protocol_commit"]==commit,"Pipeline registration")
        for domain in LAWS:
            receipt=read(args.out/f"{domain}-receipt.json")
            require(receipt["panel_sha256"]==sha(args.out/f"{domain}.npz"),f"{domain} input hash")
        if args.stage=="train":
            train(args.out,cfg)
        else:
            evaluate_and_decide(args.out,cfg,args.reuse_cost)


if __name__=="__main__":
    main()
