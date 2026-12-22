"""Audit the selected dictionary on fresh physical observations and paired fits."""

from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np
import torch

from tdcii_budget_data import R, archive, library, read, require, save, sha
from tdcii_budget_model import fixed_whitening
from tdcii_dictionary_fit import evaluate, geometry, moment_fields
from tdcii_dictionary_numerics import verify_density
from tdcii_dictionary_training import chart, fit_all, mixture_predictions, prepare_mixture, training_config
from tdcii_domain_design import stencil
from tdcii_explicit_density import ExplicitDensity
from tdcii_step028_power import screening_plan

BASE = ("D", "E", "E1_diagnostic")
TRAINED = ("L", "B", "B_noDSM")
DIM = 60
FOURTH = ("diagonal", "mixed", "projection", "tensor")
RISKS = ("ACC–AST", "P NLL/60", "G NLL/60")


def load_states(root, domain, methods, seeds):
    return {(method, j): archive(root/"weights"/f"{domain}-{method}-{seed}.npz")
            for method in methods for j,seed in enumerate(seeds)}


def projected_excess(K, k4, tensor, p, scale):
    truth = p["physical_K"]
    d = np.arange(DIM)
    i,j = np.triu_indices(DIM,1)
    loss = (K-truth)**2-truth**2
    cols = np.where(p["partition"][:,None]==3,np.arange(64,88),np.arange(40,64))
    exact = np.take_along_axis(p["physical_k4"],cols,axis=1)
    predicted = np.take_along_axis(k4,cols,axis=1)
    return np.column_stack((loss[:,d,d].mean(axis=1)/scale["diag"]**2,
                            loss[:,i,j].mean(axis=1)/scale["mixed"]**2,
                            ((predicted-exact)**2-exact**2).mean(axis=1)/scale["projection"]**2,
                            tensor/scale["tensor"]**2))


def physical_predictions(root,cfg,p):
    names = tuple(cfg["post_screen"]["methods"])
    seeds = cfg["streams"]["initialization"]
    states = load_states(root,"physical",TRAINED,seeds)
    anchor = archive(root/"weights/physical-anchor.npz")
    opt = training_config(cfg,"physical")
    scale = read(root/"fit-scales.json")["screening"]
    q = chart(cfg,p["theta"])
    dq = 2*p["directions"]/np.ptp(cfg["design"]["bounds"],axis=1)
    white = p["white_directions"]
    count,reps = p["valid"].shape
    axes = [geometry(p["raw_basis"],c,p["basis"],dc)
            for c,dc in zip(p["covariance"],p["covariance_tangent"],strict=True)]
    shapes = dict(loglike=(count,reps),score=(count,reps,13),k4=(count,len(white)),k6=(count,len(white)),
                  tails=(count,8,3),strength=(count,p["raw_basis"].shape[0]),delta=(count,),
                  fourth_excess=(count,4),tensor_excess=(count,),axis_error=(count,),amplitude_gap=(count,))
    result = {key:np.zeros((len(names),2,*rest)) for key,rest in shapes.items()}
    held = p["partition"]==2
    for k,method in enumerate(names):
        print(f"Assessing fixed observations and moments for {method}.",flush=True)
        for j in range(2):
            pair = (k,j)
            if method in BASE:
                ref = BASE.index(method)
                for out,field in (("loglike","log"),("score","score"),("tails","tails"),("delta","delta")):
                    result[out][pair] = p[f"reference_{field}"][:,ref]
                if ref:
                    for field in ("k4","k6","tensor_excess"):
                        result[field][pair] = p[f"explicit_{field}"][:,ref-1]
                    result["fourth_excess"][pair] = projected_excess(
                        p["explicit_K"][:,ref-1],result["k4"][pair],result["tensor_excess"][pair],p,scale)
                continue
            if method=="physics_anchor" and j==1:
                for data in result.values():
                    data[pair] = data[k,0]
                continue
            state = states.get((method,j))
            K = np.empty_like(p["physical_K"])
            for row,(u,du) in enumerate(axes):
                mask = p["valid"][row]
                y = p["obs"][row,mask]
                z,dz = fixed_whitening(y,p["covariance"][row],p["covariance_tangent"][row],p["basis"])
                np.testing.assert_allclose(z,p["z"][row,mask],atol=cfg["numeric"]["replay_abs"],rtol=0)
                log,score,_,a = evaluate(state,anchor,opt,z,u,np.broadcast_to(q[row],(len(z),10)),dz,du,dq)
                result["loglike"][k,j,row,mask] = p["reference_log"][row,0,mask]+log
                result["score"][k,j,row,mask] = p["reference_score"][row,0,mask]+score
                fields = moment_fields(state,anchor,opt,u,q[row:row+1],white,
                                       include_tails=bool(held[row]),tail_directions=white[p["tail_roles"]])
                K[row] = fields["K"]
                for moment in ("k4","k6"):
                    result[moment][pair][row] = fields[moment]
                if held[row]:
                    result["tails"][pair][row] = fields["tails"]
                strength = fields["a"]
                np.testing.assert_allclose(strength,a[0],rtol=1e-12,atol=1e-13)
                result["strength"][pair][row] = strength
                result["delta"][pair][row] = fields["delta"]
                gram,b,oracle = p["oracle_gram"][row],p["physical_b"][row],p["oracle"][row]
                tension = strength @ (gram@strength-2*b)
                result["tensor_excess"][pair][row] = tension
                result["amplitude_gap"][pair][row] = tension-oracle @ (gram@oracle-2*b)
                result["axis_error"][pair][row] = np.max(abs(np.linalg.norm(u,axis=1)-1))
            result["fourth_excess"][pair] = projected_excess(K,result["k4"][pair],result["tensor_excess"][pair],p,scale)
    require(all(np.isfinite(v).all() for v in result.values()),"Nonfinite candidate or control output")
    np.savez_compressed(root/"predictions.npz",model_names=names,seeds=seeds,**result)
    return names,result


def summarize(root,cfg,p,m,names,out,mix):
    hold,wide = p["partition"]==2,p["partition"]==3
    valid = p["valid"][:,::2]
    D,B = names.index("D"),names.index("B")
    error = out["score"]-p["teacher"]
    excess = (error-error[D,0])*(error+error[D,0])
    nll = (out["loglike"][D,0]-out["loglike"])/DIM
    risk = np.stack((excess[...,1::2,1],nll[...,1::2],nll[...,::2]),axis=-1)
    center = (risk*valid[None,None,:,:,None]).sum(axis=-2)/valid.sum(-1)[None,None,:,None]
    layers = [hold & (p["layer"]==i) for i in range(len(cfg["design"]["layers"]))]
    notes={}
    for k,method in enumerate(names):
        notes[method]={}
        for j,seed in enumerate(cfg["streams"]["initialization"]):
            notes[method][str(seed)] = dict(
                holdout_fourth_by_layer=[out["fourth_excess"][k,j,lay].mean(0).tolist() for lay in layers],
                holdout_risk_by_layer=[center[k,j,lay].mean(0).tolist() for lay in layers],
                broad_fourth_mean=out["fourth_excess"][k,j,wide].mean(0).tolist(),
                broad_fourth_positive_count=(out["fourth_excess"][k,j,wide]>0).sum(0).tolist(),
                broad_risk_mean=center[k,j,wide].mean(0).tolist(),
                heldout_sixth_rmse=float(np.sqrt(np.mean((out["k6"][k,j,hold,40:64]-p["physical_k6"][hold,40:64])**2))),
                heldout_tail_mae=np.abs(out["tails"][k,j,hold]-p["tail_truth"][hold]).mean(axis=(0,1)).tolist(),
                amplitude_gap_mean_by_split=[float(out["amplitude_gap"][k,j,p["partition"]==a].mean()) for a in range(4)],
                delta_max=float(out["delta"][k,j].max()))
    contrasts={}
    for ref in names:
        if ref!="B":
            a=names.index(ref)
            contrasts[ref]=dict(fourth_b_minus_reference=(out["fourth_excess"][B][:,wide]-out["fourth_excess"][a][:,wide]).mean(1).tolist(),
                                risk_b_minus_reference=(center[B][:,wide]-center[a][:,wide]).mean(1).tolist())
    mask = m["split"]==2
    known = m["exact_pair"][mask]
    mi = list(archive(root/"mixture-predictions.npz")["model_names"]).index("B")
    inputs = (out["fourth_excess"][B][:,wide].transpose(1,0,2),risk[B][:,wide].transpose(1,2,0,3),
              ((mix[mi][:,mask]-known)**2).mean(axis=(-1,-2)).transpose(1,2,0),
              (known**2).mean(axis=(-1,-2)))
    post=cfg["post_screen"]
    require(inputs[0].shape==(post["physical_power_centers"],2,4)
            and inputs[1].shape==(post["physical_power_centers"],post["physical_power_pairs"],2,3),
            "Registered physical power denominators")
    np.savez_compressed(root/"power-inputs.npz",**dict(zip(("fourth","physical","mixture","zero"),inputs,strict=True)))
    save(root/"summary.json",dict(methods=notes,contrasts=contrasts,fourth_fields=FOURTH,risk_fields=RISKS,
         tail_fields=["abs_q95","abs_q99","Pr_abs_gt_3"],layer_order=[x["name"] for x in cfg["design"]["layers"]],
         heldout_rows=int(hold.sum()),broad_rows=int(wide.sum())))
    return inputs


def full(kernel,raw,basis,y,theta,directions,bounds,method,opt,state,anchor,bank,scale):
    cov,amp,dc,da = kernel.evaluate(theta,directions)
    reference = ExplicitDensity(cov,dc,bank,amp,da,scale,opt["lambda_value"],opt["delta_cap"])
    density,g = reference.evaluate(y)
    if method in BASE:
        return density,g
    q=np.broadcast_to(2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1,(len(y),10))
    u,du=geometry(raw,cov,basis,dc)
    if directions is None:
        z=np.linalg.solve(np.linalg.cholesky(cov),y.T).T@basis
        return density+evaluate(state,anchor,opt,z,u,q)[0],None
    z,dz=fixed_whitening(y,cov,dc,basis)
    ratio,h,*_=evaluate(state,anchor,opt,z,u,q,dz,du,2*directions/np.ptp(bounds,axis=1))
    return density+ratio,g+h


def measured_checks(root,cfg,p,names,out):
    plan = cfg["cost"]
    seeds = cfg["streams"]["initialization"]
    opt = training_config(cfg,"physical")
    anchor = archive(root/"weights/physical-anchor.npz")
    states = load_states(root,"physical",TRAINED,seeds)
    raw,basis = p["raw_basis"],p["basis"]
    old = archive(R/"v191-step027/panel.npz")
    scale = np.log(p["scale"]).sum()
    bounds = np.asarray(cfg["design"]["bounds"])
    directions = p["directions"]
    start = perf_counter()
    library_cfg=dict(observation=cfg["observations"])
    _,_,_,kernel,actual_basis,_,banks,_,_=library(library_cfg,p["scale"],old["anchor_selection"])
    require(np.array_equal(actual_basis,basis),"Frozen white chart")
    precompute = perf_counter()-start
    cases = np.flatnonzero(p["partition"]==1)
    require(len(cases)==plan["call_centers"],"Registered 24 timing pairs including prior faces")
    costs = np.zeros((len(names),2,len(cases),2,plan["repetitions"]))
    errs,repeat = [np.zeros((len(names),2,len(cases),2)) for _ in range(2)]
    stable = np.zeros((len(names),2,len(cases)))
    nodes = {}

    class FixedNode:
        def evaluate(self,point,dirs):
            key=point.tobytes()
            if key not in nodes:
                nodes[key]=kernel.evaluate(point,dirs)
            return nodes[key]

    fixed = FixedNode()
    derivative_probed = np.zeros((len(names),len(cases)),dtype=bool)
    for k,method in enumerate(names):
        print(f"Timing end-to-end calls for {method}.",flush=True)
        for j in range(2):
            if method in (*BASE,"physics_anchor") and j==1:
                for rows in (costs,errs,stable,repeat):
                    rows[k,1]=rows[k,0]
                continue
            state = states.get((method,j))
            bank = banks[BASE.index(method)] if method in BASE else banks[0]
            for place,i in enumerate(cases):
                theta,y=p["theta"][i],p["obs"][i,1:2]
                for mode in (0,1):
                    dirs=directions if mode else None
                    args=(raw,basis,y,theta,dirs,bounds,method,opt,state,anchor,bank,scale)
                    value,score=full(kernel,*args)
                    for rep in range(plan["repetitions"]):
                        now=perf_counter()
                        full(kernel,*args)
                        costs[k,j,place,mode,rep]=1000*(perf_counter()-now)
                    if mode:
                        repeat[k,j,place]=abs(value[0]-out["loglike"][k,j,i,1]),np.max(abs(score[0]-out["score"][k,j,i,1]))
                if method=="E" and place not in (0,6,12,23):
                    continue
                derivative_probed[k,place]=True
                estimates=[]
                for h in cfg["numeric"]["fd_steps"]:
                    values=[]
                    for v in directions:
                        offsets,coeff,kind=stencil(theta,v,h,bounds)
                        require(kind!="unavailable","No prior-safe fixed-observation stencil")
                        ll=np.array([full(fixed,raw,basis,y,theta+(h*off)*v,None,bounds,method,
                                         opt,state,anchor,bank,scale)[0][0] for off in offsets])
                        values.append(coeff @ (ll-ll[0]))
                    estimates.append(values)
                arr=np.asarray(estimates)
                errs[k,j,place]=np.max(abs(arr-out["score"][k,j,i,1]),axis=1)
                stable[k,j,place]=np.max(abs(arr[0]-arr[1]))
    np.savez_compressed(root/"timings.npz",model_names=names,seeds=seeds,cases=cases,milliseconds=costs,
                        replay=repeat,fd_error=errs,fd_step_difference=stable,fd_measured=derivative_probed)
    arms={}
    cost_ok=numeric_ok=True
    num=cfg["numeric"]
    for k,method in enumerate(names):
        arms[method]={}
        for j,seed in enumerate(seeds):
            p95=np.quantile(costs[k,j],.95,axis=(0,2))
            rev=repeat[k,j].max(axis=0)
            fd=errs[k,j].max()
            delta=float(out["delta"][k,j].max())
            stability=stable[k,j].max()
            numeric_ok &= bool(max(fd,stability)<=num["parameter_score_fd_abs"] and rev.max()<=num["replay_abs"])
            if method in TRAINED:
                cost_ok &= bool(max(p95)<=plan["p95_learned_full_ms"])
            if method in ("physics_anchor","B","B_noDSM"):
                numeric_ok &= bool(delta<num["cap"] and out["axis_error"][k,j].max()<=num["normalized_moment_abs"])
            arms[method][str(seed)]=dict(p95_ms=p95.tolist(),replay_max=rev.tolist(),cap_max=delta,
                fixed_y_fd_centers=int(derivative_probed[k].sum()),max_score_fd_error=float(fd),
                max_score_fd_two_step_difference=float(stability))
    result=dict(passed_cost=cost_ok,passed_numerics=numeric_ok,per_arm=arms,
                score_columns=["raw density","raw density and 13 fixed-y scores"],
                source_precompute_seconds=precompute,runtime_seconds=perf_counter()-start)
    save(root/"cost-and-fixed-y.json",result)
    return result


def retest(root,cfg):
    from tdcii_dictionary_attribution import amplitude_attribution
    from tdcii_dictionary_inputs import generate_physical

    start=perf_counter()
    current,screen=[read(root/k) for k in ("decision.json","screen.json")]
    require(current["phase"]=="awaiting_calibration" and current["dictionary_selected"] is not None,
            "Fresh calibration requires a passing registered dictionary")
    require(sha(root/"screen.json")==current["screen_sha256"],"Stage I record changed")
    require(sha(root/"screen-data.npz")==screen["screen_panel_sha256"],"Stage I data changed")
    indep=read(root/"independent-screen.json")
    require(indep["passed"] and indep["selected_rank"]==current["dictionary_selected"],
            "Stage I independent replay")
    require(not any((root/name).exists() for name in ("predictions.npz","power.json")),"Only one fresh assessment")
    in_process=set()
    if not (root/"physical.npz").exists():
        generate_physical(root,cfg)
        in_process.add("physical")
    if not (root/"mixture.npz").exists():
        prepare_mixture(root,cfg)
        in_process.add("mixture")
    p,m=archive(root/"physical.npz"),archive(root/"mixture.npz")
    source=read(root/"physical-receipt.json")
    mix_receipt=read(root/"mixture-receipt.json")
    require(source["panel_sha256"]==sha(root/"physical.npz")
            and mix_receipt["panel_sha256"]==sha(root/"mixture.npz"),"Data evidence is content-bound")
    require(np.all(p["reference_valid"]), "Complete E and E1 must cover every registered comparison center")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not (root/"training.json").exists():
        fit_all(root,cfg,p,m)
        in_process.add("training")
    training=read(root/"training.json")
    replay=read(root/"training-replay.json")
    require(replay["bitwise_state_and_loss"] and replay["physical_sha256"]==source["panel_sha256"]
            and replay["mixture_sha256"]==mix_receipt["panel_sha256"],"Completed independent EMA replay")
    for domain,methods in training.items():
        for method,seeds in methods.items():
            for seed,r in seeds.items():
                require(r["weights_sha256"]==sha(root/"weights"/f"{domain}-{method}-{seed}.npz")
                        and r["updates"]==cfg["post_screen"]["steps"],"Frozen terminal weights")
    if not (root/"amplitude-attribution.json").exists():
        amplitude_attribution(root,cfg)
    names,out=physical_predictions(root,cfg,p)
    mix,_=mixture_predictions(root,cfg,m)
    inputs=summarize(root,cfg,p,m,names,out,mix)
    print("Calculating joint power on independent development flows.",flush=True)
    policy=cfg["post_screen"]["power"]
    forecast=screening_plan(*inputs,policy)
    save(root/"power.json",forecast)
    mix_ok=max(forecast["development_mixture"]["seed_rmse_nat"])<=forecast["development_mixture"]["applicable_rmse_ceiling_nat"]
    checked=measured_checks(root,cfg,p,names,out)
    mixture_density=verify_density(root,cfg,p,m)
    elapsed=perf_counter()-start
    parts=dict(dictionary=screen["seconds"]["total"],assessment_and_in_process=elapsed)
    for name,receipt in (("physical",source),("mixture",mix_receipt),("training",replay)):
        if name not in in_process:
            seconds = receipt.get("elapsed_seconds",receipt.get("seconds"))
            parts[name] = float(seconds["total"] if isinstance(seconds,dict) else seconds)
    wall=sum(parts.values())
    local_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**30 if sys.platform=="darwin" else 2**20)
    trained_rss=max(row["peak_rss_gib"] for domain in training.values()
                    for arm in domain.values() for row in arm.values())
    rss=max(local_rss,screen["peak_rss_gib"],source["peak_rss_gib"],trained_rss)
    plan=cfg["cost"]
    cost_ok=checked["passed_cost"] and rss<=plan["peak_rss_gib"] and wall<=plan["pipeline_wall_seconds"]
    cost_ok &= all(row["wall_seconds"]<=plan["arm_wall_seconds"]
                   for domain in training.values() for method in domain.values() for row in method.values())
    gates=dict(numerical=checked["passed_numerics"] and mixture_density["passed"],cost=bool(cost_ok),known_mixture_both_seeds=bool(mix_ok),
               credible_power=bool(forecast["pass"]))
    percentile=None
    if all(gates.values()):
        from tdcii_dictionary_percentile import validate_percentile
        percentile_start = perf_counter()
        named=dict(zip(("fourth","physical","mixture","zero"),inputs,strict=True))
        percentile=validate_percentile(named,forecast["sample_lock"],policy,
                                       seconds_budget=max(0.,plan["pipeline_wall_seconds"]-wall-10.))
        save(root/"percentile-validation.json",percentile)
        parts["percentile_validation"] = perf_counter()-percentile_start
        wall = sum(parts.values())
        gates["cost"] &= bool(wall<=plan["pipeline_wall_seconds"])
    gates["exact_percentile_calibration"] = bool(percentile["passed"]) if percentile is not None else None
    eligible=all(gates.values())
    code=Path(__file__).parent
    files=sorted(x for x in root.rglob("*") if x.is_file() and x.name!="decision.json")
    result=dict(current,phase="complete",physical_calibration_executed=True,dual_seed_retest_executed=True,
        gates=gates,eligible_for_step029=eligible,candidate_family="B" if eligible else None,
        screening_sample_lock=forecast["sample_lock"] if eligible else None,
        exact_percentile_status="executed" if percentile is not None else "awaiting_nomination",
        archives_sha256={str(x.relative_to(root)):sha(x) for x in files},
        code_sha256={name:sha(code/name) for name in ("tdcii_dictionary_retest.py","tdcii_dictionary_fit.py",
                     "tdcii_dictionary_inputs.py","tdcii_dictionary_training.py","tdcii_dictionary_numerics.py",
                     "tdcii_dictionary_percentile.py","tdcii_dictionary_attribution.py")},
        aggregate_wall_seconds=wall,wall_components_seconds=parts,peak_rss_gib=rss,platform=platform.platform(),
        numpy=np.__version__,torch=torch.__version__,python=sys.version.split()[0],cuda_used=False)
    save(root/"decision.json",result)
    print(f"02.9 admission {eligible}; {gates}",flush=True)
