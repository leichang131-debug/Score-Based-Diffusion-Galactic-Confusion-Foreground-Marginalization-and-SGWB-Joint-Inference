"""Fixed-observation and VP checks for every fitted 02.8 learning arm."""

from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import torch
from scipy.special import logsumexp, roots_hermitenorm

from sgwb_diffusion.models.vp import VPSchedule
from tdcii_budget_model import (
    fixed_whitening, gaussian_ratio, numpy_displacement, numpy_evaluate, numpy_gaussian,
    numpy_ratio, torch_ratio,
)
from tdcii_domain_design import stencil
from tdcii_explicit_covariance import CovarianceKernel

S = Path("scripts/research/route-b")
R = Path("results/research/route-b")
DIM = 60


def archive(name):
    with np.load(name, allow_pickle=False) as f:
        return dict(f)


def _chart(theta, bounds):
    return 2*(theta-bounds[:,0])/np.ptp(bounds,axis=1)-1


def _physical_nodes(y, theta, kernel, basis, dirs, bounds, steps, scale_log):
    nodes = {}
    formulas = {}
    for i, direction in enumerate(dirs):
        for j,h in enumerate(steps):
            offsets,coefs,kind = stencil(theta,direction,h,bounds)
            if kind == "unavailable":
                raise ValueError("Registered physical direction has no prior-safe stencil")
            keys = []
            for offset in offsets:
                point = theta+(offset*h)*direction
                key = point.tobytes()
                keys.append(key)
                if key not in nodes:
                    cov,*_ = kernel.evaluate(point)
                    chol = np.linalg.cholesky(cov)
                    unrotated = np.linalg.solve(chol,y.T).T
                    logd = -.5*(np.sum(unrotated**2,axis=1)+DIM*np.log(2*np.pi))
                    logd -= np.log(np.diag(chol)).sum()+scale_log
                    nodes[key] = (unrotated@basis,np.broadcast_to(_chart(point,bounds),(len(y),10)),logd)
            formulas[i,j] = keys,coefs,kind
    return nodes,formulas


def _nodes_scores(nodes, formulas, axes, state, experiment, reference):
    log_values = {}
    for key,(z,q,logd) in nodes.items():
        shift,_ = numpy_evaluate(z,q,axes,state,experiment["lambda_value"],experiment["delta_cap"])
        log_values[key] = logd+shift
    discrepancy = [0.,0.]
    revisions = []
    kinds = {}
    for (i,j),(keys,weights,kind) in formulas.items():
        pressure = np.stack([log_values[k] for k in keys])
        derivative = weights@(pressure-pressure[:1])
        discrepancy[j] = max(discrepancy[j],float(np.max(np.abs(derivative-reference[:,i]))))
        revisions.append(derivative)
        kinds[kind] = kinds.get(kind,0)+1
    revisions = np.array(revisions)
    return discrepancy, float(np.max(np.abs(revisions[::2]-revisions[1::2]))), kinds


def _absolute_gaussian(z, scale_log=0.):
    return -.5*(np.sum(z*z,axis=1)+DIM*np.log(2*np.pi))-scale_log


def _synthetic_nodes(y, q, derivatives, steps):
    values,formulas = {},{}
    dense = _absolute_gaussian(y)
    for i,v in enumerate(derivatives):
        for j,h in enumerate(steps):
            keys = []
            for side in (-1,1):
                key = i,j,side
                values[key] = (y, np.broadcast_to(q+side*h*v,(len(y),10)), dense)
                keys.append(key)
            formulas[i,j] = keys, np.array([-.5,.5])/h, "central"
    return values,formulas


def _mixture_terms(axes, strength, gaussian, lam, alpha, projected):
    """Independently enumerate component log densities, for arbitrary batch rows."""
    if gaussian:
        means = np.zeros((1,axes.shape[1]))
        variance = 1+alpha**2*(strength-1)
        weights = np.ones(1)
    else:
        r = len(strength)
        signs = 2*((np.arange(2**r)[:,None]>>np.arange(r)) & 1)-1
        means = signs*(alpha*strength)
        variance = 1-(alpha*strength)**2
        weights = np.full(len(means),lam/len(means))
    if not gaussian and lam < 1.:
        means = np.vstack((np.zeros((1,means.shape[1])),means))
        rvar = np.vstack((np.ones((1,means.shape[1])),np.broadcast_to(variance,means[1:].shape)))
        weights = np.r_[1-lam,weights]
    else:
        rvar = np.broadcast_to(variance,means.shape)

    def density(t):
        raw = -.5*((t[:,None,:]-means)**2/rvar+np.log(2*np.pi*rvar)).sum(axis=2)
        return logsumexp(raw + np.log(weights),axis=1)

    residual = projected[:,None,:]-means
    scores = -residual/rvar
    normal_lp = -.5*(residual**2/rvar+np.log(2*np.pi*rvar)).sum(axis=2)+np.log(weights)
    truth = (np.exp(normal_lp - logsumexp(normal_lp,axis=1,keepdims=True))[:,:,None]*scores).sum(axis=1)
    return density, truth, weights, means, rvar


def _marginal_moments(g_nodes, g_weights, strength, gaussian, lam):
    if gaussian:
        density=np.exp(.5*(g_nodes[:,None]**2*(1-1/strength)-np.log(strength)))
        expectation=strength
    else:
        rvar = 1-strength**2
        log_axis = (
            -.5*np.log(rvar) - strength**2*(1+g_nodes[:,None]**2)/(2*rvar)
            + np.logaddexp(g_nodes[:,None]*strength/rvar,-g_nodes[:,None]*strength/rvar)
            - np.log(2.))
        density=(1-lam)+lam*np.exp(log_axis)
        expectation=np.ones(len(strength))
    weight=g_weights/np.sqrt(2*np.pi)
    values=np.stack([(weight*g_nodes**k)@density for k in (0,1,2)])
    return float(np.max(np.abs(values-np.stack((np.ones(len(strength)),np.zeros(len(strength)),expectation)))))


def _vp_checks(raw, axes, strength, gaussian, lam, schedule, quadrature):
    projected = raw@axes
    vp_data = dict(explicit_log=0.,explicit_score=0.,finite_difference=0.,torch_replay=0.,
                   marginal_moments=0.,terminal_log_gap=0.,terminal_score_gap=0.)
    # Deterministic axis-wise finite differences, centered in white x.
    perturb=2e-6
    for t in (0., .001, .18, .64, 1.):
        alpha = schedule.coefficients(t).alpha
        density, truth, weights, means, var = _mixture_terms(axes,strength,gaussian,lam,alpha,projected)
        ranked = 1+alpha**2*(strength-1) if gaussian else alpha*strength
        delta=np.broadcast_to(ranked,projected.shape).copy()
        calculate = gaussian_ratio if gaussian else lambda z,s: numpy_ratio(z,s,lam)
        log_ratio, score_correction,_ = calculate(projected,delta)
        torch_log, torch_score,_ = (
            gaussian_ratio(torch.as_tensor(projected),torch.as_tensor(delta)) if gaussian else
            torch_ratio(torch.as_tensor(projected),torch.as_tensor(delta),lam))
        explicit_log_error = np.max(np.abs(log_ratio-.5*(projected**2+np.log(2*np.pi)).sum(axis=1)-density(projected)))
        score=-projected+score_correction
        error = float(np.max(np.abs(score-truth)))
        fd=np.empty_like(score)
        for k in range(len(strength)):
            step=np.zeros(len(strength)); step[k]=perturb
            fd[:,k] = (density(projected+step)-density(projected-step))/(2*perturb)
        vp_data["explicit_log"] = max(vp_data["explicit_log"],float(explicit_log_error))
        vp_data["explicit_score"] = max(vp_data["explicit_score"],error)
        vp_data["finite_difference"] = max(vp_data["finite_difference"],float(np.max(np.abs(score-fd))))
        vp_data["torch_replay"] = max(vp_data["torch_replay"],float(np.max(np.abs(log_ratio-torch_log.numpy()))),
                                      float(np.max(np.abs(score_correction-torch_score.numpy()))))
        err = _marginal_moments(*quadrature,ranked,gaussian,lam)
        mean = weights@means
        expected = ranked if gaussian else np.ones(len(ranked))
        joint_covariance = (means.T*weights)@means-np.outer(mean,mean)+np.diag(weights@var)
        moment=max(err,abs(weights.sum()-1),np.max(np.abs(mean)),
                   np.max(np.abs(joint_covariance-np.diag(expected))))
        vp_data["marginal_moments"] = max(vp_data["marginal_moments"],float(moment))
        if t==1.:
            vp_data["terminal_log_gap"] = float(np.max(np.abs(log_ratio)))
            vp_data["terminal_score_gap"] = float(np.max(np.abs(score_correction)))
    return vp_data


def _point_ids(split, total):
    """Select even positions in each split, plus the physical prior-face sentinels."""
    partitions = np.unique(split)
    take = total//len(partitions)
    if total % len(partitions):
        raise ValueError("Numerical call scope should divide development partitions")
    result = []
    for level in partitions:
        positions=np.flatnonzero(split==level)
        if len(positions)<take:
            raise ValueError("Insufficient development directions")
        result.extend(positions[np.linspace(0,len(positions)-1,take,dtype=int)].tolist())
    return np.array(result)


def verify_numerics(root, cfg):
    """Verify clean endpoints, fixed-y derivatives and VP fields for all 12 fits.

    All data come from published 02.7 or frozen 02.8 development partitions.
    The terminal discrepancy is descriptive because the analytic Gaussian
    mixture remains slightly non-Gaussian at finite t=1 by construction.
    """
    start=perf_counter(); root=Path(root)
    p,m=(archive(root/f"{domain}.npz") for domain in ("physical","mixture"))
    bounds=np.asarray(cfg["bounds"])
    steps=cfg["numerical"]["fd_steps"]
    n=cfg["cost"]["call_centers"]
    physical_ids=_point_ids(p["split"],n)
    for face in (70,90,92):
        if face not in physical_ids:
            scope = np.flatnonzero(p["split"][physical_ids]==p["split"][face])
            for slot in scope:
                if physical_ids[slot] not in (70,90,92):
                    physical_ids[slot] = face
                    break
    mixture_ids=_point_ids(m["split"],n)
    basis=p["basis"]; scale=p["scale"]
    raw=archive(R/"p66-tdcii-lc57/kernel/kernel.npz")
    project=runpy.run_path(str(S/"audit-tdcii-p66-lc5.py"))["project_stationary"]
    kernel=CovarianceKernel(raw,project,scale)
    schedule=VPSchedule(cfg["training"]["schedule"]["beta_start"],
                        cfg["training"]["schedule"]["beta_end"])
    quadrature=roots_hermitenorm(320)
    report={"center_rows":{"physical":physical_ids.tolist(),"mixture":mixture_ids.tolist()},
            "steps":steps,"rows":{},"terminal_vp_time":1.}
    for domain, ids in (("physical",physical_ids),("mixture",mixture_ids)):
        experiment=cfg["experiments"][domain]
        axes=p["axes"] if domain=="physical" else np.eye(DIM)[:,:8]
        states={f"{method}/{seed}":archive(root/"weights"/f"{domain}-{method}-{seed}.npz")
                for method in cfg["training"]["methods"] for seed in cfg["streams"]["initialization"]}
        by_model={name:{"fixed_y_at_steps":[0.,0.],"fixed_y_step_difference":0.,
                        "density_replay":0.,"white_replay":0.,"dwhite_replay":0.,
                        "vp":{}} for name in states}
        kinds={}
        for index in ids:
            if domain=="physical":
                theta=p["theta"][index]
                y=p["obs"][index,:2]
                cov,_,tangent,_=kernel.evaluate(theta,p["directions"])
                z,dz=fixed_whitening(y,cov,tangent,basis)
                z_arch=p["z"][index,:2]
                dz_arch=p["dz"][index,:2]
                dense_score=p["reference_score"][index,0,:2]
                logd=p["reference_log"][index,0,:2]
                q=_chart(theta,bounds)
                directions=p["directions"]
                df=2*directions/np.ptp(bounds,axis=1)
                values,formulas=_physical_nodes(y,theta,kernel,basis,directions,bounds,steps,
                                                 np.log(scale).sum())
                chol=np.linalg.cholesky(cov)
                dense_replay=_absolute_gaussian(z,np.log(scale).sum()+np.log(np.diag(chol)).sum())
            else:
                z = m["z"][index,:2]
                q,df = m["q"][index],m["q_tangent"][:3]
                dz=np.zeros((len(z),len(df),DIM))
                z_arch,dz_arch=z,dz
                dense_score=np.zeros(dz.shape[:2])
                logd=m["dense"][index,:2]
                dense_replay=_absolute_gaussian(z)
                values,formulas=_synthetic_nodes(z,q,df,steps)
            feature=np.broadcast_to(q,(len(z),10))
            df=np.broadcast_to(df,(len(z),*df.shape))
            for _,_,tag in formulas.values():
                kinds[tag]=kinds.get(tag,0)+1
            for name,state in states.items():
                res=by_model[name]
                gaussian="variance_weight" in state
                cap,lam=experiment["delta_cap"],experiment["lambda_value"]
                correction, score=numpy_evaluate(z,feature,axes,state,lam,cap,dz,df)
                discrepancy,revision,_=_nodes_scores(
                    values,formulas,axes,state,experiment,score+dense_score)
                res["fixed_y_at_steps"]=np.maximum(res["fixed_y_at_steps"],discrepancy).tolist()
                res["fixed_y_step_difference"]=max(res["fixed_y_step_difference"],revision)
                old_value,_=numpy_evaluate(z_arch,feature,axes,state,lam,cap)
                res["density_replay"]=max(res["density_replay"],float(
                    np.max(np.abs(logd+old_value-dense_replay-correction))))
                res["white_replay"]=max(res["white_replay"],float(np.max(np.abs(z-z_arch))))
                res["dwhite_replay"]=max(res["dwhite_replay"],float(np.max(np.abs(dz-dz_arch))))
                a = (numpy_gaussian(feature[:1],state)[0] if gaussian
                     else numpy_displacement(feature[:1],state,cap)[0])[0]
                # Test selected registered draws and deterministic moderate projections.
                white_test = np.vstack((z,np.full((1,DIM),.2),np.zeros((1,DIM))))
                vp = _vp_checks(white_test,axes,a,gaussian,lam,schedule,quadrature)
                res["vp"]={k:max(v,res["vp"].get(k,0.)) for k,v in vp.items()}
        policy=cfg["numerical"]
        for res in by_model.values():
            vp=res["vp"]
            res["passed"] = bool(
                max(res["fixed_y_at_steps"]+[res["fixed_y_step_difference"]]) <= policy["parameter_score_fd_abs"]
                and max(res["density_replay"],vp["explicit_log"],vp["explicit_score"],vp["torch_replay"])
                <= policy["replay_abs"] and vp["finite_difference"]<=policy["vp_score_fd_abs"]
                and vp["marginal_moments"]<=policy["normalized_moment_abs"])
        report["rows"][domain]=dict(stencils=kinds,models=by_model)
    report["passed"]=all(row["passed"] for e in report["rows"].values() for row in e["models"].values())
    report["seconds"]=perf_counter()-start
    return report
