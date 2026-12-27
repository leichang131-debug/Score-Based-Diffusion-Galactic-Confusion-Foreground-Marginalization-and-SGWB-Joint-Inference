#!/usr/bin/env python3
"""Independent analytic and quadrature controls for the grouped 06.4 likelihood."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import cholesky
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
import torch

try:
    from sgwb_diffusion.likelihoods import tdcii_grouped_normalized as model
except ImportError:
    import tdcii_grouped_normalized as model
from sgwb_diffusion.likelihoods.tdcii_normalized_correction import (
    mix_gaussian_log_ratios,
    moment_matched_gaussian_mixture_log_ratio,
)


CONFIG = Path("configs/research/route-b/v193-step064/protocol.json")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def maxabs(x):
    return float(np.max(np.abs(x)))


def relative(x,y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),np.linalg.norm(y),np.finfo(float).tiny))


def fixture():
    angle = .27
    a = np.array([[1.,0.],[0.,1.]])
    b = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    return model.GroupedNormalization(np.stack((a,b)),[[.71,.30],[.54,.62]],[.31,.69],.5)


def enumerate_groups(candidate,alpha=1.):
    """Expand all orthogonal sign combinations as full Gaussian components."""
    d = candidate.dimension
    means = [np.zeros(d)]
    covariances = [np.eye(d)]
    probabilities = [1.-candidate.strength]
    for u,delta,weight in zip(candidate.directions,alpha*candidate.deltas,candidate.weights,strict=True):
        covariance = np.eye(d)-u.T@(delta[:,None]**2*u)
        for signs in product([-1.,1.],repeat=len(u)):
            means.append((delta*np.array(signs))@u)
            covariances.append(covariance)
            probabilities.append(candidate.strength*weight/2**len(u))
    return np.asarray(means),np.asarray(covariances),np.asarray(probabilities)


def explicit_logratio(candidate,values,alpha=1.):
    means,covs,p = enumerate_groups(candidate,alpha)
    terms = [np.log(w)+multivariate_normal.logpdf(values,mean,cv)
             for mean,cv,w in zip(means,covs,p,strict=True) if w>0.]
    return logsumexp(terms,axis=0)-multivariate_normal.logpdf(values,np.zeros(candidate.dimension))


def wick_tensor(means,covs,weights):
    tensor = np.zeros((means.shape[1],)*4)
    for m,c,w in zip(means,covs,weights,strict=True):
        quartic = np.einsum("i,j,k,l->ijkl",m,m,m,m)
        pair = np.einsum("ij,k,l->ijkl",c,m,m)
        quartic += sum(pair.transpose(p) for p in (
            (0,1,2,3),(0,2,1,3),(0,2,3,1),(2,0,1,3),(2,0,3,1),(2,3,0,1)))
        cc = np.einsum("ij,kl->ijkl",c,c)
        quartic += cc+cc.transpose(0,2,1,3)+cc.transpose(0,2,3,1)
        tensor += w*quartic
    ident = np.eye(means.shape[1])
    dd = np.einsum("ij,kl->ijkl",ident,ident)
    return tensor-dd-dd.transpose(0,2,1,3)-dd.transpose(0,2,3,1)


def quadrature(candidate,nodes):
    x,w = hermegauss(nodes)
    z = np.stack(np.meshgrid(x,x,indexing="ij"),axis=-1).reshape(-1,2)
    factor = np.outer(w,w).ravel()/(2*np.pi)*np.exp(candidate.evaluate(z).log_ratio)
    mean = factor@z
    second = z.T@(factor[:,None]*z)
    fourth = np.einsum("n,ni,nj,nk,nl->ijkl",factor,z,z,z,z,optimize=True)
    return float(factor.sum()),mean,second,fourth


def normalized_receipt():
    f = fixture()
    x = np.array([[.3,.8],[0.,0.],[-2.2,.37],[-.4,3.],[7.,-9.]])
    explicit = explicit_logratio(f,x)
    damped = np.array([explicit_logratio(f,v[None,:],alpha).item()
                       for v,alpha in zip(x,[0.,.12,.64,.91,1.],strict=True)])
    means,covs,p = enumerate_groups(f)
    exact_mean = p@means
    exact_second = np.einsum("n,nij->ij",p,covs)+means.T@(p[:,None]*means)
    k = wick_tensor(means,covs,p)
    atoms,w = f.fourth_atoms()
    constructed = np.einsum("o,oi,oj,ok,ol->ijkl",w,atoms,atoms,atoms,atoms)
    kij = np.einsum("iijj->ij",k)
    u = np.array([[1.,0.],[1.,2.]])
    u /= np.linalg.norm(u,axis=1)[:,None]
    t4,t6 = f.projected_cumulants(u)
    second = quadrature(f,80)
    gh_delta = quadrature(f,64)
    legacy = model.GroupedNormalization(f.directions[:,:,:][:,:1],f.deltas[:,:1],f.weights,f.strength)
    legacy_components = [moment_matched_gaussian_mixture_log_ratio(
        (x@axis.T).T, [.5,.5], [[-delta],[delta]], [[1-delta**2]])
        for axis,delta in zip(legacy.directions,legacy.deltas[:,0],strict=True)]
    legacy_ratio = mix_gaussian_log_ratios(legacy_components,legacy.weights,legacy.strength)
    direct5 = []
    for v in u:
        projected_means = means@v
        projected_variances = np.einsum("i,nij,j->n",v,covs,v)
        moment4 = (projected_means**4+6*projected_means**2*projected_variances+3*projected_variances**2)@p
        moment6 = (projected_means**6+15*projected_means**4*projected_variances+
                   45*projected_means**2*projected_variances**2+15*projected_variances**3)@p
        direct5.append((moment4-3.,moment6-15*moment4+30.))
    zero = model.GroupedNormalization(f.directions,f.deltas,f.weights,0.)
    null = model.GroupedNormalization(f.directions,np.zeros_like(f.deltas),f.weights,f.strength)
    return {
        "expanded_density_logratio_nat":maxabs(f.evaluate(x).log_ratio-explicit),
        "expanded_VP_logratio_nat":maxabs(f.evaluate(x,alpha=[0.,.12,.64,.91,1.]).log_ratio-damped),
        "quadrature_normalization_abs":abs(second[0]-1.),
        "quadrature_mean_max_abs":maxabs(second[1]),
        "quadrature_covariance_max_abs":maxabs(second[2]-np.eye(2)),
        "analytic_mean_max_abs":maxabs(exact_mean),
        "analytic_covariance_max_abs":maxabs(exact_second-np.eye(2)),
        "quadrature_refined_normalization_abs":abs(second[0]-gh_delta[0]),
        "full_tensor_explicit_relative":relative(k,constructed),
        "complete_Gram_contraction_relative":relative(
            float(np.sum(k*k)),model.fourth_inner(atoms,w,atoms,w,block=2)),
        "diagonal_and_mixed_tensor_relative":relative(kij,f.fourth_iijj()),
        "negative_double_trace_relative":relative(-kij.sum(),f.fourth_trace()),
        "conditional_fourth_and_sixth_relative":relative(np.stack((t4,t6),axis=-1),np.array(direct5)),
        "single_axis_legacy_replay_nat":maxabs(legacy.evaluate(x).log_ratio-legacy_ratio),
        "strength_zero_error_nat":maxabs(zero.evaluate(x).log_ratio),
        "displacement_zero_error_nat":maxabs(null.evaluate(x).log_ratio),
        "vp_terminal_error_nat":maxabs(f.evaluate(x,alpha=0.).log_ratio),
    }


def raw_fixture(t):
    a,b = t
    root = np.array([[.91+.1*a,0.,0.],[.16+.05*b,1.5-.22*a,0.],[-.2,.13*a,1.14+.16*b]])
    dl = np.array([[[.1,0.,0.],[0.,-.22,0.],[0.,.13,0.]],
                   [[0.,0.,0.],[.05,0.,0.],[0.,0.,.16]]])
    templates = np.array([[[1.,0.],[0.,1.],[0.,0.]], [[1.,.2],[.1,.74],[.9,-.1]]])
    dt = np.array([[[[.2,.3],[.1,-.1],[.3,-.08]], [[-.1,.09],[.25,-.12],[.08,.04]]],
                   [[[.05,-.1],[.2,.1],[-.1,.03]], [[.06,.14],[.07,-.03],[-.8,.12]]]])
    axes,du = model.ordered_orthonormalize(templates+np.einsum("p,pgij->gij",t,dt),dt)
    delta = np.array([[.39,.48],[.68,.59]])+.05*a-.07*b
    probability = .4+.05*b+.01*a
    strength = .53-.12*a+.08*b
    candidate = model.GroupedNormalization(axes,delta,[probability,1.-probability],strength)
    return candidate,root,.1*a+.18*b,{
        "d_lower":dl,"d_log_jacobian":np.array([.1,.18]),
        "d_directions":du,"d_deltas":np.full_like(dt[:,:,0,:],0.)+np.array([.05,-.07])[:,None,None],
        "d_weights":np.array([[.01,-.01],[.05,-.05]]),"d_strength":np.array([-.12,.08]),
    }


def central(fn,base,step):
    identity = np.eye(len(base))
    return np.stack([(fn(base+step*d)-fn(base-step*d))/(2*step) for d in identity],axis=-1)


def derivatives_receipt():
    x = np.array([[.3,.8,.4],[1.2,-.9,.03],[-2.2,.37,.12],[1.71,-2.3,.22]])
    zero = np.zeros(2)
    model0,lower,jac,param = raw_fixture(zero)
    base = model0.evaluate_raw(x,lower,log_jacobian=jac,**param)
    def fn(t):
        current,factor,lg,_ = raw_fixture(t)
        return current.evaluate_raw(x,factor,log_jacobian=lg).logpdf
    coarse = central(fn,zero,1e-4)
    fine = central(fn,zero,5e-5)
    fd_data = np.column_stack([(model0.evaluate_raw(x+step,lower,log_jacobian=jac).logpdf-
        model0.evaluate_raw(x-step,lower,log_jacobian=jac).logpdf)/(2e-5) for step in np.eye(x.shape[1])*1e-5])
    fd_basis = central(lambda t:raw_fixture(t)[0].directions,zero,1e-5)
    explicit = .1*0.+multivariate_normal.logpdf(x,np.zeros(x.shape[1]),lower@lower.T)
    t = np.linalg.solve(lower,x.T).T
    explicit += explicit_logratio(model0,t)
    torch_vals = lambda a: torch.as_tensor(a,dtype=torch.float64)
    z = torch_vals(t).detach().requires_grad_(True)
    u = torch_vals(model0.directions.copy())
    d = torch_vals(model0.deltas.copy())
    l = torch_vals(np.log(model0.weights))
    alpha = torch_vals(np.array([.07,.32,.73,1.]))
    result,_,white = model.grouped_torch(z,u,d,l,model0.strength,alpha)
    automatic = torch.autograd.grad(result.sum(),z)[0]
    nv = model0.evaluate(t,alpha=alpha.detach().numpy())

    dz_direction = np.arange(12,dtype="f8").reshape(4,1,3)/42
    dd_direction = np.array([[[.03,.12],[.06,-.14]]])
    du_direction = param["d_directions"][[0]]
    dl_direction = param["d_weights"][[0]]/model0.weights
    native_derivative = model0.evaluate(t,alpha=alpha.numpy(),d_z=dz_direction,
        d_directions=du_direction,d_deltas=dd_direction,d_weights=param["d_weights"][[0]])
    to_torch = lambda a: torch_vals(np.broadcast_to(a,(len(t),*a.shape)).copy())
    _,torch_tangent,_ = model.grouped_torch(
        z,u,d,l,model0.strength,alpha,dz=torch_vals(dz_direction),
        dU=to_torch(du_direction),dd=to_torch(dd_direction),dl=to_torch(dl_direction))
    # Repeated singular values require no eigenvector ordering. Signed QR
    # follows the original columns continuously if the Gram stays full rank.
    near = np.array([[[1.,0.],[0.,1.],[0.,0.]]])
    perturb = np.array([[[[.001,.0001],[-.0003,-.001],[.52,-.44]]]])
    axes,adj = model.ordered_orthonormalize(near,perturb)
    near_fd = (model.ordered_orthonormalize(near+1e-6*perturb[0])[0]-
               model.ordered_orthonormalize(near-1e-6*perturb[0])[0])/(2e-6)

    def check_rejection(operation):
        try:
            operation()
        except ValueError:
            return True
        return False

    invalid = {
        "rank_deficient_W": check_rejection(lambda: model.GroupedNormalization(
            np.array([[[1.,0.],[1.,0.]]]),np.array([[.3,.5]]),[1.],.5)),
        "nonorthogonal_W": check_rejection(lambda: model.GroupedNormalization(
            np.array([[[1.,0.],[.2,np.sqrt(.96)]]]),np.array([[.3,.5]]),[1.],.5)),
        "singular_template":check_rejection(lambda: model.ordered_orthonormalize(
            np.array([[[1.,1.],[0.,1e-14]]]))),
        "outside_positive_variance":check_rejection(lambda: model.GroupedNormalization(
            np.array([[[1.,0.]]]),[[1.]],[1.],.5)),
        "broken_weight_sum":check_rejection(lambda: model.GroupedNormalization(
            np.array([[[1.,0.]]]),[[.5]],[.99],.5)),
        "broken_weight_tangent":check_rejection(lambda: model0.evaluate(t,d_weights=np.array([[.1,.2]]))),
        "wrong_factor":check_rejection(lambda: model0.evaluate_raw(x,lower+np.triu(np.ones((3,3)),1))),
        "invalid_vp_alpha":check_rejection(lambda:model0.evaluate(t,alpha=1.01)),
    }

    return {
        "raw_density_enumeration_nat":maxabs(base.logpdf-explicit),
        "fixed_y_parameter_finite_difference_nat_per_u":maxabs(fine-base.parameter_logpdf_gradient),
        "fixed_y_parameter_stencil_stability_nat_per_u":maxabs(fine-coarse),
        "raw_data_score_finite_difference":maxabs(fd_data-base.raw_data_score),
        "ordered_qr_basis_derivatives":maxabs(np.moveaxis(fd_basis,-1,0)-param["d_directions"]),
        "repeated_template_singular_values_derivative":maxabs(near_fd-adj[0]),
        "repeated_template_singular_values_orthogonality":maxabs(axes@axes.transpose(0,2,1)-np.eye(2)),
        "torch_white_vs_autograd_max_abs":maxabs((white-automatic).detach().numpy()),
        "torch_vs_numpy_logratio_max_abs":maxabs(result.detach().numpy()-nv.log_ratio),
        "torch_vs_numpy_white_score_max_abs":maxabs(white.detach().numpy()-nv.white_score_correction),
        "torch_vs_numpy_tangent_max_abs":maxabs(torch_tangent.detach().numpy()-native_derivative.parameter_log_ratio_gradient),
    },invalid


def run(protocol):
    cfg = json.loads(Path(protocol).read_text())
    budget = cfg["acceptance"]
    exact = normalized_receipt()
    deriv,invalid = derivatives_receipt()
    limits = {}
    for name in exact:
        if name.startswith("quadrature_"):
            limits[name] = budget["normalized_small_quadrature_abs_max"]
        elif "tensor" in name or "trace" in name or "relative" in name:
            limits[name] = budget["tensor_contraction_relative_max"]
        elif name.endswith("_nat"):
            limits[name] = budget["zero_correction_nat_max"]
        else:
            limits[name] = budget["moment_relative_max"]
    for name in deriv:
        limits[name] = budget["toy_derivative_abs_max"]
    metrics = {**exact,**deriv}
    checks = {key:metrics[key]<=limit for key,limit in limits.items()}
    check(cfg["legacy_sampling"]=={"LC5.9_formal_paused":True,"P6.6.6_original_paused":True}
          and cfg["held_out_physical_confirmation_opened"] is False
          and cfg["production_admitted"] is False,"Scope differs from frozen 06.4")
    return {
        "stage":"v1.9.3 06.4 grouped normalized known-answer controls",
        "protocol_sha256":digest(protocol),"verifier_sha256":digest(__file__),
        "module_sha256":digest(model.__file__),
        "orthogonal_group_count":2,"small_mixture_rank":2,"explicit_sign_components":9,
        "source_of_numerical_truth":"Expanded positive multivariate normal mixture, 2D Hermite quadrature, analytic sign moments and central fixed-observation derivatives.",
        "metrics":metrics,"limits":limits,"checks":checks,"rejected_invalid_cases":invalid,
        "passed":all(checks.values()) and all(invalid.values()),
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,
        "production_admitted":False,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol",type=Path,default=CONFIG)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    result = run(args.protocol)
    with args.out.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")
    check(result["passed"], "Grouped numerical control failed")


if __name__=="__main__":
    main()
