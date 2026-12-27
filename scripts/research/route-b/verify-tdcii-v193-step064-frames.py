#!/usr/bin/env python3
"""Validate the realized 06.4 frames at each configured size by independent formulas."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import hadamard
from scipy.special import logsumexp
import torch

try:
    from sgwb_diffusion.likelihoods import tdcii_grouped_normalized as model
except ImportError:
    import tdcii_grouped_normalized as model


CONFIG = Path("configs/research/route-b/v193-step064/protocol.json")


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def maxabs(x):
    return float(np.max(np.abs(x)))


def independent_axis_log(projected,delta):
    variance = 1.-delta**2
    one = -.5*np.log(variance)+.5*(projected**2-(projected-delta)**2/variance)
    two = -.5*np.log(variance)+.5*(projected**2-(projected+delta)**2/variance)
    return np.logaddexp(one,two)-np.log(2.)


def quadrature(delta,order):
    """Integrate in the two Gaussian component charts, including high δ."""
    x,w = hermegauss(order)
    weights = w/(2*np.sqrt(2*np.pi))
    y1 = np.sqrt(1.-delta[...,None]**2)*x+delta[...,None]
    y2 = y1-2*delta[...,None]
    return np.broadcast_to(2*weights.sum(),delta.shape), (y1+y2)@weights,(y1**2+y2**2)@weights


def verify_window(axis,union,overlap,w,model_cfg,gates):
    d,r,groups = w["dimension"],w["rank"],model_cfg["groups"]
    if axis.shape!=(groups,r,d) or union.ndim!=2 or union.shape[1]!=d or overlap.shape!=(groups,r,len(union)):
        raise ValueError("Frozen realized frame has invalid dimensions")
    chart = axis@union.T
    notes = {
        "within_group_orthogonality_relative":maxabs(axis@axis.transpose(0,2,1)-np.eye(r)),
        "compact_basis_orthogonality_relative":maxabs(union@union.T-np.eye(len(union))),
        "compact_overlap_entrywise_max_abs":maxabs(chart-overlap),
        "compact_axis_lift_relative":float(np.linalg.norm(overlap@union-axis)/np.linalg.norm(axis)),
    }
    i = np.arange(1,d+1,dtype=np.float64)
    p = np.arange(1,r*groups+1,dtype=np.float64).reshape(groups,r)
    base_delta = model_cfg["delta_cap"]*(.61+.38*np.sin(p*.53)**2)
    delta_tangent = .006*np.cos(p*.47)
    strength = model_cfg["lambda"]
    weight = np.array([.37,.63])
    weight_tangent = np.array([-.083,.083])
    strength_tangent = .071
    cases = 4
    y = np.stack([np.sin(i*(.021+c*.07))+.17*np.cos(i*(.43-c*.03)) for c in range(cases)])
    z = y/(.85+.3*np.abs(np.sin(.13*i)))
    dz = -.08*np.sin(i*.025)*z
    logdet_derivative = float(np.sum(.08*np.sin(i*.025)))
    factor_logdet = float(np.log(.85+.3*np.abs(np.sin(.13*i))).sum())
    variables = model.GroupedNormalization(axis,base_delta,weight,strength)
    analytic = variables.evaluate(z,d_z=dz[:,None,:],d_deltas=delta_tangent[None],
                                   d_weights=weight_tangent[None],d_strength=[strength_tangent])
    joint = analytic.parameter_log_ratio_gradient[:,0]-np.sum(z*dz,axis=1)-logdet_derivative

    # A fixed raw y and evolving positive diagonal mean that determinant,
    # affine axes, group probabilities and δ all affect the finite difference.
    def density(change):
        logscale = change*.08*np.sin(i*.025)
        shifted_z = np.exp(-logscale)*z
        delta = base_delta+change*delta_tangent
        weights = weight+change*weight_tangent
        lam = strength+change*strength_tangent
        projected = np.einsum("nd,grd->ngr",shifted_z,axis)
        alternatives = np.log(lam*weights)+independent_axis_log(projected,delta).sum(axis=-1)
        ratio = np.logaddexp(np.log1p(-lam),logsumexp(alternatives,axis=1))
        gaussian = -.5*(d*np.log(2*np.pi)+np.sum(shifted_z**2,axis=1))-factor_logdet-np.sum(logscale)
        return gaussian+ratio,ratio

    steps = np.array([2e-4,1e-4])
    finite = np.stack([(density(h)[0]-density(-h)[0])/(2*h) for h in steps])
    notes["fixed_y_full_D_and_group_derivative_nat_per_u"] = maxabs(finite[-1]-joint)
    notes["fixed_y_two_step_stability_nat_per_u"] = maxabs(finite[-1]-finite[0])
    notes["independent_group_density_logratio_nat"] = maxabs(density(0.)[1]-analytic.log_ratio)
    projected = np.einsum("nm,grm->ngr",z@union.T,overlap)
    tp = torch.as_tensor(projected,dtype=torch.float64).requires_grad_(True)
    tdelta = torch.as_tensor(base_delta,dtype=torch.float64)
    logweights = torch.as_tensor(np.log(weight),dtype=torch.float64)
    ratio,axis_score = model.grouped_axis_torch(tp,tdelta,logweights,strength)
    gradient = torch.autograd.grad(ratio.sum(),tp)[0]
    transported = np.einsum("ngr,grd->nd",axis_score.detach().numpy(),axis)
    notes["compact_torch_ratio_vs_full_numpy_nat"] = maxabs(ratio.detach().numpy()-analytic.log_ratio)
    notes["compact_torch_score_vs_full_numpy"] = maxabs(transported-analytic.white_score_correction)
    notes["compact_torch_score_vs_autograd"] = maxabs((gradient-axis_score).detach().numpy())

    widths,first,second = quadrature(base_delta,12)
    group_integrals = np.exp(np.log(widths).sum(axis=1))
    normalized_mass = float(1.-strength+strength*weight@group_integrals)
    notes["factorized_quadrature_normalization_abs"] = abs(normalized_mass-1.)
    notes["axis_quadrature_mean_abs"] = maxabs(first)
    notes["axis_quadrature_variance_abs"] = maxabs(second-1.)
    # A test set of ambient vectors checks the same exact global covariance
    # identity without storing a 4740-square correction operator.
    vectors = np.stack([np.sin(i*(.08+.045*j)) for j in range(24)])
    vectors /= np.linalg.norm(vectors,axis=1)[:,None]
    coeff = np.einsum("nd,grd->ngr",vectors,axis)
    component = vectors[None]-np.einsum("ngr,gr,grd->gnd",coeff,base_delta**2,axis)
    # Balanced Walsh sign rows have the first two sign moments of the full
    # product law but are used here only as an independent covariance oracle.
    sign_panel = hadamard(1<<int(r).bit_length(),dtype=np.float64)[:,1:r+1]
    means = (sign_panel[None]*base_delta[:,None])@axis
    source_means = means.mean(axis=1)
    covariance_of_means_action = (vectors@means.transpose(0,2,1))@means/len(sign_panel)
    notes["Walsh_sign_mean_max_abs"] = maxabs(source_means)
    notes["white_covariance_action_max_abs"] = maxabs(component+covariance_of_means_action-vectors)
    eigmin = float(np.min(1.-base_delta**2))
    if eigmin<=0.:
        raise ValueError("Actual frame negative component variance")
    native_atoms,weights = variables.fourth_atoms()
    compact_atoms = overlap.reshape(-1,len(union))
    norm2 = model.fourth_inner(native_atoms,weights,native_atoms,weights)
    gram = compact_atoms@compact_atoms.T
    exact_norm2 = float(np.sum(gram**4*(weights[:,None]*weights)))
    values = variables.projected_cumulants(vectors)[0]
    exact_values = np.einsum("ngj,g,gj->n",coeff**4,-2*strength*weight,base_delta**4)
    notes["full_tensor_Gram_native_vs_compact_relative"] = abs(norm2-exact_norm2)/max(norm2,exact_norm2)
    notes["projected_fourth_analytic_relative"] = float(np.linalg.norm(values-exact_values)/np.linalg.norm(exact_values))
    threshold = {
        key: (gates["fixed_y_derivative_abs_nat_per_u_max"] if "derivative_nat_per_u" in key or "stability" in key
              else gates["zero_correction_nat_max"] if key.endswith("_nat")
              else gates["moment_relative_max"]) for key in notes
    }
    check = {key:abs(num)<=threshold[key] for key,num in notes.items()}
    return {
        "dimension":d,"rank":r,"groups":groups,"compact_rank":len(union),
        "minimum_component_eigenvalue":eigmin,"negative_fourth_double_trace":variables.fourth_trace(),
        "full_fourth_frobenius_norm":float(np.sqrt(norm2)),
        "checks":check,"metrics":notes,"threshold":threshold,"passed":all(check.values()),
    }


def run(protocol,frames):
    cfg = json.loads(Path(protocol).read_text())
    if cfg["legacy_sampling"]!={"LC5.9_formal_paused":True,"P6.6.6_original_paused":True} or (
            cfg["held_out_physical_confirmation_opened"] or cfg["production_admitted"]):
        raise ValueError("06.4 frozen scope changed")
    plan = cfg["models"]
    checks = {}
    with np.load(frames,allow_pickle=False) as data:
        expected = {w["id"]+"__"+suffix for w in cfg["windows"] for suffix in ("axis","union","overlap")}
        if set(data.files)!=expected:
            raise ValueError("Actual frame arrays differ from the full protocol")
        for w in cfg["windows"]:
            name = w["id"]
            if plan["ranks"][name]!=w["rank"]:
                raise ValueError("Realized rank differs from frozen plan")
            axes,union,overlap = (data[f"{name}__{key}"] for key in ("axis","union","overlap"))
            checks[name] = verify_window(axes,union,overlap,w,plan,cfg["acceptance"])
    return {
        "stage":"v1.9.3 06.4 realized full-rank engineering controls",
        "protocol_sha256":digest(protocol),"frame_sha256":digest(frames),
        "module_sha256":digest(model.__file__),"verifier_sha256":digest(__file__),
        "scope":"Every actual anchor frame. Synthetic normalized Gaussian and model-coordinate paths for engineering validation.",
        "minimum_scope_group_and_whitening_controls_passed":all(row["passed"] for row in checks.values()),
        "windows":checks,"passed":all(row["passed"] for row in checks.values()),
        "legacy_sampling":cfg["legacy_sampling"],"held_out_physical_confirmation_opened":False,"production_admitted":False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--frames",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = run(args.protocol,args.frames)
    with args.out.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")
    if not result["passed"]:
        raise SystemExit("Actual frame engineering check failed")


if __name__=="__main__":
    main()
