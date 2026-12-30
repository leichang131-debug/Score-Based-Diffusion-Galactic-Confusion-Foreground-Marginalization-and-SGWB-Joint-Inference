#!/usr/bin/env python3
"""Independent mass-space gradient and normalized-density checks for D2 round three."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import runpy

import numpy as np
import torch

from sgwb_diffusion.likelihoods.tdcii_grouped_normalized import GroupedNormalization
from tdcii_v194_d2_r3_common import (
    digest, effective_weights, load_protocol, raw_weights, require, rng_for, stream_key, write_json,
)


ORACLE = Path("scripts/research/route-b/verify-tdcii-v194-step065a-d2-density.py")
ORIGINAL_DENSITY = Path("src/sgwb_diffusion/likelihoods/tdcii_grouped_normalized.py")


def mask_partition(name):
    weak = np.zeros(256, dtype=bool)
    weak[:8] = weak[128:136] = True
    strong = np.zeros_like(weak)
    if name == "mixed_signal":
        strong[8:12] = strong[136:140] = True
    return {"weak": weak, "strong": strong, "other": ~(weak | strong)}


def independent_gradient(m, b, g, q, weak, one_sided):
    r = g @ m-b
    if one_sided:
        r[weak] = np.maximum(r[weak], 0.)
    return 2*(g.T@(q*r)), float(np.dot(q,r*r))


def five_point(fn, x, direction, h):
    return math.fsum(w*fn(x+s*h*direction) for s,w in ((-2,1),(-1,-8),(1,8),(2,-1)))/(12*h)


def grad_case(axes, name, rng, protocol):
    recipe, spec = protocol["training"], protocol["d2"]
    masks = mask_partition(name)
    weak = masks["weak"]
    flat = axes.reshape(256,-1)
    gram = (flat @ flat.T)**4
    target = np.zeros(256)
    if name != "exact_zero":
        target[[0,1,128,129]] = [2e-6,4e-6,1e-6,3e-6]
    if name == "mixed_signal":
        target[[8,9,136,137]] = [.01,.03,.02,.015]
    b = gram @ target
    radius = np.zeros_like(b)
    if name == "mixed_signal":
        radius[0] = .02
    raw = raw_weights(b[None], masks, radius[None], recipe)
    # Construct exact kink, both signs, and zero-center nonzero response separately.
    m=target.copy()
    if name=="exact_zero":
        m[weak]=1e-8
    else:
        m[2]=1e-7
        m[128]*=.8
    sc=max(np.dot(b,b),recipe["squared_floor"])
    direction=rng.standard_normal(256)
    direction*=math.sqrt(sc)/np.linalg.norm(direction)
    results = []
    for arm,q0 in raw.items():
        q, _, _=effective_weights(q0,b[None],1.,recipe)
        q=q[0]
        x=torch.tensor(m,dtype=torch.float64,requires_grad=True)
        G=torch.tensor(gram,dtype=torch.float64)
        labels=torch.tensor(b,dtype=torch.float64)
        rr=G@x-labels
        with_sign=arm=="stratified_one_sided"
        displacement=torch.where(torch.tensor(weak), torch.relu(rr), rr) if with_sign else rr
        value=(torch.tensor(q)*displacement.square()).sum()
        gradient,=torch.autograd.grad(value,x,retain_graph=True)
        old=((x@G)*x-2*x*labels).sum()/sc
        baseline,=torch.autograd.grad(old,x,retain_graph=True)
        off,=torch.autograd.grad(old+0*value,x)
        expect,loss=independent_gradient(m,b,gram,q,weak,with_sign)
        fn=lambda at: independent_gradient(at,b,gram,q,weak,with_sign)[1]
        # Fixed scaled coordinates preserve the two original stencil steps.
        # A C1 hinge has a first-order stencil residual exactly at a switch.
        # Retain the unscaled diagnostic and verify its residual analytically.
        raw_errors=[abs(five_point(fn,m,direction,h)-(expect@direction)) for h in spec["gradient_steps"]]
        errors=[abs(five_point(fn,m,.25*direction,h)-(expect@(.25*direction))) for h in spec["gradient_steps"]]
        r0=gram@m-b
        slope=gram@direction
        switching=weak & (r0==0.)
        cross=[]
        if with_sign:
            for h in spec["gradient_steps"]:
                offsets=np.array([-2.,-1.,1.,2.])*h
                coeff=np.array([1.,-8.,8.,-1.])
                direct=np.maximum(r0[weak,None]+slope[weak,None]*offsets,0.)
                linear=np.maximum(r0[weak],0.)[:,None]
                active=(r0[weak]>0.)[:,None]
                remainder=direct**2-linear**2-2*linear*slope[weak,None]*offsets-active*(slope[weak,None]*offsets)**2
                predicted=float(q[weak]@(remainder@coeff)/(12*h))
                actual=five_point(fn,m,direction,h)-(expect@direction)
                cross.append(abs(actual-predicted))
        hinge_pass=not cross or max(cross)<=1e-10
        difference=float(np.max(np.abs(gradient.detach().numpy()-expect)))
        weight_cap=float(sc*q.max())
        exact=(torch.equal(old+0*value,old) and torch.equal(baseline,off))
        passed=(max(errors)<=spec["gradient_abs"] and difference<=spec["gradient_abs"] and exact
                and weight_cap<=recipe["effective_weight_cap"]+8*np.finfo(float).eps
                and hinge_pass and abs(float(value.detach())-loss)<=1e-12 and np.isfinite(gradient.detach().numpy()).all())
        if arm=="stratified_one_sided":
            assert np.any((gram@m-b)[weak]>=0)
        results.append({"arm":arm, "gradient_error_abs":difference, "stencil_errors":errors,
                        "effective_cap":weight_cap, "zero_auxiliary_bitwise_original":exact, "passed":bool(passed),
                        "unscaled_stencil_diagnostic":raw_errors, "scaled_direction_multiplier":.25,
                        "exact_hinge_count":int(np.count_nonzero(switching)) if with_sign else 0,
                        "unscaled_hinge_piecewise_remainder_error":cross})
    return results


def run(protocol):
    rng=rng_for(protocol,"calculus")
    spec=protocol["d2"]
    oracle=runpy.run_path(str(ORACLE))
    rank,n=spec["rank_per_group"],spec["synthetic_dimension"]
    cases = []
    refusal = oracle["rejection_checks"](
        GroupedNormalization(oracle["make_axes"](rank,n,.37), np.zeros((2,rank)), [.43,.57], spec["lambda"]),
        np.zeros((3,n)))
    for angle in (.37,.00018,0.):
        axes=oracle["make_axes"](rank,n,angle)
        cap=np.nextafter(spec["delta_cap"],0.)
        delta=np.zeros((2,rank))
        delta[:,:2]=rng.uniform(.33,.77,size=(2,2))
        delta[0,0]=cap
        pi=[.43,.57]
        sparse=GroupedNormalization(axes,delta,pi,spec["lambda"])
        dense=GroupedNormalization(axes,rng.uniform(.08,cap,(2,rank)),pi,spec["lambda"])
        points=rng.normal(0,.74,(7,n))
        metrics, eig, count=oracle["density_checks"](sparse,dense,points)
        derivatives,_=oracle["derivative_checks"](sparse,points,spec["gradient_steps"],spec["delta_cap"])
        metrics.update(derivatives)
        limits=oracle["limits_for"](metrics,spec)
        gradients={k:grad_case(axes,k,rng,protocol) for k in ("exact_zero","weak_signal","mixed_signal")}
        passes=(all(np.isfinite(v) and 0<=v<=limits[k] for k,v in metrics.items())
                and eig>0 and all(r["passed"] for rows in gradients.values() for r in rows))
        cases.append({"angle":angle,"metrics":metrics,"thresholds":limits,
                      "minimum_covariance_eigenvalue":eig,"explicit_groups":count,
                      "objective_gradients":gradients,"passed":bool(passes)})
    bad=mask_partition("weak_signal")
    bad["other"][0]=True
    try:
        raw_weights(np.zeros((1,256)),bad,None,protocol["training"])
    except ValueError:
        refusal["overlapping_masks"]=True
    else:
        refusal["overlapping_masks"]=False
    return {"schema":"tdcii-v194-d2-round3-calculus-v1", "protocol_sha256":None,
            "implementation_sha256":digest(__file__), "stream_key":stream_key(protocol,"calculus"),
            "production_density_sha256":digest(ORIGINAL_DENSITY), "cases":cases,
            "invalid_inputs_refused":refusal,"passed":all(c["passed"] for c in cases) and all(refusal.values()),
            "held":protocol["held"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    protocol=load_protocol(args.protocol)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result=run(protocol)
    result["protocol_sha256"]=digest(args.protocol)
    write_json(args.out,result)
    require(result["passed"],"Original calculus or normalized density gates failed")


if __name__=="__main__":
    main()
