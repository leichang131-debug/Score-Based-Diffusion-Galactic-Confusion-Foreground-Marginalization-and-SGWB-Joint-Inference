#!/usr/bin/env python3
"""Four fixed-center, conditional whitening envelopes from phase moments."""

import argparse
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from scipy.linalg import solve_triangular
from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor

DIRECT = Path(__file__).with_name("audit-tdcii-v193-step065a-endpoint-cholesky.py")
CORE = runpy.run_path(str(DIRECT))
(
    OLD, LOCAL, PART, REF, PLAN, S, DIM, BUDGET, FAMILIES, PHASES, TINY,
    up, down, gamma, require, positive_sum, norm, frob, upper, abs_product,
    digest, read, write, array_pin, factor_product, symmetrize,
    inverse_residual, congruence, lower_half, known_answer, archived_inputs,
    build_model,
) = (CORE[key] for key in (
    "OLD", "LOCAL", "PART", "REF", "PLAN", "S", "DIM", "BUDGET", "FAMILIES", "PHASES",
    "TINY", "up", "down", "gamma", "require", "positive_sum", "norm", "frob", "upper",
    "abs_product", "digest", "read", "write", "array_pin", "factor_product", "symmetrize",
    "inverse_residual", "congruence", "lower_half", "known_answer", "archived_inputs",
    "build_model",
))


def shadow_variance(v_norm, mapped_norm, remainder, source_spectral):
    """Second phase-ray moment for each vector or sum of weighted coordinates."""
    variance = upper(.75*source_spectral, 5)
    base = upper(variance*v_norm**2, 8)
    increment = upper(variance*upper(mapped_norm+remainder*v_norm,5)**2, 8)
    return base, increment


def scalar_four_gap_from_second(base_second, delta_second):
    """For these four phase rays, the fourth moment is at most 8/3 times V²."""
    p=upper(np.sqrt(base_second), 8)
    d=upper(np.sqrt(delta_second), 8)
    return upper((8./3.)*LOCAL["positive_quartic_gap"](p,d), 9)


def fast_endpoints(axes,probes,masses,q,phi,phi_rad,nonlinear,source_spectral):
    geometry=LOCAL["model_geometry"](axes,probes,masses)
    n=len(phi)
    row_mapped=upper(norm(phi)+norm(phi_rad),7)

    def projected_gap(rows):
        p=matmul(rows,phi)
        p_err=upper(abs_product(rows,phi_rad)+gamma(2*n+4)*abs_product(rows,phi)+96*n*TINY,8)
        return scalar_four_gap_from_second(*shadow_variance(
            norm(rows),upper(norm(p)+norm(p_err),8),nonlinear,source_spectral))

    full=upper(matmul(masses,projected_gap(axes)[:,None])[:,0],2*len(axes)+6)
    direction=upper(matmul(geometry["probe_model_upper"],projected_gap(probes)[:,None])[:,0],
                    2*len(probes)+6)
    diag_gap=scalar_four_gap_from_second(*shadow_variance(np.ones(n),row_mapped,nonlinear,source_spectral))
    diagonal=upper(matmul(geometry["diag_model_upper"],diag_gap[:,None])[:,0],2*n+6)
    weighted_map=upper(np.sqrt(upper(matmul(geometry["axes_sq"],(row_mapped**2)[:,None])[:,0],
                                          2*n+7)),8)
    weighted_gap=scalar_four_gap_from_second(*shadow_variance(geometry["axes_norm"],weighted_map,
                                                              nonlinear,source_spectral))
    mix_total=upper(matmul(masses,weighted_gap[:,None])[:,0],2*len(axes)+6)
    mixed=upper(.5*(mix_total+diagonal),5)
    return upper(2*np.stack((full,direction,diagonal,mixed),axis=1)/q,12)


def nonlinear_remainder(eta):
    lam=down(1-eta)
    x=upper(up(math.sqrt(up(1+eta)))*eta/lam,12)
    return upper((1.+up(1./down(math.sqrt(lam))))*x*x,12)


def source_spectral_bound(lib, factor, inv, inv_rows, inv_radius, source_parts):
    """Upper spectral radius of decoded source Gram in the exact L chart."""
    zero=np.zeros_like(source_parts[0])
    center,error=OLD["compensated_residual"](lib,source_parts,factor,zero,zero,zero)
    n=len(inv)
    mid=matmul(inv,center)
    gram=matmul(mid,inv.T)
    positive=abs_product(inv,center)
    error_after=upper(abs_product(abs_product(inv,error),inv.T)
                      +gamma(2*n+4)*(abs_product(positive,inv.T)+abs_product(mid,inv.T))
                      +64*n*TINY*(2+np.abs(inv).sum(axis=1)[None,:]),8)
    gram,error_after=symmetrize(gram,error_after)
    both=upper(np.abs(gram)+error_after,6)
    frobenius=float(frob(both))
    row_sum=float(np.max(positive_sum(both,1)))
    residual_lower=down(1.-inv_radius)
    spectral=float(upper(min(frobenius,row_sum)/down(residual_lower**2),10))
    require(np.isfinite(spectral),"Nonfinite chart Gram")
    return spectral,{"gram_frobenius_before_exact_inverse_upper":frobenius,
                     "gram_row_sum_before_exact_inverse_upper":row_sum,
                     "gram_spectral_in_exact_whitening_chart_upper":spectral}


def verify_fast_known_answer():
    """Check moment constants and endpoint coverage using independent exact sums."""
    from fractions import Fraction as Q
    from itertools import product
    vectors = ((Q(3,7),Q(1,11)),(Q(5,13),-Q(2,3)),(Q(1,9),Q(0)))
    powers=(2,4)
    for c,s in vectors:
        for power in powers:
            exact=sum(Q(alpha)*(Q(a)*c+Q(b)*s)**power for a,b,alpha in PHASES)
            require(exact==Q(3,8)*(c*c+s*s)**(power//2),"Phase moment identity failed")
    width=3
    axes=np.asarray([[1.,0.,0.],[.5,.5,.5]])
    probes=np.eye(width)
    masses=np.asarray([[.6,.1],[.2,.8]])
    dictionary_denominator=np.ones((2,4))
    rays=np.asarray([[.2,.13,.71],[-.23,.142,.31],[.58,-.28,.31],[-.3,-.4,.23]])
    gram=.5*rays.T@rays
    phi=np.asarray([[.003,0.,0.],[.012,-.0012,0.],[-.0041,.002,.0032]])
    g_source=upper(float(np.linalg.norm(gram)),25)
    mapped=fast_endpoints(axes,probes,masses,dictionary_denominator,phi,np.zeros_like(phi),
                          nonlinear_remainder(.02),g_source)
    mapped_strict=fast_endpoints(axes,probes,masses,dictionary_denominator,phi,
                                 np.zeros_like(phi),0.,g_source)
    positive=lambda w: w**4
    def actual(z,m):
        full=sum(a*positive(axis@z) for a,axis in zip(m,axes,strict=True))
        direction=sum(sum(a*positive(axis@p) for a,axis in zip(m,axes,strict=True))*positive(p@z)
                      for p in probes)
        diagonal=sum(sum(a*axis[i]**4 for a,axis in zip(m,axes,strict=True))*z[i]**4 for i in range(width))
        mixed=sum(sum(a*axis[i]**2*axis[j]**2 for a,axis in zip(m,axes,strict=True))*z[i]**2*z[j]**2
                  for i,j in product(range(width),repeat=2) if i<j)
        return np.asarray((full,direction,diagonal,mixed))
    for j,m in enumerate(masses):
        check=np.zeros(4)
        for c,s in zip(rays[::2],rays[1::2],strict=True):
            for a,b,alpha in PHASES:
                phase=a*c+b*s
                check+=2*alpha*np.abs(actual(phase-phi@phase,m)-actual(phase,m))
        require(np.all(check<=mapped_strict[j]) and np.all(mapped_strict[j]<=mapped[j]),
                "Exact finite-ray checks exceeded spectral moment bound")
    return {"passed":True,"exact_rational_phase_moments":len(vectors)*len(powers),"endpoint_upper_checks":8}


def run_fast_side(side,lib,args,center,input_row,stationary,weights,model):
    source,gram,manifest,receipt=input_row
    print(center,side,"independently verified Gram assembly",flush=True)
    rounded=stationary.copy()
    high=stationary.copy()
    signal_hi=np.zeros_like(high)
    low,rad,signal_lo,signal_rad=(np.zeros_like(high) for _ in range(4))
    for b,x in enumerate(receipt["bands"]):
        plane=source/manifest["moments"][b]["file"]
        bundle=gram/f"band-{b:02}.npy"
        require(digest(plane)==x["stored_plane_sha256"]==manifest["moments"][b]["sha256"]
                and digest(bundle)==x["bundle_sha256"],"Decoded stored or compensated Gram changed")
        rounded+=weights[b]*np.load(plane,mmap_mode="r")
        band=np.load(bundle,mmap_mode="r")
        lib.tdcii_cov_dense_add(DIM*DIM,high,low,rad,*band,float(weights[b]))
        lib.tdcii_cov_dense_add(DIM*DIM,signal_hi,signal_lo,signal_rad,*band,float(weights[b]))
    rounded=(rounded+rounded.T)*.5
    native=DenseGaussian.factor(rounded)
    factor=native if side=="A" else DenseGaussian(blocked_factor(rounded,native.scale,block_size=160)[0],native.scale)
    factor_parts=factor_product(factor.lower)
    inv=solve_triangular(factor.lower,np.eye(DIM),lower=True,check_finite=False)
    inv_rows,inv_radius=inverse_residual(factor.lower,inv)
    spectral,spectral_summary=source_spectral_bound(lib,factor,inv,inv_rows,inv_radius,
                                                     (signal_hi,signal_lo,signal_rad))
    del signal_hi,signal_lo,signal_rad
    print(center,side,"source second moments enclosed",flush=True)
    metrics={}
    endpoints={}
    empty=np.zeros_like(rounded)
    names,axes,probes,masses,q=model
    for name,parts in (("factor_only",(rounded,empty,empty)),("combined",(high,low,rad))):
        r,e=OLD["compensated_residual"](lib,parts,factor,*factor_parts)
        center_r,radius=symmetrize(r,e)
        g,g_r,stats=congruence(inv,inv_rows,inv_radius,center_r,radius)
        eta=stats["certified_congruence_frobenius"]
        nonlinear=nonlinear_remainder(eta)
        scaled=fast_endpoints(axes,probes,masses,q,lower_half(g),lower_half(g_r),nonlinear,spectral)
        metrics[name]={**stats,"nonlinear_action_operator_upper":float(nonlinear)}
        endpoints[name]={"endpoints":{label:{family:{"positive_q_lower":float(q[i,j]),
            "conditional_whitening_upper_over_q_lower":float(scaled[i,j]),
            "whitening_allocation_passed":bool(scaled[i,j]<=BUDGET)} for j,family in enumerate(FAMILIES)}
            for i,label in enumerate(names)}}
    return {"bank_manifest_sha256":receipt["bank_manifest_sha256"],"gram_receipt_sha256":digest(gram/"receipt.json"),
            "factor_representation_sha256":array_pin(factor.lower),"scale_sha256":array_pin(factor.scale),
            "represented_inverse_residual_frobenius":float(inv_radius),
            "source_second_moment_enclosure":spectral_summary,"matrix_enclosures":metrics,
            "local_endpoint_enclosures":endpoints}


def run(args,lib,compiled):
    began=perf_counter()
    plan=read(PLAN)
    registration=read(args.registration)
    require(plan["schema"]=="tdcii-v193-step065a-spatial-whitening-recheck-v1"
            and registration["runner_sha256"]==digest(Path(__file__))
            and registration["direct_source_sha256"]==digest(DIRECT)
            and registration["schema"]=="tdcii-v193-step065a-spatial-moment-whitening-freeze-v1"
            and registration["native_sha256"]==compiled["c_source_sha256"]
            and registration["protocol_sha256"]==digest(PLAN)
            and registration["known_answer_sha256"]==digest(args.known_answer_receipt)
            and registration["pair"]=="spatial-replacement"
            and not plan["new_observation_draws"] and not plan["held_out_physical_confirmation_opened"]
            and plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"]==BUDGET,
            "Incomplete freeze")
    for item, value in plan["pinned_files"].items():
        require(digest(Path(item))==value,"Frozen input changed: "+item)
    center=f"a-{args.ordinal:03d}"
    require(center in plan["centers"],"Outside four preregistered centers")
    known={"direct_checks":known_answer(lib),"second_moment_checks":verify_fast_known_answer()}
    require(known==read(args.known_answer_receipt)["known_answer"],"Synthetic known answer changed")
    inputs=archived_inputs(args,registration,plan)
    history,_,_=REF["history"](args.ordinal)
    theta=np.asarray(history["center"]["theta"])
    model=build_model(theta,history)
    stationary,weights=OLD["centered_stationary"](theta,inputs["A"][2])
    results={}
    for side in "AB":
        results[side]=run_fast_side(side,lib,args,center,inputs[side],stationary,weights,model)
    return {"schema":"tdcii-v193-step065a-moment-whitening-v1","center":center,
            "protocol_sha256":digest(PLAN),"runner_sha256":digest(Path(__file__)),
            "registration_sha256":digest(args.registration),"native":compiled,"direct_source_sha256":digest(DIRECT),
            "known_answer":known,"pair":registration["pair"],"banks":results,
            "stationary_sha256":array_pin(stationary),"represented_weights":weights.tolist(),
            "sources_each":218547,"coefficient_batches_each":720,"phase_rays_each_source":4,
            "endpoint_hypotheses":6,"endpoint_families":list(FAMILIES),
            "conditional_covariance_should_be_positive":True,
            "full_absolute_forward_budget_certified":False,"eligible_to_start_52":False,
            "scope":"Independent endpoint-specific conditional moment envelope with signed first-order whitening and contractive inverse. The seven Gram planes count every decoded source; no raw source phase multiplication. Factor-only and full decoded compensated covariance targets. Historical source provenance, physical stationary generation, waveform/input precision and endpoint summation remain outside scope.",
            "original_whitening_allocation":BUDGET,"original_total_relative_gate":1e-10,
            "original_sha256_gate_passed":False,"formal_52_started":False,"new_observation_draws":0,
            "held_out_physical_confirmation_opened":False,"sealed_streams":plan["sealed_streams"],
            "legacy_sampling":plan["legacy_sampling"],"wall_seconds":perf_counter()-began}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--gram-a",type=Path)
    p.add_argument("--gram-b",type=Path)
    p.add_argument("--ordinal",type=int)
    p.add_argument("--registration",type=Path)
    p.add_argument("--known-answer-receipt",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--known-answer",action="store_true")
    args=p.parse_args()
    require(not args.out.exists(),"Do not overwrite a receipt")
    native=Path(__file__).with_name("tdcii_cov_eft.c")
    if not native.exists():
        native=S/native.name
    lib,compiled=PART["native_engine"](native,args.out.with_suffix(".dylib"))
    result=({"known_answer":{"direct_checks":known_answer(lib),"second_moment_checks":verify_fast_known_answer()},"native":compiled,"runner_sha256":digest(Path(__file__))}
            if args.known_answer else run(args,lib,compiled))
    write(args.out,result)


if __name__=="__main__":
    main()
