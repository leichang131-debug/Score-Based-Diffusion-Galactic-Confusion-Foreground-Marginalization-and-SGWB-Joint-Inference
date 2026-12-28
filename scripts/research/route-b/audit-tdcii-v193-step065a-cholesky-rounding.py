#!/usr/bin/env python3
"""Signed covariance/Cholesky enclosures on decoded inputs in four frozen charts."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor


S=Path("scripts/research/route-b")
HERE=Path(__file__).resolve().parent
PART=runpy.run_path(str(HERE/"audit-tdcii-v193-step065a-covariance-rounding.py"))
LOCAL=runpy.run_path(str(S/"replay-tdcii-v193-step065a-precise-delay-local-bounds.py"))
REF=runpy.run_path(str(S/"verify-tdcii-v193-step065a-rebuild-canary.py"))
PLAN=PART["PLAN"]
PREVIOUS=PART["PREVIOUS"]
CONFS=PART["CONFS"]
DIM=PART["DIM"]
CHART_BUDGET=PART["CHART_BUDGET"]
BLOCK=PART["RESIDUAL_BLOCK"]
up, down, require, read, write, digest, gamma, frob, split, outward=(
    PART[x] for x in ("up","down","require","read","write","digest","gamma","frob_upper",
                      "split_product","outward_nonnegative"))
positive_sum=PART["positive_sum"]
FAMILIES=("full","direction","diagonal","mixed")


def array_pin(x):
    return sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest()


def read_gram(root, label, registration):
    receipt=read(root/"receipt.json")
    require(receipt["schema"]=="tdcii-v193-step065a-history-compensated-Gram-v1",
            "Invalid Gram receipt")
    require(receipt["protocol_sha256"]==digest(PLAN)
            and receipt["registration_sha256"]==registration["gram_registration_sha256"]
            and receipt["runner_sha256"]==digest(HERE/"audit-tdcii-v193-step065a-covariance-rounding.py")
            and receipt["known_answer"]["passed"] and receipt["label"]==label,
            "Gram implementation or input is unbound")
    require(receipt["batches"]==720 and receipt["sources"]==218547 and
            [r["band"] for r in receipt["bands"]]==list(range(7)), "Partial Gram")
    return receipt


def centered_stationary(theta, bank):
    weights_mod=runpy.run_path(str(S/"measure-tdcii-v193-step063-information.py"))
    stationary=runpy.run_path(str(S/"verify-tdcii-v193-step0603-reference.py"))["dense_band_periodic"]
    kernel,table=REF["load"](REF["KERNEL"]),REF["load"](REF["SPECTRAL"])
    h0=table["hubble_si"].item()
    power=weights_mod["target_band_power"](kernel["band_edges_hz"],theta[2:6],h0,
              float(kernel["reference_frequency_hz"]),int(kernel["quadrature_order"]))
    weights=power[kernel["populated_band_indices"]]/kernel["uncut_catalogue_power"]
    spectra=sum(weights_mod["stationary_component_psds"](table,theta,h0).values())
    cfg=read(CONFS/"protocol.json")
    layout=cfg["layout"]
    matrix=stationary(spectra.conj()/(2*layout["cadence_s"]),layout["raw_samples_per_day"],
                     layout["fft_samples"],np.asarray(bank["frequency_bins"]))
    require(matrix.shape==(DIM,DIM) and np.isfinite(matrix).all()
            and np.all(np.isfinite(weights)) and np.all(weights>=0),"Invalid frozen covariance")
    return matrix,weights


def compensated_residual(lib, directory, center, factorhi, factorlo, factorrad):
    n=len(center.scale)
    signed,error=(np.empty((n,n)) for _ in range(2))
    lib.tdcii_cov_scaled_residual(n,signed,error,center.scale,*directory,factorhi,factorlo,factorrad)
    require(np.isfinite(signed).all() and np.isfinite(error).all() and np.all(error>=0),
            "Nonfinite signed scaled residual")
    return signed,error


def residual_parts(lib, triangle, floored, compensated):
    """Part-dependent signed residuals and certified outward matrix radii."""
    n=len(triangle.scale)
    factorH,factorL,factorE=(np.empty((n,n)) for _ in range(3))
    lowerT=np.ascontiguousarray(triangle.lower.T)
    for j in range(0,n,BLOCK):
        stop=min(j+BLOCK,n)
        # Compute each signed term against full rows. The common scaling by
        # positive rounded diag roots is algebraically exact if the target
        # Cholesky is defined in that fixed chart.
        h,l,e=split(lowerT[:,j:stop], lowerT)
        factorH[j:stop],factorL[j:stop],factorE[j:stop]=h,l,e
    same=np.zeros_like(floored)
    factor_resid=compensated_residual(lib,(floored,same,same),triangle,factorH,factorL,factorE)
    physical_resid=compensated_residual(lib,compensated,triangle,factorH,factorL,factorE)
    return factor_resid,physical_resid


def inverse_certificate(L):
    # Existing conservative enclosure is used only as a multiplier on the
    # already compensated signed residual, not on unrelated large matrices.
    return LOCAL["inverse_certificate"](L)


def inverse_scaled_bound(inv, inv_resid, signed, interval):
    """Enclose T E Tᵀ, T=exact inverse. The two signed products are BLAS."""
    n=len(inv)
    one=matmul(inv,signed)
    two=matmul(one,inv.T)
    # Both signed products use coordinatewise nonnegative majorants with the
    # absolute decoded operands. The incoming residual interval is propagated
    # here directly. Loss through dividing by the inverse residual is small.
    ai=np.abs(inv)
    g=gamma(2*n+6)
    positive_left=outward(matmul(ai,np.abs(signed)),2*n+4)
    positive_right=outward(matmul(np.abs(one),ai.T),2*n+4)
    second=outward(matmul(positive_left,ai.T),2*n+4)
    input_left=outward(matmul(ai,interval),2*n+4)
    input_error=outward(matmul(input_left,ai.T),2*n+4)
    residual_error=outward(g*(positive_right+second)+input_error,12)
    approx=frob(two)
    arithmetic=frob(residual_error)
    joint=outward((approx+arithmetic)/down(1-inv_resid)**2,10)
    symmetric=outward((frob(two-two.T)+2*arithmetic)/down(1-inv_resid)**2,10)
    return {"scaled_residual_frobenius_upper":float(outward(frob(signed)+frob(interval),5)),
            "signed_inverse_scaled_observed_frobenius":float(approx),
            "inverse_scaled_maximum_absolute_point":float(np.max(np.abs(two))),
            "inverse_scaled_multiply_enclosure_frobenius":float(arithmetic),
            "inverse_scaled_frobenius_upper":float(joint),
            "symmetry_rounding_enclosure_frobenius":float(symmetric),
            "inverse_residual_frobenius_upper":float(inv_resid)}


def chol_forward(eta):
    """Uniform forward perturbation from a symmetric Frobenius residual bound."""
    require(0<=eta<1,"Could not certify positive scaled target")
    lm=down(1-eta)
    root=down(math.sqrt(lm))
    # W(t)=chol(I+tG): ||W^-1||² <= 1/(1-e) uniformly, and the
    # lower/half-diagonal extraction of a symmetric matrix is a
    # Frobenius contraction. Integrate W' = W · phi(W^-1 G W^-T).
    rel=outward(up(math.sqrt(up(1+eta)))*eta/lm,12)
    whitening=outward(rel/root,8)
    return {"minimum_relative_covariance_eigenvalue_lower":float(lm),
            "cholesky_difference_from_identity_frobenius_upper":float(rel),
            "relative_whitening_action_norm_upper":float(whitening)}


def endpoint_q_lower(q_geometry, frames, probes, masses):
    """Same original model q, reconstructed positive lower enclosures."""
    dim=frames.shape[1]
    gamma_d=gamma(2*dim+5)
    mul=lambda x,y: matmul(x,y)
    gxy=np.abs(mul(frames,frames.T))
    norms=LOCAL["norm"](frames)
    sq=np.maximum(0.,down(gxy-outward(gamma_d*norms[:,None]*norms[None,:],8)))
    kernel=np.maximum(0.,down(sq**4/(1+gamma(10))))
    full=np.maximum(0.,down(np.sum((masses@kernel)*masses,axis=1)/(1+gamma(4*len(frames)+20))))
    probe_mod=np.abs(mul(frames,probes.T))
    tail=outward(gamma_d*norms[:,None]*LOCAL["norm"](probes)[None,:],8)
    vals=np.maximum(0.,down(np.maximum(0.,down(probe_mod-tail))**4/(1+gamma(10))))
    direction=np.maximum(0.,down(np.sum((masses@vals)**2,axis=1)/(1+gamma(4*len(frames)+120))))
    diag_low=np.maximum(0.,down((masses@(frames**4))/(1+gamma(2*len(frames)+12))))
    diag=np.maximum(0.,down(np.sum(diag_low**2,axis=1)/(1+gamma(2*dim+12))))
    diag_hi=np.nextafter(np.sum(q_geometry["diag_model_upper"]**2,axis=1)/(1-gamma(2*dim+12)),np.inf)
    gram=np.maximum(0.,down(mul(frames**2,(frames**2).T)/(1+gamma(2*dim+12))))
    coord=np.maximum(0.,down(np.sum((masses@gram**2)*masses,axis=1)/(1+gamma(4*len(frames)+25))))
    mixed=np.maximum(0.,down(.5*down(coord-diag_hi)))
    q=np.stack((full,direction,diag,mixed),axis=1)
    require(np.all(q>0),"A denominator q lower enclosure is not positive")
    return q


def readonly_source_energy(bank_root, bank, triangle, weights, inv, rr):
    """All 218547 source norm fourth moments bounded from covariance and RHS."""
    n=len(triangle.scale)
    sharp=[]; maxbound=0.
    seen=0
    # Each row has at most its sparse support. The induced operator restricted
    # to that support is computed via its exact inverse residual enclosure.
    # At least 720 phase batches remain in the denominator.
    for rec in bank["coefficient_files"]:
        path=bank_root/rec["file"]
        require(digest(path)==rec["sha256"],"Changed source bytes after Gram")
        with np.load(path,allow_pickle=False) as f:
            c,s,cols=(f[k] for k in ("cosine","sine","columns"))
        seen+=len(c)
        pre=triangle.scale[cols]
        weight=math.sqrt(weights[rec["band_index"]])
        c=c/pre*weight
        s=s/pre*weight
        invs=np.ascontiguousarray(inv[:,cols].T)
        # Direct A/B independently whiten rows with distinct prepared
        # Cholesky charts. Norm error folds in left inverse closure and doubles
        # the dot budget for the scaled inputs and phase addition.
        ic,sc=matmul(c,invs),matmul(s,invs)
        support=frob(invs)
        for raw,white,alpha,rounding_ref in (
                (c,ic,.25,c),(c+s,ic+sc,.0625,np.abs(c)+np.abs(s)),
                (s,sc,.25,s),(c-s,ic-sc,.0625,np.abs(c)+np.abs(s))):
            raw_norm=LOCAL["norm"](rounding_ref)
            white_norm=LOCAL["norm"](white)
            u=gamma(2*len(cols)+20)
            # Sparse support and signed direct solves yield a substantially
            # tighter H bound than a global Cauchy norm for the entire chart.
            e=outward((rr*white_norm+u*support*raw_norm)/down(1.-rr),12)
            whole=outward(white_norm+e,3)
            sharp.append(positive_sum((alpha*outward(whole**4,11)).tolist()))
            maxbound=max(maxbound,float(np.max(whole,initial=0.)))
    require(seen==218547,"Incomplete source action denominator")
    return {"source_actions":seen,"four_phase_rays_per_source":4,
            "H_upper_decoded_source_chart":positive_sum(sharp),
            "maximum_phase_ray_norm_upper":maxbound}


def endpoint_bounds(forward,h,axes,probes,q):
    # For each phase ray w, ||w'−w|| <= eta_w ||w||. The Frobenius
    # tensor norm is multiplicative on rank-one tensor products so a
    # telescoping four-factor identity gives (1+eta_w)^4−1. The
    # diagonal and strict-upper projections are norm contractions. The
    # directional operator has norm bounded by sqrt(sum ||p||^8).
    p=forward["relative_whitening_action_norm_upper"]
    term=outward(p*(4.+p*(6.+p*(4.+p))),12)
    total=outward(term*h,8)
    factor=outward(math.sqrt(positive_sum((LOCAL["norm"](probes)**8).tolist())),12)
    out=outward(2.*total/np.sqrt(q)*np.array([1.,factor,1.,1.])[None,:],16)
    return out, {"tensor_frobenius_absolute_upper":float(total),"directional_map_operator_upper":float(factor)}


def model_theory(archive,theta):
    state=REF["load"](REF["FRAMES"])["f395-0__axis"]
    axes=state.reshape(-1,state.shape[-1])
    cfg=read(CONFS/"protocol.json")
    names=[f"{arm}-{seed}" for arm in cfg["method_arms"] for seed in cfg["seeds"]]
    methods=runpy.run_path(str(S/"verify-tdcii-v193-step065-stress-tensor.py"))
    masses=np.array([methods["checkpoint_weights"](
           PREVIOUS.parent/"v193-step064"/f"model-f395-0-{name}.npz",theta,state.shape[0]) for name in names])
    require(np.all(masses>=0),"Expected nonnegative frozen model masses")
    source=cfg["physical_runner"]
    rng=LOCAL["rng"](source["tail_projection_root"],source["root_roles"]["diagnostic_projection"])
    probes=rng.standard_normal((24,DIM))[:,np.arange(DIM)]
    probes=probes/np.linalg.norm(probes,axis=1,keepdims=True)
    require(LOCAL["array_sha"](probes)==archive["custody"]["source_and_model_custody"]["independent_probe_sha256"]["f395-0"],
            "Frozen directions changed")
    geometry=LOCAL["model_geometry"](axes,probes,masses)
    q=endpoint_q_lower(geometry,axes,probes,masses)
    return names,axes,probes,q


def side_run(args, lib, center, plan, registration, label, source, gram_root, stationary, weights, problem):
    phase=read_gram(gram_root,label,registration)
    manifest=source/"source-bank.json"
    j=read(manifest)
    require(digest(manifest)==phase["bank_manifest_sha256"] and
            digest(manifest)==digest(PREVIOUS/"producers"/f"{label.lower()}-source-bank.json"),
            "Bad compensated-input authentication")
    names,axes,probes,q=problem
    rounded=stationary.copy()
    hi=stationary.copy()
    lo,rad=(np.zeros((DIM,DIM)) for _ in range(2))
    for rec in phase["bands"]:
        b=rec["band"]
        f=gram_root/f"band-{b:02}.npy"
        require(digest(f)==rec["bundle_sha256"],"Compensated Gram artifact changed")
        marker=j["moments"][b]
        original=source/marker["file"]
        require(digest(original)==rec["stored_plane_sha256"]==marker["sha256"],"Original plane changed")
        p=np.load(original,mmap_mode="r")
        rounded+=weights[b]*p
        compensated=np.load(f,mmap_mode="r")
        lib.tdcii_cov_dense_add(DIM*DIM,hi,lo,rad,*compensated,float(weights[b]))
        del p,compensated
    rounded=(rounded+rounded.T)*.5
    nat=DenseGaussian.factor(rounded)
    if label=="B":
        planned=DenseGaussian(blocked_factor(rounded,nat.scale,block_size=160)[0],nat.scale)
    else:
        planned=nat
    # Explicit symmetrization of the represented stationary matrix is a
    # covariance convention. Both off-diagonal residuals individually enclose
    # the symmetric target and are averaged with outward addition guards.
    factor_only,complete=residual_parts(lib,planned,rounded,(hi,lo,rad))
    del stationary,lo,hi,rad,rounded
    inv,r_inv=inverse_certificate(planned.lower)
    rows={}
    for name,(state,error) in (("factor_against_represented_covariance",factor_only),
                               ("full_compensated_foreground_plus_represented_stationary",complete)):
        mid=(state+state.T)*.5
        outward_error=outward(.5*(error+error.T)+gamma(3)*.5*(np.abs(state)+np.abs(state.T)),8)
        measured=inverse_scaled_bound(inv,r_inv,mid,outward_error)
        measured["forward"]=chol_forward(measured["inverse_scaled_frobenius_upper"])
        rows[name]=measured
        del mid,outward_error
    nerr=outward(frob(complete[0]-factor_only[0])+frob(complete[1])+frob(factor_only[1]),12)
    del factor_only,complete
    print(center,label,"Cholesky enclosures complete; propagating",flush=True)
    energy=readonly_source_energy(source,j,planned,weights,inv,r_inv)
    endpoints={}
    for estimand,row in rows.items():
        ub,extras=endpoint_bounds(row["forward"],energy["H_upper_decoded_source_chart"],axes,probes,q)
        row["tensor_bound"]=extras
        endpoints[estimand]={
            model:{family:{"whitening_relative_upper_over_positive_q":float(ub[i,k]),
                           "q_model_norm_squared_lower":float(q[i,k]),
                           "within_original_whitening_allocation":bool(ub[i,k]<=CHART_BUDGET)}
                   for k,family in enumerate(FAMILIES)}
            for i,model in enumerate(names)}
    return {"bank":label,"bank_manifest_sha256":digest(manifest),
            "compensated_Gram_evidence_sha256":digest(gram_root/"receipt.json"),
            "factor_style":"native Cholesky" if label=="A" else "blocked upper panel Cholesky",
            "factor_sha256":array_pin(planned.lower),"scale_sha256":array_pin(planned.scale),
            "factor_min_diag":float(np.min(planned.lower.diagonal())),
            "weighted_covariance_change_frobenius_upper_in_equilibrated_chart":float(nerr),
            "covariance_and_factor_rounding":rows,"independent_all_source_H":energy,
            "all_source_endpoint_whitening_upper":endpoints}


def synthetic_chol(lib):
    from decimal import Decimal as Dec, localcontext
    rng=np.random.default_rng(0)
    n=12
    A=np.tril(rng.standard_normal((n,n))*.125)+np.eye(n)
    diag=np.ldexp(np.ones(n),np.arange(n)%7)
    V=(A*diag[:,None])@(A*diag[:,None]).T
    # Represented V SPD by its independently enclosed relation to rounded L.
    fac=DenseGaussian.factor(V)
    h,l,rad=split(fac.lower.T,fac.lower.T)
    signed,err=compensated_residual(lib,(V,np.zeros_like(V),np.zeros_like(V)),fac,h,l,rad)
    probe_count=0
    f=Fraction.from_float
    for i in range(n):
        for j in range(n):
            elem=f(V[i,j])/f(fac.scale[i])/f(fac.scale[j])
            elem-=sum(f(a)*f(b) for a,b in zip(fac.lower[i],fac.lower[j],strict=True))
            require(abs(elem-f(signed[i,j]))<=f(err[i,j]),"Cholesky signed residual missed rational known answer")
            probe_count+=1
    inv,r=inverse_certificate(fac.lower)
    metric=inverse_scaled_bound(inv,r,signed,err)
    bd=chol_forward(metric["inverse_scaled_frobenius_upper"])
    # Independently compute exact Cholesky to 90 decimal digits on the same
    # decoded inputs via scalar Decimal entries.
    with localcontext() as context:
        context.prec=90
        exact=[[Dec(0)]*n for _ in range(n)]
        for i in range(n):
            for j in range(i+1):
                value=Dec(float(V[i,j]))/Dec(float(fac.scale[i]))/Dec(float(fac.scale[j]))
                v=value-sum(exact[i][k]*exact[j][k] for k in range(j))
                exact[i][j]=v.sqrt() if i==j else v/exact[j][j]
        ref=(np.array(exact,dtype=np.longdouble)).astype(float)
        change=solve_triangular(fac.lower,ref,lower=True)-np.eye(n)
        require(frob(change)<=bd["cholesky_difference_from_identity_frobenius_upper"],
                "Independent Cholesky escaped uniform enclosure")
    return {"rational_signed_residual_checks":probe_count,"decimal_cholesky_dps":90,
            "outward_enclosure_passed":True,"synthetic_forward_enclosure":bd}


def run(args):
    start=perf_counter()
    p=read(PLAN)
    registry=read(args.registration)
    cfile=HERE/"tdcii_cov_eft.c"
    require(registry["runner_sha256"]==digest(Path(__file__)) and
            registry["native_sha256"]==digest(cfile) and registry["protocol_sha256"]==digest(PLAN)
            and registry["known_answer_sha256"]==digest(args.known_answer_receipt),
            "This enclosure was not registered before use")
    require(p["schema"]=="tdcii-v193-step065a-historical-common-bias-v1" and
            not p["new_observation_draws"] and not p["held_out_physical_confirmation_opened"]
            and p["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"]==CHART_BUDGET,
            "Wrong or unsealed protocol")
    for path,h in p["pinned_files"].items():
        require(digest(Path(path))==h,"Frozen artifact changed: "+path)
    center=f"a-{args.ordinal:03d}"
    require(center in p["centers"],"Outside four preregistered parameters")
    dirs={"A":args.source,"B":args.reference}
    grams={"A":args.gram_a,"B":args.gram_b}
    archive,_,_=REF["history"](args.ordinal)
    theta=np.asarray(archive["center"]["theta"])
    theory=model_theory(archive,theta)
    lib,meta=PART["native_engine"](cfile,args.out.with_suffix(".dylib"))
    test=synthetic_chol(lib)
    require(test==read(args.known_answer_receipt)["known_answer"],"Known answer provenance differs")
    matrix,weights=centered_stationary(theta,read(dirs["A"]/"source-bank.json"))
    entries={}
    for label in "AB":
        entries[label]=side_run(args,lib,center,p,registry,label,dirs[label],grams[label],
                                matrix,weights,theory)
    return {"schema":"tdcii-v193-step065a-history-covariance-cholesky-enclosures-v1",
            "protocol_sha256":digest(PLAN),"runner_sha256":digest(Path(__file__)),
            "registration_sha256":digest(args.registration),"center":center,
            "native":meta,"banks":entries,"weights":weights.tolist(),
            "represented_stationary_sha256":array_pin(matrix),
            "known_answer":test,"matrix_dimension":DIM,
            "original_whitening_relative_allocation":CHART_BUDGET,
            "original_total_relative_gate":1e-10,
            "conditional_estimand":"Symmetrized fixed decoded stationary matrix and represented band weights plus exact Gram of decoded sparse coefficients. Cholesky in same positive represented diagonal scale.",
            "scope":"Bounds decoded covariance accumulation, band weighting, binary64 equilibration and Cholesky factor construction separately. The conditional whitening effect is propagated to every frozen model endpoint via all represented source phase norms. No generation/uncertainty enclosure for the stationary FFT or spectral coefficients, catalogue, spatial response, upstream source production or missing historical coefficients. Endpoint and density arithmetic outside this whitening term is separately uncertified.",
            "complete_forward_budget_certified":False,
            "original_sha256_gate_passed":False,"formal_52_started":False,
            "new_observation_draws":0,"held_out_physical_confirmation_opened":False,
            "sealed_streams":p["sealed_streams"],"legacy_sampling":p["legacy_sampling"],
            "wall_seconds":perf_counter()-start}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--gram-a",type=Path)
    p.add_argument("--gram-b",type=Path)
    p.add_argument("--ordinal",type=int)
    p.add_argument("--registration",type=Path)
    p.add_argument("--known-answer-receipt",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--known-answer",action="store_true")
    a=p.parse_args()
    require(not a.out.exists(),"Do not overwrite evidence")
    if a.known_answer:
        lib,meta=PART["native_engine"](HERE/"tdcii_cov_eft.c",a.out.with_suffix(".dylib"))
        result={"known_answer":synthetic_chol(lib),"native":meta,
                "runner_sha256":digest(Path(__file__))}
    else:
        result=run(a)
    write(a.out,result)


if __name__=="__main__":
    main()
