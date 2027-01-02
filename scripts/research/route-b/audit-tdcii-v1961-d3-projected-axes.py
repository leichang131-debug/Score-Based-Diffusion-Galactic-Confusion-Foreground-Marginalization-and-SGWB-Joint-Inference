"""Certify registered D3 axes using an independently checked projected solve."""
import argparse
from fractions import Fraction
import csv
import json
import math
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065a_block_factor_product import dot_enclosure, known_answer as product_answer
from tdcii_v193_step065a_direction_contract import outward, quartic, sum_batches, twosum
from tdcii_v193_step065a_projected_rays import safe_norms
from tdcii_v193_step065a_full_contraction_vector import row_norm

BASE=runpy.run_path('scripts/research/route-b/audit-tdcii-v1961-d3-formal-axes.py')
DIMENSION=BASE['DIMENSION']; TINY=BASE['TINY']
RAY=BASE['method']()


def residual(axes, qhi, qlo, fhi, flo, full=False):
    """r = F_ref.T q − w with compensation; two independent matrix directions."""
    if full:
        # Both leading arrays retain 20 + 20 exact binary64 limb products.
        quantities = [dot_enclosure(a, b) for a,b in ((fhi,qhi),(fhi,qlo),(flo,qhi),(flo,qlo))]
        center, radius = np.zeros_like(axes.T), np.zeros_like(axes.T)
        for value, low, ra in quantities:
            one, tail=twosum(value,low)
            center, lost=twosum(center,one)
            radius=outward(radius+ra+abs(tail)+abs(lost)+16*TINY,12)
    else:
        center, radius=RAY.combine_dot(qhi.T, fhi, flo, True)
        second, second_rad=RAY.combine_dot(qlo.T, fhi, flo, True)
        center, tail=twosum(center,second)
        center, radius=center.T, outward(radius+second_rad+abs(tail)+16*TINY,12).T
    middle, tail=twosum(center,-axes.T)
    return middle, outward(radius+abs(tail)+16*TINY,12)


def rectangular(fhi,flo,axes):
    a=solve_triangular(fhi,axes.T,lower=True,trans='T',check_finite=False)
    b=np.zeros_like(a)
    for _ in range(2):
        center, _ = residual(axes,a,b,fhi,flo)
        corr=solve_triangular(fhi,-center,lower=True,trans='T',check_finite=False)
        a,t=twosum(a,corr)
        b,u=twosum(b,t)
        a,b=twosum(a,b+u)
    r1,e1=residual(axes,a,b,fhi,flo)
    r2,e2=residual(axes,a,b,fhi,flo,True)
    require(np.all(abs(r1-r2) <= outward(e1+e2, 8)), "Independent projected residual enclosures disagree")
    which=np.minimum(row_norm(outward(abs(r1)+e1,10).T),row_norm(outward(abs(r2)+e2,10).T))
    return a,b,which


def ratio_action(fhi,flo):
    # Auxiliary known-value check: residual evaluated with unknown input vector is prohibited.
    import mpmath as mp
    dims=len(fhi)
    known_axes=np.eye(dims)
    a,b,bound=rectangular(fhi,flo,known_axes)
    with mp.workdps(80):
        f=mp.matrix(fhi.tolist())+mp.matrix(flo.tolist())
        q=mp.matrix(a.tolist())+mp.matrix(b.tolist())
        raw=f.T*q-mp.eye(dims)
        require(all(mp.norm([raw[i,j] for i in range(dims)]) <= mp.mpf(float(bound[j])) for j in range(dims)),
                "Exact high-precision rectangular residual escaped both-route check")
    return dict(passed=True, maximum_radius=float(bound.max()))


require, read, write, sha, array_sha = (BASE[k] for k in ("require", "read", "write", "sha", "array_sha"))
stage = Path("scripts/research/route-b")
base=runpy.run_path(str(stage/"verify-tdcii-v193-step065a-stationary-dominance.py"))
core=base["CORE"]
original=core["OLD"]
upper, down, frob, gamma = (core[k] for k in ("upper","down","frob","gamma"))
gemm = GEMM = original["matmul"]
up = core["up"]
CORE=core
tiny=np.nextafter(0.,1.)

def enclosed_product(a,b):
    n=a.shape[1]
    point=gemm(a,b)
    # With gamma bound g, exact absolute dot ≤ (abs GEMM+underflow)/(1−g).
    # Keep a scalar underflow term for n products and n additions.
    g=gamma(2*n+8)
    under=(8*n+8)*tiny
    error=upper((g*gemm(abs(a),abs(b))+under)/down(1-g),16)
    return point,error

def triangular_residual(inv,l):
    p,r=enclosed_product(inv,l)
    diag=np.arange(len(p))
    p[diag,diag],lost=core["two_sum"](p[diag,diag], -1.)
    r[diag,diag]=upper(r[diag,diag]+np.abs(lost),8)
    val=upper(np.abs(p)+r,8)
    rows=safe_norms(val)
    defect=float(upper(math.hypot(*rows),24))
    return rows,defect,float(frob(p)),float(frob(r))

def certify_stationary(lib, cov):
    start, t=perf_counter(),{}
    d=DenseGaussian.factor(cov)
    t["chol"]=perf_counter()-start
    point, radius=enclosed_product(d.lower,d.lower.T)
    zeros=np.zeros_like(cov)
    residual, rerror=original["compensated_residual"](lib,(cov,zeros,zeros),d,point,zeros,radius)
    residual,rerror=core["symmetrize"](residual,rerror)
    t["scaled_residual"]=perf_counter()-start-sum(t.values())
    bound=float(upper(frob(residual)+frob(rerror),12))
    inv=solve_triangular(d.lower,np.eye(len(cov)),lower=True,check_finite=False)
    _,rho,_,_=triangular_residual(inv,d.lower)
    require(0 <= rho < 1, "Stationary inverse preconditioning defect needs compensation")
    inv_bound=float(upper(frob(inv)/down(1-rho),12))
    eta=float(upper(inv_bound*inv_bound*bound,12))
    t["inv_and_enclosure"]=perf_counter()-start-sum(t.values())
    require(0 <= eta < 1, "Stationary positive definiteness needs compensation")
    return {"positive_definite":True,"preconditioned_min_eigen_lower":float(down(1-eta)),
            "preconditioned_covariance_residual_frobenius_upper":eta,"inverse_left_defect_frobenius_upper":rho,
            "inverse_frobenius_upper":inv_bound,"covariance_residual_frobenius_upper":bound,
            "dimension":len(cov),"timing_s":t,"wall_seconds":perf_counter()-start}

def known():
    a=np.array([[1.,2**-53,.3,-.2],[-1.,2**-60,3.4,0.],
                [124.,2**-45,0.,.4],[.7,0.,-.55,1.3],[1e-65,-3.6,8.2,1.]])
    b=a[:,::-1].copy()
    p,r=enclosed_product(a.T,b)
    errors=[]
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            exact=sum(Fraction(x)*Fraction(y) for x,y in zip(a.T[i],b[:,j],strict=True))
            e=abs(Fraction(p[i,j])-exact)
            require(e <= Fraction(r[i,j]), "Exact dyadic product escaped ordinary companion")
            errors.append(float(e/Fraction(r[i,j])))
    return {"checked":len(errors),"worst_fraction":max(errors)}



SCRIPTS = Path("scripts/research/route-b")
AXES_PROTOCOL = BASE["CONFIG"] / "v1961-d3-admission/axes-protocol.json"
PROJECTED_PROTOCOL = AXES_PROTOCOL.with_name("projected-axes-protocol.json")
BASE_FILE = SCRIPTS / "audit-tdcii-v1961-d3-formal-axes.py"
LIMITS, LAYOUT = BASE["LIMITS"], BASE["LAYOUT"]
known_product = known


def split_leading(a,bits):
    _,k=np.frexp(np.max(np.abs(a),axis=0))
    scaled=np.ldexp(a,-k)
    require(np.array_equal(np.ldexp(scaled,k),a),"Inexact column scale")
    high=np.ldexp(np.trunc(np.ldexp(scaled,bits)),-bits)
    require(np.all((high==0.)|(np.abs(scaled)<=2*np.abs(high))),"Sterbenz failed")
    return high,scaled-high,k

def ordinary_dot(a,b):
    n=a.shape[0]
    point=GEMM(a.T,b)
    g=gamma(2*n+8)
    # Nonnegative returned sum can be rounded low, so divide by (1-g).
    bound=upper((g*GEMM(abs(a).T,abs(b))+(8*n+8)*TINY)/np.nextafter(1-g,-np.inf),16)
    return point,bound

def one_limb_product(left, right, symmetric=False):
    n=len(left)
    bits=20
    require(0<n==len(right) and n*2**(2*bits)<2**53,"Exact high product bound failed")
    x,xt,ex=split_leading(left,bits)
    if symmetric:
        require(left is right,"Mismatched symmetric operands")
        y,yt,ey=x,xt,ex
    else:
        y,yt,ey=split_leading(right,bits)
    h=GEMM(x.T,y)
    l,r=np.zeros_like(h),np.zeros_like(h)
    p,b=ordinary_dot(x,yt)
    h,l,r=CORE["represented_sum"](h,l,r,p)
    r=up(r+b)
    if symmetric:
        h,l,r=CORE["represented_sum"](h,l,r,p.T)
        r=up(r+b.T)
    else:
        p,b=ordinary_dot(xt,y)
        h,l,r=CORE["represented_sum"](h,l,r,p)
        r=up(r+b)
    p,b=ordinary_dot(xt,yt)
    h,l,r=CORE["represented_sum"](h,l,r,p)
    r=up(r+b)
    return CORE["pack_product"](h,l,r,ex[:,None]+ey[None,:])


def evaluate(args, axes, bank, row, obs, policy, compensated_anchor=False):
    old = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step065a-repaired-chart-blocked.py"))
    engine, refinement = old["CORE"], old["FACTOR"]
    t = {}
    original_checks = BASE["known_answers"]()
    product_checks = product_answer()
    require(product_checks["passed"], "Inherited compensated dot fixture failed")
    fixture = np.array([[1., 2.**-53, -.25], [-1., 2.**-60, .75], [.3, -.125, .5]])
    gram = one_limb_product(fixture, fixture, symmetric=True)
    for i, j in np.ndindex(gram[0].shape):
        target = sum(Fraction(x)*Fraction(y) for x, y in zip(fixture[:, i], fixture[:, j], strict=True))
        require(abs(target-Fraction(gram[0][i, j])-Fraction(gram[1][i, j])) <= Fraction(gram[2][i, j]),
                "One-limb Gram fixture escaped enclosure")
    known = ratio_action(np.array([[1., 0, 0], [.7, 1e-6, 0], [-.125, .13, 1.4]]),
                         np.tril(np.array([[1.,0,0], [-.0004,.001,0], [1.,.3,-1.]]))*1e-20)
    with TemporaryDirectory(dir=args.scratch, prefix=f"{row['id']}-projected-") as folder:
        lib,_=old['RAYS']['native_library'](Path(folder)/'native.json')
        positive_fixture = certify_stationary(lib, np.array([[2., .375], [.375+2**-40, 1.]]))
        require(positive_fixture["preconditioned_min_eigen_lower"] > 0, "Stationary positivity fixture failed")
        try:
            certify_stationary(lib, np.array([[1., 2.], [2., 1.]]))
        except (ValueError, np.linalg.LinAlgError):
            pass
        else:
            raise ValueError("Indefinite fixture passed stationary positivity")
        t0=perf_counter()
        stationary, weights=engine['OLD']['centered_stationary'](np.asarray(row['theta']),bank)
        require(array_sha(weights) == obs["foreground_weights_sha256"] and
                array_sha(stationary) == obs["stationary_sha256"], "Observation chart fingerprint changed")
        t['stationary']=perf_counter()-t0
        t0=perf_counter()
        try:
            positive = certify_stationary(lib, stationary)
            stationary_method = "absolute_companion"
        except (ValueError, np.linalg.LinAlgError):
            positive = old["STATIONARY"]["check_positive"](lib, stationary)
            stationary_method = "compensated_fallback"
        require(positive["positive_definite"] and positive["preconditioned_min_eigen_lower"] > 0,
                "Exact stationary covariance positivity could not be certified")
        t['positivity']=perf_counter()-t0
        print(f"{row['id']} stationary positivity via {stationary_method}",flush=True)
        t0=perf_counter()
        rounded=stationary.copy(); hi=stationary; lo=np.zeros_like(hi); rad=np.zeros_like(hi)
        for j,infile in enumerate(bank['moments']):
            old_plane=np.load(args.bank/infile['file'],allow_pickle=False,mmap_mode='r')
            fresh=np.load(args.bank/f'fine/band-{j:02d}.npy',allow_pickle=False,mmap_mode='r')
            require(old_plane.shape == (DIMENSION, DIMENSION) and
                    fresh.shape == (3, DIMENSION, DIMENSION), "Fine Gram shape changed")
            rounded+=weights[j]*old_plane
            lib.tdcii_cov_dense_add(DIMENSION**2,hi,lo,rad,*fresh,float(weights[j]))
        native=DenseGaussian.factor((rounded+rounded.T)*.5)
        del rounded
        t['assembly']=perf_counter()-t0
        t0=perf_counter(); inv=solve_triangular(native.lower,np.eye(DIMENSION),lower=True,check_finite=False)
        if compensated_anchor or not policy["fast_anchor_inverse"]:
            inv_rows, inv_radius, inverse_mid, inverse_rad = old["block_inverse_certificate"](inv, native.lower)
            anchor_method = "compensated_fallback"
        else:
            try:
                inv_rows, inv_radius, inverse_mid, inverse_rad = triangular_residual(inv, native.lower)
                require(0 <= inv_radius < 1, "Ordinary inverse bound is not contractive")
                anchor_method = "absolute_companion"
            except ValueError:
                inv_rows, inv_radius, inverse_mid, inverse_rad = old["block_inverse_certificate"](inv, native.lower)
                anchor_method = "compensated_fallback"
        lowtri = np.ascontiguousarray(native.lower.T)
        one_limb_active = policy["one_limb_anchor"] and not compensated_anchor
        if one_limb_active:
            product = one_limb_product(lowtri, lowtri, symmetric=True)
        else:
            product = dot_enclosure(lowtri, lowtri, symmetric=True)
        del lowtri
        t['anchor']=perf_counter()-t0
        print(f"{row['id']} projected factor anchor via {anchor_method}",flush=True)
        t0=perf_counter()
        fh,fl,correction,certificate=refinement['cholesky_reference']((hi,lo,rad),native.scale,native.lower,
                                                                     inv,inv_rows,inv_radius,product,lib)
        t['factor']=perf_counter()-t0
        pins = dict(decoded_high=array_sha(hi), decoded_low=array_sha(lo), decoded_radius=array_sha(rad),
                    factor_high=array_sha(fh), factor_low=array_sha(fl), scale=array_sha(native.scale))
        del hi,lo,rad,correction,inv,product,inv_rows
        eps=certificate['reference_left_relative_to_exact_factor_error_frobenius_upper']
        t0=perf_counter(); qh,ql,radius=rectangular(fh,fl,axes); t['rectangular']=perf_counter()-t0
        print(f"{row['id']} projected rectangular solve proved",flush=True)
        t0=perf_counter()
        require(0 <= eps < .01, "Projected solve requires a certified nearby exact positive factor")
        # In exact white coordinates h = ||F_ref^T q-a|| + eps*(||a||+||F_ref^T q-a||).
        # The common normalized foreground covariance is <= I. Therefore the
        # quartic root of the error's phase projection is <= (3/2)^(1/4) h.
        exact_chart_error=outward(radius+eps*(row_norm(axes)+radius)+32*TINY,18)
        fourth_root_error=outward(outward(np.sqrt(np.sqrt(1.5)),10)*exact_chart_error,14)
        pins.update(projected_q_hi=array_sha(qh), projected_q_lo=array_sha(ql))
        operator, low_limb = twosum(qh/native.scale[:,None], ql/native.scale[:,None])
        operator_rad=outward(abs(low_limb)+8*2.**-53*(abs(qh/native.scale[:,None])+abs(ql/native.scale[:,None]))+32*TINY,18)
        roster=RAY.verified(args.bank/bank['source_ids_file']['file'],bank['source_ids_file']['sha256'],True)
        seen=np.zeros(len(roster),dtype=bool); first=[]; second=[]; sentinels=0
        for batch,item in enumerate(bank['coefficient_files']):
            cols, raw_c, raw_s=RAY.checked_batch(args.bank,item,roster,seen,DIMENSION)
            sub=operator[cols]; sub_rad=operator_rad[cols]
            c,ca=RAY.project_axis(raw_c,sub,sub_rad,True)
            s,sa=RAY.project_axis(raw_s,sub,sub_rad,True)
            zero=np.zeros_like(c); w=float(weights[item['band_index']]); first.append(RAY.phase_reduce(quartic((c,ca,zero),(s,sa,zero),weight=w)))
            second.append(RAY.phase_reduce(RAY.independent_quartic(c,s,ca,sa,zero,zero,w)))
            if batch%90==0:
                # Independent native white-then-axis, enclosed by its own compensated solve residual.
                rhs=np.zeros((DIMENSION,2)); rhs[cols,0]=raw_c[0]/native.scale[cols]; rhs[cols,1]=raw_s[0]/native.scale[cols]
                y=solve_triangular(fh,rhs,lower=True,check_finite=False)
                for _ in range(2):
                    r=(RAY.dot(fh,y,True)[0]+RAY.enclosing_gemm(fl,y)[0])-rhs
                    y-=solve_triangular(fh,r,lower=True,check_finite=False)
                p,pa=RAY.project_axis(y.T,axes.T,np.zeros_like(axes.T),True)
                h,herr=RAY.dot(fh,y,True); l,lerr=RAY.enclosing_gemm(fl,y)
                mid,loss=twosum(h,l); rr, lost=twosum(mid,-rhs)
                residual_y=outward(abs(rr)+herr+lerr+abs(loss)+abs(lost)+32*TINY,16)
                # Do not use generic norm(F^-1): use the bounded projected solve vector q.
                span=outward(abs(qh)+abs(ql),10)
                e=outward(RAY.enclosing_gemm(residual_y.T,span)[0],4*DIMENSION+22)
                discrepancy=e + pa + row_norm(y.T)[:,None]*radius[None,:]
                discrepancy+=outward((16*2.**-53*np.abs(rhs).T)@span,4*DIMENSION+22)
                require(np.all(abs(p - np.vstack((c[:1], s[:1]))) <=
                               outward(discrepancy + np.vstack((ca[:1], sa[:1])) + 32*TINY, 32)),
                        "Whiten-first and projected sentinel intervals disagree")
                sentinels+=p.size
            if (batch+1) % 180 == 0:
                print(f"{row['id']}: {batch+1} / {BASE['BATCHES']} batches", flush=True)
        require(len(roster) == BASE['SOURCE_COUNT'] and seen.all() and sentinels == 4096,
                'Incomplete projected source roster or sentinel panel')
        v,a,_=sum_batches(first); q,b,_=sum_batches(reversed(second))
        def white(x,z):
            y=outward(np.sqrt(np.sqrt(outward(x+z,8))),8); h=fourth_root_error
            return outward(h*(4*y**3+h*(6*y*y+h*(4*y+h)))+32*TINY,30)
        gram=BASE['axis_geometry'](RAY,axes)
        arrays=dict(zip(BASE['LAYOUT'],(v,a,white(v,a),q,b,white(q,b),*gram),strict=True)); t['projection']=perf_counter()-t0

    numeric = dict(stationary_sha256=obs["stationary_sha256"],
                   foreground_weights_sha256=array_sha(weights), foreground_weights=weights.tolist(),
                   stationary_positivity=positive, stationary_method=stationary_method,
                   anchor_product_method="single_exact_limb" if one_limb_active else "compensated",
                   anchor_method=anchor_method, inverse_anchor_frobenius_upper=inv_radius,
                   inverse_anchor_midpoint_frobenius_upper=inverse_mid,
                   inverse_anchor_radius_frobenius_upper=inverse_rad, factor_proof=certificate,
                   two_route_projected_solve_residual_max=float(radius.max()),
                   projected_exact_white_radius_max=float(exact_chart_error.max()),
                   source_error_scope="exact decoded reconstructed bank", known_answers={"projected": known,
                       "original": original_checks, "positive_companion": known_product(),
                       "one_limb_exact_gram_checks": 9, "indefinite_stationary_rejected": True},
                   matrix_representation_sha256=pins, timing_s=t)
    return arrays, numeric, sentinels


def input_policy(args, mode):
    parent, change = read(AXES_PROTOCOL), read(args.proof)
    require(change["schema"] == "tdcii-v1961-d3-projected-proof-v1" and
            change["dense_pilot_protocol_sha256"] == sha(AXES_PROTOCOL) and
            change["projected_implementation_sha256"] == sha(__file__) and
            change["dense_implementation_sha256"] == sha(BASE_FILE) == parent["implementation_sha256"] and
            change["registry_sha256"] == sha(args.cohort) == parent["registry_sha256"] and
            change["limits"] == LIMITS and change["source_relative_error"] == 0,
            "Projected proof policy or endpoint thresholds changed")
    require(all(sha(p) == h for p, h in parent["frozen_inputs_sha256"].items()) and
            all(sha(p) == h for p, h in change["new_inputs_sha256"].items()),
            "Frozen numerical dependency changed")
    if mode == "run-center":
        require(args.center in change["projected_roster"], "This center was assigned a dense pilot")
    return change


def run_center(args, axes, row, intake, policy):
    started, cpu = perf_counter(), process_time()
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    bank, _ = BASE["frozen_bank"](args.bank)
    require(sha(args.bank/"source-bank.json") == intake["bank"]["bank_manifest_sha256"] and
            sha(args.bank/"fine/receipt.json") == intake["bank"]["fine_receipt_sha256"], "Wrong proof source bank")
    observation_path = args.cohort_work / "centers" / row["id"] / "receipt.json"
    observations = BASE["registered_observations"](observation_path, row, axes)
    payload, path = (args.out / f"{row['id']}-axes.{suffix}" for suffix in ("npz", "json"))
    require(not payload.exists() and not path.exists(), "Center has already produced a formal receipt")
    rejects = []
    for stronger in (False, True):
        try:
            values, numeric, sentinels = evaluate(args, axes, bank, row, observations, policy, stronger)
            labels = BASE["axis_passes"](values)
            bad = [label["axis"] for label in labels if not label["passed"]]
            if bad:
                rejects.append({"compensated_anchor": stronger, "endpoint_failures": bad, "numeric": numeric})
                continue
            break
        except (ValueError, np.linalg.LinAlgError) as issue:
            rejects.append({"compensated_anchor": stronger, "error": str(issue)})
    else:
        write(args.out / f"{row['id']}-projected-attempts.json",
              dict(schema="tdcii-v1961-d3-projected-noncertified-v1", center=row,
                   projected_protocol_sha256=sha(args.proof), attempts=rejects,
                   legacy_replay_required=True, physical_fit_started=False))
        BASE["build_center"](args, axes, intake, row)
        return
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **values)
    receipt = dict(schema="tdcii-v1961-d3-formal-axis-center-v1", protocol_sha256=BASE["PIN"],
                   supplemental_axis_protocol_sha256=sha(args.proof), implementation_sha256=sha(__file__),
                   registry_sha256=sha(args.cohort), center=row, frames_sha256=sha(BASE["AXES"]),
                   axes_payload_sha256=array_sha(axes), bank_manifest_sha256=sha(args.bank/"source-bank.json"),
                   coefficient_batches=BASE["BATCHES"], source_count=BASE["SOURCE_COUNT"],
                   independent_projection_agreements=sentinels, source_relative_error=0,
                   original_historical_source_equivalence_passed=False, numerical=numeric,
                   axis_count=len(labels), each_budget=LIMITS, axes_passed=sum(label["passed"] for label in labels),
                   payload_sha256=sha(payload), observation_receipt_sha256=sha(observation_path),
                   observation_raw_gp_sha256=observations["raw_GP_sha256"], generated_observations=0,
                   physical_fit_started=False, axis_seconds=numeric["timing_s"]["projection"],
                   spent_cpu_seconds=process_time()-cpu, wall_seconds=perf_counter()-started,
                   rejected_projected_attempts=rejects)
    write(path, receipt)
    print(f"{row['id']}: {receipt['axes_passed']}/256 axes passed", flush=True)


def accepted_method(path, receipt, policy, args):
    center = receipt["center"]["id"]
    dense = receipt["implementation_sha256"] == policy["dense_implementation_sha256"]
    if center in policy["dense_pilots"]:
        require(dense and receipt.get("supplemental_axis_protocol_sha256") is None, "Original pilot method changed")
        return "dense_pilot"
    if dense:
        attempts = read(path.with_name(f"{center}-projected-attempts.json"))
        require(attempts["center"] == receipt["center"] and attempts["legacy_replay_required"] and
                attempts["projected_protocol_sha256"] == sha(args.proof) and len(attempts["attempts"]) == 2 and
                not attempts["physical_fit_started"], "Dense replay lacks the registered failed projected attempt")
        return "dense_fallback"
    require(receipt["implementation_sha256"] == policy["projected_implementation_sha256"] and
            receipt["supplemental_axis_protocol_sha256"] == sha(args.proof), "Unregistered projection method")
    numeric = receipt["numerical"]
    require(numeric["stationary_positivity"]["positive_definite"] and
            numeric["stationary_positivity"]["preconditioned_min_eigen_lower"] > 0 and
            0 <= numeric["factor_proof"]["reference_left_relative_to_exact_factor_error_frobenius_upper"] < .01 and
            numeric["known_answers"]["one_limb_exact_gram_checks"] == 9 and
            numeric["known_answers"]["indefinite_stationary_rejected"], "Projected proof certificate is incomplete")
    return "projected"


def aggregate(args, axes, registry, policy):
    import csv

    known = BASE["known_answers"]()
    declared = set(registry)
    found = {p.name.removesuffix("-axes.json") for p in args.out.glob("*-axes.json")}
    require(found <= declared, "Extra axis receipt with absent registered center")
    require((set(policy["dense_pilots"]) | set(policy["projected_roster"])) == declared and
            not (set(policy["dense_pilots"]) & set(policy["projected_roster"])), "Proof roster has gaps")
    closed, rows = {}, []
    for center, row in registry.items():
        if center not in found:
            continue
        path = args.out / f"{center}-axes.json"
        receipt = read(path)
        method = accepted_method(path, receipt, policy, args)
        array_file = args.out / f"{center}-axes.npz"
        require(receipt["schema"] == "tdcii-v1961-d3-formal-axis-center-v1" and
                receipt["protocol_sha256"] == BASE["PIN"] and receipt["registry_sha256"] == sha(args.cohort) and
                receipt["center"] == row and
                receipt["payload_sha256"] == sha(array_file) and receipt["axes_payload_sha256"] == array_sha(axes) and
                receipt["axis_count"] == 256 and receipt["source_count"] == BASE["SOURCE_COUNT"] and
                receipt["coefficient_batches"] == BASE["BATCHES"] and receipt["independent_projection_agreements"] == 4096 and
                receipt["source_relative_error"] == 0 and receipt["each_budget"] == LIMITS and
                receipt["generated_observations"] == 0 and not receipt["physical_fit_started"], "Wrong axis receipt scope")
        observation_path = args.cohort_work / "centers" / center / "receipt.json"
        observations = BASE["registered_observations"](observation_path, row, axes)
        for key in ("stationary_sha256", "foreground_weights_sha256", "foreground_weights"):
            require(observations[key] == receipt["numerical"][key], "Axis covariance differs from raw G/P custody")
        if receipt["observation_receipt_sha256"] is not None:
            require(receipt["observation_receipt_sha256"] == sha(observation_path) and
                    receipt["observation_raw_gp_sha256"] == observations["raw_GP_sha256"], "Raw G/P identity changed")
        with np.load(array_file, allow_pickle=False) as payload:
            proof = BASE["axis_passes"](dict(payload))
        passed = sum(axis["passed"] for axis in proof)
        require(passed == receipt["axes_passed"], "Axis status differs under rational verification")
        for axis in proof:
            one = {"center": center, "role": row["role"], "layer": row["layer"],
                   "axis": axis["axis"], "group": axis["group"], "axis_within_group": axis["axis_within_group"],
                   "arithmetic_intervals_overlap": axis["arithmetic_intervals_overlap"], "passed": axis["passed"]}
            for method_name in ("phase", "four_ray"):
                item = axis[method_name]
                one.update({f"{method_name}_estimate": item["estimate"], f"{method_name}_lower": item["positive_lower"]})
                one.update({f"{method_name}_{key}_relative": value for key, value in item["relative"].items()})
            rows.append(one)
        closed[center] = dict(method=method, role=row["role"], layer=row["layer"], axes_passed=passed,
                              observation_receipt_sha256=sha(observation_path), raw_gp_sha256=observations["raw_GP_sha256"],
                              axis_file_sha256=receipt["payload_sha256"], axis_receipt_sha256=sha(path),
                              white_chart=dict(covariance=receipt["numerical"]["stationary_sha256"],
                                               weights=receipt["numerical"]["foreground_weights_sha256"],
                                               axes=receipt["axes_payload_sha256"],
                                               limbs=receipt["numerical"]["matrix_representation_sha256"]),
                              wall_seconds=receipt["wall_seconds"], cpu_seconds=receipt["spent_cpu_seconds"])
    require(rows, "No independently reviewed formal axes yet")
    with (args.out / "axis-bounds.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    axis_passed = sum(one["passed"] for one in rows)
    passed_all = set(closed) == declared and axis_passed == len(declared) * BASE["AXIS_COUNT"]
    write(args.out / "formal-axis-audit.json", dict(
        schema="tdcii-v1961-d3-formal-axis-audit-v1", protocol_sha256=BASE["PIN"], registry_sha256=sha(args.cohort),
        verifier_sha256=sha(__file__), supplemental_axis_protocol_sha256=sha(args.proof),
        method_denominators={m: sum(r["method"] == m for r in closed.values())
                             for m in ("dense_pilot", "projected", "dense_fallback")}, expected_centers=len(declared), terminal_centers=len(closed),
        expected_axis_count=len(declared)*BASE["AXIS_COUNT"], audited_axis_count=len(rows), axes_passed=axis_passed,
        missing_centers=sorted(declared - set(closed)), limits=LIMITS, centers=closed, known_answers=known,
        axis_csv_sha256=sha(args.out/"axis-bounds.csv"), formal_axis_condition_passed=passed_all,
        physical_fit_started=False, original_sha256_failure_preserved=True, any_held_prior_stream_opened=False,
        completed_node_seconds=math.fsum(x["wall_seconds"] for x in closed.values()),
    ))
    print(f"Formal D3 axis evidence: {axis_passed}/{len(declared)*256} axes in {len(closed)}/39 centers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run-center", "aggregate"))
    parser.add_argument("--protocol", type=Path, default=BASE["D3_CONFIG"])
    parser.add_argument("--proof", type=Path, default=PROJECTED_PROTOCOL)
    parser.add_argument("--cohort", type=Path, default=BASE["D3_RESULT"] / "registry.json")
    parser.add_argument("--cohort-work", type=Path, default=BASE["D3_RESULT"])
    parser.add_argument("--out", type=Path, default=BASE["D3_RESULT"] / "axes")
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp"))
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--center")
    args = parser.parse_args()
    axes = BASE["load_axes"]()
    intake = BASE["bind_protocol"](args.protocol, axes)
    registry = BASE["fixed_centers"](args.cohort, intake)
    policy = input_policy(args, args.mode)
    if args.mode == "run-center":
        require(args.center in registry and args.bank is not None, "Unknown center or absent proof source bank")
        run_center(args, axes, registry[args.center], intake, policy)
    else:
        aggregate(args, axes, registry, policy)


if __name__ == "__main__":
    main()
