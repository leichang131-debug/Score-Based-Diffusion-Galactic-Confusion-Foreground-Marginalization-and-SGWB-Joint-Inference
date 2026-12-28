#!/usr/bin/env python3
"""Bound each frozen endpoint with a small chart perturbation; stored inputs only."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from tdcii_v193_step062_gaussian import DenseGaussian
from tdcii_v193_step065_direct import matmul
from tdcii_v193_step065_reference import blocked_factor, gamma, norm_bound
from tdcii_v193_step065_physical import array_sha, rng


ROOT = Path("results/research/route-b")
SCRIPTS = Path("scripts/research/route-b")
CONFIG = Path("configs/research/route-b/v193-step065a")
PROTOCOL = CONFIG/"high-precision-delay-repair.json"
FROZEN_WINDOW = "f395-0"
FAMILIES = ("full", "direction", "diagonal", "mixed")
BUDGET = {
    "source_coefficients_at_endpoint": 4e-11,
    "covariance_and_whitening_at_endpoint": 2e-11,
    "arithmetic_and_summation_at_endpoint": 4e-11,
}
PHASES = ((1., 0., .25), (1., 1., .0625), (0., 1., .25), (1., -1., .0625))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def up(x):
    return np.nextafter(x, np.inf)


def down(x):
    return np.nextafter(x, -np.inf)


def norm(x):
    return norm_bound(x)[1]


def fnorm(x):
    return float(norm(x.ravel()))


def positive_sum(array, axis):
    n = array.shape[axis]
    return up(array.sum(axis=axis)/(1.-gamma(n+2)))


def upper(arithmetic, ops):
    # Elementwise for expressions using only finite nonnegative terms.
    return up(arithmetic/(1.-gamma(ops)))


def checked(result, label):
    require(np.all(np.isfinite(result)), label + " overflow")
    return result


def abs_product(left, right):
    """Upper bound on the positive product |left| |right|."""
    return upper(matmul(np.abs(left), np.abs(right)), 2*left.shape[1]+2)


def inverse_certificate(lower):
    """Keep the crude inverse error as a residual on the small action."""
    dim = len(lower)
    inv = solve_triangular(lower, np.eye(dim), lower=True, check_finite=False)
    close = matmul(inv, lower)
    close.flat[::dim+1] -= 1.
    dot_error = upper(gamma(2*dim+2)*abs_product(inv, lower), 3)
    closure = upper(np.abs(close)+dot_error, 3)
    residual = fnorm(closure)
    require(residual < 1., "Stored factor inverse residual is not contractive")
    return inv, residual


def small_chart_increment(left, right, ia, ib, erra, errb):
    """U=I_B (D_B^-1 D_A L_A - L_B) I_A with error on U and K."""
    dim = len(left.scale)
    ratio_delta = (left.scale-right.scale)/right.scale
    product = ratio_delta[:, None]*left.lower
    difference = left.lower-right.lower
    middle = checked(difference+product, "Small chart matrix")
    middle_error = upper(gamma(4)*(np.abs(difference)+np.abs(product)), 4)
    k = matmul(ib, middle)
    dk = upper(matmul(np.abs(ib), middle_error)/(1.-gamma(2*dim+2))
               + gamma(2*dim+2)*abs_product(ib,middle), 5)
    u = matmul(k, ia)
    du = upper(matmul(dk, np.abs(ia))/(1.-gamma(2*dim+2))
               + gamma(2*dim+2)*abs_product(k,ia), 5)
    k_norm = upper(fnorm(k)+fnorm(dk), 2)
    return u, du, k_norm, {
        "A_inverse_residual_frobenius_upper": erra,
        "B_inverse_residual_frobenius_upper": errb,
        "aligned_scale_difference_maximum_absolute": float(np.max(np.abs(ratio_delta))),
        "small_chart_middle_frobenius_upper": float(upper(fnorm(middle)+fnorm(middle_error),2)),
        "stored_chart_action_matrix_frobenius_upper": float(upper(fnorm(u)+fnorm(du),2)),
        "stored_chart_action_matrix_construction_error_frobenius_upper": fnorm(du),
    }


def normalize_parts(cosine, sine, divisor, weight, *, differences=False):
    parts = []
    steps = 3 if differences else 2
    for raw in (cosine, sine):
        value = checked(raw/divisor[None, :]*weight, "Normalized source")
        error = upper(gamma(steps)*np.abs(value), steps+2)
        parts.append((value,error))
    return parts


def phase_value(parts, a, b):
    if a==0.:
        return parts[1]
    if b==0.:
        return parts[0]
    c, ec = parts[0]
    s, es = parts[1]
    z = c+b*s
    ez = upper(ec+es+gamma(1)*np.abs(z), 6)
    return z,ez


def action(value, error, op, norm_op):
    """Approximate x op^T and norm error from rounded x and GEMM."""
    res = matmul(value, op.T)
    size = norm(value)
    error_size = norm(error)
    guard = upper(norm_op*(error_size+gamma(2*value.shape[1]+2)*size), 5)
    return res, guard


def action_support(cols, ia, u, du):
    inverse, chart = ia[:,cols], u[:,cols]
    return inverse, chart, fnorm(inverse), fnorm(chart), fnorm(du[:,cols])


def increment_actions(xa, ea, xb, eb, diff, ediff, support, kn, ra, rb):
    ia_block, u_block, ni, nu, ndu = support
    baseline, ea_arithmetic = action(xa, ea, ia_block, ni)
    baseline_norm = norm(baseline)
    radius_A = upper((ea_arithmetic+ra*baseline_norm)/down(1.-ra), 6)
    src, step_source = action(diff, ediff, ia_block, ni)
    src_norm = norm(src)
    radius_source = upper((step_source+ra*src_norm)/down(1.-ra), 6)

    # Solve the right chart increment through the small aligned difference.
    # (I+R_B) delta = U z_B + K(T_A-I_A) z_B.
    x_B_norm_upper = upper(norm(xb)+norm(eb), 2)
    ua, ea_work = action(xb, eb, u_block, nu)
    ua_size = norm(ua)
    u_forward = upper(ea_work+ndu*x_B_norm_upper, 3)
    ia_z_B = upper(baseline_norm+ea_arithmetic+src_norm+step_source, 5)
    chart_radius = upper((u_forward+rb*ua_size+
                         kn*ra/down(1.-ra)*ia_z_B)/down(1.-rb), 14)
    mid = baseline+src
    mid_round = upper(gamma(1)*(norm(baseline)+src_norm), 4)
    mid_radius = upper(radius_A+radius_source+mid_round, 3)
    return baseline, radius_A, src, radius_source, mid, mid_radius, ua, chart_radius


def positive_quartic_gap(p,e):
    """(p+e)^4-p^4 in positive polynomial form."""
    p2,e2=p*p,e*e
    return upper(e*(4.*p*p2+6.*e*p2+4.*e2*p+e*e2), 24)


def absolute_projection(x, radius, directions, dir_norm):
    estimate = np.abs(matmul(x, directions.T))
    dot_upper = gamma(2*x.shape[1]+2)*norm(x)
    return upper(estimate+(radius+dot_upper)[:,None]*dir_norm[None,:], 7)


def weighted_row_norm(x, radius, frames_sq, frame_linf):
    center = upper(matmul(x*x, frames_sq.T), 2*x.shape[1]+8)
    largest_error = radius[:,None]*frame_linf[None,:]
    return upper(np.sqrt(center)+largest_error, 5)


def model_geometry(axes, probes, masses):
    axes_sq = upper(axes*axes, 2)
    axes_fourth = upper(axes_sq*axes_sq, 3)
    diag_model_upper = upper(matmul(masses, axes_fourth), 2*len(axes)+5)
    model_probes_upper = absolute_projection(axes, np.zeros(len(axes)), probes, norm(probes))
    model_probes_upper = upper(model_probes_upper**4, 8)
    probe_model = upper(matmul(masses, model_probes_upper), 2*len(axes)+4)
    return {
        "axes_sq": axes_sq,
        "axes_linf": np.max(np.abs(axes), axis=1),
        "axes_norm": norm(axes),
        "probe_norm": norm(probes),
        "diag_model_upper": diag_model_upper,
        "probe_model_upper": probe_model,
    }


def endpoint_increment(base, e_base, inc, e_inc, axes, probes, masses, geom, alpha):
    # Choose the original model contractions. On the strict mixed slice use
    # (coordinate-total - diagonal)/2 and pay both positive absolute bounds.
    x = absolute_projection(base, e_base, axes, geom["axes_norm"])
    d = absolute_projection(inc, e_inc, axes, geom["axes_norm"])
    full_by_axis = positive_sum(positive_quartic_gap(x,d), 0)
    full = upper(matmul(full_by_axis[None,:], masses.T)[0],2*len(axes)+4)
    x = absolute_projection(base, e_base, probes, geom["probe_norm"])
    d = absolute_projection(inc, e_inc, probes, geom["probe_norm"])
    probe_gap = positive_sum(positive_quartic_gap(x,d), 0)
    direction = upper(matmul(probe_gap[None,:],geom["probe_model_upper"].T)[0],
                      2*len(probes)+4)

    x = upper(np.abs(base)+e_base[:,None],2)
    d = upper(np.abs(inc)+e_inc[:,None],2)
    diag_vec = positive_sum(positive_quartic_gap(x,d),0)
    diagonal = upper(matmul(diag_vec[None,:],geom["diag_model_upper"].T)[0],
                     2*base.shape[1]+3)
    x = weighted_row_norm(base,e_base,geom["axes_sq"],geom["axes_linf"])
    d = weighted_row_norm(inc,e_inc,geom["axes_sq"],geom["axes_linf"])
    all_coords = positive_sum(positive_quartic_gap(x,d),0)
    total = upper(matmul(all_coords[None,:],masses.T)[0],2*len(axes)+3)
    mixed = upper(.5*(total+diagonal),3)
    # Phase weights are exact powers of two.
    return upper(alpha*np.stack((full,direction,diagonal,mixed),axis=1),3)


def terminal_bounds_up(x, index_count):
    return upper(x, 2*index_count+3)


def exact_known_answer():
    """Check the small-chart identity and each norm enclosure on a rational case."""
    from fractions import Fraction as Q
    s_a, s_b = [2,3], [4,5]
    l_a = [[1,0],[Q(1,4),2]]
    l_b = [[1,0],[Q(1,8),Q(3,2)]]
    ca,cb = [Q(3,8),Q(5,16)], [Q(7,8),Q(-9,16)]
    def white(v, d, L):
        a = v[0]/d[0]/L[0][0]
        return [a,(v[1]/d[1]-L[1][0]*a)/L[1][1]]
    ta,tb,tm = white(ca,s_a,l_a),white(cb,s_b,l_b),white(cb,s_a,l_a)
    arr = lambda x: np.asarray(x,dtype=float)
    f_a, f_b = DenseGaussian(arr(l_a),arr(s_a)),DenseGaussian(arr(l_b),arr(s_b))
    ia,ra = inverse_certificate(f_a.lower)
    ib,rb = inverse_certificate(f_b.lower)
    u,du,kn,_ = small_chart_increment(f_a,f_b,ia,ib,ra,rb)
    a,ea,src,es,mid,em,b,eb = increment_actions(
        arr([ca])/f_a.scale,np.zeros((1,2)),arr([cb])/f_a.scale,np.zeros((1,2)),
        arr([[q-p for p,q in zip(ca,cb,strict=True)]])/f_a.scale,np.zeros((1,2)),
        action_support(np.arange(2),ia,u,du),kn,ra,rb)
    delta_src = [y-x for x,y in zip(ta,tm,strict=True)]
    delta_chart = [y-x for x,y in zip(tm,tb,strict=True)]
    for observed, guard, exact in ((a,ea,ta),(src,es,delta_src),
                                   (mid,em,tm),(b,eb,delta_chart)):
        squared = sum((Q(float(x))-y)**2 for x,y in zip(observed[0],exact,strict=True))
        require(squared<=Q(float(guard[0]))**2,"Exact rational action escaped guard")
    axes=np.array([[1.,0.],[0.,1.],[.5,.5]])
    probes=np.array([[2.,1.],[1.,-.25]])
    masses=np.array([[.25,.125,.03125],[0.,.5,.125]])
    geom=model_geometry(axes,probes,masses)
    def contractions(v,weights):
        ax=axes.tolist()
        pr=probes.tolist()
        inner=lambda x,y: sum(Q(a)*Q(b) for a,b in zip(x,y,strict=True))
        full=sum(Q(w)*inner(r,v)**4 for w,r in zip(weights,ax,strict=True))
        direction=sum(sum(Q(w)*inner(r,p)**4 for w,r in zip(weights,ax,strict=True))
                      *inner(p,v)**4 for p in pr)
        diag=sum(sum(Q(w)*Q(r[i])**4 for w,r in zip(weights,ax,strict=True))
                 *v[i]**4 for i in range(2))
        mixed=sum(Q(w)*Q(r[0])**2*Q(r[1])**2 for w,r in zip(weights,ax,strict=True))*v[0]**2*v[1]**2
        return full,direction,diag,mixed
    for x,ex,z,ez,left,right in ((a,ea,src,es,ta,tm),(mid,em,b,eb,tm,tb)):
        bound=endpoint_increment(x,ex,z,ez,axes,probes,masses,geom,.25)
        for which, w in enumerate(masses):
            for pos,(x0,x1) in enumerate(zip(contractions(left,w),contractions(right,w),strict=True)):
                require(abs(x1-x0)/4<=Q(float(bound[which,pos])),"Exact quartic escaped guard")
    return {"method":"rational Fraction actions and endpoint contractions",
            "independent_action_checks":4,"endpoint_bound_checks":16,"passed":True}


def setup(args):
    plan = read(args.protocol)
    require(plan["schema"]=="tdcii-v193-step065a-high-precision-delay-repair-v1"
            and not plan["held_out_physical_confirmation_opened"]
            and plan["new_observation_draws"]==0,"Unexpected protocol or flow")
    validation = plan["validation"]
    require(validation["absolute_forward_budget"]==BUDGET
            and validation["positive_scale_and_fallback"]["relative_gate"]==1e-10,
            "Original acceptance has changed")
    for file,expected in plan["pinned_files"].items():
        require(digest(Path(file))==expected,"Changed pin "+file)
    center = f"a-{args.ordinal:03d}"
    require(center in plan["centers"],"Center is outside registration")
    refresh = runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065a-rebuild-canary.py"))
    old_plan = read(CONFIG/"rebuilt-equivalence.json")
    record_A, ids, auth_A = refresh["inputs"](old_plan,args.source)
    record_B, other, auth_B = refresh["inputs"](old_plan,args.reference)
    freeze=digest(args.protocol)
    require(np.array_equal(ids,other) and auth_A==auth_B=={"moments":3,"coefficient_files":606},
            "Changed source roster or historical custody")
    require(record_A["stable_response_protocol_sha256"]==record_B["stable_response_protocol_sha256"]==freeze
            and record_A["stable_response_copy"]=="A" and record_B["stable_response_copy"]=="B",
            "Mismatched reconstruction paths")
    cfg=read(CONFIG/"protocol.json")
    original,_,_=refresh["history"](args.ordinal)
    theta=np.asarray(original["center"]["theta"])
    a_cov,b_cov,_,weights=refresh["assemble"](args.source,record_A,args.reference,record_B,theta,cfg)
    a=DenseGaussian.factor(a_cov)
    basic_b=DenseGaussian.factor(b_cov)
    b=DenseGaussian(blocked_factor(b_cov,basic_b.scale,block_size=160)[0],basic_b.scale)
    frames=ROOT/"v193-step064"
    with np.load(frames/"frames.npz",allow_pickle=False) as fh:
        state=fh[FROZEN_WINDOW+"__axis"]
    axes=state.reshape(-1,state.shape[-1])
    names=[arm+"-"+str(seed) for arm in cfg["method_arms"] for seed in cfg["seeds"]]
    checkpoint=runpy.run_path(str(SCRIPTS/"verify-tdcii-v193-step065-stress-tensor.py"))["checkpoint_weights"]
    masses=np.asarray([checkpoint(frames/f"model-{FROZEN_WINDOW}-{name}.npz",theta,state.shape[0]) for name in names])
    source=cfg["physical_runner"]
    generator=rng(source["tail_projection_root"],source["root_roles"]["diagnostic_projection"])
    # Match the frozen advanced-index memory layout before normalization.
    raw_probes=generator.standard_normal((24,len(a.scale)))
    probes=raw_probes[:,np.arange(len(a.scale))]
    probes=probes/np.linalg.norm(probes,axis=1,keepdims=True)
    require(array_sha(probes)==original["custody"]["source_and_model_custody"]["independent_probe_sha256"][FROZEN_WINDOW],
            "Historical fixed directions differ")
    return plan,center,a,b,weights,record_A,record_B,ids,axes,probes,masses,names


def run(args):
    start=perf_counter()
    known=exact_known_answer()
    plan,center,a,b,weights,recs_A,recs_B,ids,axes,probes,masses,names=setup(args)
    # q is rebuilt from frozen model data with a nonnegative lower enclosure.
    # Mixed q is (coordinate-total q minus diagonal q)/2.
    geom = model_geometry(axes,probes,masses)
    axes_dot = np.abs(matmul(axes,axes.T))
    dot_guard=upper(gamma(2*axes.shape[1]+3)*norm(axes)[:,None]*norm(axes)[None,:],6)
    full_kernel = np.maximum(0.,down(np.maximum(0.,down(axes_dot-dot_guard))**4))
    full_q_lo = np.maximum(0.,down(np.sum((masses @ full_kernel)*masses,axis=1)/
                                     (1.+gamma(4*len(axes)+20))))
    model_proj = np.abs(matmul(axes,probes.T))
    proj_guard=upper(gamma(2*axes.shape[1]+3)*norm(axes)[:,None]*norm(probes)[None,:],6)
    proj_low=np.maximum(0.,down(np.maximum(0.,down(model_proj-proj_guard))**4))
    q_probe=np.maximum(0.,down(np.sum((masses@proj_low)**2,axis=1)/(1.+gamma(4*len(axes)+120))))
    lo_diag_model=np.maximum(0.,down((masses@(axes**4))/(1.+gamma(2*len(axes)+10))))
    diag_q_lo=np.maximum(0.,down(np.sum(lo_diag_model**2,axis=1)/(1.+gamma(2*axes.shape[1]+8))))
    diag_q_hi=positive_sum(geom["diag_model_upper"]**2,1)
    sqaxes=axes**2
    pair2=np.maximum(0.,down(matmul(sqaxes,sqaxes.T)/(1.+gamma(2*axes.shape[1]+8))))
    square_accum=np.maximum(0.,down(pair2**2))
    coord_total_q_lo=np.maximum(0.,down(np.sum((masses@square_accum)*masses,axis=1)/
                                            (1.+gamma(4*len(axes)+20))))
    mixed_q_lo=np.maximum(0.,down(.5*down(coord_total_q_lo-diag_q_hi)))
    positive=np.stack((full_q_lo,q_probe,diag_q_lo,mixed_q_lo),axis=1)
    require(np.all(positive>0.),"Candidate normalization q lower bound is nonpositive")

    ia,ra=inverse_certificate(a.lower)
    ib,rb=inverse_certificate(b.lower)
    u,du,kn,chart=small_chart_increment(a,b,ia,ib,ra,rb)
    visited=np.zeros(len(ids),dtype=bool)
    source_rows, white_rows = [],[]
    max_componentwise_abs=0.
    for index,(fra,frb) in enumerate(zip(recs_A["coefficient_files"],recs_B["coefficient_files"],strict=True)):
        with (np.load(args.source/fra["file"],allow_pickle=False) as of_a,
              np.load(args.reference/frb["file"],allow_pickle=False) as of_b):
            cols,rows = of_a["columns"],of_a["source_rows"]
            require(len(np.unique(rows))==len(rows) and np.all(rows>=0) and np.all(rows<len(ids))
                    and not visited[rows].any() and np.array_equal(ids[rows],of_a["source_ids"])
                    and all(np.array_equal(of_a[k],of_b[k]) for k in ("columns","source_rows","source_ids")),
                    "Archived coefficient coordinates changed")
            cos_a,sin_a = of_a["cosine"],of_a["sine"]
            cos_b,sin_b = of_b["cosine"],of_b["sine"]
        visited[rows]=True
        require(len(cols)==len(np.unique(cols)) and np.all(cols>=0) and np.all(cols<len(a.scale))
                and fra["band_index"]==frb["band_index"],"Changed sparse band packing")
        if len(cols):
            scale=a.scale[cols]
            weight=math.sqrt(weights[fra["band_index"]])
            ap=normalize_parts(cos_a,sin_a,scale,weight)
            bp=normalize_parts(cos_b,sin_b,scale,weight)
            diff=normalize_parts(cos_b-cos_a,sin_b-sin_a,scale,weight,differences=True)
            support=action_support(cols,ia,u,du)
            for c,s,alpha in PHASES:
                xa,ea=phase_value(ap,c,s)
                xb,eb=phase_value(bp,c,s)
                delta,ed=phase_value(diff,c,s)
                base,e0,src,e1,mid,e2,chart_change,e3=increment_actions(
                    xa,ea,xb,eb,delta,ed,support,kn,ra,rb)
                source_rows.append(endpoint_increment(base,e0,src,e1,axes,probes,masses,geom,alpha))
                white_rows.append(endpoint_increment(mid,e2,chart_change,e3,axes,probes,masses,geom,alpha))
                max_componentwise_abs=max(max_componentwise_abs,float(np.max(upper(
                    np.abs(chart_change)+e3[:,None], 3),initial=0.)))
        if (index+1)%180==0:
            print(center,index+1,"/720",flush=True)
    require(visited.all() and len(visited)==218547 and len(recs_A["coefficient_files"])==720,
            "Incomplete full source denominator")
    source=terminal_bounds_up(2*positive_sum(np.asarray(source_rows),0)/positive,len(source_rows))
    white=terminal_bounds_up(2*positive_sum(np.asarray(white_rows),0)/positive,len(white_rows))
    checked(source,"source bound")
    checked(white,"white bound")
    endpoint={}
    for row,name in enumerate(names):
        endpoint[name]={}
        for slot,family in enumerate(FAMILIES):
            s=float(source[row,slot])
            w=float(white[row,slot])
            endpoint[name][family]={
                "q_lower_positive_scale":float(positive[row,slot]),
                "source_leg_over_positive_scale":s,
                "white_chart_leg_over_positive_scale":w,
                "source_budget_met_conditionally":s<=BUDGET["source_coefficients_at_endpoint"],
                "white_chart_budget_met_conditionally":w<=BUDGET["covariance_and_whitening_at_endpoint"],
                "arithmetic_and_summation_for_model_q_and_c_certified":False,
            }
    return {
        "schema":"tdcii-v193-step065a-precise-delay-local-endpoint-bounds-v1",
        "center":center,"protocol_sha256":digest(args.protocol),"runner_sha256":digest(Path(__file__)),
        "A_manifest_sha256":digest(args.source/"source-bank.json"),
        "B_manifest_sha256":digest(args.reference/"source-bank.json"),
        "batches":len(recs_A["coefficient_files"]),"sources":int(visited.sum()),
        "four_phase_atoms_per_source":4,"known_answer":known,
        "whitening_diagnostic":{**chart,"max_chart_increment_componentwise_absolute_upper":max_componentwise_abs},
        "conditional_propagated_endpoints":endpoint,
        "conditional_scope":"Guard over exact decoded source coefficients, frozen represented mass/weight values, frames, scale and stored factorizations. Uses positive quartic contractions on each candidate with q lower bounding q+2|c|. The selected strict mixed overlap pays both coordinate-total and diagonal bounds. Does not enclose coefficient generation, physical upstream data, covariance accumulation, factor construction or independent end-to-end q and c production arithmetic.",
        "end_to_end_upper_bound_certified":False,"formal_52_started":False,
        "original_sha256_gate_passed":False,"new_observation_draws":0,
        "held_out_physical_confirmation_opened":False,"sealed_streams":plan["sealed_streams"],
        "legacy_sampling":plan["legacy_sampling"],"wall_seconds":perf_counter()-start,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--ordinal",type=int)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--known-answer",action="store_true")
    args=parser.parse_args()
    if args.known_answer:
        print(json.dumps(exact_known_answer()))
        return
    require(all(getattr(args,key) is not None for key in ("source","reference","ordinal","out"))
            and not args.out.exists(),"Missing inputs or existing immutable output")
    result=run(args)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()
