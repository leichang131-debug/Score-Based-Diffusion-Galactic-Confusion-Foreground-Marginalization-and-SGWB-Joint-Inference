#!/usr/bin/env python3
"""Read-only fixed chart label replay and interval QP diagnostics."""
import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize
from tdcii_v193_step065a_direction_contract import outward, quartic, sum_batches, twosum
from tdcii_v193_step065a_full_contraction_vector import matmul, row_norm, sum_up, tree_sum

NATIVE_EPS = 2.0**-53
TINY = float(np.nextafter(0., 1.))
CLOSED_CAP = .97**4
INNER_CAP = CLOSED_CAP - 2e-10
OUTER_CAP = CLOSED_CAP + 2e-12
CONTROL_ARCHIVE = Path("results/research/route-b/v193-step065a-development-reference")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verified(path, pin, array=False):
    require(digest(path) == pin, f"Mismatch {path.name}")
    return np.load(path, allow_pickle=False, mmap_mode="r") if array else read(path)


def enclosing_gemm(a, b):
    """Standard dot product rounding via an absolute companion."""
    center = matmul(a, b)
    absolute = matmul(np.abs(a), np.abs(b))
    radius = outward((2*a.shape[1]+20)*NATIVE_EPS*absolute + 32*a.shape[1]*TINY)
    return center, radius


def split_gemm(a, b):
    """Exact 20-bit leading product and bounded low-limb binary64 products."""
    def split(x):
        _, ex = np.frexp(np.max(np.abs(x),axis=1))
        scaled=np.ldexp(x,-ex[:,None])
        require(np.array_equal(np.ldexp(scaled,ex[:,None]),x),"Lost scaling bits")
        hi=np.ldexp(np.trunc(np.ldexp(scaled,20)),-20)
        require(np.all((hi==0.) | (np.abs(scaled) <= 2*np.abs(hi))), "Split requires exact subtraction")
        return hi,scaled-hi,ex
    require(a.shape[1]*2**40 < 2**53, "Leading accumulation may round")
    a0,a1,ax=split(a)
    b0,b1,bx=split(np.ascontiguousarray(b.T))
    c=matmul(a0,b0.T)
    r=np.zeros_like(c)
    for x,y in ((a0,b1),(a1,b0),(a1,b1)):
        v,e=enclosing_gemm(x,y.T)
        c,lost=twosum(c,v)
        r=outward(r+e+np.abs(lost)+16*TINY)
    ex=ax[:,None]+bx[None,:]
    return np.ldexp(c,ex),outward(np.ldexp(r,ex)+16*TINY)


def dot(a,b,split):
    return split_gemm(a,b) if split else enclosing_gemm(a,b)


def combine_dot(a, hi, lo, split=False):
    h, dh = dot(a, hi, split)
    l, dl = enclosing_gemm(a, lo)
    c, lost = twosum(h,l)
    return c, outward(dh + dl + np.abs(lost) + 16*TINY)


def prepare_operator(axes, bhi, blo, scale, split):
    d, radius = combine_dot(axes, bhi, blo, split)
    d = d / scale
    radius = outward(radius/scale + 4*NATIVE_EPS*np.abs(d) + 16*TINY)
    return d, radius


def project_axis(x, operator, radius, split=False):
    y, err = dot(x, operator, split)
    prop = matmul(np.abs(x), radius)
    e = outward(err + outward(prop, 2*x.shape[1]+30) + 16*TINY)
    return y, e


def independent_quartic(c, s, ac, ass, wc, ws, weight):
    """Second route uses four exact positive weights and guarded phase intervals."""
    entries = []
    for d, a, w, pi in ((c, ac, wc, .25), (s, ass, ws, .25),
                         (c+s, ac+ass, wc+ws, .0625), (c-s, ac+ass, wc+ws, .0625)):
        a = outward(a+5*NATIVE_EPS*np.abs(d)+16*TINY)
        p = np.abs(d)
        x = p**4
        wide = outward(p+a+16*TINY)
        # (x+h)^4 - x^4 in a cancellation-free positive polynomial
        def delta(x, h):
            return outward(h * (4*x**3 + h*(6*x*x + h*(4*x+h)))+32*TINY, 25)
        f = pi*weight*weight
        entries.append((f*x, outward(f*delta(p, a)+24*NATIVE_EPS*f*x+16*TINY),
                        outward(f*delta(wide,w)+16*TINY)))
    v, r, e = (np.stack(col) for col in zip(*entries, strict=True))
    values = np.sum(v,axis=0)
    return values, outward(sum_up(r,0)+10*NATIVE_EPS*values+16*TINY), sum_up(e,0)


def phase_reduce(parts):
    # BLAS and polynomial errors in each source already enclosed. Use a
    # pairwise reduction with a conservative linear-length sum bound.
    v, a, w = parts
    m, ra = tree_sum(v, 0)
    return m, outward(ra + sum_up(a,0)), sum_up(w,0)


def whiten_bounds(x, cols, hi, lo, scale):
    ys = x / scale[cols]
    yh, yr = combine_dot(ys, np.ascontiguousarray(hi[:,cols].T), np.ascontiguousarray(lo[:,cols].T))
    bound = matmul(np.abs(ys), np.abs(hi[:,cols].T)+np.abs(lo[:,cols].T))
    e = outward(yr+outward(8*NATIVE_EPS*bound, 2*len(cols)+20)+16*TINY)
    return yh, e


def checked_batch(bank_path, info, roster, seen, dim):
    filename = bank_path / info["file"]
    require(digest(filename) == info["sha256"], "Changed source batch bytes")
    with np.load(filename, allow_pickle=False) as batch:
        rows, ids, cols, c, s = (batch[k] for k in ("source_rows", "source_ids", "columns", "cosine", "sine"))
    require((rows>=0).all() and (rows<len(roster)).all() and len(np.unique(rows)) == len(rows) == info["count"]
            and not np.any(seen[rows]) and np.array_equal(roster[rows], ids)
            and (cols>=0).all() and (cols<dim).all() and len(np.unique(cols)) == len(cols)
            and c.shape == s.shape == (len(rows), len(cols)) and c.dtype == s.dtype == np.float64
            and np.isfinite(c).all() and np.isfinite(s).all(), "Wrong source ID or support")
    seen[rows] = True
    return cols, c, s


def labels(protocol, bank_path, chart_root, inv_root, control, previous, manifest, split, shared_action):
    chart_file = chart_root / "chart/chart.json"
    factor_file = chart_root / "factor/receipt.json"
    chart = verified(chart_file, previous["chart_receipt_sha256"])
    factor = verified(factor_file, previous["factor_receipt_sha256"])
    inverse_file = inv_root / "receipt.json"
    inverse = read(inverse_file)
    require(chart["bank_manifest_sha256"] == protocol["bank_manifest_sha256"]
            and factor["chart_receipt_sha256"] == previous["chart_receipt_sha256"] == inverse["chart_sha256"]
            and inverse["factor_sha256"] == previous["factor_receipt_sha256"] and inverse["target"] == "combined"
            and list(chart["thresholds"].values()) == [protocol["total_relative"], protocol["whitening_relative"],
                                                       protocol["source_relative"], protocol["arithmetic_relative"]]
            and factor["known_answer"]["passed"] and inverse["known_answer"]["passed"], "Uncertified whitening lineage")
    require(chart["center"] == inverse["center"] == control and chart["bank"] == inverse["bank"] == "A",
            "Wrong rebuilt center")
    # Verify both raw limbs referenced by the inherited factor certificate,
    # although the projected label hot path needs only the inverse limbs.
    for limb in ("hi","lo"):
        file = f"factor-{limb}.npy"
        require(digest(chart_root/"factor/combined"/file) ==
                factor["targets"]["combined"]["outputs"][file], "Changed stored factor limb")
    hi, lo = (verified(inv_root/f"inverse-{x}.npy", inverse["outputs"][f"inverse-{x}.npy"], True) for x in ("hi","lo"))
    axes, masses, scale, weights = (verified(chart_root/"chart"/f"{x}.npy", chart["array_sha256"][x], True)
                                    for x in ("axes", "masses", "scale", "weights"))
    dim = protocol["dimension"]
    require(axes.shape==(256,dim) and hi.shape==lo.shape==(dim,dim)
            and np.all(np.isfinite(axes)) and np.all(scale>0), "Wrong chart shape")
    gdot, rgdot = enclosing_gemm(axes, axes.T)
    orth = max(np.max(np.abs(gdot[g,g]-np.eye(128))+rgdot[g,g])
               for g in (slice(0,128), slice(128,256)))
    require(orth <= protocol["total_relative"], "Axes dropped orthogonality")
    g_hi = outward(np.abs(gdot)+rgdot)
    g_mid = gdot**4
    g_rad = outward(4*g_hi**3 * rgdot + 18*NATIVE_EPS*g_hi**4 + 32*TINY)
    d_mid = np.diag(gdot)**2
    d_rad = outward(2*np.diag(g_hi)*np.diag(rgdot) + 16*NATIVE_EPS*d_mid+16*TINY)
    op, op_radius = prepare_operator(axes, hi, lo, scale, split)
    roster_entry = manifest["source_ids_file"]
    roster = verified(bank_path/roster_entry["file"], roster_entry["sha256"], True)
    require(len(roster) == protocol["source_count"], "Source roster denominator changed")
    # True balanced Cholesky map differs from the accepted split inverse
    # by at most delta times the represented whitened vector in 2-norm.
    eps = factor["targets"]["combined"]["factor_refinement"]["reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inverse["left_defect_frobenius_upper"]
    e = float(outward(eps+rho+eps*rho+16*TINY, 12))
    require(0<=e<.01, "Unusable inverse bound")
    delta = float(outward(e / np.nextafter(1-e,-np.inf),12))
    abs_axes = row_norm(axes)
    first, second = [], []
    trace_high = previous["coordinates_tight_fallback"]["all_source_double_trace"][
        "positive_minus_fourth_double_trace_direct_interval"][1]
    root_shift = outward(e * abs_axes * np.sqrt(np.sqrt(trace_high)),10)
    seen = np.zeros(len(roster), dtype=bool)
    replay = manifest["coefficient_files"]
    require(len(replay) == protocol["batches"], "Wrong bank batch count")
    independent_projection_count = 0
    for i, info in enumerate(replay):
        cols, c, s = checked_batch(bank_path, info, roster, seen, dim)
        # Use the squared norm of the full represented map action to avoid
        # inflating the white error by the inverse's raw input condition number.
        def part(raw):
            p, a = project_axis(raw, np.ascontiguousarray(op[:,cols].T),
                                np.ascontiguousarray(op_radius[:,cols].T), split)
            if shared_action:
                z,zr = whiten_bounds(raw[:1],cols,hi,lo,scale) if i%90==0 else (None,None)
                white = np.zeros_like(p)
            else:
                z,zr = whiten_bounds(raw, cols, hi, lo, scale)
                white = outward(delta*row_norm(outward(np.abs(z)+zr))[:,None]*abs_axes[None,:]+16*TINY)
            return p, a, white, z, zr
        c, ac, wc, cz, ce = part(c)
        s, ass, ws, sz, se = part(s)
        weight = float(weights[info["band_index"]])
        first.append(phase_reduce(quartic((c,ac,wc), (s,ass,ws), weight=weight)))
        second.append(phase_reduce(independent_quartic(c,s,ac,ass,wc,ws,weight)))
        if i%90 == 0:
            for point, rad, z, zr in ((c,ac,cz,ce), (s,ass,sz,se)):
                direct, ar = project_axis(z[:1], axes.T, np.zeros_like(axes.T))
                ar = outward(ar+row_norm(zr[:1])[:,None]*abs_axes[None,:]+16*TINY)
                require(np.all(np.abs(direct - point[:1]) <= outward(ar+rad[:1],12)),
                        "Independent direct white-then-axis intervals were disjoint")
                independent_projection_count += direct.size
        if (i+1)%90 == 0:
            print(control, i+1, "batches", flush=True)
    require(np.all(seen), "Incomplete physical contraction")
    v, ar, wh = sum_batches(first)
    q, ar2, wh2 = sum_batches(reversed(second))
    if shared_action:
        def convert_action(value, arithmetic):
            root = outward(np.sqrt(np.sqrt(outward(value+arithmetic,6))),6)
            h = root_shift
            return outward(h*(4*root**3+h*(6*root*root+h*(4*root+h)))+32*TINY,24)
        wh = convert_action(v,ar)
        wh2 = convert_action(q,ar2)
    require(np.all(np.abs(v-q) <= outward(ar+ar2,12)), "Independent quadrature intervals were disjoint")
    # Keep the original scientific thresholds, using a positive verified
    # lower endpoint of |b| as the relative scale for nonzero labels.
    lower = v - ar - wh
    pass_label = ((lower>0) & (wh <= protocol["whitening_relative"] * lower)
                  & (ar <= protocol["arithmetic_relative"] * lower)
                  & ((ar+wh) <= protocol["total_relative"] * lower))
    checks = []
    for name in protocol["models"]:
        k = chart["model_names"].index(name)
        m = masses[k]
        cross = -2*math.fsum(m*v)
        radius = 2*math.fsum(m*(ar+wh+8*NATIVE_EPS*v)) + 16*math.ulp(cross)
        original = next(row for row in previous["models"] if row["model"]==name and row["family"]=="full")
        ref = original["minus_2c"]
        rr = outward(original["q_lower"]*(original["arithmetic_relative_upper"]+original["whitening_relative_upper"]))
        checks.append(dict(model=name, old=ref, recomputed=cross, absolute_difference=abs(ref-cross),
                           combined_radius=float(outward(rr+radius)), overlap=bool(abs(ref-cross)<=rr+radius)))
    require(all(row["overlap"] for row in checks), "Full cross-contraction differs from archived target")
    return (g_mid,g_rad,d_mid,d_rad,v,ar,wh,q,ar2,wh2,pass_label,
            dict(orthogonality_error_upper=float(orth), independent_projection_count=independent_projection_count,
                 known_cross_checks=checks, chart_sha256=digest(chart_file), inverse_sha256=digest(inverse_file),
                 factor_sha256=digest(factor_file), axes_sha256=chart["array_sha256"]["axes"],
                 max_phase_agreement_absolute=float(np.max(np.abs(v-q))), whiten_action_upper=(e if shared_action else delta),
                 model_masses={name:masses[chart["model_names"].index(name)].tolist() for name in protocol["models"]}))

def archive_centres(protocol):
    adjudication = read(CONTROL_ARCHIVE / "adjudication.json")
    require(adjudication["custody_passed"] and adjudication["new_control_count"]=={"passed": 4, "failed": 0, "missing": 0}
            and adjudication["bank_manifest_sha256"] == protocol["bank_manifest_sha256"]
            and not adjudication["original_sha256_gate_passed"], "Unrecognized rebuilt control receipt")
    ctr = adjudication["new_control_receipts"]
    require(set(ctr) == set(protocol["locally_replayed_controls"]), "Changed control roster")
    for center, record in ctr.items():
        require(record["status"]=="passed" and all(record["component_pass"].values()),
                f"Control not qualified {center}")
    return ctr


def label_main(args):
    protocol = args.protocol
    bank_path = args.runtime/"primary"
    manifest = verified(bank_path/"source-bank.json", protocol["bank_manifest_sha256"])
    ctr = archive_centres(protocol)
    for center in protocol["locally_replayed_controls"]:
        root = args.runtime/"charts"/center/"A"
        inv = args.runtime/"whitening"/center/"A/combined/inverse"
        started = perf_counter()
        output = labels(protocol, bank_path, root, inv, center, ctr[center], manifest, args.split, args.shared_action)
        names = ("gram", "gram_radius", "trace", "trace_radius", "label", "arithmetic_radius", "whitening_radius",
                 "independent_label", "independent_arithmetic_radius", "independent_whitening_radius", "passed")
        payload = dict(zip(names, output[:-1], strict=True))
        path = args.scratch/f"{center}-labels.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **payload)
        trace = ctr[center]["coordinates_tight_fallback"]["all_source_double_trace"][
            "positive_minus_fourth_double_trace_direct_interval"]
        packet=dict(plan_sha256=args.protocol_pin, center=center, arithmetic_fallback_sha256=args.fallback_pin, whitening_action_sha256=args.action_pin, source_count=protocol["source_count"],
                    coefficient_batches=protocol["batches"], bounds_from_prior_trace_receipt=trace,
                    projection_report=output[-1], labels=output[-2].size, passed=int(output[-2].sum()),
                    npz_sha256=digest(path), elapsed_seconds=perf_counter()-started)
        write_json(args.scratch/f"{center}-labels.json",packet)
        print(center, "labels",packet["passed"],"/",packet["labels"], flush=True)


def write_json(path, data):
    with path.open("x") as stream:
        stream.write(json.dumps(data, allow_nan=False, indent=2)+"\n")


def input_args():
    here=Path(__file__).parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default=here/"protocol.json", type=Path)
    parser.add_argument("--parent", default=here.parent/"protocol.json", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--only-center", default=None, help="One registered control in QP-only mode")
    parser.add_argument("--mode", required=True, choices=("labels","qp"))
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--shared-action", action="store_true")
    args=parser.parse_args()
    args.action_pin=None
    if args.shared_action:
        require(args.split, "Shared action needs the registered arithmetic fallback")
        ap=here/"whitening-action.json"
        args.action_pin=digest(ap)
        require(args.action_pin==ap.with_suffix(".sha256").read_text().split()[0], "Changed action protocol")
    args.fallback_pin=None
    if args.split:
        fp=here/"arithmetic-fallback.json"
        args.fallback_pin=digest(fp)
        require(args.fallback_pin==fp.with_suffix(".sha256").read_text().split()[0], "Changed fallback protocol")
    args.protocol_pin=digest(args.protocol)
    require(args.protocol_pin == args.protocol.with_suffix(".sha256").read_text().split()[0],
            "Changed checksummed sub-protocol")
    args.protocol=read(args.protocol)
    require(args.only_center is None or args.mode=="qp" and args.only_center in args.protocol["locally_replayed_controls"], "Only-center must be a registered QP control")
    require(digest(args.parent)==args.protocol["parent_sha256"], "Changed parent protocol")
    if args.split:
        require(read(fp)["parent_protocol_sha256"]==args.protocol_pin, "Fallback binds another protocol")
    if args.shared_action:
        require(read(ap)["fallback_parent_sha256"]==args.fallback_pin, "Action binds another fallback")
    for path, pin in args.protocol["sha256_pins"].items():
        require(digest(Path(path))==pin,f"Changed archived input {path}")
    return args


def polytope(group_size, cap, trace_lo=None, trace_hi=None, weights_lo=None, weights_hi=None):
    """Return a polytope in axis weights and first-group probability."""
    n=2*group_size
    a=np.column_stack((np.eye(n), np.repeat([-cap,cap],group_size)))
    rhs=np.repeat([0.,cap], group_size)
    if trace_lo is not None:
        require(weights_lo is not None and weights_hi is not None, "Trace weights missing")
        a=np.vstack((a,np.r_[-weights_hi,0.],np.r_[weights_lo,0.]))
        rhs=np.r_[rhs,-trace_lo,trace_hi]
    return a, rhs, np.r_[np.full(n,cap),1.]


def lp_dual_lower(c, a, rhs, ceiling, dual):
    """Check a Lagrangian bound using y <= 0 and every box endpoint."""
    dual=np.minimum(0.,dual)
    product=a.T@dual
    residual=c-product
    correction=np.minimum(0.,residual)*ceiling
    lower=math.fsum(dual*rhs)+math.fsum(correction)
    envelope=(2*len(rhs)+32)*NATIVE_EPS*(
             math.fsum(np.abs(dual*rhs)) + math.fsum(ceiling*(np.abs(c)+np.abs(a.T)@np.abs(dual))))
    return float(np.nextafter(lower-envelope,-np.inf)),residual,dual


def quadratic_min(g,b,a,rhs,hi, initial):
    """Produce a feasible candidate. Independently verified bounds follow."""
    def obj(x):
        m=x[:-1]
        return m@g@m - 2*b@m
    def grad(x):
        return np.r_[2*(g@x[:-1]-b),0.]
    fit=minimize(obj,initial,jac=grad,method="SLSQP",bounds=Bounds(0.,hi),
                 constraints=LinearConstraint(a,-np.inf,rhs),
                 options={"ftol":1e-11,"maxiter":280})
    return fit.x, {"iterations":int(fit.nit),"status":int(fit.status),"converged":bool(fit.success)}


def certified_lower(candidate,g,gr,b,br,a,rhs,hi,cap):
    n=candidate.size-1
    m=np.minimum(hi[:-1],np.maximum(0.,candidate[:-1]))
    f=m@g@m-2*b@m
    grad=2*(g@m-b)
    valrad=m@gr@m+2*br@m
    gradrad=2*(gr@m+br) + (2*n+20)*NATIVE_EPS*(np.abs(g)@np.abs(m)+2*np.abs(b))
    bound=np.maximum(m,hi[:-1]-m)
    noise=valrad + np.dot(gradrad,bound)+(4*n+40)*NATIVE_EPS*(
          (m@np.abs(g)@m + 4*np.abs(b)@m) + np.abs(grad)@m + valrad
          + gradrad@bound)
    opt=linprog(np.r_[grad,0.],A_ub=a,b_ub=rhs,bounds=list(zip(0*hi,hi,strict=True)),method="highs")
    require(opt.success and opt.ineqlin.marginals is not None, "Linear support solve failed")
    linear,resid,dual=lp_dual_lower(np.r_[grad,0.],a,rhs,hi,opt.ineqlin.marginals)
    pred=f-grad@m
    lower=np.nextafter(pred+linear-noise,-np.inf)
    y=opt.x
    sl=a@y-rhs
    return float(lower),dict(value_at_tangent=float(f), roundoff_and_input_radius=float(noise),
                             verified_linear_lower=float(linear), dual_gap=float(opt.fun-linear),
                             linear_max_constraint_violation=float(np.max(np.maximum(0.,sl))),
                             linear_dual_y=dual.tolist(),
                             linear_max_complementarity=float(np.max(np.abs(dual * sl))),
                             dual_stationarity_box_max=float(max(np.max(np.abs(resid*np.where(resid>=0,y,hi-y))),0.)),
                             tangent_candidate_box_only=np.r_[m,np.clip(candidate[-1],0.,1.)].tolist(),
                             solver_group_cap=cap)


def upper_for_mass(x,g,gr,b,br):
    n=len(b)
    val=x@g@x - 2*b@x
    rad=x@gr@x + 2*br@x
    err=(4*n+40)*NATIVE_EPS*(x@np.abs(g)@x+4*np.abs(b)@x+rad) + 32*TINY
    return float(np.nextafter(val+rad+err,np.inf))


def strict_witness(g,b,trace=None,d=None):
    group_size=len(b)//2
    hi=np.r_[np.full(len(b),INNER_CAP),1.]
    a,rhs,_=polytope(group_size,INNER_CAP,trace,trace,d,d)
    init=np.r_[np.full(len(b),0. if trace is None else trace/sum(d)),.5]
    cand,diagnostic=quadratic_min(g,b,a,rhs,hi,init)
    p=float(np.clip(cand[-1],0.,1.))
    boxes=np.repeat([p,1-p],group_size)*INNER_CAP
    m=np.minimum(boxes,np.maximum(cand[:-1],0.))
    diagnostic["candidate_distance_after_clipping"]=float(np.max(np.abs(m-cand[:-1])))
    return m,p,diagnostic


def scale_to_trace(x,p,t,d,dr,upper):
    """Find witnesses bracketing the target interval using strict caps."""
    if t==0:
        return np.zeros_like(x)
    d0=d+(-dr if upper else dr)
    point=math.fsum(x*d0)
    if point <=0:
        return None
    margin=(4*len(x)+60)*NATIVE_EPS
    ratio=t/point*(1+margin if upper else 1-margin)
    y=x*ratio
    caps=(CLOSED_CAP-1e-10)*np.repeat([p,1-p], len(x)//2)
    endpoint=math.fsum(y*d0)
    if np.any(y<0) or np.any(y>caps) or (endpoint<t if upper else endpoint>t):
        return None
    return y


def interval_qp(g,gr,d,dr,b,br,trace,frac):
    """Conservative numerical optimum interval for all physical trace values."""
    n=len(b)
    if frac is None:
        tlo=thi=None
        low=high=None
    else:
        tlo,thi=trace
        factor=Fraction(float(frac))
        low=float(np.nextafter(float(Fraction(tlo)*(1-factor)),-np.inf))
        high=float(np.nextafter(float(Fraction(thi)*(1+factor)),np.inf))
    common={"trace_relative_tolerance":frac,"original_trace_interval":list(trace)}
    if low is not None and low>float(np.max([sum((d+dr)[:n//2]),sum((d+dr)[n//2:])]))*OUTER_CAP*(1+1e-12):
        return {**common,"status":"infeasible_by_group_cap","lower":None,"upper":None}
    a,rhs,hi=polytope(n//2,OUTER_CAP,low,high,np.nextafter(d-dr,-np.inf),np.nextafter(d+dr,np.inf))
    init=np.r_[np.full(n,0. if low is None else min(np.mean(trace)/sum(d),.4)),.5]
    candidate,solver=quadratic_min(g,b,a,rhs,hi,init)
    lower,linear=certified_lower(candidate,g,gr,b,br,a,rhs,hi,OUTER_CAP)
    witnesses=[]
    if frac is None:
        m,p,sol=strict_witness(g,b)
        witnesses.append((m,p,sol))
    elif frac == 0:
        for t,bracket in ((tlo,False),(thi,True)):
            m,p,sol=strict_witness(g,b,t,d)
            y=scale_to_trace(m,p,t,d,dr,bracket)
            if y is not None:
                witnesses.append((y,p,sol))
    else:
        # A fixed mass is valid for every true trace in the certified interval.
        inner_lo=thi*(1-frac)
        inner_hi=tlo*(1+frac)
        require(inner_hi>inner_lo, "Trace interval wider than positive relaxation")
        margin=(8*n+120)*NATIVE_EPS*max(1.,inner_hi)
        ai,ri,h=polytope(n//2,INNER_CAP,inner_lo+margin,inner_hi-margin,d+dr,d-dr)
        x,sol=quadratic_min(g,b,ai,ri,h,init)
        p=float(np.clip(x[-1],0.,1.))
        m=np.minimum(np.maximum(0., x[:-1]),INNER_CAP*np.repeat([p,1-p], n//2))
        if inner_lo+margin/4 <= math.fsum((d-dr)*m) and math.fsum((d+dr)*m) <= inner_hi - margin/4:
            witnesses.append((m,p,sol))
    uw=[dict(m=m.tolist(),pi_group0=p,upper=upper_for_mass(m,g,gr,b,br),solver=sol,
             represented_trace_interval=[math.fsum(m*(d-dr)),math.fsum(m*(d+dr))])
        for m,p,sol in witnesses]
    upper=max([x["upper"] for x in uw]) if len(uw)==(2 if frac==0 else 1) else None
    require(upper is None or lower<=upper, "Certificate endpoints crossed")
    return {**common,"lower":lower,"upper":upper,"status":"enclosed" if upper is not None else "upper_unresolved",
            "outer_solver":solver,"tangent_certificate":linear,"strict_witnesses":uw}


def validate_receipt(npz_path,receipt,protocol_pin, center):
    require(receipt["plan_sha256"]==protocol_pin and receipt["center"]==center and
            receipt["npz_sha256"]==digest(npz_path),"Missing or changed label packet")
    with np.load(npz_path,allow_pickle=False) as pack:
        result={k:pack[k] for k in pack.files}
    require(all(np.isfinite(v).all() for v in result.values()),"Non-finite label packet")
    for name in ("gram_radius","trace_radius","arithmetic_radius","whitening_radius"):
        require(np.all(result[name]>=0), "Negative numerical uncertainty")
    return result


def known_answer():
    g=np.eye(4)
    d=np.ones(4)
    r=np.zeros(4)
    diag=np.array([.12,.06,.16,.11])
    trace0=float(np.sum(diag))
    expected=-float(diag@diag)
    a=interval_qp(g,np.zeros_like(g),d,r,diag,r,[trace0,trace0],0)
    b=interval_qp(g,np.zeros_like(g),d,r,diag,r,[3.,3.],0)
    # Rational dot-phase identity at a deterministic dyadic fixture.
    u,v=Fraction(7,16),Fraction(-3,8)
    weight=Fraction(15,16)
    target=Fraction(3,8)*(u*u+v*v)**2*weight**2
    z=np.zeros((1,1))
    phases=independent_quartic(np.array([[float(u)]]),np.array([[float(v)]]),z,z,z,z,float(weight))
    mid,error=map(lambda x: Fraction(float(x[0,0])), phases[:2])
    require(mid-error <= target <= mid+error and a["lower"]<=expected<=a["upper"] and
            b["status"]=="infeasible_by_group_cap", "Known answer failed")
    # Independent exact rational dot, including near cancellation.
    aa=np.array([[.125,.50000000000004,-.250000000000001,0.0000000001]])
    bb=np.array([[.999999999994],[.249999999999],[.999999999997],[-.01]])
    v,e=split_gemm(aa,bb)
    actual=sum(Fraction(float(x))*Fraction(float(y)) for x,y in zip(aa[0],bb[:,0],strict=True))
    require(Fraction(float(v[0,0]))-Fraction(float(e[0,0])) <= actual
            <= Fraction(float(v[0,0]))+Fraction(float(e[0,0])),
            "Compensated dot interval missed exact dyadic answer")
    bad=[]
    with TemporaryDirectory(prefix="v196-axis-certificate-") as temp:
        tmp=Path(temp)/"labels.npz"
        result={"plan_sha256":"pin","center":"a-010","npz_sha256":"missing"}
        for name in ("missing_lineage","altered_label_packet","negative_gram_radius"):
            if name=="missing_lineage":
                result["plan_sha256"]="other"
            elif name=="altered_label_packet":
                np.savez(tmp,label=np.ones(4))
                result["plan_sha256"]="pin"
            else:
                np.savez(tmp,gram_radius=-np.ones((4,4)),trace_radius=np.zeros(4),
                         arithmetic_radius=np.zeros(4),whitening_radius=np.zeros(4))
                result["npz_sha256"]=digest(tmp)
            try:
                validate_receipt(tmp,result,"pin","a-010")
            except ValueError:
                bad.append(name)
            else:
                raise ValueError("Known-bad label packet passed")
    return {"phase_interval_contains_exact_dyadic":True,"split_dot_contains_exact_dyadic":True,
            "qp_exact_value":expected,"qp_enclosure":[a["lower"],a["upper"]],
            "closure_refused":True,"rejected":bad}


def qp_main(args):
    ans=known_answer()
    ctr=archive_centres(args.protocol)
    handoff=read(Path("results/research/route-b/v195-step065a-a800-handoff/final/numerical-handoff.json"))
    registry=read(Path("results/research/route-b/v193-step065a/development-a-registry.json"))
    require(handoff["numerical_handoff_issued"] and not handoff["formal_streams_opened"], "Unverified parent handoff")
    output={}
    for center in args.protocol["locally_replayed_controls"]:
        if args.only_center is not None and center!=args.only_center:
            continue
        started=perf_counter()
        incoming=args.scratch/f"{center}-labels.json"
        npz_path=args.scratch/f"{center}-labels.npz"
        receipt=read(incoming)
        require(receipt["arithmetic_fallback_sha256"]==args.fallback_pin and receipt["whitening_action_sha256"]==args.action_pin, "Wrong arithmetic path")
        arrays=validate_receipt(npz_path,receipt,args.protocol_pin,center)
        require(len(arrays["label"])==math.prod(args.protocol["shared_axes"]),
                "Missing axis labels")
        require(receipt["passed"]==int(arrays["passed"].sum()), "Changed label pass count")
        physical_trace=receipt["bounds_from_prior_trace_receipt"]
        g,gr,d,dr,b=(arrays[key] for key in ("gram","gram_radius","trace","trace_radius","label"))
        br=outward(arrays["arithmetic_radius"]+arrays["whitening_radius"]+16*TINY)
        gates=(receipt["passed"]==256)
        rows=[]
        if gates or args.split:
            for frac in args.protocol["relative_trace_radii"]:
                test=interval_qp(g,gr,d,dr,b,br,physical_trace,frac)
                u=test["upper"]
                test["upper_below_D"]=u is not None and u<0
                test["upper_below_frozen_B"]={model:u is not None and u < handoff["model_endpoints"][center][
                    "model_intervals"][model]["full"]["interval"][0] for model in args.protocol["models"]}
                rows.append(test)
        output[center]=dict(numerical_gate_pass=gates, label_receipt=receipt, trace_bands=rows,
                            elapsed_qp_seconds=perf_counter()-started,
                            missing_axis_labels=np.flatnonzero(~arrays["passed"]).tolist())
        print(center,len(rows),"QP rows",flush=True)
    new=[c for c,p in output.items() if p["numerical_gate_pass"]]
    full=sorted(x["id"] for x in registry["centers"])
    require(len(full)==52 and len(set(full))==52,"Development A denominator changed")
    out={"schema":"tdcii-v196-fixed-basis-reachability-receipt-v1",
         "protocol_sha256":args.protocol_pin,"implementation_sha256":digest(Path(__file__)),
         "known_answer":ans,"registered_centres":52,"adjudicated_new_centres":new,
         "missing":sorted(set(full)-set(new)), "controls":output,
         "original_sha256_gate_passed":False,"original_failures_retained":["a-004","a-008","a-022"],
         "physical_held_streams_opened":False,"legacy_chains_restarted":False,
         "full_stratified_capacity_claim":False,"physical_fit_admitted":False}
    write_json(args.scratch/"reachability.json",out)


if __name__=="__main__":
    args=input_args()
    if args.mode=="labels":
        label_main(args)
    else:
        qp_main(args)
