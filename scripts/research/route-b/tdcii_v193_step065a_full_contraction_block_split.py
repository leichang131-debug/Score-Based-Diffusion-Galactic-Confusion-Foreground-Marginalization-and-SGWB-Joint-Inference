#!/usr/bin/env python3
"""Recompute the full, diagonal, and strict mixed endpoint contractions."""

from pathlib import Path
import math
import sys
from ctypes import CDLL, c_double, c_int, c_size_t
from time import perf_counter
import subprocess

import numpy as np

from tdcii_v193_step065a_direction_contract import (
    compile_native, digest, equilibrate, outward, require, twosum,
)
from tdcii_v193_step065a_full_family_caps import FAMILIES, model_caps

TINY = np.nextafter(0., 1.)
UNIT = 2.**-53


def matmul(a, b):
    """Use the platform float64 GEMM with the usual scalar-dot error bound."""
    if sys.platform != "darwin":
        return a @ b
    a, b = (np.ascontiguousarray(x) for x in (a, b))
    m, k = a.shape
    _, n = b.shape
    out = np.empty((m,n),dtype=np.float64)
    gemm(101,111,111,m,n,k,1.,a,k,b,n,0.,out,n)
    return out


if sys.platform == "darwin":
    accelerate = CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    gemm = accelerate.cblas_dgemm
    pointer = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    gemm.argtypes = [c_int]*6+[c_double,pointer,c_int,pointer,c_int,c_double,pointer,c_int]
    gemm.restype = None


def absmax(x):
    return float(np.max(np.abs(x), initial=0.))


def sum_up(a, axis):
    return outward(np.sum(a, axis=axis) + 16*a.shape[axis]*TINY, 2*a.shape[axis]+10)


def sum_rows(a):
    """Positive row reduction with consistent amplification bound."""
    return sum_up(a, 1)


def row_norm(a):
    m = np.max(np.abs(a), axis=1)
    work = a/np.where(m > 0., m, 1.)[:, None]
    return outward(np.sqrt(sum_rows(work**2))*m + 16*TINY, 14)


def fold(a, b, c):
    """Collapse three decoded arrays with a compensated final addition."""
    h, x = twosum(a, b)
    h, y = twosum(h, c)
    return h, outward(np.abs(x)+np.abs(y)+16*TINY)


def exact_scale_and_split_rows(x):
    _, ex = np.frexp(np.max(np.abs(x), axis=1))
    xn = np.ldexp(x, -ex[:, None])
    require(np.array_equal(np.ldexp(xn, ex[:, None]), x), "Projection scaling lost input bits")
    a = np.ldexp(np.trunc(np.ldexp(xn, 20)), -20)
    require(np.all((a == 0) | (np.abs(xn) <= 2*np.abs(a))),
            "Projection splitting needs an exact difference")
    return a, xn-a, xn, ex


def projection_operator(lib, high, low, scale):
    h, l, ar, _ = equilibrate(
        lib, (np.ascontiguousarray(high.T), np.ascontiguousarray(low.T), np.zeros_like(high)),
        scale, (len(scale), len(scale)))
    h, l, ar = (np.ascontiguousarray(v.T) for v in (h, l, ar))
    # Equilibrate divides the kth input column by the frozen physical scale[k].
    b0, b1, bn, exp = exact_scale_and_split_rows(h)
    bl, br = (np.ldexp(v, -exp[:, None]) for v in (l, ar))
    require(np.array_equal(np.ldexp(bl, exp[:, None]), l), "Operator low limb lost scaling bits")
    br = np.nextafter(br, np.inf)
    require(np.all(np.ldexp(br, exp[:, None]) >= ar), "Operator radius rescaling narrowed")
    return b0, b1, bn, bl, br, exp


def operator_support(precomputed, cols):
    arrays = [np.ascontiguousarray(x[:, cols]) for x in precomputed[:-1]]
    return [np.ascontiguousarray(x.T) for x in arrays], [row_norm(x) for x in arrays], precomputed[-1]


def blocked_project(sources, support):
    """Two exact 20-bit leading limbs and four small BLAS tails."""
    b, norms, eb = support
    b0, b1, _, bl, _ = b
    n0, n1, _, nl, ne = norms
    a0, a1, a, ea = exact_scale_and_split_rows(sources)
    require(len(a.T) * 2**40 < 2**53, "Leading fixed-point sum is out of budget")
    # a0 b0 product and its signed sum are exact binary64 on the chosen grid.
    m = matmul(a0,b0)
    aa0, aa1, na = (row_norm(x) for x in (a0, a1, a))
    g = outward((2*a.shape[1]+12)*UNIT, 6)
    error = 16*a.shape[1]*TINY
    for left, right, la, rb in ((a0, b1, aa0, n1), (a1, b0, aa1, n0),
                                (a1, b1, aa1, n1), (a, bl, na, nl)):
        m, lost = twosum(m, matmul(left,right))
        error = outward(error+np.abs(lost)+g*la[:, None]*rb[None, :]+32*a.shape[1]*TINY)
    error = outward(error+na[:, None]*ne[None, :]+32*a.shape[1]*TINY)
    exp = ea[:, None]+eb[None, :]
    return np.ldexp(m, exp), outward(np.ldexp(error, exp)+16*TINY)


def square_pair(c, s, ec, es):
    c2, s2, cs = c*c, s*s, c*s
    rc = outward(ec*(2*np.abs(c)+ec)+3*UNIT*np.abs(c2)+16*TINY)
    rs = outward(es*(2*np.abs(s)+es)+3*UNIT*np.abs(s2)+16*TINY)
    re = outward(np.abs(c)*es+np.abs(s)*ec+ec*es+3*UNIT*np.abs(cs)+16*TINY)
    return (c2,s2,cs), (rc,rs,re)


def phase_sum(c2, s2, cs, rc, rs, re):
    """Four rays after any diagonal coordinate weighting, with interval."""
    require(c2.shape == s2.shape == cs.shape == rc.shape == rs.shape == re.shape,
            "Four-phase interval shape changed")
    x = (3*(c2*c2+s2*s2)+2*c2*s2+4*cs*cs)*.125
    dy = (3*(rc*(2*c2+rc)+rs*(2*s2+rs))+
          2*(c2*rs+s2*rc+rc*rs)+4*re*(2*np.abs(cs)+re))*.125
    e = outward(dy + 24*UNIT*x + 64*TINY, 36)
    return x, e


def tree_sum(values, axis):
    val = np.sum(values, axis=axis)
    mag = sum_up(np.abs(values), axis)
    return val, outward((values.shape[axis]+8)*UNIT*mag+16*values.shape[axis]*TINY)


def aggregate_chunks(chunks):
    a, b = zip(*chunks, strict=True)
    m = np.asarray(a)
    r = np.asarray(b)
    def signed(x):
        center = math.fsum(x)
        guard = 4*math.ulp(center)+16*TINY
        return center, guard
    shape = m.shape[1:]
    linear = m.reshape(len(m), -1).T
    rad = r.reshape(len(r), -1).T
    midpoint = np.array([signed(z)[0] for z in linear])
    own = np.array([signed(z)[1] for z in linear])
    scatter = np.array([sum(signed(z)) for z in rad])
    return midpoint.reshape(shape), outward(own+scatter+16*TINY).reshape(shape)


def build_native(dst):
    filename = Path("scripts/research/route-b/tdcii_direction_eft.c")
    lib, record = compile_native(dst/"rays.dylib",filename)
    src = Path(__file__).with_name("tdcii_coordinate_quartic.c")
    new = dst/"coordinates.dylib"
    subprocess.run(["clang", *record["flags"], str(src), "-o", str(new)], check=True)
    other = CDLL(str(new))
    dot = other.tdcii_coordinate_quartic
    p = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    dot.argtypes = [c_size_t]+[p]*12
    dot.restype = None
    lib.tdcii_coordinate_quartic = dot
    return lib,{**record, "coordinate_source_sha256": digest(src), "coordinate_binary_sha256": digest(new)}


def timed_values(lib, source, manifest, axes, masses, scales, weights, inverse_hi, inverse_lo,
                 *, progress=True, limits=None):
    """Use all source IDs with independent projection and exact phase identity.

    Output errors are arithmetic envelopes for the represented split inverse.
    The operator's relative solve defect is handled by the Loewner budget.
    """
    start = perf_counter()
    dims = len(scales)
    axis_count = len(axes)
    require(inverse_hi.shape == inverse_lo.shape == (dims,dims) and
            theta_arrays_ok(axes, masses, scales, weights), "Invalid fixed chart for contraction")
    chart = projection_operator(lib, inverse_hi, inverse_lo, scales)
    ax2 = axes**2
    ax2_round = outward(3*UNIT*ax2+16*TINY)
    ids_file = manifest["source_ids_file"]
    roster_path = source / ids_file["file"]
    require(digest(roster_path) == ids_file["sha256"], "Source roster bytes changed")
    roster = np.load(roster_path, allow_pickle=False)
    seen = np.zeros(len(roster), dtype=bool)
    batches = manifest["coefficient_files"]
    require(len(roster) == 218547 and len(batches) == 720, "Frozen roster denominator changed")
    full_values, diag_values, mixed_sum_values, mixed_roots_values = [], [], [], []
    # One contiguous support is shared by many source batches. Cache the latest.
    prior_support = None
    axis_trans = np.ascontiguousarray(axes.T)
    weighted_trans = np.ascontiguousarray(ax2.T)
    weighted_error_trans = np.ascontiguousarray(ax2_round.T)
    axes_norm = row_norm(axes)
    batch_total = len(batches) if limits is None else limits
    max_arithmetic_radius_projection = 0.
    for index, info in enumerate(batches[:batch_total]):
        filename = source / info["file"]
        require(digest(filename) == info["sha256"], "Source coefficient bytes changed")
        with np.load(filename, allow_pickle=False) as batch:
            rows, ids, cols, c, s = (batch[k] for k in ("source_rows","source_ids","columns","cosine","sine"))
            require(len(rows) == len(ids) == len(np.unique(rows)) == info["count"]
                    and not np.any(seen[rows]) and np.all((rows >= 0) & (rows < len(roster)))
                    and np.array_equal(ids, roster[rows]) and len(cols) == len(np.unique(cols))
                    and np.all((cols >= 0) & (cols < dims))
                    and c.dtype == s.dtype == np.float64 and c.shape == s.shape == (len(rows),len(cols))
                    and np.isfinite(c).all() and np.isfinite(s).all(), "Source IDs or support changed")
        seen[rows] = True
        if prior_support is None or not np.array_equal(cols, prior_support):
            support = operator_support(chart, cols)
            prior_support = cols.copy()
        c, ec = blocked_project(c, support)
        s, es = blocked_project(s, support)
        max_arithmetic_radius_projection = max(max_arithmetic_radius_projection, absmax(ec), absmax(es))
        values, radii = batch_moments(c, s, ec, es, axes, ax2, ax2_round,
                                     native=lib, axis_trans=axis_trans, weighted_trans=weighted_trans,
                                     weighted_error_trans=weighted_error_trans,
                                     axes_norm=axes_norm)
        weight = float(weights[info["band_index"]])
        w2 = weight*weight
        for out, (val, rad) in zip((full_values,diag_values,mixed_sum_values,mixed_roots_values),
                                     zip(values,radii,strict=True),strict=True):
            m, own = tree_sum(val*w2, 0)
            propagated = sum_up(rad*w2+16*TINY, 0)
            out.append((m, outward(propagated + own + 5*UNIT*np.abs(m) + 16*TINY, 10)))
        if progress and (index+1)%90 == 0:
            print(f"{index+1}/{batch_total} full-coordinate source contraction", flush=True)
    require(limits is not None or seen.all(), "Incomplete enrolled source replay")
    results = [aggregate_chunks(v) for v in (full_values, diag_values, mixed_sum_values, mixed_roots_values)]
    moments = []
    input_errors = []
    for mass in masses:
        diag_mass_mid = mass @ (ax2*ax2)
        diag_mass_rad = outward((3*axis_count+30)*UNIT*diag_mass_mid+32*axis_count*TINY)
        fm, fr = positive_compensated_contraction(mass, np.zeros_like(mass), *results[0])
        dm, dr = positive_compensated_contraction(diag_mass_mid, diag_mass_rad, *results[1])
        cm, cr = positive_compensated_contraction(mass, np.zeros_like(mass), *results[2])
        difference, tail = twosum(cm,-dm)
        moments.append([-2*fm,-2*dm,-difference])
        input_errors.append([outward(2*fr),outward(2*dr),outward(cr+dr+abs(tail)+16*TINY)])
    roots = {}
    for key, (center, rad), coeff in (
            ("full", results[0], 8/3), ("diagonal", results[1], 8/3), ("mixed", results[3], 1.)):
        upper_moment = outward(center+rad+16*TINY)
        roots[key] = outward(np.sqrt(np.sqrt(outward(coeff*upper_moment+16*TINY)))+16*TINY).tolist()
    return {
        "elapsed_seconds": perf_counter()-start, "sources": int(seen.sum()),
        "batches": batch_total, "four_phase_rays": 4,
        "represented_negative_twice_contraction": moments,
        "contraction_arithmetic_radius": [[float(x) for x in row] for row in input_errors],
        "represented_source_fourth_roots_upper": roots,
        "matrix_backend": "Apple Accelerate cblas_dgemm" if sys.platform == "darwin" else "NumPy matmul",
        "maximum_per_coordinate_arithmetic_radius": max_arithmetic_radius_projection,
    }


def theta_arrays_ok(axes, masses, scales, weights):
    return (axes.shape == (256,len(scales)) and masses.shape == (6,len(axes))
            and len(weights) == 7 and np.all(masses >= 0.) and np.all(scales > 0.)
            and np.all(weights >= 0.) and all(np.isfinite(x).all() for x in (axes,masses,scales,weights)))


def positive_compensated_contraction(a, ar, b, br):
    terms = a*b
    center = math.fsum(terms)
    er = outward(np.abs(a)*br+np.abs(b)*ar+ar*br+3*UNIT*np.abs(terms)+16*TINY)
    radius = math.fsum(er)+8*math.ulp(center)+16*TINY
    return center, float(outward(radius+4*math.ulp(radius)+16*TINY))


def balanced_merge(mid,rad):
    while len(mid)>1:
        mins=[]
        rads=[]
        for i in range(0,len(mid)-1,2):
            m,l=twosum(mid[i],mid[i+1])
            mins.append(m)
            rads.append(outward(rad[i]+rad[i+1]+np.abs(l)+16*TINY))
        if len(mid)%2:
            mins.append(mid[-1])
            rads.append(rad[-1])
        mid,rad=mins,rads
    return mid[0],rad[0]


def bounded_matmul(left, right, radius, *, positive=False,
                   weight_radii=None, size=256, group_ends=None):
    if group_ends is None:
        group_ends=list(range(size,left.shape[1],size))+[left.shape[1]]
    mid, spread = [], []
    start=0
    for stop in group_ends:
        band=slice(start,stop)
        columns=stop-start
        a,b=left[:,band], right[band]
        center=matmul(a,b)
        gamma=outward((2*columns+12)*UNIT)
        if positive:
            envelope=center
            target = b
        else:
            envelope=matmul(np.abs(a),np.abs(b))
            target = np.abs(b)
        rhs=matmul(radius[:,band],target)
        weight_err=0.
        if weight_radii is not None:
            # Keep this product distinct from signed input error. Add both
            # coordinate-coefficient contributions to uncertain weights.
            weight_err=matmul(outward(np.abs(a)+radius[:,band]),weight_radii[band])
        rounding=outward(rhs+weight_err+gamma*(envelope+rhs+weight_err)+
                         16*columns*TINY,2*columns+16)
        mid.append(center)
        spread.append(rounding)
        start=stop
    return balanced_merge(mid,spread)


def batch_moments(c, s, ec, es, axes, ax2, ax2_round, *, native=None, axis_trans=None,
                  weighted_trans=None, weighted_error_trans=None, axes_norm=None):
    axis_trans = axes.T if axis_trans is None else axis_trans
    weighted_trans = ax2.T if weighted_trans is None else weighted_trans
    weighted_error_trans = ax2_round.T if weighted_error_trans is None else weighted_error_trans
    ndim=c.shape[1]
    csa,eca=bounded_matmul(c,axis_trans,ec)
    ssa,esa=bounded_matmul(s,axis_trans,es)
    full_pair, full_rad = square_pair(csa,ssa,eca,esa)
    full, fullr = phase_sum(*full_pair,*full_rad)
    if native is None:
        terms, spreads = square_pair(c,s,ec,es)
        diagonal, diagonalr = phase_sum(*terms,*spreads)
    else:
        diagonal, diagonalr, *all_terms = [np.empty(c.shape,dtype=np.float64) for _ in range(8)]
        native.tdcii_coordinate_quartic(c.size,c,s,ec,es,diagonal,diagonalr,*all_terms)
        terms = all_terms[:3]
        spreads = all_terms[3:]
    dotters=tuple(bounded_matmul(x,weighted_trans,e,positive=i<2,
                                  weight_radii=weighted_error_trans)
                   for i,(x,e) in enumerate(zip(terms,spreads,strict=True)))
    (wc,wc_r),(ws,ws_r),(wd,wd_r)=dotters
    mixed,mixedr=phase_sum(wc,ws,wd,wc_r,ws_r,wd_r)
    plus,plus_lost=twosum(wc,ws)
    bound=outward(wc_r+ws_r+np.abs(plus_lost)+16*TINY)
    roots=plus*plus
    rootsr=outward(bound*(2*plus+bound)+3*UNIT*roots+16*TINY)
    return (full,diagonal,mixed,roots),(fullr,diagonalr,mixedr,rootsr)

def combined_caps(axes, masses, q, eps, rho, kappa, moments):
    # B F_r = I + R, F_* = F_r(I+E), so B F_* = I+R+E+RE.
    effective = float(outward(eps+rho+eps*rho+16*TINY))
    ax_norm = row_norm(axes)
    sqrt2k = float(outward(np.sqrt(outward(2*kappa))+16*TINY))
    extra_step = {
        "full": outward(effective*sqrt2k*ax_norm+16*TINY),
        "diagonal": outward(effective*sqrt2k+16*TINY),
        "mixed": outward(effective*sqrt2k*np.max(np.abs(axes),axis=1)+16*TINY),
    }
    roots = {family: outward(np.asarray(value)+extra_step[family]+16*TINY)
             for family,value in moments["represented_source_fourth_roots_upper"].items()}
    caps = model_caps(axes,masses,q,effective,kappa,base_roots=roots)
    all_arithmetic = outward(np.asarray(moments["contraction_arithmetic_radius"])/q[:,(0,2,3)])
    caps["arithmetic_relative_upper"] = all_arithmetic.tolist()
    caps["combined_white_and_arithmetic_relative_upper"] = outward(
        np.asarray(caps["normalized_endpoint_change_upper"])+all_arithmetic+16*TINY).tolist()
    return caps


def certification(args):
    import json

    def read(p):
        return json.loads(p.read_text())

    plan = read(args.protocol)
    chart_path = args.chart / "chart.json"
    source_path = args.source / "source-bank.json"
    inverse_path = args.inverse / "receipt.json"
    chart, source, factor, inverse, dominance = (
        read(p) for p in (chart_path, source_path, args.factor_receipt, inverse_path, args.dominance))
    flags = {key: plan[key] for key in
             ("original_sha256_gate_passed", "formal_52_started", "held_out_physical_confirmation_opened",
              "new_observation_draws", "sealed_streams", "legacy_sampling")}
    require(plan["thresholds"] == {"total_relative": 1e-10, "whitening_relative": 2e-11,
                                    "source_relative_allocation": 4e-11,
                                    "arithmetic_relative_allocation": 4e-11}
            and args.target in plan["controls"]["targets"]
            and (chart["center"] in plan["controls"]["centers"] and chart["bank"] in plan["controls"]["banks"])
            and inverse["protocol_sha256"] == digest(args.protocol)
            and inverse["chart_sha256"] == factor["chart_receipt_sha256"] == digest(chart_path)
            and chart["bank_manifest_sha256"] == digest(source_path)
            and (inverse["center"], inverse["bank"], inverse["target"])
            == (chart["center"], chart["bank"], args.target)
            and factor["center"] == dominance["center"] == chart["center"]
            and factor["bank"] == dominance["bank"] == chart["bank"]
            and inverse["factor_sha256"] == dominance["factor_receipt_sha256"] == digest(args.factor_receipt)
            and dominance["chart_receipt_sha256"] == digest(chart_path)
            and inverse["verified_against_two_limb_triangular_factor"] is True
            and all(inverse[k] == v for k,v in flags.items())
            and all(dominance[k] == v for k,v in flags.items()),
            "Changed repair protocol, inverse, or Loewner certificate")
    artifact_paths = {f"{key}.npy": args.chart / f"{key}.npy"
                      for key in ("axes", "q", "masses", "scale", "weights")}
    artifact_paths.update((key, args.inverse / key) for key in ("inverse-hi.npy", "inverse-lo.npy"))
    expected = {f"{key}.npy": chart["array_sha256"][key]
                for key in ("axes", "q", "masses", "scale", "weights")}
    expected.update(inverse["outputs"])
    require(all(digest(path) == expected[key] for key, path in artifact_paths.items()),
            "Changed factor or endpoint array")
    kappa_key = "rounded" if args.target == "factor_only" else "fine"
    kappa = dominance[f"certified_foreground_upper_ratio_{kappa_key}"]
    eps = factor["targets"][args.target]["factor_refinement"][
        "reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inverse["left_defect_frobenius_upper"]
    require(0 < kappa <= 2 and 0 <= eps < 1 and 0 <= rho < 1, "Invalid relative enclosure")
    paths = {
        "protocol": args.protocol, "chart": chart_path, "source": source_path,
        "inverse": inverse_path, "factor": args.factor_receipt, "dominance": args.dominance,
        "implementation": Path(__file__),
        "geometry_implementation": Path(__file__).with_name("tdcii_v193_step065a_full_family_caps.py"),
        "native_contraction": Path("scripts/research/route-b/tdcii_direction_eft.c"),
        "native_coordinate": Path(__file__).with_name("tdcii_coordinate_quartic.c"),
    }
    return {
        "schema": "tdcii-v193-step065a-repaired-full-contraction-freeze-v1",
        "inputs_sha256": {key: digest(path) for key,path in paths.items()},
        "arrays_sha256": expected,
        "center": chart["center"], "bank": chart["bank"], "target": args.target,
        "thresholds": plan["thresholds"],
        "factor_error_frobenius_upper": eps, "solve_error_frobenius_upper": rho,
        "source_covariance_ratio_upper": kappa, "family_order": list(FAMILIES),
        "model_order": chart["model_names"], **flags,
    }, artifact_paths, source


def apply_registration(args, reg, artifacts, source):
    from tempfile import TemporaryDirectory

    start = perf_counter()
    arrays = {name.removesuffix(".npy"): np.load(path, mmap_mode="r", allow_pickle=False)
              for name,path in artifacts.items()}
    with TemporaryDirectory(prefix="tdcii-4pt-") as native_tmp:
        lib, binary = build_native(Path(native_tmp))
        data = timed_values(lib, args.source, source, arrays["axes"], arrays["masses"],
                            arrays["scale"], arrays["weights"], arrays["inverse-hi"], arrays["inverse-lo"])
    args_for_caps = (arrays["axes"], arrays["masses"], arrays["q"])
    eps, rho, kappa = (reg[k] for k in ("factor_error_frobenius_upper",
                                        "solve_error_frobenius_upper", "source_covariance_ratio_upper"))
    caps = combined_caps(*args_for_caps, eps, rho, kappa, data)
    factor_caps = combined_caps(*args_for_caps, eps, 0., kappa, data)["normalized_endpoint_change_upper"]
    solve_caps = combined_caps(*args_for_caps, 0., rho, kappa, data)["normalized_endpoint_change_upper"]
    result = {}
    for i, model in enumerate(reg["model_order"]):
        row = {}
        for j, name in enumerate(FAMILIES):
            q_low = float(arrays["q"][i, (0,2,3)[j]])
            white = caps["normalized_endpoint_change_upper"][i][j]
            ar = caps["arithmetic_relative_upper"][i][j]
            row[name] = {
                "q_lower": q_low,
                "signed_minus_2c": data["represented_negative_twice_contraction"][i][j],
                "contraction_arithmetic_radius": data["contraction_arithmetic_radius"][i][j],
                "factor_only_relative_upper_diagnostic": factor_caps[i][j],
                "solve_only_relative_upper_diagnostic": solve_caps[i][j],
                "shared_factor_solver_whitening_relative_upper": white,
                "contraction_arithmetic_relative_upper": ar,
                "combined_white_arithmetic_relative_upper": caps["combined_white_and_arithmetic_relative_upper"][i][j],
                "whitening_pass": white <= reg["thresholds"]["whitening_relative"],
                "arithmetic_pass": ar <= reg["thresholds"]["arithmetic_relative_allocation"],
            }
        result[model] = row
    return {
        **reg, "schema": "tdcii-v193-step065a-repaired-full-contraction-v1",
        "registration_sha256": digest(args.registration), "native": binary, "replay": data,
        "endpoints": result, "wall_seconds": perf_counter()-start,
    }


def known_answer(lib):
    from fractions import Fraction

    hi = np.array([[.9,0.,0.], [-.33,1.4,0.],[1.2,-.25,1.7]])
    lo = np.array([[.4,0.,0.], [-.2,.5,0.],[.2,-.1,-.1]]) * (2.**-55)
    scales = np.array([.33,1.125,1.65])
    c = np.array([[.37,-.125,.3],[-.3,.125,-.5]])
    s = np.array([[.2,.21,-.23],[-.25,.4,.33]])
    axes = np.array([[.33,-.56,.28],[-.4,.44,.47]])
    ax2 = axes**2
    support = operator_support(projection_operator(lib,hi,lo,scales), np.arange(len(scales)))
    pc, rc = blocked_project(c,support)
    ps, rs = blocked_project(s,support)
    Q = Fraction
    def exact_project(pair):
        return [[sum((Q(x)+Q(y))*Q(z)/Q(v) for x,y,z,v in zip(hi[i],lo[i],row,scales,strict=True))
                 for i in range(len(scales))] for row in pair]
    yc, ys = exact_project(c), exact_project(s)
    count = 0
    for p, rad, reference in ((pc,rc,yc),(ps,rs,ys)):
        for mid, rr, exact in zip(p.flat,rad.flat,np.asarray(reference,dtype=object).flat,strict=True):
            require(abs(Q(mid)-exact) <= Q(rr), "Independent rational projected source missed enclosure")
            count += 1
    moments, radii = batch_moments(pc,ps,rc,rs,axes,ax2,outward(3*UNIT*ax2),native=lib)
    phase = ((1,0,Q(1,4)), (0,1,Q(1,4)), (1,1,Q(1,16)), (1,-1,Q(1,16)))
    expected = tuple(np.array([[Q(0)]*width for _ in range(len(c))],dtype=object)
                     for width in (len(axes),len(scales),len(axes),len(axes)))
    for row, (ec,es) in enumerate(zip(yc,ys,strict=True)):
        for a,b,mass in phase:
            ray = [a*x+b*y for x,y in zip(ec,es,strict=True)]
            for i, val in enumerate(ray):
                expected[1][row,i] += mass*val**4
            for j, axis in enumerate(axes):
                z = [Q(u)*v for u,v in zip(axis,ray,strict=True)]
                expected[0][row,j] += mass*sum(z)**4
                expected[2][row,j] += mass*sum(v*v for v in z)**2
        for j, axis in enumerate(axes):
            expected[3][row,j] = sum(Q(a)**2*(x*x+y*y)
                                        for a,x,y in zip(axis,ec,es,strict=True))**2
    for mid, radius, exact in zip(moments,radii,expected,strict=True):
        for m,r,t in zip(mid.flat,radius.flat,exact.flat,strict=True):
            require(abs(Q(m)-t) <= Q(r), "Independent rational four-phase check missed enclosure")
            count += 1
    return {"passed": True, "exact_rational_contract_checks": count, "rays": len(phase)}


def main():
    import argparse
    import json
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "chart", "source", "inverse", "factor-receipt", "dominance",
                 "out", "freeze", "registration"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--target", choices=("factor_only","combined"))
    parser.add_argument("--known-answer", action="store_true")
    args = parser.parse_args()
    if args.known_answer:
        with TemporaryDirectory(prefix="tdcii-4pt-fixture-") as temp:
            lib, native = build_native(Path(temp))
            print(json.dumps({**known_answer(lib),"native":native}, indent=2, allow_nan=False))
        return
    state, artifacts, source = certification(args)
    if args.freeze:
        with args.freeze.open("x") as output:
            json.dump(state,output,indent=2,allow_nan=False)
            output.write("\n")
        return
    require(args.registration is not None and state == json.loads(args.registration.read_text())
            and not args.out.exists(), "Use the pre-run freeze, and keep existing evidence")
    result = apply_registration(args,state,artifacts,source)
    with args.out.open("x") as output:
        json.dump(result,output,indent=2,allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
