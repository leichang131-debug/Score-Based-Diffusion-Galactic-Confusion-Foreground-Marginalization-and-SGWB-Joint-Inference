#!/usr/bin/env python3
"""Certify each fourth-moment coordinate on one fixed reconstructed input."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
OLD = SCRIPTS / "replay-tdcii-v193-step065a-coordinate-sheet.py"
OLD_CHART = Path("results/research/route-b/v193-step065a-forward-coordinate-completion/whitening/charts")
SHEET = runpy.run_path(str(OLD))
METHOD = SHEET["METHOD"]
REFINER = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065a-refined-cholesky.py"))
INVERSE = runpy.run_path(str(SCRIPTS / "build-tdcii-v193-step065a-two-limb-whitener.py"))
CORE = REFINER["CORE"]
TINY, UNIT = SHEET["TINY"], SHEET["UNIT"]
outward, digest, read, require, write = (SHEET[k] for k in ("outward", "digest", "read", "require", "write"))
multiply = METHOD["matmul"]
up = CORE["up"]
CENTERS = ("a-010", "a-012", "a-013", "a-040")
FLAGS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}
THRESHOLDS = {"total_relative": 1e-10, "whitening_relative": 2e-11,
              "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}


def power_product(a, b):
    """Outward matrix product for nonnegative operands."""
    require(a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0], "Changed product shape")
    n = a.shape[1]
    return outward(multiply(a, b) + 32 * n * TINY, 2 * n + 12)


def native_factor_product(fh, fl):
    """Enclose exact (F_hi+F_lo)(F_hi+F_lo)^T in separate limbs."""
    fht = np.ascontiguousarray(fh.T)
    hi, lo, radius = REFINER["dot_enclosure"](fht, fht, symmetric=True)
    for a, b, symmetric_copy in ((fh, fl.T, True), (fl, fl.T, False)):
        center = multiply(a, b)
        local = outward((2 * len(a) + 12) * UNIT * power_product(np.abs(a), np.abs(b))
                        + 32 * len(a) * TINY, 10)
        hi, lo, radius = CORE["represented_sum"](hi, lo, radius, center)
        radius = up(radius + local)
        if symmetric_copy:
            hi, lo, radius = CORE["represented_sum"](hi, lo, radius, center.T)
            radius = up(radius + local.T)
    return hi, lo, radius


def supported_map(cov, scale, fh, fl, bh, bl, library, scalar_upper):
    """Use exact triangular B and a local enclosure of B C B^T−I."""
    n = len(scale)
    residual, cov_rad = CORE["OLD"]["compensated_residual"](
        library, cov, CORE["DenseGaussian"](fh, scale), *native_factor_product(fh, fl))
    residual, cov_rad = CORE["symmetrize"](residual, cov_rad)
    defect, defect_rad, defect_frob = INVERSE["left_defect"](bh, bl, fh, fl)
    babs = outward(np.abs(bh) + np.abs(bl), 6)
    dabs = outward(np.abs(defect) + defect_rad, 6)
    q, qlost = CORE["two_sum"](defect, defect.T)
    room = outward(defect_rad + defect_rad.T + np.abs(qlost) + power_product(dabs, dabs.T), 10)
    del defect, defect_rad, dabs
    # B_h R B_h^T retains the signed first-order part. Every omitted
    # inverse-low and R enclosure term is transported as a positive product.
    one = multiply(bh, residual)
    two = multiply(one, bh.T)
    rabs = np.abs(residual)
    g = outward((2 * n + 16) * UNIT, 8)
    first_radius = outward(g * power_product(np.abs(bh), rabs) + 32 * n * TINY, 8)
    rad = outward(power_product(first_radius, np.abs(bh.T))
                   + g * power_product(np.abs(one), np.abs(bh.T)) + 32 * n * TINY, 10)
    del first_radius, one
    low_abs = np.abs(bl)
    rad = outward(rad + power_product(power_product(low_abs, rabs), babs.T)
                   + power_product(power_product(np.abs(bh), rabs), low_abs.T)
                   + power_product(power_product(babs, cov_rad), babs.T), 10)
    del residual, cov_rad, rabs, babs, low_abs
    mid, lost = CORE["two_sum"](q, two)
    ran = outward(room + rad + np.abs(lost) + 32 * TINY, 12)
    mid, ran = CORE["symmetrize"](mid, ran)
    bound = outward(np.abs(mid) + ran, 8)
    eta = float(CORE["frob"](bound))
    require(0 <= eta < 0.01 and 0 <= defect_frob < 0.01, "Exact chart not certified positive")
    # H=chol(I+G)-I satisfies ||H||_F ≤ sqrt(1+eta) eta/(1-eta).
    # chol(I+G)^−1−I + Phi(G)=Phi(H H^T)+H² chol(I+G)^−1.
    lam = np.nextafter(1. - eta, -np.inf)
    h = outward(np.sqrt(outward(1. + eta, 6)) * eta / lam, 14)
    tnorm = outward(1. / np.nextafter(np.sqrt(lam), -np.inf), 8)
    second = float(outward((1. + tnorm) * h * h + 32 * TINY, 20))
    linear = CORE["lower_half"](bound)
    require(np.isfinite(linear).all() and np.all(linear >= 0), "Invalid component chart majorant")
    return linear, second, {"combined_congruence_frobenius_upper": eta,
                            "independently_recomputed_inverse_defect_frobenius_upper": defect_frob,
                            "componentwise_linear_maximum": float(linear.max()),
                            "nonlinear_action_bound": second,
                            "previous_scalar_action_bound": scalar_upper}


def exact_second_limb(tail):
    shifted = np.ldexp(np.trunc(np.ldexp(tail, 40)), -40)
    require(np.all((shifted == 0.) | (np.abs(tail) <= 2. * np.abs(shifted))),
            "Second leading limb failed exact subtraction")
    return shifted, tail - shifted


def second_limb_project(sources, support):
    """Accumulate two exact 20-bit leading limbs, keeping tails independently bounded."""
    b, norms, eb = support
    b0, b1, _, blo, _ = b
    _, _, _, nl, ne = norms
    a0, a1, a, ex = METHOD["exact_scale_and_split_rows"](sources)
    a_mid, a_tail = exact_second_limb(a1)
    b_mid, b_tail = exact_second_limb(b1)
    N = a.shape[1]
    require(N*2**40 < 2**53, "Second leading dot exceeds exact binary64 integer range")
    value = multiply(a0, b0)
    rad = np.full_like(value, 32 * N * TINY)
    for left, right in ((a0,b_mid), (a_mid,b0), (a_mid,b_mid)):
        value, lost = SHEET["twosum"](value, multiply(left,right))
        rad = outward(rad + np.abs(lost) + 32*N*TINY, 8)
    a_head = a0 + a_mid
    b_head = b0 + b_mid
    require(np.array_equal(a_head + a_tail, a)
            and np.array_equal(b_head + b_tail, b[2]), "Leading limbs lost a decoded coefficient")
    a_hi, a_left, anorm = (METHOD["row_norm"](x) for x in (a_head, a_tail, a))
    b_hi, b_left = (METHOD["row_norm"](x.T) for x in (b_head, b_tail))
    g = outward((2*N+12)*UNIT, 6)
    for left,right,encl_l,encl_r in ((a_head,b_tail,a_hi,b_left),
                                    (a_tail,b[2],a_left,outward(b_hi+b_left,6)),
                                    (a,blo,anorm,nl)):
        value, lost = SHEET["twosum"](value, multiply(left,right))
        rad = outward(rad + np.abs(lost) + g*encl_l[:, None]*encl_r[None, :] + 32*N*TINY, 10)
    rad = outward(rad + anorm[:, None]*ne[None, :] + 32*N*TINY, 10)
    exponent = ex[:, None] + eb[None, :]
    return np.ldexp(value,exponent), outward(np.ldexp(rad,exponent)+16*TINY)


def chart_projection_error(values, arithmetic, linear, second, scalar):
    """Per-source white errors, using independently enclosed local Taylor map."""
    bound = outward(np.abs(values) + arithmetic, 8)
    norms = METHOD["row_norm"](bound)
    rest = outward(second * norms + 32 * TINY, 10)[:, None]
    comp = outward(power_product(bound, np.ascontiguousarray(linear.T)) + rest + 32 * TINY, 10)
    return np.minimum(outward(scalar * norms[:, None] + 32 * TINY, 12), comp)


def rays(c, s, ac, ass, white_c, white_s, weight):
    # Reverse phase order and use separate directed intervals. The measure
    # uses 1/4, 1/4, 1/16, 1/16 on c, s, c+s and c−s.
    for a, b, scale in reversed(SHEET["RAYS"]):
        if a and b:
            u, lost = SHEET["twosum"](c, b * s)
            ar = outward(ac + ass + np.abs(lost) + 16 * TINY, 10)
            wh = outward(white_c + white_s + 16 * TINY, 10)
        elif a:
            u, ar, wh = c, ac, white_c
        else:
            u, ar, wh = s, ass, white_s
        absolute = np.abs(u)
        v = scale * (weight * (u * u))
        amplitude = outward(absolute + ar + 16 * TINY, 10)
        ar_sq = outward((scale * weight) * ar * (2. * absolute + ar)
                         + 16. * UNIT * np.abs(v) + 64 * TINY, 20)
        wh_sq = outward((scale * weight) * wh * (2. * amplitude + wh) + 64 * TINY, 20)
        yield v, ar_sq, wh_sq


def square_up(v, r):
    return outward(v + r + 16 * TINY, 12)


def square_down(v, r):
    return np.maximum(0., np.nextafter(v - r, -np.inf))


class QuarticIntervals:
    def __init__(self, dimension):
        self.arrays = [SHEET["PhaseGram"](dimension) for _ in range(4)]
        self.groups = self.rows = self.width = 0
        self.trace_lower, self.trace_upper = 0., 0.

    def add(self, values, cut):
        blocks = [[] for _ in self.arrays]
        for mid, ar, wh in values:
            joint = outward(ar + wh + 16 * TINY, 8)
            ar_upper = square_up(mid, ar)
            exact_upper = square_up(ar_upper, wh)
            representations = (mid, square_down(mid, ar), ar_upper, exact_upper)
            for dst, x in zip(blocks, representations, strict=True):
                dst.append(x)
            lower_sum = np.sum(square_down(mid, joint), axis=1)
            lower_sum = np.maximum(0., np.nextafter(lower_sum*(1-(2*mid.shape[1]+10)*UNIT), -np.inf))
            higher_sum = METHOD["sum_rows"](exact_upper)
            center_lo = np.maximum(0., np.nextafter(lower_sum**2, -np.inf))
            center_hi = outward(higher_sum**2 + 16*TINY, 10)
            floor = np.nextafter(np.sum(center_lo)*(1-(2*len(center_lo)+10)*UNIT), -np.inf)
            ceil = METHOD["sum_up"](center_hi, 0)
            self.trace_lower = max(0., np.nextafter(self.trace_lower + floor, -np.inf))
            self.trace_upper = float(outward(self.trace_upper + ceil + 16*TINY, 10))
        count = sum(len(a) for a in blocks[0])
        for grp, block in zip(self.arrays, blocks, strict=True):
            mat = np.asfortranarray(np.concatenate(block).T)
            n = mat.shape[0]
            if grp.syrk:
                grp.syrk(102, 121, 111, n, count, 1., mat.ctypes.data, n, 1.,
                         grp.upper[cut:, cut:].ctypes.data, len(grp.upper))
            else:
                grp.upper[cut:, cut:] += np.triu(mat @ mat.T)
        self.rows += count
        self.groups += 1
        self.width = max(self.width, count)

    def products(self, i, j):
        mid, arlo, arhi, fullhi = (matrix.upper[i, j] for matrix in self.arrays)
        g = (2 * self.width + 2 * self.groups + 24) * UNIT
        g = float(outward(g / (1. - g), 9))
        tiny = 128 * self.rows * TINY

        def lower(x):
            return np.maximum(0., np.nextafter(x - outward(g*x + tiny, 14), -np.inf))

        def upper(x):
            return outward(x + outward(g*x + tiny, 14) + tiny, 6)

        # Let exact unrounded U be this ray's positive arithmetic upper
        # squared coordinate, and U+D its inflated rounded white upper.
        # For any represented v within the arithmetic brackets, the
        # white change |v_i v_j - (v_i+d_i)(v_j+d_j)| is ≤
        # U_i |d_j| + U_j |d_i| + |d_i||d_j| ≤ (U+D)_i(U+D)_j-U_iU_j.
        # Subtract the two independent positive products in outward arithmetic.
        white = np.nextafter(np.maximum(0., upper(fullhi) - lower(arhi)), np.inf)
        exact_lower = np.maximum(0., np.nextafter(lower(arlo)-white, -np.inf))
        return mid, (lower(arlo), upper(arhi)), (exact_lower, upper(fullhi)), white


def known_answer(library=None):
    gram = QuarticIntervals(3)
    c = np.array([[1., -0.1, 0.36], [-.37, .25, .03]])
    s = np.array([[.25, .73, -.06], [.3, -.4, -.7]])
    ar = np.array([[1., 2., 3.], [4., 5., 6.]]) * 2.**-48
    wh = 3 * ar
    gram.add(rays(c, s, ar, ar, wh, wh, .61), 0)
    def exact(data_c, data_s, err, row, col):
        return [Fraction(x) + err * Fraction(r) for x, r in
                zip((data_c[row, col], data_s[row, col]), (ar[row, col], -ar[row, col]), strict=True)]
    checks = 0
    for i in range(3):
        for j in range(i, 3):
            _, ar_span, total_span, white_radius = gram.products(np.array([i]), np.array([j]))
            truth_shift = {}
            for shift, bracket in ((1, ar_span), (4, total_span), (-1, ar_span), (-4, total_span)):
                truth = Fraction(0)
                for a, b, scale in SHEET["RAYS"]:
                    for k in range(len(c)):
                        x, y = exact(c, s, shift, k, i), exact(c, s, shift, k, j)
                        truth += Fraction(scale)**2 * Fraction(.61)**2 * (a * x[0] + b * x[1])**2 * (a * y[0] + b * y[1])**2
                lower, upper = (Fraction(float(a[0])) for a in bracket)
                require(lower <= truth <= upper, "Exact positive coordinate interval failed known answer")
                truth_shift[shift] = truth
                checks += 1
            require(all(abs(truth_shift[k] - truth_shift[4*k]) <= Fraction(float(white_radius[0]))
                        for k in (-1, 1)), "Exact isolated white known answer escaped enclosure")
            checks += 2
    result = {"passed": True, "exact_rational_cell_bracket_checks": checks}
    if library is not None:
        import mpmath as mp
        from scipy.linalg import solve_triangular
        scale = np.array([.3, 1.4, .7])
        low = np.tril(np.array([[4.,0,0],[-5.,3.,0],[1.,-2.,4.]]))*2.**-56
        factor = np.array([[1.,0,0],[.25,1.3,0],[.1,-.3,1.4]])
        raw = factor @ factor.T * (scale[:,None]*scale[None,:])
        extra = np.eye(3)*1e-14
        inv = solve_triangular(factor, np.eye(3), lower=True)
        ih, il, _ = INVERSE["refine"](inv, factor, low)
        linear, second, report = supported_map((raw,extra,np.zeros_like(raw)), scale, factor, low, ih, il, library, .01)
        with mp.workdps(90):
            q = mp.diag([1/mp.mpf(float(x)) for x in scale])
            l = mp.matrix(ih.tolist()) + mp.matrix(il.tolist())
            f = l*q*(mp.matrix(raw.tolist())+mp.matrix(extra.tolist()))*q*l.T
            defect = f-mp.eye(3)
            require(mp.norm(defect) <= mp.mpf(report["combined_congruence_frobenius_upper"]),
                    "MP congruence escaped independent localized interval")
            exact = mp.cholesky(f)**-1-mp.eye(3)
            for i in range(3):
                for j in range(3):
                    require(abs(exact[i,j]) <= mp.mpf(float(linear[i,j])) + mp.mpf(second),
                            "MP local triangular correction escaped interval")
        result.update({"multiprecision_chart_checks": 10, "multiprecision_digits": 90})
    test = np.array([[.123456789,-.98,.98765],[-.4444,.74389,.15331000000001]])
    lead = np.array([[.8319961,-.0000000001,.0027911],
                     [.2232889,.8961056127899,-.05512]])
    h, e = METHOD["exact_scale_and_split_rows"](lead)[0::3]
    tail = np.ldexp(lead,-e[:,None])-h
    full = np.ldexp(lead,-e[:,None])
    low = np.ldexp(lead*2.**-56,-e[:,None])
    zero = np.zeros_like(lead)
    pp = ([x.T.copy() for x in (h,tail,full,low,zero)],
          [METHOD["row_norm"](x) for x in (h,tail,full,low,zero)], e)
    observed, enclosure = second_limb_project(test, pp)
    for i,row in enumerate(test):
        for j,op in enumerate(lead):
            truth = sum(Fraction(x)*(Fraction(y)+Fraction(y*2.**-56)) for x,y in zip(row,op,strict=True))
            require(abs(Fraction(observed[i,j])-truth) <= Fraction(enclosure[i,j]),
                    "Exact second-limb projection oracle escaped")
    return {**result, "exact_second_limb_projection_tests": 4}


def lineage(args):
    plan = read(args.protocol)
    frozen = read(args.parent_protocol)
    path = args.reference_sheet / "receipt.json"
    old = read(path)
    require(plan["schema"] == "tdcii-v193-step065a-development-reference-v1"
            and plan["centers"] == list(CENTERS)
            and plan["thresholds"] == frozen["thresholds"] == THRESHOLDS
            and all(obj[k] == v for obj in (plan, frozen, old) for k, v in FLAGS.items())
            and plan["reference_sheet_receipts_sha256"][args.center] == digest(path)
            and digest(args.source/"source-bank.json") == plan["bank_manifest_sha256"]
            and old["inputs_sha256"]["source"] == plan["bank_manifest_sha256"]
            and old["center"] == args.center and old["bank"] == "A" and old["target"] == "combined"
            and old["source_count"] == 218547 and old["phase_rays"] == 4 and old["coefficient_batches"] == 720,
            "Reference, canonical bank, thresholds or holds changed")
    chart = read(args.chart/"chart.json")
    prior = read(OLD_CHART/args.center/"A/chart/chart.json")
    factor = read(args.factor)
    inv_p = args.inverse / "receipt.json"
    inv = read(inv_p)
    require(digest(OLD_CHART/args.center/"A/chart/chart.json") == old["inputs_sha256"]["chart"]
            and chart["center"] == args.center and chart["bank"] == "A"
            and all(chart[k] == prior[k] for k in ("dimension", "bank_manifest_sha256", "stationary_sha256",
                         "fine_gram_bundle_sha256", "model_names", "theta"))
            and all(chart["array_sha256"][k] == prior["array_sha256"][k]
                    for k in ("combined", "scale", "weights", "axes", "masses", "q"))
            and factor["chart_receipt_sha256"] == inv["chart_sha256"] == digest(args.chart/"chart.json")
            and inv["protocol_sha256"] == digest(args.parent_protocol)
            and inv["factor_sha256"] == digest(args.factor) and inv["target"] == "combined"
            and factor["known_answer"]["passed"] and inv["known_answer"]["passed"],
            "The archived and new mathematical covariance/white targets differ")
    for x in ("combined", "scale", "weights"):
        require(digest(args.chart/f"{x}.npy") == chart["array_sha256"][x], "Changed common-chart array")
    for x in ("hi","lo"):
        require(digest(args.factor.parent/"combined"/f"factor-{x}.npy")
                == factor["targets"]["combined"]["outputs"][f"factor-{x}.npy"], "Changed factor limb")
        require(digest(args.inverse/f"inverse-{x}.npy") == inv["outputs"][f"inverse-{x}.npy"],
                "Changed inverse limb")
    require(all(digest(args.reference_sheet/name) == sha for name,sha in old["coordinate_files_sha256"].items()),
            "Changed archival coordinate arrays")
    return plan, chart, factor, inv


def evaluate(args):
    started = perf_counter()
    plan, chart, factor, inv = lineage(args)
    eps = factor["targets"]["combined"]["factor_refinement"][
        "reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inv["left_defect_frobenius_upper"]
    e = outward(eps + rho + eps*rho + 16*TINY, 12)
    scalar = float(outward(e / np.nextafter(1.-e, -np.inf), 12))
    bundle = np.load(args.chart/"combined.npy", mmap_mode="r", allow_pickle=False)
    weights = np.load(args.chart/"weights.npy", allow_pickle=False)
    scale = np.load(args.chart/"scale.npy", allow_pickle=False)
    fh, fl = (np.load(args.factor.parent/"combined"/f"factor-{x}.npy", mmap_mode="r", allow_pickle=False)
              for x in ("hi", "lo"))
    bh, bl = (np.load(args.inverse/f"inverse-{x}.npy", mmap_mode="r", allow_pickle=False)
              for x in ("hi", "lo"))
    with TemporaryDirectory(prefix="tdcii-canonical-cells-") as tmp:
        work = Path(tmp)
        covariance_native, _ = CORE["PART"]["native_engine"](SCRIPTS/"tdcii_cov_eft.c", work/"cov.dylib")
        answer = known_answer(covariance_native)
        linear, nonlinear, whitening_proof = supported_map(bundle, scale, fh, fl, bh, bl, covariance_native, scalar)
        lib, native = METHOD["build_native"](work)
        operator = METHOD["projection_operator"](lib, bh, bl, scale)
        print(args.center, "component map ready", json.dumps(whitening_proof), flush=True)
        gram = QuarticIntervals(chart["dimension"])
        manifest = read(args.source/"source-bank.json")
        roster_entry = manifest["source_ids_file"]
        require(digest(args.source/roster_entry["file"]) == roster_entry["sha256"], "Changed canonical source IDs")
        roster = np.load(args.source/roster_entry["file"], allow_pickle=False)
        seen = np.zeros(len(roster), dtype=bool)
        last_cols = None
        for ordinal, item in enumerate(reversed(manifest["coefficient_files"]), 1):
            p = args.source/item["file"]
            require(digest(p) == item["sha256"], "Changed canonical coefficients")
            with np.load(p, allow_pickle=False) as pack:
                rows, ids, cols, c, s = (pack[k] for k in ("source_rows", "source_ids", "columns", "cosine", "sine"))
            require(np.all((rows >= 0) & (rows < len(roster))) and not seen[rows].any()
                    and len(np.unique(rows)) == len(rows) == item["count"]
                    and np.array_equal(roster[rows], ids) and len(np.unique(cols)) == len(cols)
                    and np.all((cols >= 0) & (cols < chart["dimension"]))
                    and c.shape == s.shape == (len(rows), len(cols))
                    and c.dtype == s.dtype == np.float64 and np.isfinite(c).all() and np.isfinite(s).all(),
                    "Repeated or changed source/coordinate support")
            seen[rows] = True
            cut = int(min(cols))
            if last_cols is None or not np.array_equal(cols, last_cols):
                support = METHOD["operator_support"]([x[cut:] for x in operator], cols)
                last_cols = cols.copy()
            wc, ac = second_limb_project(c, support)
            ws, ass = second_limb_project(s, support)
            # Exact rows preceding the first input support are zero by lower triangularity.
            wl = linear[cut:, cut:]
            w_c = chart_projection_error(wc, ac, wl, nonlinear, scalar)
            w_s = chart_projection_error(ws, ass, wl, nonlinear, scalar)
            gram.add(rays(wc, ws, ac, ass, w_c, w_s, float(weights[item["band_index"]])), cut)
            if ordinal % 90 == 0:
                print(args.center, f"{ordinal}/720 component-certified batches", flush=True)
    require(seen.all() and gram.rows == 4 * len(seen) == 874188 and gram.groups == 720,
            "Canonical source coverage changed")
    archive = np.load(args.reference_sheet/"upper.npy", mmap_mode="r", allow_pickle=False)
    counts, trace = adjudicate(gram, archive, chart["dimension"])
    return {"schema": "tdcii-v193-step065a-canonical-all-cell-receipt-v1",
            "new_protocol_sha256": digest(args.protocol), "chart_sha256": digest(args.chart/"chart.json"),
            "fixed_covariance_sha256": chart["array_sha256"]["combined"],
            "source_bank_sha256": plan["bank_manifest_sha256"], "center": args.center,
            "factor_receipt_sha256": digest(args.factor), "inverse_receipt_sha256": digest(args.inverse/"receipt.json"),
            "reference_sheet_receipt_sha256": digest(args.reference_sheet/"receipt.json"),
            "runner_sha256": digest(Path(__file__)), "thresholds": THRESHOLDS,
            "known_answer": answer, "independent_phase_method": "reverse phases and batches, directed positive Gram brackets",
            "componentwise_whitening_proof": whitening_proof, "native": native,
            "source_count": int(seen.sum()), "phase_rays": 4, "coefficient_batches": gram.groups,
            "counts": counts, "cell_passed": all(v["joint_passed"] == v["checked"] for v in counts.values()),
            "white_radius_excludes_arithmetic_projection_and_uses_outward_positive_product_difference": True,
            "all_source_double_trace": trace, "wall_seconds": perf_counter()-started, **FLAGS}


def adjudicate(gram, archive, n):
    import math

    keys = ("checked", "arithmetic_qualified", "white_qualified", "total_qualified",
            "archive_point_qualified", "joint_passed")
    counts = {name: {**dict.fromkeys(keys, 0), "arithmetic_max": 0., "white_max": 0.,
                      "total_max": 0., "archive_point_max": 0., "unresolved_first": []}
              for name in ("diagonal", "strict_mixed")}
    coordinate_trace = [[], []]
    for start in range(0, n, 48):
        rows = np.arange(start, min(start+48,n))
        ri, rj = np.where(rows[:,None] < np.arange(n))
        for family, i, j in (("diagonal", rows, rows), ("strict_mixed", rows[ri], rj)):
            if not len(i):
                continue
            m, (alo, ahi), (tlo, thi), isolated_white = gram.products(i,j)
            old = archive[i,j]
            require(np.isfinite(thi).all() and np.isfinite(old).all() and np.all(old >= 0.),
                    "Nonfinite or corrupt quartic coordinate")
            multiplicity = 1 if family == "diagonal" else 2
            bottom = max(0., np.nextafter(np.sum(tlo)*(1-(2*len(tlo)+10)*UNIT),-np.inf))
            coordinate_trace[0].append(multiplicity*bottom)
            coordinate_trace[1].append(multiplicity*METHOD["sum_up"](thi,0))
            # Both matrices use the same exact-cell lower scale. No fitted floor.
            ar = outward(np.maximum(np.abs(alo-m), np.abs(ahi-m)) + 16*TINY, 10)
            total = outward(np.maximum(np.abs(tlo-m), np.abs(thi-m)) + 16*TINY, 10)
            w = isolated_white
            old_outer = outward(np.maximum(np.abs(tlo-old), np.abs(thi-old))+16*TINY, 10)
            errors = [outward(np.divide(rad, tlo, where=tlo>0., out=np.full_like(tlo,np.inf)), 10)
                      for rad in (ar,w,total,old_outer)]
            membership = [rad <= lim for rad,lim in zip(errors, (4e-11,2e-11,1e-10,1e-10),strict=True)]
            t = counts[family]
            t["checked"] += len(i)
            joint = np.logical_and.reduce(membership)
            for key, status in zip(keys[1:],(*membership,joint),strict=True):
                t[key] += int(status.sum())
            for label, err in zip(("arithmetic_max","white_max","total_max","archive_point_max"), errors, strict=True):
                top = float(err.max())
                t[label] = None if t[label] is None or not np.isfinite(top) else max(t[label], top)
            failures = np.flatnonzero(~joint)[:max(0,16-len(t["unresolved_first"]))]
            t["unresolved_first"].extend([[int(i[k]),int(j[k])] for k in failures])
    require(counts["diagonal"]["checked"] == n == 4740
            and counts["strict_mixed"]["checked"] == n*(n-1)//2 == 11231430,
            "Incomplete coordinate denominator")
    coord = [float(np.nextafter(math.fsum(coordinate_trace[0]), -np.inf)),
             float(np.nextafter(math.fsum(coordinate_trace[1]), np.inf))]
    direct = [float(gram.trace_lower), float(gram.trace_upper)]
    positive = max(coord[0],direct[0])
    worst = np.nextafter(max(coord[1]-direct[0], direct[1]-coord[0]) / positive,np.inf)
    trace = {"positive_minus_fourth_double_trace_direct_interval": direct,
             "positive_minus_fourth_double_trace_coordinates_interval": coord,
             "certified_relative_cross_enclosure": float(worst),
             "passed": bool(positive <= min(coord[1],direct[1]) and worst <= 1e-10)}
    return counts, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "parent-protocol", "source", "chart", "factor", "inverse", "reference-sheet", "out"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--center", choices=CENTERS)
    p.add_argument("--known-answer", action="store_true")
    p.add_argument("--register", action="store_true")
    args = p.parse_args()
    if args.known_answer:
        with TemporaryDirectory(prefix="tdcii-canonical-cell-answer-") as tmp:
            covlib, _ = CORE["PART"]["native_engine"](SCRIPTS/"tdcii_cov_eft.c", Path(tmp)/"cov.dylib")
            print(json.dumps(known_answer(covlib), indent=2))
    else:
        require(all(getattr(args,k) is not None for k in
                    ("protocol","parent_protocol","source","chart","factor","inverse","reference_sheet","out","center")),
                "Missing canonical input")
        require(not args.out.exists(), "Refusing to overwrite canonical control result")
        registration = args.out.with_name("coordinates-registration.json")
        frozen = {"schema": "tdcii-v193-step065a-canonical-all-cell-registration-v1",
                   "center": args.center, "thresholds": THRESHOLDS,
                   "new_protocol_sha256": digest(args.protocol),
                   "parent_protocol_sha256": digest(args.parent_protocol),
                   "source_manifest_sha256": digest(args.source/"source-bank.json"),
                   "chart_receipt_sha256": digest(args.chart/"chart.json"),
                   "factor_receipt_sha256": digest(args.factor),
                   "inverse_receipt_sha256": digest(args.inverse/"receipt.json"),
                   "reference_sheet_receipt_sha256": digest(args.reference_sheet/"receipt.json"),
                   "implementation_sha256": digest(Path(__file__)), **FLAGS}
        if args.register:
            lineage(args)
            write(registration, frozen)
        else:
            require(frozen == read(registration), "Coordinate block requires frozen input and implementation")
            write(args.out, {**evaluate(args), "registration_sha256": digest(registration)})


if __name__ == "__main__":
    main()
