#!/usr/bin/env python3
"""Certified two-limb Cholesky references in the frozen a-012/A chart."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

SCRIPTS = Path("scripts/research/route-b")
DIRECT = SCRIPTS / "audit-tdcii-v193-step065a-endpoint-cholesky.py"
CORE = runpy.run_path(str(DIRECT))
TARGETS = ("factor_only", "combined")
CENTER = "a-012"
ALLOCATION = 2e-11
TOTAL = 1e-10
LIMB_BITS = 20
matmul, upper, up, down, gamma, require, frob, norm, abs_product, digest, read, write = (
    CORE[name] for name in ("matmul", "upper", "up", "down", "gamma", "require", "frob",
                            "norm", "abs_product", "digest", "read", "write"))
TINY = CORE["TINY"]


def split_20(values):
    _, scale = np.frexp(np.max(np.abs(values), axis=0))
    rest = np.ldexp(values, -scale)
    require(np.array_equal(np.ldexp(rest, scale), values), "Exact column scaling failed")
    parts = []
    for bits in range(LIMB_BITS, 3 * LIMB_BITS + 1, LIMB_BITS):
        part = np.ldexp(np.trunc(np.ldexp(rest, bits)), -bits)
        require(np.all((part == 0.) | (np.abs(rest) <= 2. * np.abs(part))),
                "Limb extraction did not satisfy Sterbenz exactness")
        rest = rest - part
        parts.append(part)
    return (*parts, rest), scale


def dot_enclosure(left, right, symmetric=False):
    """Compensated transpose-times-column product without first-order dot loss."""
    count = len(left)
    require(0 < count == len(right) and count * 2**(2 * LIMB_BITS) < 2**53,
            "Exact integer accumulation would overflow")
    a, eleft = split_20(left)
    if symmetric:
        require(left is right, "Same operands required for symmetric product")
        b, eright = a, eleft
    else:
        b, eright = split_20(right)
    head = matmul(a[0].T, b[0])
    rest, radius = np.zeros_like(head), np.zeros_like(head)
    for i, a_part in enumerate(a):
        for j, b_part in enumerate(b):
            if i == j == 0 or (symmetric and j < i):
                continue
            product = matmul(a_part.T, b_part)
            head, rest, radius = CORE["represented_sum"](head, rest, radius, product)
            if symmetric and i != j:
                head, rest, radius = CORE["represented_sum"](head, rest, radius, product.T)
            if i == 3 or j == 3:
                span = abs_product(a_part.T, b_part)
                component = upper(gamma(2 * count + 4) * span + 128 * count * TINY, 10)
                radius = up(radius + (up(component + component.T) if symmetric and i != j else component))
    return CORE["pack_product"](head, rest, radius, eleft[:, None] + eright[None, :])


def left_inverse_certificate(lower, preconditioner, old=True):
    """Enclose B L - I directly, preserving cancellation."""
    hi, lo, er = dot_enclosure(np.ascontiguousarray(preconditioner.T), lower)
    diag = np.arange(len(lower))
    hi[diag, diag], lost = CORE["two_sum"](hi[diag, diag], -1.)
    er[diag, diag] = upper(er[diag, diag] + np.abs(lost), 5)
    residual, lost = CORE["two_sum"](hi, lo)
    spread = upper(er + np.abs(lost) + 16 * TINY, 8)
    difference = upper(np.abs(residual) + spread, 6)
    upper_norm = float(frob(difference))
    require(0. <= upper_norm < 1., "Left-inverse defect is not contractive")
    return norm(difference), upper_norm, float(frob(residual)), float(frob(spread))


def cholesky_reference(covariance, scale, lower, precon, inverse_rows, inverse_radius,
                       lower_product, lib):
    """Verify exact nearby Cholesky via T=I+X, never rounding L*(I+X) to one limb."""
    obj = CORE["DenseGaussian"](lower, scale)
    residual, error = CORE["OLD"]["compensated_residual"](lib, covariance, obj, *lower_product)
    residual, error = CORE["symmetrize"](residual, error)
    signed, chart_radius, previous = CORE["congruence"](
        precon, inverse_rows, inverse_radius, residual, error)
    raw_residual_radius = float(frob(error))
    del residual, error
    eta = previous["certified_congruence_frobenius"]
    x = CORE["lower_half"](signed)
    n = len(x)
    initial_distance = float(upper(math.sqrt(up(1. + eta)) * eta / down(1. - eta), 12))
    require(initial_distance < .125, "No contraction in the local Cholesky chart")
    for _ in range(3):
        x = CORE["lower_half"](signed - matmul(x, x.T))
    xx = matmul(x, x.T)
    xx_abs = abs_product(x, x.T)
    y0, yerr = CORE["two_sum"](signed, -xx)
    correction_roundoff = upper(
        gamma(2 * n + 6) * xx_abs + np.abs(yerr) + 64 * n * TINY, 12)
    mismatch, subtract_error = CORE["two_sum"](CORE["lower_half"](y0), -x)
    defect = float(frob(upper(np.abs(mismatch) + np.abs(subtract_error)
        + CORE["lower_half"](up(correction_roundoff + chart_radius)) + 64 * n * TINY, 14)))
    contraction = float(down(1. - float(upper(initial_distance + frob(x), 8))))
    require(contraction > .5, "Cholesky reference error denominator failed")
    cholesky_chart_error = float(upper(defect / contraction, 12))
    del signed, chart_radius, xx, xx_abs, y0, yerr, correction_roundoff, mismatch
    # Store signed two-limb F=L*(I+X). Positive product bound controls the
    # remaining native matrix action and is separate from chart construction.
    inc = matmul(lower, x)
    correction_radius = upper(gamma(2 * n + 5) * abs_product(lower, x) + 64 * n * TINY, 12)
    high, low = CORE["two_sum"](lower, inc)
    require(np.array_equal(np.tril(high), high) and np.array_equal(np.tril(low), low)
            and np.all(high.diagonal() + low.diagonal() > 0.),
            "Corrected factor not positive triangular")
    lower_norm = float(frob(lower))
    inv_norm = float(upper(frob(precon) / down(1. - inverse_radius), 12))
    # All stored factor roundoff is in the coordinate materialization, not
    # the exact triangular refiner. Bound the representation perturbation.
    material_absolute = float(frob(correction_radius))
    material_chart = float(upper(inv_norm * material_absolute, 12))
    ref_in_old_chart_error = float(upper(cholesky_chart_error + material_chart, 12))
    x_norm = float(frob(x))
    chart_ref_delta = float(upper(x_norm + material_chart, 12))
    old_preconditioning_ref_defect = float(upper(inverse_radius
        + (1. + inverse_radius) * chart_ref_delta, 15))
    require(old_preconditioning_ref_defect < 1., "Reference solver preconditioner failed")
    ref_to_exact_left_relative = float(upper(
        ref_in_old_chart_error / down(1. - chart_ref_delta), 12))
    require(ref_to_exact_left_relative < 1., "Reference is not near exact factor")
    info = {
        "raw_covariance_residual_radius_frobenius_upper": raw_residual_radius,
        "inverse_congruence_original_factor_residual_frobenius_upper": eta,
        "inverse_congruence_initial_cholesky_displacement_frobenius_upper": initial_distance,
        "old_inverse_congruence_components": previous,
        "cholesky_correction_midpoint_frobenius_upper": x_norm,
        "fixed_point_iterations": 3,
        "fixed_point_defect_frobenius_upper": defect,
        "fixed_point_denominator_lower": contraction,
        "refined_cholesky_chart_error_frobenius_upper": cholesky_chart_error,
        "representation_roundoff_raw_frobenius_upper": material_absolute,
        "representation_roundoff_chart_frobenius_upper": material_chart,
        "reference_in_old_whitened_chart_delta_frobenius_upper": chart_ref_delta,
        "reference_in_old_whitened_chart_error_frobenius_upper": ref_in_old_chart_error,
        "reference_left_relative_to_exact_factor_error_frobenius_upper": ref_to_exact_left_relative,
        "reference_inverse_preconditioner_residual_frobenius_upper": old_preconditioning_ref_defect,
        "original_factor_frobenius_upper": lower_norm,
        "original_inverse_frobenius_upper": inv_norm,
        "factor_approx_error_interpretation": "bound on ||F_ref^-1 F_exact-I||_F for F_ref=(factor_hi+factor_lo) in original scale",
    }
    return high, low, x, info


def known_answer(lib):
    from fractions import Fraction
    import mpmath as mp

    checks = []
    for diag in (1., 4e-6):
        lower = np.asarray([[1.,0.,0.],[.3,diag,0.],[-.125,.2,1.25]])
        scale = np.array([.3,.9,1.4])
        initial = lower @ lower.T * (scale[:,None]*scale[None,:])
        offset = np.asarray([[6.,-2.,3.],[-2.,5.,1.],[3.,1.,4.]])*1e-17
        cov_radius = np.zeros_like(initial)
        inv = solve_triangular(lower, np.eye(3), lower=True, check_finite=False)
        rows, rho, midpoint, radius = left_inverse_certificate(lower, inv)
        t = np.ascontiguousarray(lower.T)
        product = dot_enclosure(t, t, symmetric=True)
        for i in range(3):
            for j in range(3):
                truth = sum(Fraction(float(a))*Fraction(float(b))
                            for a,b in zip(t[:,i],t[:,j],strict=True))
                h, l, interval = (Fraction(float(x[i,j])) for x in product)
                require(abs(truth-h-l) <= interval, "Dyadic factor product escaped enclosure")
        h, l, x, stats = cholesky_reference((initial, offset, cov_radius), scale, lower, inv,
                                             rows, rho, product, lib)
        with mp.workdps(90):
            old = mp.matrix(lower.tolist())
            one = mp.eye(3)
            midpoint_inv = mp.matrix(inv.tolist())
            exact_inverse_residual = mp.norm(midpoint_inv*old-one)
            require(exact_inverse_residual <= mp.mpf(rho), "Inverse product escaped enclosure")
            s = mp.matrix(scale.tolist())
            raw = mp.matrix(initial.tolist()) + mp.matrix(offset.tolist())
            scaled = mp.matrix(3,3)
            for i in range(3):
                for j in range(3):
                    scaled[i,j] = raw[i,j]/s[i]/s[j]
            refined = mp.matrix(h.tolist())+mp.matrix(l.tolist())
            exact = mp.cholesky(scaled)
            relative = mp.norm(refined**-1*exact-one)
            require(relative <= mp.mpf(stats["reference_left_relative_to_exact_factor_error_frobenius_upper"]),
                    "Independent refined MP reference escaped enclosure")
            require(mp.norm(old**-1*refined-one) <= mp.mpf(
                stats["reference_in_old_whitened_chart_delta_frobenius_upper"]),
                "Known correction escaped enclosure")
            require(mp.norm(midpoint_inv*refined-one) <= mp.mpf(
                stats["reference_inverse_preconditioner_residual_frobenius_upper"]),
                "Known preconditioned solve escaped enclosure")
        checks.append({"factor_subdiagonal_control": diag, "exact_dyadic_product_cells": 9,
                       "multiprecision_digits": 90, "multiprecision_frobenius_checks": 4,
                       "left_inverse_midpoint": midpoint, "left_inverse_arithmetic_radius": radius})
    return {"passed": True, "cases": checks}


def input_pins(chart):
    return {path.name: digest(path) for path in [
        chart/"factor.npy", chart/"scale.npy", chart/"rounded.npy", chart/"combined.npy"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--known-answer", action="store_true")
    p.add_argument("--known-answer-receipt", type=Path)
    p.add_argument("--target", choices=TARGETS+("both",), default="both")
    args = p.parse_args()
    require(not args.out.exists(), "Refusing to overwrite frozen receipts")
    args.out.mkdir()
    lib, native = CORE["PART"]["native_engine"](SCRIPTS/"tdcii_cov_eft.c", args.out/"native.dylib")
    known = known_answer(lib)
    if args.known_answer:
        write(args.out/"known-answer.json", {"known_answer":known,"native":native,
                                            "runner_sha256":digest(Path(__file__))})
        return
    registration = read(args.registration)
    check = read(args.known_answer_receipt)
    chart_receipt = read(args.chart / "chart.json")
    require(registration["chart_receipt_sha256"] == digest(args.chart / "chart.json")
            and registration["protocol_sha256"] == chart_receipt["protocol_sha256"]
            and registration["input_pins"] == {
                name + ".npy": chart_receipt["array_sha256"][name]
                for name in ("factor", "scale", "rounded", "combined")}
            and registration["center"] == CENTER and registration["bank"] == "A"
            and registration["runner_sha256"] == digest(Path(__file__))
            and registration["input_pins"] == input_pins(args.chart)
            and registration["known_answer_sha256"] == digest(args.known_answer_receipt)
            and registration["original_total_relative_gate"] == TOTAL
            and registration["original_whitening_allocation"] == ALLOCATION
            and not registration["formal_52_started"] and not registration["new_observation_draws"]
            and not registration["held_out_physical_confirmation_opened"]
            and not registration["original_sha256_gate_passed"]
            and all(registration["legacy_sampling"].values())
            and known == check["known_answer"] and check["runner_sha256"] == digest(Path(__file__)),
            "Factor enrollment or known answer changed")
    start = perf_counter()
    lower, scale, rounded, combined = (np.load(args.chart / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                                      for name in ("factor", "scale", "rounded", "combined"))
    n = CORE["DIM"]
    require(lower.shape == rounded.shape == (n,n) and scale.shape == (n,)
            and combined.shape == (3,n,n) and np.all(scale > 0.), "Frozen shape/scale changed")
    inv = solve_triangular(lower, np.eye(n), lower=True, check_finite=False)
    print("certifying original inverse", flush=True)
    rows, rho, mid, rad = left_inverse_certificate(lower, inv)
    np.save(args.out/"inverse.npy", inv, allow_pickle=False)
    np.save(args.out/"inverse_residual_rows.npy", rows, allow_pickle=False)
    print("computing exact split factor product", flush=True)
    t = np.ascontiguousarray(lower.T)
    product = dot_enclosure(t, t, symmetric=True)
    zeros = np.zeros((n,n))
    names = TARGETS if args.target == "both" else (args.target,)
    results = {}
    for name in names:
        t0 = perf_counter()
        parts = (rounded, zeros, zeros) if name == "factor_only" else combined
        print("refining", name, flush=True)
        h, l, x, stats = cholesky_reference(parts, scale, lower, inv, rows, rho, product, lib)
        path = args.out/name
        path.mkdir()
        for filename, value in (("factor-hi.npy",h),("factor-lo.npy",l),("correction.npy",x)):
            np.save(path/filename, value, allow_pickle=False)
        results[name] = {"outputs": {f.name:digest(f) for f in path.glob("*.npy")},
                         "factor_refinement": stats, "wall_seconds": perf_counter()-t0}
        del h,l,x
    output = {
        "schema":"tdcii-v193-step065a-refined-cholesky-factor-receipt-v1",
        "center":CENTER,"bank":"A", "registration_sha256":digest(args.registration),
        "runner_sha256":digest(Path(__file__)), "native":native, "known_answer":known,
        "protocol_sha256":registration["protocol_sha256"],
        "chart_receipt_sha256":registration["chart_receipt_sha256"],
        "input_pins":registration["input_pins"],"dimension":n,"targets":results,
        "original_inverse_defect_frobenius_upper":rho, "original_inverse_defect_midpoint_frobenius_upper":mid,
        "original_inverse_arithmetic_radius_frobenius_upper":rad,
        "original_inverse_outputs":{f:digest(args.out/f) for f in ("inverse.npy","inverse_residual_rows.npy")},
        "wall_seconds":perf_counter()-start,
        **{k:registration[k] for k in ("original_total_relative_gate","original_whitening_allocation",
                "original_sha256_gate_passed","formal_52_started","sealed_streams","legacy_sampling",
                "new_observation_draws","held_out_physical_confirmation_opened")},
    }
    write(args.out/"receipt.json",output)


if __name__ == "__main__":
    main()
