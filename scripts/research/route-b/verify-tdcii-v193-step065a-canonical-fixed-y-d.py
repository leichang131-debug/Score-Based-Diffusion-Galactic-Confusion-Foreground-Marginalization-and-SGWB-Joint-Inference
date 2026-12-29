#!/usr/bin/env python3
"""Verify fixed historical G/P likelihoods on one canonical finite-window covariance."""

import argparse
from decimal import Decimal, localcontext
from hashlib import file_digest
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
ARCHIVE = Path("results/research/route-b/v193-step065a")
HISTORY = SCRIPTS / "verify-tdcii-v193-step065a-rebuild-canary.py"
SOLVE = SCRIPTS / "tdcii_fine_direction_solve.py"
NATIVE = SCRIPTS / "tdcii_dd_triangular.c"
CENTERS = ("a-010", "a-012", "a-013", "a-040")
HOLDS = {"original_sha256_gate_passed": False, "formal_52_started": False,
         "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
         "sealed_streams": ["development_b", "confirmation_a", "confirmation_b"],
         "legacy_sampling": {"LC5.9_formal_paused": True, "P6.6.6_original_paused": True}}
LN2PI = "1.8378770664093454835606594728112352797227949472755668256343030809655313918545"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, report):
    with path.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def holds(record):
    return all(record[key] == value for key, value in HOLDS.items())


def registration(args):
    plan = read(args.protocol)
    chart_path = args.chart_root / "chart/chart.json"
    factor_path = args.chart_root / "factor/receipt.json"
    inverse_path = args.inverse_root / "receipt.json"
    chart, factor, inverse = map(read, (chart_path, factor_path, inverse_path))
    require(holds(plan) and all(holds(r) and r["center"] == args.center and r["bank"] == "A"
                                for r in (chart, factor, inverse))
            and chart["dimension"] == factor["dimension"] == 4740
            and inverse["target"] == "combined"
            and factor["chart_receipt_sha256"] == inverse["chart_sha256"] == digest(chart_path)
            and inverse["factor_sha256"] == digest(factor_path)
            and chart["bank_manifest_sha256"] == plan["bank_manifest_sha256"]
            and factor["known_answer"]["passed"] and inverse["known_answer"]["passed"]
            and inverse["verified_against_two_limb_triangular_factor"]
            and plan["canary"]["fixed_observation_nat"] == 0.01,
            "Fixed-y lineage, same combined covariance or frozen threshold changed")
    target = factor["targets"]["combined"]
    files = {key: args.chart_root / f"chart/{key}.npy" for key in ("scale", "combined")}
    files.update({f"factor-{part}": args.chart_root / f"factor/combined/factor-{part}.npy"
                  for part in ("hi", "lo")})
    files.update({f"inverse-{part}": args.inverse_root / f"inverse-{part}.npy"
                  for part in ("hi", "lo")})
    array_sha = {key: digest(path) for key, path in files.items()}
    for name, values in (("factor", target["outputs"]), ("inverse", inverse["outputs"])):
        require(all(array_sha[f"{name}-{part}"] == values[f"{name}-{part}.npy"]
                    for part in ("hi", "lo")), "Factor or inverse bytes changed")
    require(all(array_sha[name] == chart["array_sha256"][name] for name in ("scale", "combined")),
            "Same combined covariance or chart scales changed")
    original = ARCHIVE / "development-a" / f"center-{args.center[-3:]}"
    theta_receipt = read(original.with_suffix(".json"))
    require(chart["theta"] == theta_receipt["center"]["theta"],
            "Historical center parameters do not match this covariance")
    receipt = {
        "schema": "tdcii-v193-step065a-canonical-fixed-y-d-registration-v1",
        "protocol_sha256": digest(args.protocol),
        "center": args.center,
        "bank_manifest_sha256": plan["bank_manifest_sha256"],
        "chart_receipt_sha256": digest(chart_path),
        "combined_array_sha256": array_sha["combined"],
        "factor_receipt_sha256": digest(factor_path),
        "inverse_receipt_sha256": digest(inverse_path),
        "original_receipt_sha256": digest(original.with_suffix(".json")),
        "original_npz_sha256": digest(original.with_suffix(".npz")),
        "archived_raw_array_sha256": theta_receipt["raw_GP_sha256"],
        "arrays_sha256": array_sha,
        "implementations_sha256": {path.name: digest(path) for path in (Path(__file__), HISTORY, SOLVE, NATIVE)},
        "original_nat_budget": plan["canary"]["fixed_observation_nat"],
        "registered_rows": 32,
        **HOLDS,
    }
    return receipt, files, target["factor_refinement"], inverse


def direct_solution(lib, methods, hi, lo, rhs):
    # Reverse both axes to use the independently implemented native upper solve
    # for the same lower triangular system, without forming an inverse.
    upper = np.ascontiguousarray(hi[::-1, ::-1])
    low = np.ascontiguousarray(lo[::-1, ::-1])
    reversed_rhs = np.ascontiguousarray(rhs[:, ::-1])
    high, tail = np.empty_like(reversed_rhs), np.empty_like(reversed_rhs)
    require(lib.tdcii_dd_triangular_upper(len(hi), len(rhs), upper, low, reversed_rhs, high, tail) == 0,
            "Independent forward substitution failed")
    residual = methods["get_residual"](lib, upper, low, reversed_rhs, high, tail)
    return high[:, ::-1].copy(), tail[:, ::-1].copy(), tuple(part[:, ::-1] for part in residual)


def inverse_solution(lib, methods, hi, lo, inverse_hi, inverse_lo, rhs):
    upper = np.ascontiguousarray(hi[::-1, ::-1])
    low = np.ascontiguousarray(lo[::-1, ::-1])
    reversed_rhs = np.ascontiguousarray(rhs[:, ::-1])
    high, tail = methods["two_sum"](rhs @ inverse_hi.T, rhs @ inverse_lo.T)

    def residual():
        return methods["get_residual"](lib, upper, low, reversed_rhs,
                                       np.ascontiguousarray(high[:, ::-1]),
                                       np.ascontiguousarray(tail[:, ::-1]))

    # One residual correction gives a distinct full triangular calculation.
    midpoint, remainder, _ = residual()
    delta = (midpoint[:, ::-1] + remainder[:, ::-1]) @ inverse_hi.T
    corrected, lost = methods["two_sum"](tail, delta)
    high, tail = methods["two_sum"](high, corrected)
    tail += lost
    return high, tail, tuple(part[:, ::-1] for part in residual())


def norm_upper(methods, hi, lo):
    return methods["outward"](methods["stable_norm"](hi) + methods["stable_norm"](lo), 5)


def row_radii(methods, mid, low, residual, rhs, inverse_norm, rho, epsilon):
    """Propagate equation residual, input division and exact factor error separately."""
    up = methods["outward"]
    tiny = methods["TINY"]
    mid_r, low_r, error_r = residual
    radius = up(np.abs(mid_r) + np.abs(low_r) + error_r + 16*tiny, 8)
    rnorm = methods["stable_norm"](radius)
    # Division t_i=y_i/s_i rounds once. Ordinary and subnormal cases
    # are both enclosed by a relative bound on represented t plus underflow.
    rhs_split = up(methods["gamma"](2)*np.abs(rhs) + 16*tiny, 5)
    rnorm = up(rnorm + methods["stable_norm"](rhs_split) + 16*tiny, 5)
    solver_r = up(inverse_norm / np.nextafter(1-rho, -np.inf) * rnorm + 16*tiny, 8)
    norm = norm_upper(methods, mid, low)
    exact = up((solver_r + epsilon*norm)/np.nextafter(1-epsilon, -np.inf) + 16*tiny, 12)
    quadratic = up(exact*(2*norm+exact) + 16*tiny, 14)
    return np.asarray(solver_r), np.asarray(quadratic)


def densities(scale, hi, lo, result):
    """Compute density values of represented split solutions, including raw XYZ measure."""
    xh, xl = result[:2]
    with localcontext() as ctx:
        ctx.prec = 70
        n = len(scale)
        logdet = 2*sum((Decimal.from_float(float(r)).ln() +
                        (Decimal.from_float(float(a))+Decimal.from_float(float(b))).ln()
                        for r, a, b in zip(scale, hi.diagonal(), lo.diagonal(), strict=True)), Decimal(0))
        constant = -Decimal("0.5")*(n*Decimal(LN2PI)+logdet) + (n//3)*Decimal(6).ln()
        values = []
        for high, tail in zip(xh, xl, strict=True):
            square = sum(((Decimal.from_float(float(a))+Decimal.from_float(float(b)))**2
                          for a,b in zip(high, tail, strict=True)), Decimal(0))
            values.append(constant - Decimal("0.5")*square)
        # Precision 70 computes positive square sums and signed log sums; this
        # covers Decimal arithmetic, decimal ln, and the tabulated ln(2π).
        scale_guard = (Decimal(1)+abs(logdet)+max(map(abs, values)))*Decimal("1e-55")
        return logdet, values, scale_guard


def anchor(lib, methods, scale, hi, lo, inv_hi, inv_lo, raw, rho, epsilon):
    require(0 <= rho < 1 and 0 <= epsilon < 1 and
            np.isfinite(scale).all() and np.all(scale > 0)
            and np.all(hi.diagonal()+lo.diagonal() > 0)
            and np.isfinite(raw).all(), "Invalid covariance factor or fixed observation")
    raw_scaled = np.ascontiguousarray(raw/scale)
    primary = inverse_solution(lib, methods, hi, lo, inv_hi, inv_lo, raw_scaled)
    reference = direct_solution(lib, methods, hi, lo, raw_scaled)
    inverse_norm = float(methods["outward"](methods["frobenius"](inv_hi)+methods["frobenius"](inv_lo), 8))
    factor_logdet_r = float(methods["outward"](
        2*np.sqrt(len(scale))*epsilon/np.nextafter(1-epsilon, -np.inf), 16))
    reports = []
    for solution in (primary, reference):
        solve_r, quad_r = row_radii(methods, *solution, raw_scaled, inverse_norm, rho, epsilon)
        determinant, logpdf, decimal_r = densities(scale, hi, lo, solution)
        bound = methods["outward"]((quad_r + factor_logdet_r)*0.5 + float(decimal_r), 12)
        require(np.isfinite(bound).all(), "Density enclosure overflowed")
        reports.append((logpdf, bound, float(solve_r.max())))
    return determinant, factor_logdet_r, inverse_norm, reports


def absolute_gap(x, y):
    with localcontext() as ctx:
        ctx.prec = 70
        return float(np.nextafter(float(abs(x-y)), np.inf))


def mp_known_answer(lib, methods):
    import mpmath as mp
    hi = np.array([[1.5,0,0],[-3,0.125,0],[0.5,-2,0.75]])
    lo = np.zeros_like(hi)
    lo[2,1] = 2.**-54
    inverse = np.linalg.inv(hi)
    scale = np.array([0.875,1.25,0.25])
    raw = np.array([[1.,-2.,3.],[0.,0.25,2.]])
    with mp.workdps(90):
        factor_exact = mp.matrix(hi.tolist())+mp.matrix(lo.tolist())
        inverse_exact = mp.matrix(inverse.tolist())
        residual = inverse_exact*factor_exact-mp.eye(3)
        rho = float(np.nextafter(float(mp.norm(residual)), np.inf))
        report = anchor(lib, methods, scale, hi, lo, inverse, np.zeros_like(hi), raw, rho, 0.0)
        expected = []
        for y in raw:
            true = mp.lu_solve(factor_exact,mp.matrix([mp.mpf(float(v))/float(s)
                                                       for v,s in zip(y,scale,strict=True)]))
            func = -.5*(3*mp.log(2*mp.pi)+2*mp.fsum(mp.log(float(s)*factor_exact[i,i])
                       for i,s in enumerate(scale))+mp.fsum(z*z for z in true))+mp.log(6)
            expected.append(func)
        for predictions, bounds, _ in report[-1]:
            for value,bound,wanted in zip(predictions,bounds,expected,strict=True):
                require(abs(mp.mpf(str(value))-wanted) <= bound,
                        "Fixed-y Gaussian enclosure did not contain the independent mpmath result")
    return {"passed": True, "mp_digits": 90, "methods": 2, "points": len(raw)}


def run(args, frozen, files, refinement, inverse):
    begin = perf_counter()
    history = runpy.run_path(str(HISTORY))
    old, raw, values = history["history"](int(args.center[-3:]))
    require(old["raw_GP_sha256"] == frozen["archived_raw_array_sha256"]
            and raw.shape == (2,16,4740) and values.size == 32,
            "Fixed historical G/P denominator or bytes changed")
    methods = runpy.run_path(str(SOLVE))
    lib, native = methods["native_compile"](NATIVE, args.out / "triangular.dylib")
    known = mp_known_answer(lib, methods)
    arrays = {key: np.load(file, mmap_mode="r", allow_pickle=False)
              for key, file in files.items() if key != "combined"}
    pars = tuple(arrays[k] for k in ("scale","factor-hi","factor-lo","inverse-hi","inverse-lo"))
    require(pars[0].shape==(4740,) and all(x.shape==(4740,4740) for x in pars[1:]),
            "Full-band chart dimensions changed")
    eps = refinement["reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = inverse["left_defect_frobenius_upper"]
    det, det_bound, inv_norm, records = anchor(lib, methods, *pars, raw.reshape(32,4740), rho, eps)
    row_receipts = []
    for i, old_val in enumerate(values.ravel()):
        v1,r1 = records[0][0][i],records[0][1][i]
        v2,r2 = records[1][0][i],records[1][1][i]
        old_dec = Decimal.from_float(float(old_val))
        historical_difference = float(methods["outward"](
            max(absolute_gap(v1,old_dec)+r1, absolute_gap(v2,old_dec)+r2), 12))
        gap = absolute_gap(v1,v2)
        common = gap <= float(methods["outward"](r1+r2, 8))
        row_receipts.append({"law": "G" if i<16 else "P", "draw_index": i%16,
                             "frozen_old_nat":float(old_val), "inverse_nat":str(v1), "independent_nat":str(v2),
                             "inverse_abs_radius_nat":float(r1), "independent_abs_radius_nat":float(r2),
                             "method_point_gap_nat":gap, "method_intervals_overlap":bool(common),
                             "max_old_vs_new_abs_error_upper_nat":historical_difference})
    old_gap = max(row["max_old_vs_new_abs_error_upper_nat"] for row in row_receipts)
    split_gap = max(row["method_point_gap_nat"] for row in row_receipts)
    overlap = all(row["method_intervals_overlap"] for row in row_receipts)
    return {**frozen, "schema":"tdcii-v193-step065a-canonical-fixed-y-d-v1",
            "registration_sha256":digest(args.out/"fixed-y-registration.json"),
            "known_answer":known, "native":native, "occupied_rows":len(row_receipts), "rows":row_receipts,
            "shared_logdet_nat":str(det), "logdet_abs_radius_nat":det_bound,
            "exact_factor_left_relative_upper":eps, "inverse_left_defect_upper":rho,
            "inverse_frobenius_upper":inv_norm, "inverse_solve_l2_radius_max":records[0][2],
            "independent_solve_l2_radius_max":records[1][2],
            "max_method_point_gap_nat":split_gap, "all_method_intervals_overlap":overlap,
            "max_old_vs_new_abs_error_upper_nat":old_gap,
            "passed":bool(overlap and old_gap<=frozen["original_nat_budget"]
                          and split_gap<=frozen["original_nat_budget"]),
            "scope":"fixed archived y in one new combined covariance and raw XYZ probability measure",
            "wall_seconds":perf_counter()-begin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "known-answer"))
    parser.add_argument("--center", choices=CENTERS)
    for name in ("protocol", "chart-root", "inverse-root", "out"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.mode == "known-answer":
        from tempfile import TemporaryDirectory
        methods = runpy.run_path(str(SOLVE))
        with TemporaryDirectory() as tmp:
            lib, _ = methods["native_compile"](NATIVE,Path(tmp)/"triangular.dylib")
            answer = mp_known_answer(lib, methods)
        print(json.dumps(answer))
        return
    frozen, files, refinement, inverse = registration(args)
    args.out.mkdir(parents=True, exist_ok=True)
    reg = args.out/"fixed-y-registration.json"
    if args.mode == "freeze":
        write(reg, frozen)
    else:
        require(read(reg) == frozen, "Fixed-y execution inputs differ from frozen registration")
        write(args.out/"fixed-y.json", run(args, frozen, files, refinement, inverse))


if __name__ == "__main__":
    main()
