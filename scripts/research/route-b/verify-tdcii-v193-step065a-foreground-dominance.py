#!/usr/bin/env python3
"""Certify foreground domination in the frozen a-012/A covariance chart."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

SCRIPTS = Path("scripts/research/route-b")
FACTOR_CODE = Path(__file__).resolve().parents[1] / "verify-tdcii-v193-step065a-refined-cholesky.py"
if not FACTOR_CODE.is_file():
    FACTOR_CODE = Path(__file__).with_name("verify-tdcii-v193-step065a-refined-cholesky.py")
REFINE = runpy.run_path(str(FACTOR_CODE))
CORE = REFINE["CORE"]
BASE = runpy.run_path(str(SCRIPTS / "replay-tdcii-v193-step065a-direct-rays.py"))
digest, read, require, write, upper, up, down = (
    CORE[name] for name in ("digest", "read", "require", "write", "upper", "up", "down"))
TINY = CORE["TINY"]
CENTER = "a-012"
WEIGHT = 1. - 2.**-20


def signed_enclosure(rounded, fine, stationary, weight):
    """Enclose weight*Crounded - Cfine + Cstationary with signed cancellation."""
    hi, lo = CORE["two_sum"](rounded, -fine[0])
    rad = np.array(fine[2], copy=True)
    hi, lo, rad = CORE["represented_sum"](hi, lo, rad, stationary)
    hi, lo, rad = CORE["represented_sum"](hi, lo, rad, -fine[1])
    if weight == 2.:
        hi, lo, rad = CORE["represented_sum"](hi, lo, rad, rounded)
    else:
        require(weight == WEIGHT, "Unregistered covariance shift")
        shift = np.ldexp(rounded, -20)
        require(np.array_equal(np.ldexp(shift, 20), rounded), "Nonexact dyadic shift")
        hi, lo, rad = CORE["represented_sum"](hi, lo, rad, -shift)
    return hi, lo, rad


def certify(rounded, fine, stationary, weight, lib):
    """Use a fresh Cholesky and signed verified residual for raw SPD."""
    hi, lo, rad = signed_enclosure(rounded, fine, stationary, weight)
    center = hi + lo
    center = .5 * (center + center.T)
    try:
        approx = CORE["DenseGaussian"].factor(center)
    except np.linalg.LinAlgError:
        return {"positive_definite_certified": False, "approximate_factor_succeeded": False}
    finally:
        del center
    lower, scale = approx.lower, approx.scale
    precon = solve_triangular(lower, np.eye(len(lower)), lower=True, check_finite=False)
    inv_rows, inv_error, inv_mid, inv_rad = REFINE["left_inverse_certificate"](lower, precon)
    transpose = np.ascontiguousarray(lower.T)
    product = REFINE["dot_enclosure"](transpose, transpose, symmetric=True)
    residual, radius = CORE["OLD"]["compensated_residual"](lib, (hi, lo, rad), approx, *product)
    del hi, lo, rad, product
    residual, radius = CORE["symmetrize"](residual, radius)
    _, _, congruence = CORE["congruence"](precon, inv_rows, inv_error, residual, radius)
    eta = congruence["certified_congruence_frobenius"]
    return {"positive_definite_certified": True, "approximate_factor_succeeded": True,
            "minimum_relative_eigenvalue_lower": float(down(1. - eta)),
            "inverse_residual_frobenius_upper": inv_error,
            "inverse_residual_midpoint_frobenius_upper": inv_mid,
            "inverse_residual_arithmetic_frobenius_upper": inv_rad,
            "factor_representation_sha256": CORE["array_pin"](lower),
            "factor_scale_sha256": CORE["array_pin"](scale),
            "residual": congruence}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "source", "factor-receipt", "registration", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    started = perf_counter()
    frozen = read(a.registration)
    chart_path = a.chart / "chart.json"
    bank_path = a.source / "source-bank.json"
    inputs = {"chart_receipt_sha256": digest(chart_path),
              "bank_manifest_sha256": digest(bank_path),
              "factor_receipt_sha256": digest(a.factor_receipt),
              "runner_sha256": digest(Path(__file__)),
              "factor_runner_sha256": digest(FACTOR_CODE)}
    require(frozen["schema"] == "tdcii-v193-step065a-foreground-dominance-freeze-v1"
            and frozen["center"] == CENTER and frozen["bank"] == "A"
            and frozen["thresholds"] == {"total_relative": 1e-10, "whitening_relative": 2e-11}
            and frozen["input_pins"] == inputs and frozen["weights"] == [WEIGHT, 2.],
            "Changed registered input, implementation, or weights")
    chart, factor, bank = map(read, (chart_path, a.factor_receipt, bank_path))
    require(chart["center"] == CENTER and chart["bank"] == "A"
            and inputs["bank_manifest_sha256"] == chart["bank_manifest_sha256"],
            "Changed chart source")
    for name in ("rounded", "combined"):
        require(digest(a.chart / (name + ".npy")) == chart["array_sha256"][name],
                "Physical covariance array pin changed")
    require(all(chart[key] == value for key, value in BASE["paused_flags"](frozen).items()),
            "A previously sealed stream was opened")
    stationary, weights = CORE["OLD"]["centered_stationary"](np.asarray(chart["theta"]), bank)
    require(CORE["array_pin"](stationary) == chart["stationary_sha256"]
            and weights.tolist() == np.load(a.chart / "weights.npy").tolist()
            and digest(a.chart / "weights.npy") == chart["array_sha256"]["weights"],
            "Stationary or weights differ from frozen chart")
    rounded = np.load(a.chart / "rounded.npy", mmap_mode="r")
    fine = np.load(a.chart / "combined.npy", mmap_mode="r")
    a.out.mkdir(parents=True, exist_ok=False)
    lib, native = BASE["native_library"](a.out / "receipt.json")
    checks = {}
    for weight in frozen["weights"]:
        rec = certify(rounded, fine, stationary, weight, lib)
        checks[str(weight)] = rec
        print(str(weight), rec["positive_definite_certified"], flush=True)
    target_stats = factor["targets"]
    eta_rounded = target_stats["factor_only"]["factor_refinement"][
        "inverse_congruence_original_factor_residual_frobenius_upper"]
    eta_fine = target_stats["combined"]["factor_refinement"][
        "inverse_congruence_original_factor_residual_frobenius_upper"]
    # In the same old factor chart, ||Vfine-Vrounded|| <= eta_fine+eta_rounded.
    # Shift together with this buffer yields an ordered bound in both charts.
    relative_fine_wrt_rounded = float(upper(upper(eta_rounded + eta_fine, 4)
                                            / down(1. - eta_rounded), 8))
    unit = (checks[str(WEIGHT)]["positive_definite_certified"]
            and relative_fine_wrt_rounded < 2.**-20)
    two = checks["2.0"]["positive_definite_certified"]
    write(a.out / "receipt.json", {
        "schema": "tdcii-v193-step065a-foreground-dominance-v1",
        "center": CENTER, "bank": "A", "dimension": len(stationary),
        "registration_sha256": digest(a.registration), **inputs,
        "native": native, "stationary_sha256": chart["stationary_sha256"],
        "gram_bundle_sha256": chart["fine_gram_bundle_sha256"],
        "comparisons": checks,
        "delta_fine_relative_to_rounded_spectral_upper": relative_fine_wrt_rounded,
        "certified_foreground_upper_ratio_rounded": 1. if unit else (2. if two else None),
        "certified_foreground_upper_ratio_fine": (1. if unit else (
            float(upper(2. / down(1. - relative_fine_wrt_rounded), 8)) if two else None)),
        "original_total_relative_gate": 1e-10, "original_whitening_allocation": 2e-11,
        **BASE["paused_flags"](frozen), "wall_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
