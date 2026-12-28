#!/usr/bin/env python3
"""Certify positivity of the frozen decoded stationary covariance."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular


HERE = Path("scripts/research/route-b")
CORE = runpy.run_path(str(HERE / "audit-tdcii-v193-step065a-endpoint-cholesky.py"))
require, digest, read, write, frob, upper, down, array_pin = (
    CORE[name] for name in ("require", "digest", "read", "write", "frob", "upper", "down", "array_pin"))
SOURCE = "7b9b63e5e6e6ffe851d0595ba613a5aec432a6405a0aa89487df0e0ddb07c724"
STATIONARY = CORE["OLD"]["centered_stationary"]


def check_positive(lib, exact_decoded):
    """Certify sym(V); numerical Cholesky serves only as a preconditioner."""
    # Native cov residual routine encloses exact decoded V/(d_i*d_j)-L L^T.
    # Its outward symmetrization is exact-target symmetrization before the proof.
    matrix_factor = CORE["DenseGaussian"].factor(exact_decoded)
    zeros = np.zeros_like(exact_decoded)
    parts = CORE["factor_product"](matrix_factor.lower)
    residual, error = CORE["OLD"]["compensated_residual"](
        lib, (exact_decoded, zeros, zeros), matrix_factor, *parts)
    residual, error = CORE["symmetrize"](residual, error)
    residual_bound = float(upper(frob(residual) + frob(error), 12))
    inverse = solve_triangular(matrix_factor.lower, np.eye(len(exact_decoded)),
                               lower=True, check_finite=False)
    _, inverse_defect = CORE["inverse_residual"](matrix_factor.lower, inverse)
    inverse_norm = float(upper(frob(inverse) / down(1. - inverse_defect), 12))
    eta = float(upper(inverse_norm * inverse_norm * residual_bound, 12))
    require(0. <= inverse_defect < 1. and 0. <= eta < 1., "Positive definiteness not certified")
    return {"covariance_residual_frobenius_upper": residual_bound,
            "inverse_left_defect_frobenius_upper": inverse_defect,
            "inverse_frobenius_upper": inverse_norm,
            "preconditioned_covariance_residual_frobenius_upper": eta,
            "preconditioned_min_eigen_lower": float(down(1. - eta)),
            "positive_definite": True, "dimension": len(exact_decoded)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "chart", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    chart = read(args.chart)
    manifest_path = args.source / "source-bank.json"
    require(digest(manifest_path) == chart["bank_manifest_sha256"] == SOURCE
            and (chart["center"], chart["bank"]) == ("a-012", "A"),
            "Original decoded stationary reference changed")
    script = Path(__file__)
    pointers = [script, HERE / "audit-tdcii-v193-step065a-endpoint-cholesky.py",
                HERE / "audit-tdcii-v193-step065a-covariance-rounding.py",
                HERE / "audit-tdcii-v193-step065a-cholesky-rounding.py",
                HERE / "verify-tdcii-v193-step0603-reference.py",
                Path("src/sgwb_diffusion/likelihoods/tdcii_stationary_spectrum.py")]
    registration = {"scope": "positivity of symmetrized exact decoded stationary covariance at a-012/A",
                    "inputs_sha256": {p.name: digest(p) for p in (manifest_path, args.chart, *pointers)},
                    "stationary_array_sha256": chart["stationary_sha256"], "allocation": 2e-11,
                    "full_relative_total_gate": 1e-10, "formal_52_started": False,
                    "held_out_physical_confirmation_opened": False, "original_sha256_gate_passed": False}
    if args.freeze:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "registration.json", registration)
        return
    require(registration == read(args.out / "registration.json") and not (args.out / "receipt.json").exists(),
            "Stationary dominance registration changed or receipt already exists")
    start = perf_counter()
    native = HERE / "tdcii_cov_eft.c"
    lib, flags = CORE["OLD"]["PART"]["native_engine"](native, args.out / "stationary-dominance.dylib")
    fixture = np.array([[2., .375], [.375 + 2**-40, 1.]])
    known = check_positive(lib, fixture)
    stationary, _ = STATIONARY(np.asarray(chart["theta"]), read(manifest_path))
    require(array_pin(stationary) == chart["stationary_sha256"], "Decoded stationary fingerprint changed")
    audit = check_positive(lib, stationary)
    write(args.out / "receipt.json", {"schema": "tdcii-v193-step065a-a012-stationary-dominance-v1",
          "registration_sha256": digest(args.out / "registration.json"), "native": flags,
          "stationary_array_sha256": chart["stationary_sha256"], "known_answer": known, "audit": audit,
          "foreground_cone": "Exact fine foreground is a positive weighted half-Gram of cosine and sine columns.",
          "consequence": "Exact fine foreground <= exact symmetrized decoded stationary plus exact fine foreground.",
          "wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
