#!/usr/bin/env python3
"""Two-limb triangular directional pullbacks with a compensated equation check.

All systems have exact decoded binary64 inputs. An interval for the triangular
solve is separate from the Cholesky construction error. Componentwise output
radii use the compensated residual and a contractive approximate inverse.
"""

import argparse
import ctypes
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

TINY = np.nextafter(0., 1.)
UNIT = 2.**-53
BASE = Path("scripts/research/route-b/audit-tdcii-v193-step065a-endpoint-cholesky.py")
NATIVE = Path(__file__).with_name("tdcii_dd_triangular.c")


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sha_array(values):
    return sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


def gamma(count):
    a = count * UNIT
    require(0 <= a < 1, "Unknown dot rounding count")
    return float(np.nextafter(a/(1-a), np.inf))


def up(value):
    return np.nextafter(value, np.inf)


def down(value):
    return np.nextafter(value, -np.inf)


def outward(value, operations):
    return up(value/(1-gamma(operations)))


def stable_norm(x, axis=-1):
    """Outward L2 norm including empty/subnormal-scale represented values."""
    n = x.shape[axis]
    p = np.max(np.abs(x), axis=axis)
    m = np.where(p > 0., p, 1.)
    y = x / np.expand_dims(m, axis)
    inner = outward(np.sum(y*y, axis=axis) + 16*n*TINY, 2*n+12)
    return outward(np.sqrt(inner)*p + 16*TINY, 10)


def frobenius(x):
    rows = np.concatenate([stable_norm(x[t:t+128, :]) for t in range(0, len(x), 128)])
    return float(stable_norm(rows))


def two_sum(a, b):
    s = a+b
    t = s-a
    return s, (a-(s-t))+(b-t)


def native_compile(native, binary):
    args = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off",
            "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    subprocess.run(["clang", *args, str(native), "-o", str(binary)], check=True)
    lib = ctypes.CDLL(str(binary.resolve()))
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.tdcii_dd_triangular_upper.argtypes = [ctypes.c_size_t]*2 + [pointer]*5
    lib.tdcii_dd_triangular_residual.argtypes = [ctypes.c_size_t]*2 + [pointer]*8
    for obj in (lib.tdcii_dd_triangular_upper, lib.tdcii_dd_triangular_residual,
                lib.tdcii_triangular_ieee_binary64):
        obj.restype = ctypes.c_int
    require(lib.tdcii_triangular_ieee_binary64() == 1, "IEEE binary64 mode required")
    return lib, {"native_source_sha256": digest(native), "native_binary_sha256": digest(binary),
                 "flags": args}


def get_residual(lib, upper, low, rhs, x, xlow):
    n, directions = upper.shape[0], rhs.shape[0]
    r, rlow, rad = [np.empty_like(rhs) for _ in range(3)]
    require(lib.tdcii_dd_triangular_residual(n, directions, upper, low, rhs,
                                             x, xlow, r, rlow, rad) == 0,
            "Nonfinite compensated equation residual")
    return r, rlow, rad


def transport_residual(residual, inverse, rho):
    """Componentwise bound on |L^-T r| using R = B L - I."""
    r, rlow, rrad = residual
    n = len(inverse)
    total_radius = outward(np.abs(rlow)+rrad+16*TINY, 10)
    mid = r @ inverse
    dot_error = outward(np.abs(r) @ np.abs(inverse) + 16*n*TINY, 2*n+12)
    dot_error = outward(gamma(2*n+8)*dot_error + 16*n*TINY, 10)
    passed_radius = outward(total_radius @ np.abs(inverse) + 16*n*TINY, 2*n+12)
    # L^-T = B^T (I+R)^-T, so transport the inverse remainder
    # by a column norm of B and a scalar residual norm for each RHS.
    col_norm = stable_norm(inverse, axis=0)
    rnorm = stable_norm(outward(np.abs(r)+total_radius+16*TINY, 12))
    remainder = outward(outward(rho/down(1-rho), 6)*rnorm[:,None]*col_norm[None,:]+16*TINY, 10)
    return outward(np.abs(mid)+dot_error+passed_radius+remainder+32*TINY, 14)


def physical_rho(inverse, anchor, lower_hi, lower_lo, rho_anchor):
    """Use separately checked B anchor-I, with outward distance to the new factor."""
    if anchor is None:
        require(lower_lo is None, "Anchor matrix needed to compare a split factor")
        return float(rho_anchor), 0.
    n = len(anchor)
    norms = []
    for i in range(0, n, 128):
        mid, tail = two_sum(lower_hi[i:i+128], -anchor[i:i+128])
        rad = outward(np.abs(mid)+np.abs(tail)+16*TINY, 10)
        if lower_lo is not None:
            rad = outward(rad+np.abs(lower_lo[i:i+128])+16*TINY, 10)
        norms.extend(stable_norm(rad))
    change = float(stable_norm(np.asarray(norms)))
    rho = float(outward(rho_anchor+outward(frobenius(inverse)*change+16*TINY, 8), 6))
    return rho, change


def compute(lib, lower_hi, lower_lo, probes, approximate_inverse, rho):
    require(lower_hi.ndim == 2 and lower_hi.shape[0] == lower_hi.shape[1]
            and probes.ndim == 2 and probes.shape[1] == len(lower_hi)
            and approximate_inverse.shape == lower_hi.shape
            and all(np.isfinite(x).all() for x in (lower_hi, probes, approximate_inverse))
            and 0. <= rho < 1., "Unexpected or uncertified solve inputs")
    n, directions = len(lower_hi), len(probes)
    upper = np.ascontiguousarray(lower_hi.T)
    low = np.zeros_like(upper) if lower_lo is None else np.ascontiguousarray(lower_lo.T)
    rhs = np.ascontiguousarray(probes)
    x, xlo = [np.empty_like(rhs) for _ in range(2)]
    require(lib.tdcii_dd_triangular_upper(n, directions, upper, low, rhs, x, xlo) == 0,
            "Compensated triangular solve did not close")
    fixed = solve_triangular(lower_hi, probes.T, lower=True, trans="T",
                             check_finite=False).T
    fixed = np.ascontiguousarray(fixed)
    dd_res = get_residual(lib, upper, low, rhs, x, xlo)
    binary64_res = get_residual(lib, upper, low, rhs, fixed, np.zeros_like(fixed))
    dd_radius = transport_residual(dd_res, approximate_inverse, rho)
    binary_radius = transport_residual(binary64_res, approximate_inverse, rho)
    # Exact difference of binary64 solve minus the two-limb certified result.
    first, tail = two_sum(fixed, -x)
    second, q = two_sum(tail, -xlo)
    delta_mid, delta_low = two_sum(first, second)
    delta_rad = outward(dd_radius+np.abs(q)+16*TINY, 8)
    require(all(np.isfinite(y).all() for y in (dd_radius, binary_radius, delta_mid, delta_low, delta_rad)),
            "Projection enclosure overflow")
    return {
        "projected-hi": x.T.copy(order="C"), "projected-lo": xlo.T.copy(order="C"),
        "projected-radius": dd_radius.T.copy(order="C"), "binary64": fixed.T.copy(order="C"),
        "binary64-own-residual-radius": binary_radius.T.copy(order="C"),
        "binary64-delta-hi": delta_mid.T.copy(order="C"), "binary64-delta-lo": delta_low.T.copy(order="C"),
        "binary64-delta-radius": delta_rad.T.copy(order="C"),
    }, {
        "directions": directions, "dimension": n,
        "two_limb_residual_upper_max": float(np.max(outward(np.abs(dd_res[0])+np.abs(dd_res[1])+dd_res[2], 10))),
        "binary64_residual_upper_max": float(np.max(outward(
            np.abs(binary64_res[0])+np.abs(binary64_res[1])+binary64_res[2], 10))),
        "two_limb_solve_radius_max": float(np.max(dd_radius)),
        "binary64_solve_radius_max": float(np.max(binary_radius)),
        "binary64_minus_two_limb_coefficient_upper": float(np.max(outward(
            np.abs(delta_mid)+np.abs(delta_low)+delta_rad, 10))),
        "binary64_lower_matrix_uses_only_high_limb": True,
        "certified_inverse_left_residual_frobenius": rho,
    }


def known_answer(lib):
    import mpmath as mp

    checks = []
    for width in (1., 4e-6, 3e-8):
        matrix = np.array([[1., 0., 0., 0.], [.3, width, 0., 0.],
                           [-.7, .23, 1.7, 0.], [.04, -.18, .234, 1.61]])
        correction = np.tril(np.array([[.8, 0., 0., 0.], [.31, -.3, 0., 0.],
                                       [.23, .71, -.04, 0.], [-.93, .41, .018, .67]]))*1e-17
        probes = np.array([[.7, .13, -.123, -.29], [-.78, .256, .24, .51]])
        inv = solve_triangular(matrix, np.eye(len(matrix)), lower=True, check_finite=False)
        with mp.workdps(110):
            mp_a = mp.matrix(matrix.tolist()) + mp.matrix(correction.tolist())
            residual_b = mp.matrix(inv.tolist())*mp_a-mp.eye(len(matrix))
            r_exact = mp.sqrt(sum(x*x for x in residual_b))
            rho = up(float(r_exact))
            got, diagnostics = compute(lib, matrix, correction, probes, inv, rho)
            for j, probe in enumerate(probes):
                expect = mp.lu_solve(mp_a.T, mp.matrix(probe.tolist()))
                for i in range(len(matrix)):
                    x = mp.mpf(got["projected-hi"][i,j])+mp.mpf(got["projected-lo"][i,j])
                    xrad = mp.mpf(got["projected-radius"][i,j])
                    directly_rounded = mp.mpf(got["binary64"][i,j])
                    directly_radius = mp.mpf(got["binary64-own-residual-radius"][i,j])
                    delta = (mp.mpf(got["binary64-delta-hi"][i,j])
                             + mp.mpf(got["binary64-delta-lo"][i,j]))
                    delta_radius = mp.mpf(got["binary64-delta-radius"][i,j])
                    require(abs(expect[i]-x) <= xrad
                            and abs(expect[i]-directly_rounded) <= directly_radius
                            and abs((directly_rounded-expect[i])-delta) <= delta_radius,
                            "Independent 110-digit enclosure check failed")
        checks.append({"width": width, "directions": len(probes), "dimension": len(matrix),
                       "known_exact_comparisons": 3*len(probes)*len(matrix),
                       "precision_digits": 110, "enclosures": diagnostics})
    return {"passed": True, "cases": checks}


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("factor-hi", "factor-lo", "probes", "inverse", "inverse-anchor", "registration", "out"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--known-answer", action="store_true")
    return parser.parse_args()


def main():
    args = read_args()
    start = perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    lib, program = native_compile(NATIVE, args.out/"tdcii_dd_triangular.dylib")
    known = known_answer(lib)
    meta = {"schema": "tdcii-v193-step065a-projected-two-limb-triangular-solve-v1",
            "runner_sha256": digest(Path(__file__)), "native": program, "known_answer": known}
    if not args.known_answer:
        registration = json.loads(args.registration.read_text())
        require(registration["runner_sha256"] == digest(Path(__file__))
                and registration["native_source_sha256"] == digest(NATIVE)
                and registration["known_answer"]["passed"]
                and registration["known_answer"] == known,
                "Solve registration or known answer changed")
        sources = {k: getattr(args, k) for k in ("factor_hi", "factor_lo", "probes", "inverse", "inverse_anchor")}
        pins = {k: digest(v) for k, v in sources.items() if v is not None}
        require(pins == registration["input_sha256"], "Triangular solve inputs changed after freeze")
        inputs = {k: np.load(v, mmap_mode="r") if v is not None else None for k, v in sources.items()}
        hi, lo, probes, inv, anchor = inputs.values()
        inverse_rho = registration.get("inverse_anchor_rho")
        if inverse_rho is None:
            require(inv is None and anchor is None, "Inverse without measured closure")
            inverse = solve_triangular(hi, np.eye(len(hi)), lower=True, check_finite=False)
            _, inverse_rho = runpy.run_path(str(BASE))["inverse_residual"](hi, inverse)
            inv, anchor = inverse, hi
        else:
            require(inv is not None and anchor is not None, "Missing registered inverse inputs")
        rho, distance = physical_rho(inv, anchor, hi, lo, inverse_rho)
        out, audit = compute(lib, hi, lo, probes, np.asarray(inv), rho)
        for name, values in out.items():
            np.save(args.out/f"{name}.npy", values, allow_pickle=False)
        meta.update({"input_sha256": pins, "registration_sha256": digest(args.registration),
                     "source_array_sha256": {k: sha_array(v) for k,v in inputs.items() if v is not None},
                     "output_array_sha256": {name: sha_array(values) for name,values in out.items()},
                     "anchor_residual_frobenius_upper": inverse_rho,
                     "factor_difference_from_inverse_anchor_frobenius_upper": distance, "audit": audit})
    meta["wall_seconds"] = perf_counter()-start
    (args.out/"receipt.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
