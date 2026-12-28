#!/usr/bin/env python3
"""Recompute the seven frozen spatial A Gram bands with three exact limbs."""

import argparse
from datetime import datetime
from fractions import Fraction
import math
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

SCRIPTS = Path("scripts/research/route-b")
BASE_PATH = SCRIPTS / "audit-tdcii-v193-step065a-spatial-gram.py"
BASE = runpy.run_path(str(BASE_PATH))
DIM = BASE["DIM"]
NATIVE = SCRIPTS / "tdcii_cov_eft.c"
PLAN = BASE["PLAN"]
SHARED = BASE["CONFS"] / "legacy-origin-fine-gram.json"
ARCHIVE = Path("results/research/route-b/v193-step065a-spatial-whitening-recheck")
PREVIOUS = Path("results/research/route-b/v193-step065a-direct-ray-recovery")
ORIGINAL_GRAM = PREVIOUS / "recovered-gram-a.json"
LABEL = "A"
LIMB_BITS = 21
LIMBS = 3
TINY = BASE["TINY"]
GATE = 1e-10
BUDGET = 2e-11
digest, read, write, require, up, upper, gamma, frob, matmul = (
    BASE[name] for name in ("digest", "read", "write", "require", "up",
                            "outward_nonnegative", "gamma", "frob_upper", "matmul")
)


def two_sum(a, b):
    total = a + b
    right = total - a
    return total, (a - (total - right)) + (b - right)


def split_columns(column):
    """Three signed exact fixed-point limbs, plus the exact residual."""
    _, exponent = np.frexp(np.max(np.abs(column), axis=0))
    rest = np.ldexp(column, -exponent)
    require(np.array_equal(np.ldexp(rest, exponent), column),
            "Normalized source values lose bits")
    limbs = []
    for j in range(1, LIMBS + 1):
        digits = j * LIMB_BITS
        part = np.ldexp(np.trunc(np.ldexp(rest, digits)), -digits)
        require(np.all((part == 0.) | (np.abs(rest) <= 2 * np.abs(part))),
                "An exact Sterbenz subtraction would not apply")
        rest = rest - part
        limbs.append(part)
    return (*limbs, rest), exponent


def insert(high, low, radius, product):
    total, tail = two_sum(high, product)
    low_total, lost = two_sum(low, tail)
    high, low = two_sum(total, low_total)
    return high, low, up(radius + np.abs(lost))


def split_product(left, right):
    """Return binary64 hi/lo and outward radius for an exact decoded Gram."""
    count = len(left)
    require(0 < count == len(right) and count * 2**(2 * LIMB_BITS) < 2**53,
            "Fixed-point limb contraction exceeds exact integer range")
    first, scale_l = split_columns(left)
    second, scale_r = split_columns(right)
    symmetric = right is left
    shape = (left.shape[1], right.shape[1])
    high, low, radius = (np.zeros(shape) for _ in range(3))
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            if symmetric and j < i:
                continue
            product = matmul(a.T, b)
            high, low, radius = insert(high, low, radius, product)
            if symmetric and j > i:
                high, low, radius = insert(high, low, radius, product.T)
            if i == LIMBS or j == LIMBS:
                magnitude = matmul(np.abs(a).T, np.abs(b))
                # Absolute products also round. The additive pad pays subnormal
                # error in both GEMMs before exponent restoration.
                local = upper(gamma(2 * count + 4) * upper(magnitude, 2 * count + 4)
                              + (64 * count + 128) * TINY, 8)
                radius = up(radius + (up(local + local.T) if symmetric and j > i else local))
    shift = scale_l[:, None] + scale_r[None, :]
    result_hi, result_lo = (np.ldexp(part, shift) for part in (high, low))
    result_radius = up(np.ldexp(radius, shift))
    require(all(np.isfinite(p).all() for p in (result_hi, result_lo, result_radius))
            and np.array_equal(np.ldexp(result_hi, -shift), high)
            and np.array_equal(np.ldexp(result_lo, -shift), low),
            "Gram endpoint exponent restoration would lose decoded bits")
    return result_hi, result_lo, result_radius


def exact_rounding_pair(hi, lo, prev_hi, prev_lo):
    """Compensated center gap and a separate arithmetic radius."""
    h, t = two_sum(hi, -prev_hi)
    l, v = two_sum(lo, -prev_lo)
    s, u = two_sum(h, l)
    tail = (t + v) + u
    middle = s + tail
    error = upper(gamma(12) * (np.abs(s) + np.abs(t) + np.abs(v) + np.abs(u))
                  + 32 * TINY, 8)
    return middle, error


def known_answer(lib):
    """Independent exact dyadic dot and native accumulation witnesses."""
    def exact(source, h, l, r):
        ans = []
        for i in range(source.shape[1]):
            row = []
            for j in range(source.shape[1]):
                v = sum(Fraction(float(a)) * Fraction(float(b))
                        for a, b in zip(source[:, i], source[:, j], strict=True))
                require(abs(v-Fraction(float(h[i, j]))-Fraction(float(l[i, j])))
                        <= Fraction(float(r[i, j])), "Exact Gram lies outside the represented interval")
                row.append(v)
            ans.append(row)
        return ans

    cases = [
        np.array([[.3, .0000014, .08], [.59, -.000004, -.13],
                  [1e-12, 3.1e-7, .021], [-.17, .0000066, 1e-16]]),
        np.array([[1., 1., 2**-17, 2**-56], [1., -1., 2**-18, 2**-120],
                  [2**-19, 1., -2**-32, 2**-200], [2**-100, -1., 2**-43, 2**-256],
                  [2**-400, -2**-211, 2**-325, 2**-320]]),
        np.asarray([[math_sign * (1 + (j + 1) * 2**-33), 1 + (i + 1) * 2**-52,
                     .5 + (i + 1) * 2**-43]
                    for i in range(1024) for j, math_sign in [(i % 5, (-1 if i % 2 else 1))]]),
    ]
    result = []
    for basis in cases:
        n = basis.shape[1]
        output = split_product(basis, basis)
        reference = exact(basis, *output)
        low = [np.zeros((n, n)) for _ in range(3)]
        lib.tdcii_cov_insert_banded(n, n, np.arange(n, dtype=np.intc), *low, *output)
        # Repeat two weighted native insertions to exercise the budget used at
        # the final endpoints without replacing the decoded exact target.
        high = [np.zeros((n, n)) for _ in range(3)]
        for weight in (.8633, .2847):
            lib.tdcii_cov_dense_add(n*n, *high, *low, weight)
        for i in range(n):
            for j in range(n):
                expected = sum(Fraction(w) for w in (.8633, .2847)) * reference[i][j] / 2
                a, b, error = (Fraction(float(ele[i, j])) for ele in high)
                require(abs(expected-a-b) <= error, "Weighted native Gram interval escaped")
        old = BASE["split_product"](basis, basis)
        result.append({"rows": len(basis), "columns": n, "py_rational_dot_cells": n*n,
                       "c_weighted_gram_cells": n*n, "radius_reduction": frob(old[2])/frob(output[2])})
    require(all(row["radius_reduction"] > 1e6 for row in result), "Fine Gram did not tighten synthetic witnesses")
    return {"scope": "Exact rational decoded dots and weighted native accumulation",
            "limb_bits": LIMB_BITS, "exact_limbs": LIMBS, "cases": result, "passed": True}


def check_plan():
    plan = read(PLAN)
    require(plan["schema"] == "tdcii-v193-step065a-spatial-whitening-recheck-v1"
            and plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"] == BUDGET
            and plan["validation"]["positive_scale_and_fallback"]["relative_gate"] == GATE
            and not plan["new_observation_draws"] and not plan["held_out_physical_confirmation_opened"],
            "Original physical plan or tolerance changed")
    for path, checksum in plan["pinned_files"].items():
        require(digest(Path(path)) == checksum, "Changed frozen asset " + path)
    shared = read(SHARED)
    require(shared["schema"] == "tdcii-v193-step065a-legacy-origin-fine-gram-v1"
            and shared["thresholds"] == {"total_relative": GATE, "whitening_relative": BUDGET}
            and shared["whitening_scope"]["bank"] == LABEL
            and shared["whitening_scope"]["center"] == "a-012"
            and shared["whitening_scope"]["families"] == ["direction"]
            and not shared["original_sha256_gate_passed"]
            and not shared["formal_52_started"]
            and not shared["held_out_physical_confirmation_opened"]
            and shared["sealed_streams"] == plan["sealed_streams"]
            and shared["legacy_sampling"] == plan["legacy_sampling"],
            "Shared endpoint registration changed")
    for path, checksum in shared["pinned_files"].items():
        require(digest(Path(path)) == checksum, "Changed shared frozen asset " + path)
    return plan


def registration(source, previous, known_path):
    plan = check_plan()
    prior = read(ORIGINAL_GRAM)
    archive = read(ARCHIVE / "spatial-gram-registration.json")
    require(digest(source / "source-bank.json") == prior["bank_manifest_sha256"] == archive["bank_manifests"]["A"],
            "Unexpected spatial A manifest")
    require(digest(previous / "receipt.json") == digest(ORIGINAL_GRAM),
            "Original Gram receipt is not the resumed A receipt")
    known = read(known_path)
    require(known["known_answer"]["passed"] and known["runner_sha256"] == digest(Path(__file__)),
            "No passing enrolled known answer")
    require([x["band"] for x in prior["bands"]] == list(range(7)), "Original band roster changed")
    for band in prior["bands"]:
        idx = band["band"]
        require(digest(previous / f"band-{idx:02}.npy") == band["bundle_sha256"],
                "Prior Gram payload changed")
    return {
        "schema": "tdcii-v193-step065a-fine-spatial-gram-freeze-v1",
        "runner_sha256": digest(Path(__file__)), "base_sha256": digest(BASE_PATH),
        "native_sha256": digest(NATIVE), "protocol_sha256": digest(PLAN),
        "shared_protocol_sha256": digest(SHARED),
        "known_answer_sha256": digest(known_path),
        "previous_gram_a_sha256": digest(previous / "receipt.json"),
        "previous_spatial_registry_sha256": digest(ARCHIVE / "spatial-gram-registration.json"),
        "bank_manifests": archive["bank_manifests"], "original_total_relative_gate": GATE,
        "original_whitening_allocation": BUDGET,
        "bank": "A", "center": "a-012", "endpoint_family": "direction",
        "sources": 218547, "batches": 720, "bands": 7,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "original_sha256_gate_passed": False, "formal_52_started": False,
        "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"],
        "registered_local": datetime.now().astimezone().isoformat(),
    }


def run(args, lib, native, known):
    start = perf_counter()
    reg = read(args.registration)
    actual = registration(args.source, args.previous, args.known_answer_receipt)
    require({k: v for k, v in reg.items() if k != "registered_local"}
            == {k: v for k, v in actual.items() if k != "registered_local"}
            and read(args.known_answer_receipt)["known_answer"] == known,
            "Fine physical replay differs from immutable preregistration")
    helpers = runpy.run_path(str(BASE["HELPER_PATH"]))
    bank, roster, retained = helpers["inputs"](read(BASE["CONFS"] / "rebuilt-equivalence.json"), args.source)
    require(bank["stable_response_copy"] == LABEL and retained == {"moments": 3, "coefficient_files": 606},
            "Wrong source bank or changed historical custody")
    previous = read(args.previous / "receipt.json")
    seen = np.zeros(len(roster), dtype=bool)
    bands = []
    for i, ref in enumerate(previous["bands"]):
        moment = bank["moments"][i]
        require(moment["band_index"] == i
                and digest(args.source / moment["file"]) == moment["sha256"] == ref["stored_plane_sha256"],
                "Represented historical covariance bytes changed")
        high, low, radius = (np.zeros((DIM, DIM)) for _ in range(3))
        batches = [x for x in bank["coefficient_files"] if x["band_index"] == i]
        sources = 0
        for batch in batches:
            path = args.source / batch["file"]
            require(digest(path) == batch["sha256"], "Frozen source coefficient bytes changed")
            with np.load(path, allow_pickle=False) as f:
                cols, rows, ids = (f[k] for k in ("columns", "source_rows", "source_ids"))
                require(len(np.unique(cols)) == len(cols) and np.all((cols >= 0) & (cols < DIM))
                        and len(np.unique(rows)) == len(ids) == len(rows) == batch["count"]
                        and np.all((rows >= 0) & (rows < len(roster))) and not np.any(seen[rows])
                        and np.array_equal(roster[rows], ids), "Frozen support or source roster changed")
                seen[rows] = True
                c, s = (f[k] for k in ("cosine", "sine"))
            require(c.shape == s.shape == (batch["count"], len(cols))
                    and np.isfinite(c).all() and np.isfinite(s).all(), "Nonfinite or malformed source coefficients")
            phases = np.concatenate((c, s), axis=0)
            result = tuple(np.ascontiguousarray(p) for p in split_product(phases, phases))
            lib.tdcii_cov_insert_banded(DIM, len(cols), np.asarray(cols, dtype=np.intc),
                                      high, low, radius, *result)
            sources += batch["count"]
        old = np.load(args.previous / f"band-{i:02}.npy", mmap_mode="r")
        plane = np.load(args.source / moment["file"], mmap_mode="r")
        max_gap, max_diag, interval_fail = 0., 0., 0
        old_radius_outside_new = 0
        block_norms = []
        for first in range(0, DIM, BASE["RESIDUAL_BLOCK"]):
            sl = slice(first, min(first + BASE["RESIDUAL_BLOCK"], DIM))
            difference, guard = exact_rounding_pair(high[sl], low[sl], old[0, sl], old[1, sl])
            absolute_difference = up(np.abs(difference) + guard)
            max_gap = max(max_gap, float(np.max(absolute_difference)))
            interval_fail += int(np.sum(np.nextafter(np.abs(difference)-guard, -np.inf)
                                        > up(radius[sl] + old[2, sl])))
            # Count or report point-cell differences separately from certified interval overlap.
            old_radius_outside_new += int(np.sum(up(absolute_difference + radius[sl]) > old[2, sl]))
            stored_difference, stored_guard = exact_rounding_pair(high[sl], low[sl], plane[sl], np.zeros_like(low[sl]))
            ds = np.arange(sl.stop-sl.start)
            diagonal = plane[sl, :][ds, ds+sl.start]
            diag_gap = up((np.abs(stored_difference)+stored_guard)[ds, ds+sl.start])
            max_diag = max(max_diag, float(np.max(np.divide(
                diag_gap, diagonal, out=np.zeros_like(diag_gap), where=diagonal > 0))))
            block_norms.append(frob(absolute_difference))
        require(interval_fail == 0 and sources == ref["sources"] and len(batches) == ref["batches"],
                "Independent Gram intervals are disjoint or source denominator changed")
        band_radius = float(frob(radius))
        old_radius = ref["accumulation_radius_frobenius_upper"]
        require(0 < band_radius < old_radius and np.isfinite(radius).all()
                and np.all(radius >= 0), "Fine Gram accumulation did not tighten every band")
        bundle = args.out / f"band-{i:02}.npy"
        mapped = np.lib.format.open_memmap(bundle, mode="w+", dtype=np.float64, shape=(3, DIM, DIM))
        for limb, array in enumerate((high, low, radius)):
            mapped[limb] = array
        mapped.flush()
        del mapped, old, plane, high, low, radius
        entry = {"band": i, "sources": sources, "batches": len(batches),
                 "stored_plane_sha256": moment["sha256"],
                 "bundle_sha256": digest(bundle), "previous_bundle_sha256": ref["bundle_sha256"],
                 "accumulation_radius_frobenius_upper": band_radius,
                 "previous_radius_frobenius_upper": old_radius,
                 "old_to_fine_radius_ratio": old_radius / band_radius,
                 "old_to_fine_midpoint_maximum_absolute_upper": max_gap,
                 "old_to_fine_midpoint_frobenius_upper": float(upper(math.hypot(*block_norms), 8)),
                 "disjoint_gram_cells": interval_fail,
                 "strict_containment_not_proven_cells": old_radius_outside_new,
                 "compensated_vs_stored_maximum_positive_diagonal_relative": max_diag}
        bands.append(entry)
        print(i, "fine Gram", sources, f"radius ratio {entry['old_to_fine_radius_ratio']:.4e}", flush=True)
    require(seen.all() and len(roster) == 218547 and sum(b["batches"] for b in bands) == 720,
            "Incomplete source/covariance denominator")
    return {
        "schema": "tdcii-v193-step065a-fine-spatial-compensated-Gram-v1",
        "label": LABEL, "bank_manifest_sha256": digest(args.source / "source-bank.json"),
        "batches": 720, "sources": int(seen.sum()), "historical_sha_matches": retained,
        "bands": bands, "elapsed_seconds": perf_counter()-start,
        "runner_sha256": digest(Path(__file__)), "known_answer": known, "native": native,
        "protocol_sha256": digest(PLAN), "registration_sha256": digest(args.registration),
        "shared_protocol_sha256": digest(SHARED),
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "original_sha256_gate_passed": False, "formal_52_started": False,
        "sealed_streams": reg["sealed_streams"], "legacy_sampling": reg["legacy_sampling"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--registration", type=Path)
    p.add_argument("--known-answer-receipt", type=Path)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--known-answer", action="store_true")
    kind.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    require(not args.out.exists(), "Do not overwrite a frozen output")
    if args.freeze:
        write(args.out, registration(args.source, args.previous, args.known_answer_receipt))
        return
    args.out.mkdir(parents=True)
    library = args.out.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
    require(not library.exists(), "Do not overwrite a native implementation")
    lib, native = BASE["native_engine"](NATIVE, library)
    known = known_answer(lib)
    result = ({"known_answer": known, "native": native, "runner_sha256": digest(Path(__file__))}
              if args.known_answer else run(args, lib, native, known))
    write(args.out / "receipt.json", result)


if __name__ == "__main__":
    main()
