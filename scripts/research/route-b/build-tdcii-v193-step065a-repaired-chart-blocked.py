#!/usr/bin/env python3
"""Freeze and construct both repaired covariance factors for one registered control."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

import tdcii_v193_step065a_block_factor_product as blocked

SCRIPTS = Path("scripts/research/route-b")
RESULTS = Path("results/research/route-b")
OLD = RESULTS / "v193-step065a-direct-ray-recovery"
OLD_CHART = RESULTS / "v193-step065a-spatial-whitening-recheck"
PLAN = Path("configs/research/route-b/v193-step065a/repaired-whitening.json")
RAY_CODE = SCRIPTS / "replay-tdcii-v193-step065a-direct-rays.py"
FACTOR_CODE = SCRIPTS / "verify-tdcii-v193-step065a-refined-cholesky.py"
POSITIVE_CODE = SCRIPTS / "verify-tdcii-v193-step065a-stationary-dominance.py"
RAYS = runpy.run_path(str(RAY_CODE))
CORE = RAYS["CORE"]
FACTOR = runpy.run_path(str(FACTOR_CODE))
STATIONARY = runpy.run_path(str(POSITIVE_CODE))
digest, read, require, write = (CORE[key] for key in ("digest", "read", "require", "write"))
TOTAL, WHITE = 1e-10, 2e-11
TARGETS = ("factor_only", "combined")
THRESHOLDS = {"total_relative": TOTAL, "whitening_relative": WHITE,
              "source_relative_allocation": 4e-11, "arithmetic_relative_allocation": 4e-11}


def controls(args):
    before = read(args.protocol)
    require(before["schema"] == "tdcii-v193-step065a-repaired-whitening-v1"
            and before["thresholds"] == THRESHOLDS
            and before["controls"]["targets"] == list(TARGETS)
            and before["controls"]["expected_endpoint_count"] == 384
            and before["sealed_streams"] == ["development_b", "confirmation_a", "confirmation_b"]
            and all(value is True for value in before["legacy_sampling"].values())
            and before["original_sha256_gate_passed"] is False
            and before["formal_52_started"] is False
            and before["held_out_physical_confirmation_opened"] is False
            and before["new_observation_draws"] == 0
            and all(digest(Path(path)) == sha for path, sha in before["pinned_files"].items()),
            "Frozen repair plan changed")
    center = f"a-{args.ordinal:03}"
    side = args.side
    require(center in before["controls"]["centers"] and side in before["controls"]["banks"],
            "Only the original four controls are admitted")
    gate = read(args.priority_gate)
    flags = RAYS["paused_flags"](before)
    require(gate["schema"] == "tdcii-v193-step065a-repaired-whitening-receipt-v1"
            and gate["mode"] == "priority" and gate["center"] == "a-012" and gate["bank"] == "A"
            and gate["protocol_sha256"] == digest(args.protocol)
            and gate["priority_passed"] is True and gate["thresholds"] == before["thresholds"]
            and all(gate[key] == value for key, value in flags.items()),
            "Priority a-012/A did not pass the frozen gates")
    prior = OLD_CHART / f"endpoint-moments-chol-{center}.json"
    prior_gram = OLD / f"recovered-gram-{side.lower()}.json"
    bank_path = args.source / "source-bank.json"
    fine_path = args.gram / "receipt.json"
    bank, gram, old_gram, archived = map(read, (bank_path, fine_path, prior_gram, prior))
    require(digest(prior) == before["pinned_files"][str(prior)]
            and digest(bank_path) == gram["bank_manifest_sha256"] == old_gram["bank_manifest_sha256"]
            == before["bank_manifest_sha256"][side] == archived["banks"][side]["bank_manifest_sha256"]
            and gram["schema"] == "tdcii-v193-step065a-fine-spatial-compensated-Gram-v1"
            and gram["label"] == bank["stable_response_copy"] == side
            and gram["batches"] == len(bank["coefficient_files"]) == 720
            and gram["sources"] == bank["source_count"] == 218547
            and len(bank["moments"]) == len(gram["bands"]) == 7
            and all(row["disjoint_gram_cells"] == 0 and row["old_to_fine_radius_ratio"] > 1.0
                    for row in gram["bands"])
            and all(fine["stored_plane_sha256"] == old["stored_plane_sha256"] == moment["sha256"]
                    and fine["previous_bundle_sha256"] == old["bundle_sha256"]
                    for fine, old, moment in zip(gram["bands"], old_gram["bands"], bank["moments"], strict=True)),
            "Fine/old Gram provenance or source custody changed")
    pins = [row["bundle_sha256"] for row in gram["bands"]]
    if side == "A":
        require(pins == before["priority_gram_bundle_sha256"], "Frozen Gram A bundles changed")
    else:
        require(args.gram_verification is not None, "Missing independent fine Gram B verification")
        verification = read(args.gram_verification)
        require(verification["all_old_and_fine_cells_contain_exact_value"] is True
                and verification["cells_checked"] == 333
                and verification["coefficient_source_count"] == 218547
                and verification["fine_gram_sha256"] == digest(fine_path)
                and verification["baseline_gram_sha256"] == digest(prior_gram)
                and all(verification[key] == value for key, value in flags.items()),
                "Fine Gram B independent check did not pass")
    stationary_proof = args.stationary_proof
    reg = {
        "schema": "tdcii-v193-step065a-repaired-whitening-chart-freeze-v1",
        "center": center, "bank": side, "protocol_sha256": digest(args.protocol),
        "priority_gate_sha256": digest(args.priority_gate), "thresholds": THRESHOLDS,
        "input_file_sha256": {"old_chart": digest(prior), "old_gram": digest(prior_gram),
                              "fine_gram": digest(fine_path), "bank": digest(bank_path),
                              "fine_gram_verification": (digest(args.gram_verification)
                                                         if args.gram_verification else None),
                              "shared_stationary": digest(stationary_proof) if stationary_proof else None},
        "fine_gram_bundle_sha256": pins,
        "runner_sha256": digest(Path(__file__)),
        "dependency_sha256": {path.name: digest(path) for path in
                              (RAY_CODE, FACTOR_CODE, POSITIVE_CODE, SCRIPTS/"tdcii_cov_eft.c",
                               Path(blocked.__file__))},
        **flags,
    }
    return reg, before, archived, bank, gram


def make_chart(args, lib, native, reg, before, archived, bank, gram):
    dst = args.out / "chart"
    dst.mkdir()
    history, _, _ = CORE["REF"]["history"](args.ordinal)
    theta = np.asarray(history["center"]["theta"])
    names, axes, probes, masses, q = CORE["build_model"](theta, history)
    stationary, weights = CORE["OLD"]["centered_stationary"](theta, bank)
    dim = CORE["DIM"]
    require(axes.shape == (256, dim) and probes.shape == (24, dim)
            and masses.shape == (6, 256) and q.shape == (6, 4)
            and names == before["controls"]["hypotheses"], "Original endpoint model changed")
    rounded = stationary.copy()
    combined = np.lib.format.open_memmap(dst/"combined.npy", mode="w+", dtype=np.float64,
                                         shape=(3, dim, dim))
    combined[0] = stationary
    combined[1:] = 0.0
    for index, (row, moment) in enumerate(zip(gram["bands"], bank["moments"], strict=True)):
        raw = args.source / moment["file"]
        fine = args.gram / f"band-{index:02}.npy"
        require(row["band"] == index and digest(raw) == row["stored_plane_sha256"]
                and digest(fine) == row["bundle_sha256"], "Gram input bytes changed")
        raw_plane = np.load(raw, mmap_mode="r", allow_pickle=False)
        fine_plane = np.load(fine, mmap_mode="r", allow_pickle=False)
        require(raw_plane.shape == (dim, dim) and raw_plane.dtype == np.float64
                and fine_plane.shape == (3, dim, dim) and fine_plane.dtype == np.float64,
                "Gram dimensions or dtype changed")
        rounded += weights[index] * raw_plane
        lib.tdcii_cov_dense_add(dim * dim, *combined, *fine_plane, float(weights[index]))
    combined.flush()
    rounded = (rounded + rounded.T) * .5
    dense = CORE["DenseGaussian"]
    initial = dense.factor(rounded)
    scale = initial.scale
    anchor = initial.lower if args.side == "A" else CORE["blocked_factor"](
        rounded, scale, block_size=160)[0]
    prior = archived["banks"][args.side]
    require(CORE["array_pin"](stationary) == archived["stationary_sha256"]
            and weights.tolist() == archived["represented_weights"]
            and np.all(weights >= 0)
            and CORE["array_pin"](anchor) == prior["factor_representation_sha256"]
            and CORE["array_pin"](scale) == prior["scale_sha256"],
            "Original factor, equilibration, weighting or stationary term did not match")
    arrays = {"rounded": rounded, "factor": anchor, "scale": scale, "axes": axes, "probes": probes,
              "masses": masses, "q": q, "weights": weights}
    for name, values in arrays.items():
        np.save(dst / f"{name}.npy", values, allow_pickle=False)
    receipt = {
        "schema": "tdcii-v193-step065a-repaired-whitening-chart-v1",
        "center": reg["center"], "bank": reg["bank"], "dimension": dim,
        "thresholds": THRESHOLDS,
        "protocol_sha256": reg["protocol_sha256"],
        "registration_sha256": digest(args.out/"registration.json"),
        "runner_sha256": reg["runner_sha256"],
        "original_chart_receipt_sha256": reg["input_file_sha256"]["old_chart"],
        "fine_gram_sha256": reg["input_file_sha256"]["fine_gram"],
        "fine_gram_bundle_sha256": reg["fine_gram_bundle_sha256"],
        "bank_manifest_sha256": reg["input_file_sha256"]["bank"],
        "stationary_sha256": archived["stationary_sha256"],
        "factor_representation_sha256": prior["factor_representation_sha256"],
        "scale_sha256": prior["scale_sha256"], "native": native,
        "array_sha256": {name: digest(dst/f"{name}.npy") for name in (*arrays, "combined")},
        "model_names": names, "theta": theta.tolist(), **RAYS["paused_flags"](before),
    }
    write(dst/"chart.json", receipt)
    return anchor, scale, rounded, combined, stationary


def block_inverse_certificate(inverse, anchor):
    hi, low, error = blocked.dot_enclosure(np.ascontiguousarray(inverse.T), anchor)
    n = len(anchor)
    safe_norms = RAYS["projected"].safe_norms
    up, frob = FACTOR["upper"], FACTOR["frob"]
    rows, mids, radii = [], [], []
    for start in range(0, n, 128):
        end = min(start + 128, n)
        j = np.arange(end - start)
        h, l, e = (a[start:end] for a in (hi, low, error))
        h[j,j+start], loss = CORE["two_sum"](h[j,j+start], -1.)
        e[j,j+start] = up(e[j,j+start] + np.abs(loss), 5)
        val, left = CORE["two_sum"](h, l)
        rad = up(e + np.abs(left) + 16 * CORE["TINY"], 8)
        rows.extend(safe_norms(up(np.abs(val) + rad, 6)))
        mids.append(float(frob(val)))
        radii.append(float(frob(rad)))
    rows = np.array(rows)
    bound = lambda values: float(up(np.linalg.norm(values) + 16*CORE["TINY"],
                                    2*len(values)+12))
    rho = bound(rows)
    require(0 <= rho < 1, "A blocked inverse proof did not pass")
    return rows, rho, bound(mids), bound(radii)


def make_factor(args, lib, native, before, reg, anchor, scale, rounded, combined):
    out = args.out / "factor"
    out.mkdir()
    start = perf_counter()
    known = FACTOR["known_answer"](lib)
    known["block_product"] = blocked.known_answer()
    require(known["passed"] and known["block_product"]["passed"], "Refined Cholesky known answer failed")
    n = len(scale)
    inverse = solve_triangular(anchor, np.eye(n), lower=True, check_finite=False)
    rows, rho, inverse_mid, inverse_radius = block_inverse_certificate(inverse, anchor)
    print(f"{reg['center']}/{reg['bank']} compensated inverse anchor ready", flush=True)
    np.save(out/"inverse.npy", inverse, allow_pickle=False)
    np.save(out/"inverse_residual_rows.npy", rows, allow_pickle=False)
    anchor_transpose = np.ascontiguousarray(anchor.T)
    product = blocked.dot_enclosure(anchor_transpose, anchor_transpose, symmetric=True)
    del anchor_transpose
    print(f"{reg['center']}/{reg['bank']} split anchor product ready", flush=True)
    zero = np.zeros_like(rounded, order="C")
    factors = {}
    for target, covariance in (("factor_only", (rounded,zero,zero)), ("combined", combined)):
        case = perf_counter()
        hi, lo, correction, stats = FACTOR["cholesky_reference"](
            covariance, scale, anchor, inverse, rows, rho, product, lib)
        target_out = out / target
        target_out.mkdir()
        for name, arr in (("factor-hi", hi), ("factor-lo", lo), ("correction", correction)):
            np.save(target_out/f"{name}.npy", arr, allow_pickle=False)
        factors[target] = {
            "outputs": {filename.name: digest(filename) for filename in sorted(target_out.glob("*.npy"))},
            "factor_refinement": stats, "wall_seconds": perf_counter()-case,
        }
        print(f"{reg['center']}/{reg['bank']} {target} ε ≤ "
              f"{stats['reference_left_relative_to_exact_factor_error_frobenius_upper']:.6g}", flush=True)
        del hi, lo, correction
    receipt = {
        "schema": "tdcii-v193-step065a-refined-cholesky-factor-receipt-v1",
        "center": reg["center"], "bank": reg["bank"], "dimension": n,
        "registration_sha256": digest(args.out/"registration.json"),
        "protocol_sha256": reg["protocol_sha256"], "runner_sha256": digest(Path(__file__)),
        "refiner_sha256": digest(FACTOR_CODE), "native": native, "known_answer": known,
        "chart_receipt_sha256": digest(args.out/"chart"/"chart.json"), "targets": factors,
        "original_inverse_defect_frobenius_upper": rho,
        "original_inverse_defect_midpoint_frobenius_upper": inverse_mid,
        "original_inverse_arithmetic_radius_frobenius_upper": inverse_radius,
        "original_inverse_outputs": {name:digest(out/name) for name in
                                     ("inverse.npy", "inverse_residual_rows.npy")},
        "original_total_relative_gate": TOTAL, "original_whitening_allocation": WHITE,
        **RAYS["paused_flags"](before), "wall_seconds": perf_counter()-start,
    }
    write(out/"receipt.json", receipt)
    return receipt


def make_dominance(args, lib, before, reg, covariance, factor):
    start = perf_counter()
    chart = read(args.out/"chart"/"chart.json")
    stationary_sha = CORE["array_pin"](covariance)
    require(stationary_sha == chart["stationary_sha256"], "Changed stationary reference")
    reuse = args.stationary_proof
    if reuse is None:
        stat = STATIONARY["check_positive"](lib, covariance)
    else:
        proof = read(reuse)
        stat = proof["stationary_positive_definite"]
        require(proof["protocol_sha256"] == reg["protocol_sha256"]
                and proof["center"] == reg["center"]
                and proof["stationary_sha256"] == stationary_sha
                and proof["registration_sha256"] == digest(reuse.parent / "registration.json"),
                "Shared positivity receipt did not bind the same decoded input")
    require(stat["positive_definite"] is True and stat["dimension"] == len(covariance)
            and stat["preconditioned_min_eigen_lower"] > 0, "Stationary positivity was not certified")
    eta = {name: row["factor_refinement"]["inverse_congruence_original_factor_residual_frobenius_upper"]
           for name, row in factor["targets"].items()}
    require(all(0 <= x < 1 for x in eta.values()), "Invalid original chart perturbation radius")
    ratio = float(CORE["upper"](CORE["upper"](1. + eta["combined"], 4)
                               / CORE["down"](1. - eta["factor_only"]), 8))
    write(args.out/"dominance.json", {
        "schema": "tdcii-v193-step065a-repaired-whitening-dominance-v1",
        "center": reg["center"], "bank": reg["bank"], "protocol_sha256": reg["protocol_sha256"],
        "runner_sha256": reg["runner_sha256"], "registration_sha256": digest(args.out/"registration.json"),
        "stationary_sha256": stationary_sha, "stationary_positive_definite": stat,
        "bank_manifest_sha256": reg["input_file_sha256"]["bank"],
        "shared_stationary_proof_sha256": digest(reuse) if reuse else None,
        "chart_receipt_sha256": digest(args.out/"chart"/"chart.json"),
        "factor_receipt_sha256": digest(args.out/"factor"/"receipt.json"),
        "certified_foreground_upper_ratio_rounded": ratio,
        "certified_foreground_upper_ratio_fine": 1.,
        "derivation": "The weighted half-Gram lies below fine covariance by stationary positivity. "
                      "The fine-to-rounded ordered bound follows in the same anchor factor chart.",
        "original_total_relative_gate": TOTAL, "original_whitening_allocation": WHITE,
        **RAYS["paused_flags"](before), "wall_seconds": perf_counter()-start,
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("freeze", "run"), required=True)
    cli.add_argument("--ordinal", type=int, required=True)
    cli.add_argument("--side", choices=("A","B"), required=True)
    cli.add_argument("--protocol", type=Path, default=PLAN)
    for name in ("source", "gram", "priority-gate", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--gram-verification", type=Path)
    cli.add_argument("--stationary-proof", type=Path)
    args = cli.parse_args()
    reg, before, prior, bank, gram = controls(args)
    path = args.out/"registration.json"
    if args.mode == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        write(path, reg)
        return
    require(read(path) == reg, "Chart registration changed after freeze")
    lib, native = RAYS["native_library"](args.out/"native.json")
    anchor, scale, rounded, combined, stationary = make_chart(
        args, lib, native, reg, before, prior, bank, gram)
    factor = make_factor(args, lib, native, before, reg, anchor, scale, rounded, combined)
    del anchor, scale, rounded, combined
    make_dominance(args, lib, before, reg, stationary, factor)


if __name__ == "__main__":
    main()
