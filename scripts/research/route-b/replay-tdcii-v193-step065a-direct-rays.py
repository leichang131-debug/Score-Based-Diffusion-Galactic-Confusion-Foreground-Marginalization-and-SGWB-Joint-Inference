#!/usr/bin/env python3
"""Restart the four frozen Cholesky ray controls with durable per-side receipts."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

import tdcii_v193_step065a_projected_rays as projected

SCRIPT = Path("scripts/research/route-b")
DIRECT = SCRIPT / "audit-tdcii-v193-step065a-endpoint-cholesky.py"
CORE = runpy.run_path(str(DIRECT))
BUDGET, DIM, PLAN, FAMILIES, OLD, PART, REF, digest, read, write, require = (
    CORE[name] for name in ("BUDGET", "DIM", "PLAN", "FAMILIES", "OLD", "PART", "REF",
                            "digest", "read", "write", "require"))
AIMS = ("factor_only", "combined")
ARCHIVE = Path("results/research/route-b/v193-step065a-spatial-whitening-recheck")


def coordinate_module():
    import tdcii_v193_step065a_coordinate_rays as coordinate
    return coordinate


def native_library(output):
    native = SCRIPT / "tdcii_cov_eft.c"
    neighbor = output.with_suffix(".dylib")
    require(not neighbor.exists(), "Do not overwrite a compiled library receipt")
    return PART["native_engine"](native, neighbor)


def closure(lib, Inputs, stationary, weights, label):
    """Reassemble the same conditional covariance and its signed whitening action."""
    source, gram, manifest, receipt = Inputs
    rounded, high = stationary.copy(), stationary.copy()
    low, radius = np.zeros_like(high), np.zeros_like(high)
    for b, row in enumerate(receipt["bands"]):
        plane = source / manifest["moments"][b]["file"]
        bundle = gram / f"band-{b:02}.npy"
        require(digest(plane) == row["stored_plane_sha256"] == manifest["moments"][b]["sha256"]
                and digest(bundle) == row["bundle_sha256"], "Compensated plane bytes changed")
        rounded += weights[b] * np.load(plane, mmap_mode="r")
        lib.tdcii_cov_dense_add(DIM * DIM, high, low, radius,
                                *np.load(bundle, mmap_mode="r"), float(weights[b]))
    rounded = (rounded + rounded.T) * .5
    dense = CORE["DenseGaussian"]
    native = dense.factor(rounded)
    factor = native if label == "A" else dense(CORE["blocked_factor"](
        rounded, native.scale, block_size=160)[0], native.scale)
    factor_parts = CORE["factor_product"](factor.lower)
    inv = solve_triangular(factor.lower, np.eye(DIM), lower=True, check_finite=False)
    inv_rows, inv_radius = CORE["inverse_residual"](factor.lower, inv)
    maps, metrics = {}, {}
    empty = np.zeros_like(rounded)
    for target, parts in (("factor_only", (rounded, empty, empty)), ("combined", (high, low, radius))):
        residual, error = OLD["compensated_residual"](lib, parts, factor, *factor_parts)
        signed, rad = CORE["symmetrize"](residual, error)
        del residual, error
        g, g_rad, stats = CORE["congruence"](inv, inv_rows, inv_radius, signed, rad)
        del signed, rad
        u, ur, norms = CORE["make_operator"](inv, g, g_rad, stats["certified_congruence_frobenius"])
        del g, g_rad
        maps[target] = (u, ur)
        metrics[target] = {**stats, **norms}
    pin = {
        "bank_manifest_sha256": receipt["bank_manifest_sha256"],
        "gram_receipt_sha256": digest(gram / "receipt.json"),
        "factor_representation_sha256": CORE["array_pin"](factor.lower),
        "scale_sha256": CORE["array_pin"](factor.scale),
        "represented_inverse_residual_frobenius": float(inv_radius),
        "matrix_enclosures": metrics,
    }
    return factor.scale, inv, inv_radius, inv_rows, maps, metrics, pin


def known_answers(lib, mode):
    result = {"original": CORE["known_answer"](lib), "projected": projected.known_answer(lib)}
    if mode == "complete":
        result["coordinate"] = coordinate_module().known_answer(CORE, lib)
    require(all(answer["passed"] for answer in result.values()), "An independent known answer failed")
    return result


def module_hashes(mode):
    values = {"projected": digest(Path(projected.__file__))}
    if mode == "complete":
        values["coordinate"] = digest(Path(coordinate_module().__file__))
    return values


def paused_flags(plan):
    return {
        "original_sha256_gate_passed": False, "formal_52_started": False,
        "new_observation_draws": 0, "held_out_physical_confirmation_opened": False,
        "sealed_streams": plan["sealed_streams"], "legacy_sampling": plan["legacy_sampling"],
    }


def check_reference(archived, stationary, weights, side, pin):
    same = all(pin[key] == archived["banks"][side][key] for key in (
        "factor_representation_sha256", "scale_sha256", "bank_manifest_sha256",
        "represented_inverse_residual_frobenius"))
    require(same and archived["stationary_sha256"] == CORE["array_pin"](stationary)
            and archived["represented_weights"] == weights.tolist(),
            "Whitening factor or parameter point differs from archived moment bound")


def restore_absolute(cover, targeted, names):
    for target in AIMS:
        require(set(cover[target]["endpoints"]) == set(targeted[target]["endpoints"]) == set(names),
                "Model roster changed")
        for name in names:
            cover[target]["endpoints"][name].update(targeted[target]["endpoints"][name])
            require(set(cover[target]["endpoints"][name]) == set(FAMILIES),
                    "Incomplete fourth-order endpoint roster")
        require(targeted[target]["coefficient_batch_count"] == 720
                and targeted[target]["source_count"] == 218547
                and targeted[target]["phase_rays_each_source"] == 4,
                "Coordinate path skipped a source or a phase")


def run(args, lib, compiled):
    start = perf_counter()
    mode = args.mode
    registration = read(args.registration)
    plan = read(PLAN)
    require(registration["mode"] == mode and registration["pair"] == "spatial-replacement"
            and registration["runner_sha256"] == digest(Path(__file__))
            and registration["modules"] == module_hashes(mode)
            and registration["direct_source_sha256"] == digest(DIRECT)
            and registration["native_sha256"] == compiled["c_source_sha256"]
            and registration["protocol_sha256"] == digest(PLAN)
            and registration["known_answer_sha256"] == digest(args.known_answer_receipt)
            and registration["original_total_relative_gate"] == 1e-10
            and registration["original_whitening_allocation"] == BUDGET
            and not plan["new_observation_draws"] and not plan["held_out_physical_confirmation_opened"]
            and plan["validation"]["absolute_forward_budget"]["covariance_and_whitening_at_endpoint"] == BUDGET,
            "Registration, input or original thresholds changed")
    for path, pin in plan["pinned_files"].items():
        require(digest(Path(path)) == pin, "Changed frozen input " + path)
    center = f"a-{args.ordinal:03d}"
    require(center in plan["centers"] and (mode == "complete" or (center == "a-012" and args.side == "A")),
            "Outside four frozen controls or the priority endpoint")
    known = known_answers(lib, mode)
    require(known == read(args.known_answer_receipt)["known_answer"], "Known answer changed")
    inputs = CORE["archived_inputs"](args, registration, plan)
    history, _, _ = REF["history"](args.ordinal)
    theta = np.asarray(history["center"]["theta"])
    model = CORE["build_model"](theta, history)
    stationary, weights = OLD["centered_stationary"](theta, inputs["A"][2])
    prev_path = ARCHIVE / f"endpoint-moments-chol-{center}.json"
    require(digest(prev_path) == registration["previous_moment_receipt_sha256"][center],
            "Changed moment reference")
    previous = read(prev_path)
    banks = {}
    flags = paused_flags(plan)
    for side in ("AB" if args.side is None else args.side):
        t0 = perf_counter()
        source, _, manifest, _ = inputs[side]
        print(center, side, "compensated closure started", flush=True)
        *action, pin = closure(lib, inputs[side], stationary, weights, side)
        check_reference(previous, stationary, weights, side, pin)
        print(center, side, "frozen factor matched exactly", flush=True)
        families = ("direction",) if mode == "priority" else ("full", "direction")
        endpoints = projected.projected_source_endpoints(
            source, manifest, *model, action[0], weights, *action[1:], families=families)
        if mode == "complete":
            targeted = coordinate_module().coordinate_source_endpoints(
                CORE, source, manifest, *model, action[0], weights, *action[1:])
            restore_absolute(endpoints, targeted, model[0])
            for target in AIMS:
                endpoints[target]["maximum_per_source_whitening_coordinate_absolute_upper"] = targeted[target][
                    "maximum_per_source_whitening_coordinate_absolute_upper"]
        pin["local_endpoint_enclosures"] = endpoints
        pin["wall_seconds"] = perf_counter()-t0
        del action
        banks[side] = pin
    return {
        "schema": "tdcii-v193-step065a-local-construction-whitening-v1",
        "mode": mode, "center": center, "protocol_sha256": digest(PLAN),
        "runner_sha256": digest(Path(__file__)), "modules": module_hashes(mode),
        "direct_source_sha256": digest(DIRECT), "registration_sha256": digest(args.registration),
        "previous_moment_receipt_sha256": digest(prev_path), "native": compiled, "known_answer": known,
        "pair": registration["pair"], "banks": banks, "stationary_sha256": CORE["array_pin"](stationary),
        "represented_weights": weights.tolist(), "sources_each": 218547, "coefficient_batches_each": 720,
        "phase_rays_each_source": 4, "endpoint_hypotheses": 6,
        "endpoint_families": list(FAMILIES) if mode == "complete" else ["direction"],
        "conditional_covariance_should_be_positive": True,
        "full_absolute_forward_budget_certified": False, "eligible_to_start_52": False,
        "scope": "All physical coefficients and phase rays conditional on the exact decoded inputs. The enclosure covers the Cholesky change for each target. Historical reference equivalence, source rendering, physical stationary covariance and final arithmetic are separate.",
        "original_whitening_allocation": BUDGET, "original_total_relative_gate": 1e-10,
        **flags, "wall_seconds": perf_counter()-start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "reference", "gram-a", "gram-b", "registration", "known-answer-receipt"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--ordinal", type=int)
    parser.add_argument("--mode", choices=("priority", "complete"), default="complete")
    parser.add_argument("--side", choices=("A", "B"))
    parser.add_argument("--known-answer", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Do not overwrite an immutable receipt")
    lib, compiled = native_library(args.out)
    result = ({"known_answer": known_answers(lib, args.mode), "native": compiled,
               "runner_sha256": digest(Path(__file__)), "modules": module_hashes(args.mode)}
              if args.known_answer else run(args, lib, compiled))
    write(args.out, result)


if __name__ == "__main__":
    main()
