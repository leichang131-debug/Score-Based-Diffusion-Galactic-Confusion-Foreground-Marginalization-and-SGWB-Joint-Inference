#!/usr/bin/env python3
"""Run the repaired two-limb whitening against the frozen directional endpoints."""

from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import file_digest
import json
import math
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

import tdcii_fine_direction_solve as solve
import tdcii_v193_step065a_direction_contract as contract

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/repaired-whitening.json")
ROOT = Path("results/research/route-b")
PREVIOUS = ROOT / "v193-step065a-high-precision-direction"
SPATIAL = ROOT / "v193-step065a-spatial-whitening-recheck"
FINE = ROOT / "v193-step065a-legacy-fine-gram"
TRANSFER = runpy.run_path(str(SCRIPTS / "verify-tdcii-v193-step065a-weighted-direction.py"))
CONTROLS = ("a-010", "a-012", "a-013", "a-040")
TARGETS = ("factor_only", "combined")
FLAGS = TRANSFER["FLAGS"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def input_paths(args):
    return {
        "chart": args.chart / "chart.json",
        "factor": args.factor / "receipt.json",
        "dominance": args.dominance,
        "bank": args.source / "source-bank.json",
        "gram": args.gram / "receipt.json",
    }


def validated_priority(path, plan_sha):
    p = read(path)
    require(p["schema"] == "tdcii-v193-step065a-repaired-whitening-receipt-v1"
            and p["mode"] == "priority" and p["center"] == "a-012" and p["bank"] == "A"
            and p["protocol_sha256"] == plan_sha and p["priority_passed"] is True
            and p["thresholds"]["whitening_relative"] == 2e-11
            and p["thresholds"]["total_relative"] == 1e-10
            and all(p[key] == val for key, val in FLAGS.items()), "Priority gate not qualified")
    return digest(path)


def frozen_inputs(args):
    plan = read(PLAN)
    require(plan["schema"] == "tdcii-v193-step065a-repaired-whitening-v1"
            and all(digest(p) == sha for p, sha in plan["pinned_files"].items())
            and all(plan[key] == val for key, val in FLAGS.items())
            and plan["thresholds"] == {"total_relative": 1e-10, "whitening_relative": 2e-11,
                                      "source_relative_allocation": 4e-11,
                                      "arithmetic_relative_allocation": 4e-11},
            "Repaired whitening protocol changed")
    require(args.center in CONTROLS and args.bank in ("A", "B")
            and (args.scope != "priority" or (args.center, args.bank) == ("a-012", "A")),
            "Input is outside the frozen deterministic center set")
    paths = input_paths(args)
    pins = {key: digest(path) for key, path in paths.items()}
    objects = {key: read(path) for key, path in paths.items()}
    chart, factor, dominance, gram = (objects[k] for k in ("chart", "factor", "dominance", "gram"))
    previous = read(SPATIAL / f"endpoint-moments-chol-{args.center}.json")
    require((chart["center"], chart["bank"]) == (args.center, args.bank)
            and (factor["center"], factor["bank"]) == (args.center, args.bank)
            and (dominance["center"], dominance["bank"]) == (args.center, args.bank)
            and factor["chart_receipt_sha256"] == pins["chart"]
            and dominance["chart_receipt_sha256"] == pins["chart"]
            and dominance["factor_receipt_sha256"] == pins["factor"]
            and chart["bank_manifest_sha256"] == dominance["bank_manifest_sha256"]
            == gram["bank_manifest_sha256"] == pins["bank"] == plan["bank_manifest_sha256"][args.bank]
            and chart["stationary_sha256"] == previous["stationary_sha256"]
            and (chart["factor_representation_sha256"], chart["scale_sha256"])
            == tuple(previous["banks"][args.bank][name] for name in
                     ("factor_representation_sha256", "scale_sha256"))
            and chart["model_names"] == plan["controls"]["hypotheses"]
            and chart["fine_gram_sha256"] == pins["gram"]
            and len(gram["bands"]) == 7
            and chart["fine_gram_bundle_sha256"] == [b["bundle_sha256"] for b in gram["bands"]]
            and all(digest(args.gram / f"band-{i:02d}.npy") == band["bundle_sha256"]
                    for i, band in enumerate(gram["bands"])),
            "Chart, covariance, repaired factor or frozen source lineage changed")
    if args.scope == "priority":
        require(chart["fine_gram_bundle_sha256"] == plan["priority_gram_bundle_sha256"]
                and pins["chart"] == plan["pinned_files"][str(PREVIOUS / "chart.json")]
                and pins["factor"] == plan["pinned_files"][str(PREVIOUS / "factor.json")]
                and pins["dominance"] == plan["pinned_files"][str(PREVIOUS / "foreground-dominance.json")],
                "Priority historical pin changed")
    if args.scope == "control":
        require(args.priority_gate is not None, "A passed priority gate is required")
    priority = validated_priority(args.priority_gate, digest(PLAN)) if args.scope == "control" else None
    implementation = (Path(__file__), Path(solve.__file__), Path(contract.__file__),
                      Path(solve.NATIVE), Path(args.contract_native))
    return {
        "schema": "tdcii-v193-step065a-repaired-directions-freeze-v1", "protocol_sha256": digest(PLAN),
        "mode": args.scope, "center": args.center, "bank": args.bank,
        "thresholds": plan["thresholds"], "input_sha256": pins,
        "implementation_sha256": {p.name: digest(p) for p in implementation},
        "priority_receipt_sha256": priority, **FLAGS,
    }, objects


def verified_array(path, pin):
    require(digest(path) == pin, f"Changed input {path.name}")
    return np.load(path, allow_pickle=False, mmap_mode="r")


def geometry_error(u, probe_norms, eps, ratio, model_upper):
    """Reduce the repaired-minus-exact gap outward with exact scalar arithmetic."""
    frac = TRANSFER["frac"]
    sqrt_upper = TRANSFER["sqrt_upper"]
    quartic_upper = [
        frac(m) + frac(e) + frac(r) for m, e, r in zip(
            u["midpoint"], u["arithmetic_radius"], u["input_map_radius"], strict=True)
    ]
    contributions = []
    for Q, norm in zip(quartic_upper, probe_norms, strict=True):
        h = sqrt_upper(sqrt_upper(Fraction(8, 3) * Q))
        d = sqrt_upper(2*frac(ratio)) * frac(eps) * frac(float(norm))
        contributions.append(Fraction(3, 8) * d * (4*h**3 + d*(6*h*h + d*(4*h+d))))
    return 2 * sum(frac(float(m)) * g for m, g in zip(model_upper, contributions, strict=True))


def run(args, frozen, objects):
    start = perf_counter()
    chart, factor, dominance = (objects[key] for key in ("chart", "factor", "dominance"))
    load = lambda name: verified_array(args.chart / f"{name}.npy", chart["array_sha256"][name])
    scales, weights, axes, probes, masses, q = (load(name) for name in
                                                ("scale", "weights", "axes", "probes", "masses", "q"))
    require((len(scales), len(probes), len(q)) == (4740, 24, 6) and q.shape == (6, 4)
            and np.isfinite(q).all() and np.all(q > 0), "Frozen model dimensions changed")
    inv = verified_array(args.factor / "inverse.npy", factor["original_inverse_outputs"]["inverse.npy"])
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_solve, compile_solve = solve.native_compile(solve.NATIVE, args.out / ("solve" + suffix))
    lib_cont, compile_contract = contract.compile_native(args.out / ("contract" + suffix), args.contract_native)
    answers = {"triangular": solve.known_answer(lib_solve), "projection": contract.known_answer(lib_cont)}
    require(all(a["passed"] for a in answers.values()), "Independent known answers failed")
    model_upper = contract.outward(sum(contract.model_projection(lib_cont, axes, probes, masses)))
    probe_norms = solve.stable_norm(probes)
    frac, rounded = (TRANSFER[k] for k in ("frac", "rounded"))
    result = {}
    for target in TARGETS:
        t0 = perf_counter()
        proof = factor["targets"][target]
        hi, lo = (verified_array(args.factor / target / f"factor-{limb}.npy",
                                 proof["outputs"][f"factor-{limb}.npy"]) for limb in ("hi", "lo"))
        stats = proof["factor_refinement"]
        eps = stats["reference_left_relative_to_exact_factor_error_frobenius_upper"]
        rho = stats["reference_inverse_preconditioner_residual_frobenius_upper"]
        kappa = dominance["certified_foreground_upper_ratio_" + (
            "rounded" if target == "factor_only" else "fine")]
        require(0 <= eps < 1 and 0 <= rho < 1 and math.isfinite(kappa) and 1 <= kappa,
                "Cholesky reference or foreground dominance was not certified")
        maps, solve_info = solve.compute(lib_solve, hi, lo, probes, inv, rho)
        repaired = tuple(maps[k] for k in ("projected-hi", "projected-lo", "projected-radius"))
        zero = tuple(np.zeros_like(p) for p in repaired)
        checked = contract.evaluate_direction(lib_cont, args.source, objects["bank"],
            scales, weights, axes, probes, masses, q[:, 1], repaired, {"identity_control": zero},
            chart["model_names"])
        require((checked["source_count"], checked["coefficient_batches"], checked["phase_rays_each_source"],
                 checked["independent_probe_count"], checked["directional_endpoint_count"])
                == (218547, 720, 4, 24, 6), "Wrong source, probe or endpoint denominator")
        point = checked["stages"]["baseline"]
        rows = {}
        for j, name in enumerate(chart["model_names"]):
            b = point["endpoints"][name]
            qj = frac(b["q_lower"])
            raw_factor = geometry_error(point["per_projection"], probe_norms, eps, kappa,
                                        model_upper[j])
            arithmetic = frac(b["arithmetic_radius"])
            solve_error = frac(b["input_map_radius"])
            white = (raw_factor + solve_error) / qj
            numerical = white + arithmetic / qj
            rows[name] = {
                "q_lower": float(qj), "repaired_minus2cross_midpoint": b["signed_center"],
                "factor_reference_upper_over_q": rounded(raw_factor/qj, True),
                "two_limb_solve_upper_over_q": rounded(solve_error/qj, True),
                "arithmetic_upper_over_q": rounded(arithmetic/qj, True),
                "whitening_upper_over_q": rounded(white, True),
                "conditional_numerical_upper_over_q": rounded(numerical, True),
                "whitening_pass": white <= frac(frozen["thresholds"]["whitening_relative"]),
                "arithmetic_pass": arithmetic/qj <= frac(frozen["thresholds"]["arithmetic_relative_allocation"]),
                "conditional_numerical_total_pass": numerical <= frac(frozen["thresholds"]["total_relative"]),
                "zero_increment_verified": all(abs(e["signed_center"]) <=
                    e["arithmetic_radius"] + e["input_map_radius"]
                    for e in checked["stages"]["identity_control"]["endpoints"].values()),
            }
        result[target] = {"factor_relative": eps, "inverse_left_defect": rho,
                          "foreground_ratio": kappa, "solve": solve_info,
                          "direction": rows, "per_projection": point["per_projection"],
                          "model_projection_upper": model_upper.tolist(),
                          "wall_seconds": perf_counter() - t0}
    passes = all(row["whitening_pass"] and row["arithmetic_pass"]
                 and row["conditional_numerical_total_pass"] and row["zero_increment_verified"]
                 for target in result.values() for row in target["direction"].values())
    receipt = {
        "schema": "tdcii-v193-step065a-repaired-whitening-receipt-v1",
        "registration_sha256": digest(args.out / "registration.json"), **{
            k: frozen[k] for k in ("protocol_sha256", "mode", "center", "bank", "thresholds")},
        "priority_passed": passes if args.scope == "priority" else None,
        "all_directional_numerical_passed": passes, "targets": result,
        "source_count": 218547, "coefficient_batches": 720, "phase_rays": 4, "probes": 24,
        "known_answers": answers, "native": {"solver": compile_solve, "contraction": compile_contract},
        "wall_seconds": perf_counter() - start, **FLAGS,
    }
    write(args.out / "receipt.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("freeze", "run"), required=True)
    p.add_argument("--scope", choices=("priority", "control"), required=True)
    p.add_argument("--center", choices=CONTROLS, required=True)
    p.add_argument("--bank", choices=("A", "B"), required=True)
    for name in ("chart", "factor", "source", "gram", "dominance", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--priority-gate", type=Path)
    p.add_argument("--contract-native", type=Path, default=Path(contract.__file__).with_name(
        "tdcii_direction_eft.c"))
    args = p.parse_args()
    registration, objects = frozen_inputs(args)
    if args.mode == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / "registration.json", registration)
    else:
        require(read(args.out / "registration.json") == registration
                and not (args.out / "receipt.json").exists(), "Repaired run is not frozen or already exists")
        run(args, registration, objects)


if __name__ == "__main__":
    main()
