#!/usr/bin/env python3
"""Freeze and independently replay the six a-012/A directional endpoints."""

import argparse
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

from tdcii_v193_step065a_direction_contract import (
    compile_native, difference_map, evaluate_direction, known_answer, outward,
)
import tdcii_v193_step065a_direction_contract as contract_module

SCRIPTS = Path("scripts/research/route-b")
PLAN = Path("configs/research/route-b/v193-step065a/high-precision-direction-controls.json")
RAYS = runpy.run_path(str(SCRIPTS / "replay-tdcii-v193-step065a-direct-rays.py"))
CORE = RAYS["CORE"]
digest, read, require, write, array_pin = (CORE[name] for name in
                                          ("digest", "read", "require", "write", "array_pin"))
TARGETS = ("factor_only", "combined")
MODES = ("original", *TARGETS)
TOTAL, WHITE = 1e-10, 2e-11


def frozen_arguments(args):
    plan = read(PLAN)
    require(plan["thresholds"] == {"total_relative": TOTAL, "whitening_relative": WHITE}
            and (plan["center"], plan["bank"]) == ("a-012", "A")
            and tuple(plan["targets"]) == TARGETS
            and all(digest(Path(path)) == sha for path, sha in plan["pinned_files"].items()),
            "Frozen protocol or predecessor changed")
    records = {"chart": args.chart / "chart.json", "factor": args.factor / "receipt.json",
               "factor_freeze": args.factor_freeze, "source": args.source / "source-bank.json",
               "known_answer": args.out / "known-answer.json"}
    for mode in MODES:
        records[f"{mode}_solve"] = args.solves / f"solve-{mode}" / "receipt.json"
        records[f"{mode}_freeze"] = args.solve_freeze / f"{mode}-registration.json"
    pins = {name: digest(path) for name, path in records.items()}
    data = {name: read(path) for name, path in records.items()}
    chart, factor = data["chart"], data["factor"]
    require(chart["protocol_sha256"] == factor["protocol_sha256"] == digest(PLAN)
            and chart["bank_manifest_sha256"] == pins["source"]
            and factor["chart_receipt_sha256"] == pins["chart"]
            and factor["registration_sha256"] == pins["factor_freeze"]
            and data["known_answer"]["passed"]
            and factor["known_answer"]["passed"]
            and chart["original_total_relative_gate"] == TOTAL
            and chart["original_whitening_allocation"] == WHITE,
            "Chart, source bank or factor lineage changed")
    for mode in MODES:
        solve = data[f"{mode}_solve"]
        freeze = data[f"{mode}_freeze"]
        require(solve["registration_sha256"] == pins[f"{mode}_freeze"]
                and freeze["chart_receipt_sha256"] == pins["chart"]
                and solve["input_sha256"] == freeze["input_sha256"]
                and solve["input_sha256"]["probes"] == chart["array_sha256"]["probes"]
                and solve["known_answer"]["passed"]
                and (solve["audit"]["dimension"], solve["audit"]["directions"]) == (4740, 24),
                f"Invalid {mode} solve lineage")
        if mode == "original":
            require(solve["input_sha256"]["factor_hi"] == chart["array_sha256"]["factor"]
                    and "factor_lo" not in solve["input_sha256"], "Changed original factor")
        else:
            source = factor["targets"][mode]["outputs"]
            require(freeze["factor_receipt_sha256"] == pins["factor"]
                    and solve["input_sha256"]["factor_hi"] == source["factor-hi.npy"]
                    and solve["input_sha256"]["factor_lo"] == source["factor-lo.npy"]
                    and solve["input_sha256"]["inverse"] == factor["original_inverse_outputs"]["inverse.npy"],
                    f"Changed reference for {mode}")
    require(Path(args.contract).resolve() == Path(contract_module.__file__).resolve(),
            "Loaded contraction source differs from registered source")
    implementation = (Path(__file__), Path(args.native), Path(args.contract))
    registration = {
        "schema": "tdcii-v193-step065a-a012-direction-endpoints-freeze-v1", "protocol_sha256": digest(PLAN),
        "center": "a-012", "bank": "A", "input_receipt_sha256": pins,
        "source_sha256": {path.name: digest(path) for path in implementation},
        "stages": ["baseline", "factor_only", "combined", "triangular_solve"],
        "endpoint_names": chart["model_names"], "q_lower_file_sha256": chart["array_sha256"]["q"],
        "reference_transport": "If F_exact=F_ref(I+E), use inverse column norms and probe norms "
                               "with ||E||/(1-||E||)/(1-||B F_ref-I||), and retain solve radii.",
        "thresholds": plan["thresholds"], **RAYS["paused_flags"](plan),
    }
    return registration, data


def chart_array(args, chart, name):
    p = args.chart / f"{name}.npy"
    require(digest(p) == chart["array_sha256"][name], f"Changed {name} chart array")
    return np.load(p, allow_pickle=False)


def solve_arrays(args, mode, receipt, names):
    arrays = tuple(np.load(args.solves / f"solve-{mode}" / f"{name}.npy", allow_pickle=False)
                   for name in names)
    require(all(array_pin(a) == receipt["output_array_sha256"][name]
                and a.shape == (4740, 24) and np.isfinite(a).all()
                for name, a in zip(names, arrays, strict=True)), f"Changed {mode} solve payload")
    return arrays


def add_factor_uncertainty(parts, factor_bound, inverse_column_norms, probe_norms):
    eps = factor_bound["reference_left_relative_to_exact_factor_error_frobenius_upper"]
    rho = factor_bound["reference_inverse_preconditioner_residual_frobenius_upper"]
    require(0 <= eps < 1 and 0 <= rho < 1, "Reference-factor transport is not contractive")
    one_minus_eps = np.nextafter(1. - eps, 0.)
    one_minus_rho = np.nextafter(1. - rho, 0.)
    multiplier = outward(eps / one_minus_eps / one_minus_rho)
    extra = outward(outward(inverse_column_norms[:, None] * probe_norms[None, :]) * multiplier
                      + 8 * CORE["TINY"])
    return (*parts[:2], outward(parts[2] + extra)), {
        "factor_relative_error_frobenius_upper": eps,
        "inverse_left_defect_frobenius_upper": rho,
        "max_projected_coefficient_radius_from_factor_reference": float(np.max(extra)),
        "max_projected_coefficient_radius_from_triangular_solve": float(np.max(parts[2])),
    }


def run(args, registration, data, lib):
    started = perf_counter()
    chart, factor = data["chart"], data["factor"]
    names = ("scale", "weights", "axes", "probes", "masses", "q")
    scales, weights, axes, probes, masses, q = (chart_array(args, chart, name) for name in names)
    inverse_path = args.factor / "inverse.npy"
    require(digest(inverse_path) == factor["original_inverse_outputs"]["inverse.npy"],
            "Changed anchored inverse")
    inverse = np.load(inverse_path, allow_pickle=False, mmap_mode="r")
    require(inverse.shape == (4740, 4740) and np.isfinite(inverse).all(), "Invalid anchored inverse")
    norm = RAYS["projected"].safe_norms
    inv_norm = np.concatenate([norm(inverse[:, j:j+96].T) for j in range(0, 4740, 96)])
    probe_norm = norm(probes)
    projected = ("projected-hi", "projected-lo", "projected-radius")
    original = data["original_solve"]
    baseline = solve_arrays(args, "original", original, projected)
    increments = {}
    transport = {}
    for mode in TARGETS:
        parts = solve_arrays(args, mode, data[f"{mode}_solve"], projected)
        interval, transport[mode] = add_factor_uncertainty(
            parts, factor["targets"][mode]["factor_refinement"], inv_norm, probe_norm)
        increments[mode] = difference_map(interval, baseline)
    increments["triangular_solve"] = solve_arrays(
        args, "original", original, ("binary64-delta-hi", "binary64-delta-lo", "binary64-delta-radius"))
    result = evaluate_direction(lib, args.source, data["source"], scales, weights, axes, probes,
                                masses, q[:, 1], baseline, increments, chart["model_names"])
    require((result["source_count"], result["coefficient_batches"], result["phase_rays_each_source"],
             result["directional_endpoint_count"], result["independent_probe_count"])
            == (218547, 720, 4, 6, 24), "Directional denominator changed")
    # The baseline itself is a functional value. Only its arithmetic radius is an error.
    for endpoint in result["stages"]["baseline"]["endpoints"].values():
        endpoint.pop("passes_whitening_budget")
    write(args.out / "direction.json", {
        "schema": "tdcii-v193-step065a-a012-signed-direction-endpoints-v1",
        "registration_sha256": digest(args.out / "endpoint-registration.json"),
        "transport": transport, "thresholds": registration["thresholds"], **RAYS["paused_flags"](read(PLAN)),
        **result, "total_wall_seconds": perf_counter() - started,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("freeze", "run"), required=True)
    for name in ("chart", "factor", "factor-freeze", "solves", "solve-freeze", "source",
                 "out", "native", "contract"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    if args.mode == "freeze":
        require(not (args.out / "endpoint-registration.json").exists(), "Registration already exists")
        args.out.mkdir(parents=True, exist_ok=True)
        lib, binary = compile_native(args.out / "directions.dylib", args.native)
        write(args.out / "known-answer.json", {**known_answer(lib), "native": binary})
        registration, _ = frozen_arguments(args)
        write(args.out / "endpoint-registration.json", registration)
        print("Frozen independent directional computation", flush=True)
    else:
        registration, data = frozen_arguments(args)
        require(registration == read(args.out / "endpoint-registration.json"),
                "Inputs or implementation changed after freeze")
        require(not (args.out / "direction.json").exists(), "Physical result already exists")
        lib, _ = compile_native(args.out / "direction-run.dylib", args.native)
        run(args, registration, data, lib)


if __name__ == "__main__":
    main()

