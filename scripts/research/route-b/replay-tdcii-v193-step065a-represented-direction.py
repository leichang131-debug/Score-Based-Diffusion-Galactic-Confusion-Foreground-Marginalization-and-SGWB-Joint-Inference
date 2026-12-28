#!/usr/bin/env python3
"""Separate represented directional changes from factor transport through a PSD cone."""

import argparse
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

from tdcii_v193_step065a_direction_contract import (
    compile_native, difference_map, evaluate_direction, model_projection, outward,
)

HERE = Path(__file__).resolve().parent
MODES = ("factor_only", "combined")
PROTOCOL = Path("configs/research/route-b/v193-step065a/high-precision-direction-controls.json")


def pin_targets(args, core, paths):
    orig = core["read"](args.box / "endpoint-registration.json")
    direction = core["read"](args.box / "direction.json")
    require, digest = core["require"], core["digest"]
    registered_path = args.box / "endpoint-registration.json"
    require(direction["registration_sha256"] == digest(registered_path)
            and orig["protocol_sha256"] == digest(PROTOCOL)
            and orig["source_sha256"][args.core.name] == digest(args.core),
            "Changed coordinatewise receipt or source")
    box_registration, data = core["frozen_arguments"](paths)
    require(box_registration == orig, "Coordinatewise input lineage changed")
    checks = {
        "schema": "tdcii-v193-step065a-a012-represented-direction-freeze-v1",
        "implementation_sha256": digest(Path(__file__)),
        "box_registration_sha256": digest(registered_path),
        "box_direction_sha256": digest(args.box / "direction.json"),
        "protocol_sha256": digest(PROTOCOL), "stages": ["baseline", *MODES],
        "interval_rule": "Represented factors include only certified two-limb solve and contraction radii. "
                         "Consume fixed covariance PSD dominance in a separate proof after replay.",
        "targets_multiply_symmetric_source_gram_by": 2.,
        "thresholds": orig["thresholds"], **core["RAYS"]["paused_flags"](core["read"](PROTOCOL)),
    }
    return checks, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("freeze", "run"), required=True)
    for name in ("core", "chart", "factor", "factor-freeze", "solves", "solve-freeze",
                 "source", "box", "out", "native", "contract"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    core = runpy.run_path(str(args.core))
    require, read, write, digest = (core[key] for key in ("require", "read", "write", "digest"))
    paths = argparse.Namespace(**vars(args))
    paths.out = args.box
    checks, data = pin_targets(args, core, paths)
    registration = args.out / "represented-registration.json"
    if args.mode == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        write(registration, checks)
        return

    start = perf_counter()
    require(read(registration) == checks, "Represented replay input changed after freeze")
    lib, native = compile_native(args.out / ("weighted.dylib" if sys.platform == "darwin" else "weighted.so"),
                                 args.native)
    chart = data["chart"]
    names = ("scale", "weights", "axes", "probes", "masses", "q")
    scales, weights, axes, probes, masses, q = (core["chart_array"](args, chart, name) for name in names)
    tuples = ("projected-hi", "projected-lo", "projected-radius")
    baseline = core["solve_arrays"](args, "original", data["original_solve"], tuples)
    increments = {
        mode: difference_map(core["solve_arrays"](args, mode, data[f"{mode}_solve"], tuples), baseline)
        for mode in MODES
    }
    numerics = evaluate_direction(lib, args.source, data["source"], scales, weights, axes, probes,
                                  masses, q[:, 1], baseline, increments, chart["model_names"])
    for endpoint in numerics["stages"]["baseline"]["endpoints"].values():
        endpoint.pop("passes_whitening_budget")
    mean, arithmetic, radius = model_projection(lib, axes, probes, masses)
    norm = core["RAYS"]["projected"].safe_norms(probes)
    write(args.out / "represented-direction.json", {
        "schema": "tdcii-v193-step065a-a012-represented-direction-receipt-v1",
        "registration_sha256": digest(registration), "native": native,
        "model_weight_upper": dict(zip(chart["model_names"],
                                       outward(mean + arithmetic + radius).tolist(), strict=True)),
        "probe_norm_upper": norm.tolist(), **numerics,
        "total_wall_seconds": perf_counter() - start,
        **core["RAYS"]["paused_flags"](read(PROTOCOL)),
    })


if __name__ == "__main__":
    main()

