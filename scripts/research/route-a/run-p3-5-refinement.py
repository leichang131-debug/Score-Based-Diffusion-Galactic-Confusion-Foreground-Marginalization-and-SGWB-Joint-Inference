#!/usr/bin/env python3
"""Repeat a flagged P3.5 fit with a larger live set and mixed proposals."""

import argparse
import importlib
from pathlib import Path

from pilot_inputs import digest, read_json, require


FIT = importlib.import_module("run-p3-5-diagnostic-fits")
CONFIG = FIT.CONFIG.with_name("p3.5-diagnostic-refinement.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    config, matrix, refinements = map(read_json, (FIT.CONFIG, FIT.MATRIX, CONFIG))
    require(args.fit in refinements["cases"], "Unknown refinement fit")
    require(args.seed in (matrix["sampling"]["diagnostic_seed"], matrix["sampling"]["repeat_seed"]),
            "Unregistered seed")
    handoff, likelihoods = FIT.preflight(config, matrix)
    config["sampler"] = refinements["sampler"]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    label = f"{args.fit}-{args.seed}"
    print(f"Refining {label} with config SHA-256 {digest(CONFIG)}", flush=True)
    FIT.run_fit(out, label, args.seed, handoff, likelihoods[args.fit], config)


if __name__ == "__main__":
    main()
