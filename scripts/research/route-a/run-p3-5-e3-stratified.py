#!/usr/bin/env python3
"""Fit a conditional E3 prior region and recover the full prior by evidence weighting."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from pilot_inputs import digest, read_json, require


FIT = importlib.import_module("run-p3-5-diagnostic-fits")
CONFIG = FIT.CONFIG.with_name("p3.5-e3-stratified.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--region", required=True, choices=("below", "above"))
    args = parser.parse_args()

    config, matrix, partition = map(read_json, (FIT.CONFIG, FIT.MATRIX, CONFIG))
    require(args.seed in (matrix["sampling"]["diagnostic_seed"], matrix["sampling"]["repeat_seed"]),
            "Unregistered parent seed")
    handoff, likelihoods = FIT.preflight(config, matrix)
    names = handoff["parameter_names"].tolist()
    index = names.index(partition["partition_parameter"])
    bounds = handoff["prior_bounds_code"].copy()
    low, high = bounds[index]
    cut = partition["partition_cut"]
    require(low < cut < high, "Partition cut must be within the original prior")
    region_index = int(args.region == "above")
    bounds[index, 1 - region_index] = cut
    mass = float(np.diff(bounds[index])[0] / (high - low))
    # Separate streams across regions and across registered parent seeds.
    seed = int(np.random.SeedSequence([args.seed, region_index]).generate_state(1)[0])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    label = f"E3-{args.seed}-{args.region}"
    print(f"Starting {label}: conditional prior {bounds[index]}, prior mass {mass}", flush=True)
    row = FIT.run_fit(out, label, seed, {**handoff, "prior_bounds_code": bounds},
                      likelihoods[partition["fit"]], {**config, "sampler": partition["sampler"]})
    row.update({"parent_seed": args.seed, "region": args.region, "conditional_bounds": bounds[index].tolist(),
                "original_prior_mass": mass, "partition_config_sha256": digest(CONFIG),
                "partition_runner_sha256": digest(Path(__file__)), "prior": "uniform conditional on the region"})
    (out / label / "summary.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
