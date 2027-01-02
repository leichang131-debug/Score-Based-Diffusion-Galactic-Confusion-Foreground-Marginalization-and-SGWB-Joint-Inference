#!/usr/bin/env python3
"""Run the frozen D3 joint fixed-axis feasibility study."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from tdcii_v1961_d3_followup_feasible import (
    arrays, digest, fit_weak_axes, input_rows, joint_bounds, known_answers, load_center, write,
)


def run(manifest_path):
    manifest_sha = digest(manifest_path)
    rows = input_rows(manifest_path)
    fixtures = known_answers()
    weak = fit_weak_axes(rows)
    centers = {}
    for row in rows:
        center = row["id"]
        wall, cpu = perf_counter(), process_time()
        bounds = joint_bounds(*arrays(load_center(row["axis_path"])), weak)
        centers[center] = {
            "role": row["role"], "axis_sha256": row["axis_sha256"], **bounds,
            "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
        }
        print(json.dumps({"center": center, "status": bounds["status"], "method": bounds["method"],
                          "width": bounds["width"]}), flush=True)
    held = [center for center, receipt in centers.items() if receipt["status"] != "pass"]
    return {"schema": "tdcii-v1961-d3-followup-feasible-v1", "input_sha256": manifest_sha,
            "weak_axes": weak, "centers": centers, "total_centers": len(centers),
            "fully_passed": not held, "held_centers": held, "known_answers": fixtures,
            "note": "Wider brackets from fallback remain conservative. Paired optimizer diagnostics do not certify infeasibility. "
                    "Per-center witnesses are development evidence and are excluded from inference inputs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    options = parser.parse_args()
    if options.self_test:
        fixtures = known_answers()
        if options.out is not None:
            write(options.out, fixtures)
        else:
            print(json.dumps(fixtures, indent=2))
        return
    if options.manifest is None or options.out is None:
        parser.error("--manifest and --out are required for the cohort run")
    write(options.out, run(options.manifest))


if __name__ == "__main__":
    main()
