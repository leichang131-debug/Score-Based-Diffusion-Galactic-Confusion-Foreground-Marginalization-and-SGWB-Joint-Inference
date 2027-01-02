#!/usr/bin/env python3
"""Certify physical-mass teacher witnesses on one authorized D3 role."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

from tdcii_v1961_d3_followup_feasible import (
    arrays, digest, fit_weak_axes, joint_bounds, known_answers, load_center, require, write,
)
from tdcii_v1961_d3_teacher_feasible import RESULT, frozen_fit_mask, role_dir, role_inputs


def run(manifest_path):
    manifest_sha = digest(manifest_path)
    role, rows = role_inputs(manifest_path)
    weak = fit_weak_axes(rows) if role == "fit" else frozen_fit_mask()
    known = known_answers()
    centers = {}
    for row in rows:
        center = row["id"]
        wall, cpu = perf_counter(), process_time()
        proof = joint_bounds(*arrays(load_center(row["axis_path"])), weak)
        centers[center] = {
            "role": role, "axis_sha256": row["axis_sha256"], **proof,
            "wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu,
        }
        print(json.dumps({"center": center, "status": proof["status"], "width": proof["width"]}), flush=True)
    held = [center for center, result in centers.items() if result["status"] != "pass"]
    require(digest(manifest_path) == manifest_sha, "Teacher feasibility manifest changed during computation")
    return {"schema": RESULT, "role": role, "input_sha256": manifest_sha, "weak_axes": weak,
            "centers": centers, "total_centers": len(centers), "fully_passed": not held, "held_centers": held,
            "known_answers": known,
            "note": "Optimizer failure certifies no infeasibility. Teacher targets are feasible physical masses. "
                    "Held-role witnesses never initialize or supervise the model."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest)
    write(role_dir(result["role"]) / "joint-feasible.json", result)


if __name__ == "__main__":
    main()
