#!/usr/bin/env python3
"""Summarize validation scores and parameter scans without opening raw observations."""
import argparse
from pathlib import Path
import runpy

import numpy as np

RUN = runpy.run_path(str(Path(__file__).with_name("run-tdcii-p5-validation-timing.py")))
MATRIX, RESULTS, read, save, interval, digest = (
    RUN[key] for key in ("MATRIX", "RESULTS", "read", "save", "interval", "digest"))


def summarize_scans(scans, names):
    summary = {}
    for key, rows in scans.items():
        anchor, *others = rows
        if anchor["label"] != "injection":
            raise ValueError("Scan lacks a first injection point")
        summary[key] = {}
        for parameter in names:
            entry = {}
            for sign in ("minus", "plus"):
                row, = [x for x in others if x["label"] == f"{parameter}_{sign}"]
                gaussian = row["log_g"]-anchor["log_g"]
                correction = row["log_r"]-anchor["log_r"]
                entry[sign] = {"delta_log_g": gaussian, "delta_log_r": correction,
                               "delta_log_b": gaussian+correction}
            summary[key][parameter] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matrix, chosen = map(read, (MATRIX, args.selection))
    if chosen["status"] != "completed" or chosen["matrix_sha256"] != digest(MATRIX):
        raise ValueError("Training and validation selection must be complete")
    first, = [row["id"] for row in matrix["observations"] if row["smoke"]]
    first_path = RESULTS / "p5-tdcii-error-separation/fast-vs-strict.json"
    later_path = RESULTS / "p5-tdcii-error-followup/remaining-fast-vs-strict.json"
    initial = {first: read(first_path)["observations"]} | read(later_path)["pairs"]
    report = {"selection_sha256": digest(args.selection), "baseline_artifacts_sha256":
              {str(path.relative_to(RUN["ROOT"])): digest(path) for path in (first_path, later_path)},
              "validation_pairs": len(initial), "baseline_1000": {}, "matched_stream_contrasts": {},
              "selected_parameter_contrasts": {}}
    for model in matrix["models"]:
        g, p = (np.array([pair[law][model]["rows"][0]["strict_log_r"] for pair in initial.values()])
                for law in ("G", "P"))
        report["baseline_1000"][model] = {"G": interval(g), "P": interval(p), "P_minus_G": interval(p-g)}
    affine, hybrid = matrix["models"]
    runs = {(r["model"], r["seed"], r["step"]): r for r in chosen["runs"]}
    for (model, seed, step), run in runs.items():
        if model != hybrid:
            continue
        reference = runs[affine, seed, step]
        difference = {}
        for law in ("G", "P"):
            difference[law] = np.array([run["scores"][rid][law]-reference["scores"][rid][law]
                                        for rid in run["scores"]])
        report["matched_stream_contrasts"][f"{seed}/{step}"] = (
            {law: interval(values) for law, values in difference.items()}
            | {"interaction_P_minus_G": interval(difference["P"]-difference["G"])})
    for name, result in chosen["selected"].items():
        report["selected_parameter_contrasts"][name] = summarize_scans(
            result["parameter_scans"], matrix["parameter_names"])
    save(args.output, report)


if __name__ == "__main__":
    main()
