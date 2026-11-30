#!/usr/bin/env python3
"""Check P3.5 archive integrity and apply the frozen seed gate to final runs."""

import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np

from pilot_inputs import digest, read_json, require


FIT = importlib.import_module("run-p3-5-diagnostic-fits")
REFINEMENT = FIT.CONFIG.with_name("p3.5-diagnostic-refinement.json")


def check_sample_archive(path, row):
    require(digest(path) == row["artifacts"]["samples.npz"]["sha256"], f"Sample hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        names, samples, weights = data["parameter_names"].tolist(), data["samples"], data["weights"]
        require(len(names) == 10 and samples.shape == (len(weights), 10), "Invalid weighted samples")
        np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-8)
        np.testing.assert_allclose(1 / np.sum(weights**2), row["weighted_posterior_ess"], rtol=1e-12)
        np.testing.assert_equal(data["calls_per_sample"].sum(), row["sampler_likelihood_calls"])
        np.testing.assert_equal(data["posterior"].shape, (row["posterior_rows"], 10))
        for name, values in zip(names, samples.T, strict=True):
            np.testing.assert_array_equal(FIT.weighted_quantiles(values, weights), row["quantiles_q16_q50_q84"][name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    base = args.evidence
    first_file = base / "first-pass-verification.json"
    first = read_json(first_file)
    cfg, refinement = read_json(FIT.CONFIG), read_json(REFINEMENT)
    matrix = read_json(FIT.MATRIX)
    require(first["config_sha256"] == digest(FIT.CONFIG)
            and first["runner_sha256"] == digest(Path(FIT.__file__))
            and first["matrix_sha256"] == digest(FIT.MATRIX), "Primary run contract mismatch")
    rows = {}
    for tag, row in first["runs"].items():
        check_sample_archive(base / "first-pass" / tag / "samples.npz", row)
        rows[tag] = {**row, "source": "first-pass"}
    first_seed, repeat_seed = (matrix["sampling"][k] for k in ("diagnostic_seed", "repeat_seed"))
    flagged = [case for case, values in first["repeat_seed_comparisons"].items() if not values["pass"]]
    require(flagged == refinement["cases"], "Refinement selection does not match failed seed comparisons")
    for case in flagged:
        for seed in (first_seed, repeat_seed):
            tag = f"{case}-{seed}"
            directory = base / "refinement" / tag
            row = read_json(directory / "summary.json")
            check_sample_archive(directory / "samples.npz", row)
            for key in ("fit", "seed", "likelihood", "observation_id", "observation_csd_sha256_complex128_le"):
                require(row[key] == rows[tag][key], f"Refinement changed the target: {tag}/{key}")
            np.testing.assert_allclose(row["injection_loglike"], rows[tag]["injection_loglike"], atol=1e-5, rtol=0)
            rows[tag] = {**row, "source": "refinement"}

    gate = cfg["repeat_seed_gate"]
    stability = {case: FIT.compare_seeds(rows[f"{case}-{first_seed}"], rows[f"{case}-{repeat_seed}"], gate)
                 for case in cfg["repeat_cases"]}
    acceptance = all(x["pass"] for x in stability.values()) and all(
        x["weighted_posterior_ess"] >= gate["minimum_weighted_ess"] for x in rows.values())
    for a, b in (("E2", "E5"), ("E3", "E4")):
        ids = {rows[f"{case}-{seed}"]["observation_csd_sha256_complex128_le"]
               for case in (a, b) for seed in (first_seed, repeat_seed)}
        require(len(ids) == 1, "Same-observation pair has different observations")

    # Track the E3 upper-tail mass relative to the injection frequency. A
    # shift across 16% can move q84 between the low-frequency peak and tail.
    contract = read_json(FIT.ROUTE / "p3.1-experiment-matrix/verification.json")
    peak_index = contract["parameter_order"].index("log_fp")
    threshold = contract["injection_code"][peak_index]
    tail_mass = {}
    for seed in (first_seed, repeat_seed):
        tag = f"E3-{seed}"
        row = rows[tag]
        with np.load(base / row["source"] / tag / "samples.npz", allow_pickle=False) as data:
            tail_mass[str(seed)] = float(data["weights"][data["samples"][:, peak_index] > threshold].sum())

    csv_path = base / "posterior-quantiles.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["fit", "seed", "source", "parameter", "q16", "q50", "q84"])
        for row in rows.values():
            for name, values in row["quantiles_q16_q50_q84"].items():
                writer.writerow([row["fit"], row["seed"], row["source"], name, *values])
    report = {"status": "pass_p3_5_diagnostic_fits" if acceptance else "completed_fits_seed_gate_not_met",
              "first_pass_sha256": digest(first_file), "refinement_config_sha256": digest(REFINEMENT),
              "refinement_runner_sha256": digest(Path(__file__).with_name("run-p3-5-refinement.py")),
              "posterior_quantiles_sha256": digest(csv_path), "repeat_seed_gate": gate, "seed_comparisons": stability,
              "sampling_events_sha256": digest(base / "sampling-events.txt"),
              "refinement_cases": flagged,
              "e3_sound_wave_peak_tail": {"log_fp_threshold": threshold, "posterior_weight_above": tail_mass},
              "runs": rows}
    (base / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"])


if __name__ == "__main__":
    main()
