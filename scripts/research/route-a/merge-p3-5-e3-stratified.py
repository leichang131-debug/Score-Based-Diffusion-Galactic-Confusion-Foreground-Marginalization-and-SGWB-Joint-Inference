#!/usr/bin/env python3
"""Recombine the E3 conditional fits and check both sound-wave intervals."""

import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from pilot_inputs import digest, read_json, require


FIT = importlib.import_module("run-p3-5-diagnostic-fits")
ARCHIVES = importlib.import_module("verify-p3-5-archives")
PARTITION = importlib.import_module("run-p3-5-e3-stratified")


def evidence_weights(mass, conditional_logz):
    parts = np.log(mass) + conditional_logz
    logz = float(logsumexp(parts))
    weights = np.exp(parts - logz)
    return logz, weights / weights.sum()


def merge_seed(path, seed, cfg, previous, names, bounds):
    regions = ("below", "above")
    rows = [read_json(path / f"E3-{seed}-{r}/summary.json") for r in regions]
    target = previous["runs"][f"E3-{seed}"]
    cut = cfg["partition_cut"]
    col = names.index(cfg["partition_parameter"])
    low, high = bounds[col]
    intervals = [[low, cut], [cut, high]]
    masses = np.diff([low, cut, high]) / (high - low)
    np.testing.assert_array_equal([r["conditional_bounds"] for r in rows], intervals)
    np.testing.assert_array_equal([r["original_prior_mass"] for r in rows], masses)
    for k, (region, row) in enumerate(zip(regions, rows, strict=True)):
        require(row["region"] == region and row["parent_seed"] == seed, "Unexpected partition or seed")
        np.testing.assert_equal(row["seed"], int(np.random.SeedSequence([seed, k]).generate_state(1)[0]))
        require(row["partition_config_sha256"] == digest(PARTITION.CONFIG)
                and row["partition_runner_sha256"] == digest(Path(PARTITION.__file__)), "Partition code changed")
        for key in ("fit", "likelihood", "observation_id", "observation_csd_sha256_complex128_le", "injection_loglike"):
            require(row[key] == target[key], f"Partition fit changed target field: {key}")
        require(row["pre_live_delta_logz"] < cfg["sampler"]["dlogz"], "Partition did not meet stopping threshold")
    logz, probs = evidence_weights(masses, np.array([r["log_evidence"] for r in rows]))
    sigma = float(np.linalg.norm(probs * np.array([r["log_evidence_error"] for r in rows])))
    samples, logl, weights, index = [], [], [], []
    for pos, region in enumerate(regions):
        archive = path / f"E3-{seed}-{region}/samples.npz"
        ARCHIVES.check_sample_archive(archive, rows[pos])
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["parameter_names"], names)
            samples.append(data["samples"])
            logl.append(data["log_likelihood"])
            conditional_weights = data["weights"]
            weights.append(probs[pos] * conditional_weights / conditional_weights.sum())
            index.append(np.full(len(weights[-1]), pos, dtype=np.int8))
        conditional = samples[-1][:, col]
        require(np.all((conditional >= intervals[pos][0]) & (conditional <= intervals[pos][1])),
                "Samples outside their conditional region")
    samples, logl, weights, index = map(np.concatenate, (samples, logl, weights, index))
    weights /= weights.sum()
    np.testing.assert_allclose(np.bincount(index, weights=weights), probs, rtol=1e-12, atol=0)
    archive = path / f"E3-{seed}-weighted-posterior.npz"
    arrays = {"parameter_names": np.asarray(names), "samples": samples, "log_likelihood": logl,
              "weights": weights, "partition_index": index, "partition_posterior_weights": probs}
    np.savez_compressed(archive, **arrays)
    with np.load(archive, allow_pickle=False) as data:
        for key, values in arrays.items():
            np.testing.assert_array_equal(data[key], values)
    return {
        "fit": "E3", "seed": seed, "source": "stratified",
        "observation_id": target["observation_id"], "likelihood": target["likelihood"],
        "observation_csd_sha256_complex128_le": target["observation_csd_sha256_complex128_le"],
        "log_evidence": logz, "log_evidence_error_linearized": sigma,
        "weighted_posterior_ess": float(1 / np.sum(weights**2)),
        "posterior_weight_above_cut": float(probs[1]), "sampler_likelihood_calls": sum(r["sampler_likelihood_calls"] for r in rows),
        "quantiles_q16_q50_q84": {name: FIT.weighted_quantiles(values, weights).tolist()
                                   for name, values in zip(names, samples.T, strict=True)},
        "conditional_summary_sha256": {region: digest(path / f"E3-{seed}-{region}/summary.json") for region in regions},
        "artifact": {"name": archive.name, "sha256": digest(archive), "bytes": archive.stat().st_size},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    path = args.runs
    cfg, matrix, fit_config = map(read_json, (PARTITION.CONFIG, FIT.MATRIX, FIT.CONFIG))
    previous_path = FIT.ROUTE / "p3.5-diagnostic-fits/verification.json"
    previous = read_json(previous_path)
    check = read_json(FIT.ROUTE / "p3.1-experiment-matrix/verification.json")
    seeds = [matrix["sampling"][key] for key in ("diagnostic_seed", "repeat_seed")]
    logz, weights = evidence_weights(np.array([0.2, 0.8]), np.array([5.0, 5.0]))
    np.testing.assert_allclose(logz, 5.0, atol=1e-14)
    np.testing.assert_allclose(weights, [0.2, 0.8], atol=1e-14)
    merged = [merge_seed(path, seed, cfg, previous, check["parameter_order"], check["prior_bounds_code"])
              for seed in seeds]
    gate = fit_config["repeat_seed_gate"]
    e3 = FIT.compare_seeds(*merged, gate)
    stability = {**previous["seed_comparisons"], "E3": e3}
    accepted = all(item["pass"] for item in stability.values())
    final = {**previous["runs"], **{f"E3-{r['seed']}": r for r in merged}}

    quantiles = path / "posterior-quantiles.csv"
    with quantiles.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["fit", "seed", "source", "parameter", "q16", "q50", "q84"])
        for row in final.values():
            for name, values in row["quantiles_q16_q50_q84"].items():
                writer.writerow([row["fit"], row["seed"], row["source"], name, *values])
    bins = check["prior_bounds_code"][check["parameter_order"].index(cfg["partition_parameter"])]
    report = {
        "status": "pass_p3_5_diagnostic_fits" if accepted else "completed_fits_seed_gate_not_met",
        "reference_revision": cfg["reference_revision"], "config_sha256": digest(PARTITION.CONFIG),
        "merge_script_sha256": digest(Path(__file__)), "matrix_sha256": digest(FIT.MATRIX),
        "previous_verification_sha256": digest(previous_path), "full_partition_bounds": [bins[0], cfg["partition_cut"], bins[1]],
        "repeat_seed_gate": gate, "seed_comparisons": stability, "E3_stratified": merged,
        "posterior_quantiles_sha256": digest(quantiles),
    }
    (path / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"])


if __name__ == "__main__":
    main()
