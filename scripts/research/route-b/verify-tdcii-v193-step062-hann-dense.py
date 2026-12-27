#!/usr/bin/env python3
"""Verify dense Gaussian actions in the fixed Hann chart on physical covariances."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tdcii_v193_step062_gaussian import (
    DenseGaussian,
    FixedHannGaussian,
    algebra_probes,
    fixed_hann_layout,
    native_algebra_probes,
)


CONFIG = Path("configs/research/route-b/v193-step062/protocol.json")
RELEASE = Path("results/research/route-b/v193-step062")
PARENT = Path("configs/research/route-b/v193-step0605/protocol.json")
SELECTORS = ("five-scattered", "f128-267", "f395-0")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def array_digest(value):
    return sha256(np.ascontiguousarray(value, dtype="<f8").tobytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(protocol, freeze, matrices):
    started = perf_counter()
    config = read(protocol)
    freeze_record = read(freeze)
    bank_path = matrices/"covariance-bank.json"
    bank = read(bank_path)
    require(bank["protocol_sha256"] == freeze_record["protocol_sha256"] == digest(protocol)
            and bank["input_freeze_sha256"] == digest(freeze)
            and bank["source_ids_sha256"] == freeze_record["source_ids_sha256"]
            == config["foreground"]["source_ids_sha256"]
            and bank["source_count"] == freeze_record["source_count"]
            == config["foreground"]["source_ids_count"], "Unverified covariance-bank custody")
    limit = config["acceptance"]["algebra_relative_max"]
    require(limit == read(PARENT)["error_budget"]["algebra_relative_max"],
            "Algebra tolerance changed")
    plan = {win["id"]:win["fft_bins"] for level in config["ladders"] for win in level["windows"]}
    all_bins = plan["f395-0"]
    require(all_bins == list(range(87,482)) and bank["matrix_dimension"] == len(all_bins)*12,
            "Wrong full-band chart")
    panel = config["panel"]
    points = [*panel["theta"], *(item["theta"] for item in panel["additional_diagnostics"])]
    require(len(bank["nodes"]) == len(points) == 30, "Missing physical parameter nodes")
    probe = config["action_and_whitening_probes"]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([probe["root"],probe["role"]])))
    packed = np.arange(len(all_bins)*12).reshape(2,len(all_bins),6)
    frequency_major = rng.standard_normal((packed.size,probe["count"]))
    pair_probes = np.empty_like(frequency_major)
    pair_probes[packed.transpose(1,0,2).ravel()] = frequency_major
    indices = {key:packed[:,np.asarray(plan[key])-all_bins[0]].ravel() for key in SELECTORS}
    charts = {key:fixed_hann_layout(config["layout"]["fft_samples"],plan[key]) for key in SELECTORS}
    results = {key:[] for key in SELECTORS}
    for node, (entry, theta) in enumerate(zip(bank["nodes"],points,strict=True)):
        path = matrices/entry["file"]
        require(entry["index"] == node and entry["theta"] == theta
                and entry["sha256"] == digest(path), f"Physical covariance node {node} changed")
        full = np.load(path,mmap_mode="r",allow_pickle=False)
        require(full.shape == (packed.size,packed.size), f"Wrong covariance dimension at node {node}")
        for key in SELECTORS:
            at = indices[key]
            matrix = full if key == "f395-0" else full[np.ix_(at,at)]
            probes = pair_probes[at]
            original = DenseGaussian.factor(matrix)
            fixed = FixedHannGaussian.factor(charts[key],matrix)
            raw_native = native_algebra_probes(original,matrix,probes)
            fixed_native = native_algebra_probes(fixed,matrix,probes)
            exact = algebra_probes(fixed,original,matrix,probes)
            results[key].append({
                "node":node,
                "original_chart_algebra":raw_native,
                "fixed_hann_native_algebra":fixed_native,
                "fixed_hann_bridge_to_original":exact,
                "raw_logdet_difference_nat":float(abs(fixed.logdet-original.logdet)),
            })
        print(f"Verified fixed Hann dense algebra at node {node+1}/{len(points)}",flush=True)
    summary = {}
    for key, rows in results.items():
        maxima = {
            group:{name:max(row[group][name] for row in rows)
                   for name in rows[0][group]}
            for group in ("original_chart_algebra", "fixed_hann_native_algebra",
                          "fixed_hann_bridge_to_original")
        }
        require(all(np.isfinite(value) for group in maxima.values() for value in group.values()),
                f"Invalid algebra metric in window {key}")
        summary[key] = {
            "fft_bins":plan[key], "dimension":len(indices[key]), "node_count":len(rows),
            "hann_fingerprint":charts[key].window.fingerprint,
            "maximum_raw_logdet_difference_nat":max(row["raw_logdet_difference_nat"] for row in rows),
            "maximum_algebra_residuals":maxima,
            "fixed_hann_native_passed":all(value <= limit for value in maxima["fixed_hann_native_algebra"].values()),
            "per_node":rows,
        }
    return {
        "stage":"v1.9.3 06.2 independent dense fixed Hann algebra",
        "protocol_sha256":digest(protocol), "input_freeze_sha256":digest(freeze),
        "covariance_bank_sha256":digest(bank_path), "verifier_sha256":digest(Path(__file__)),
        "gaussian_helper_sha256":digest(Path(__file__).with_name("tdcii_v193_step062_gaussian.py")),
        "source_count":bank["source_count"], "source_ids_sha256":bank["source_ids_sha256"],
        "original_packed_probe_sha256":array_digest(pair_probes),
        "relative_algebra_max":limit, "windows":summary,
        "passed":all(result["fixed_hann_native_passed"] for result in summary.values()),
        "wall_seconds":perf_counter()-started,
        "legacy_sampling":config["legacy_sampling"],
        "held_out_physical_confirmation_opened":False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--freeze-receipt", type=Path, default=RELEASE/"input-freeze.json")
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result=verify(args.protocol,args.freeze_receipt,args.matrices)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
