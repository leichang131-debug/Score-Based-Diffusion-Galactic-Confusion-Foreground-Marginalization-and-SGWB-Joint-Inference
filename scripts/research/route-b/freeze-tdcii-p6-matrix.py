#!/usr/bin/env python3
"""Audit the P6.1 registry and replay its inference handoff on nonlocked P5 data."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sgwb_diffusion.data.tdcii_p6_contract import (
    build_registry, content_id, match_run, read_contract, read_fft_bundle,
    save_fft_bundle, verify_file,
)

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b/tdcii-p6-matrix.json"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def reject(operation, message):
    try:
        operation()
    except ValueError as error:
        if message in str(error):
            return str(error)
        raise
    raise RuntimeError(f"Invalid input was accepted: {message}")


def replay(config, frequency, registry, cohort_path):
    fit = json.loads(verify_file(ROOT, config["sources"]["p5_fit_manifest"]).read_bytes())
    case = next(row for row in fit["observations"] if row["split"] == "validation")
    # Resolve only the single explicitly allowed validation member.
    if case["id"] != "tdcii-validation-000000" or case["archive"] != f"validation/{case['id']}.npz":
        raise ValueError("Unexpected P5 replay fixture")
    archive = cohort_path / case["archive"]
    if digest(archive) != case["sha256"]:
        raise ValueError("P5 validation replay fixture fingerprint mismatch")
    selection = [row for row in registry["posterior_runs"]
                 if row["id"] == "tdcii-p6-gp-development-000000"
                 and row["method"] == "B-linear"]
    shape = config["observation"]["shape"]
    products, rejected = {}, {}
    with TemporaryDirectory() as tmp, np.load(archive, allow_pickle=False) as source:
        if not np.array_equal(source["frequency"], frequency):
            raise ValueError("P5 validation archive does not match the P6 mask")
        for run in selection:
            law = run["cell"]
            fft = source[f"{law}_fft_xyz"]
            path = Path(tmp) / f"{law}.npz"
            save_fft_bundle(path, fft, frequency, run)
            actual = read_fft_bundle(path, digest(path), run, frequency, shape)
            if not np.array_equal(fft, actual):
                raise ValueError("FFT replay changed the observation")
            products[law] = digest(path)
        run = selection[-1]
        rejected["wrong_weight"] = reject(
            lambda: match_run(run, {**run, "weights_sha256": "0" * 64}), "registered identity")
        rejected["wrong_role"] = reject(
            lambda: match_run(run, {**run, "role": "locked_test"}), "registered identity")
        wrong_mask = Path(tmp) / "wrong_mask.npz"
        save_fft_bundle(wrong_mask, fft, frequency[::-1], run)
        rejected["wrong_mask"] = reject(
            lambda: read_fft_bundle(wrong_mask, digest(wrong_mask), run, frequency, shape),
            "frequency mask mismatch")
        rejected["wrong_hash"] = reject(
            lambda: read_fft_bundle(path, "0" * 64, run, frequency, shape), "SHA-256 mismatch")
        rejected["wrong_observation_token"] = reject(
            lambda: read_fft_bundle(path, digest(path), selection[0], frequency, shape),
            "does not belong to this run")
        for field in ("injection_parameters", "component_streams", "modulator_paths"):
            contaminated = Path(tmp) / f"{field}.npz"
            np.savez(contaminated, fft_xyz=fft, frequency_hz=frequency,
                     run_token=np.array(content_id(run)), **{field: np.zeros(1)})
            rejected[field] = reject(
                lambda: read_fft_bundle(contaminated, digest(contaminated), run, frequency, shape),
                "only the registered fields")
    return {"fixture": case["id"], "fixture_sha256": case["sha256"],
            "scope": "exact projection replay of archived P5 validation, no new P6 observations",
            "bundle_hashes": products, "rejected": rejected}


def check_registry(config, registry):
    roles = Counter(row["role"] for row in registry["observations"])
    expected = {key: entry["count"] for key, entry in config["cohorts"].items()}
    observations = registry["observations"]
    runs = registry["posterior_runs"]
    if roles != expected or len({row["id"] for row in observations}) != len(observations):
        raise ValueError("P6 observation rows are incomplete or duplicate")
    by_role = {}
    for row in observations:
        keys = [key for entry in row["stream_keys"].values()
                for key in (entry.values() if isinstance(entry, dict) else [entry])]
        group = by_role.setdefault(row["role"], set())
        for key in keys:
            key = tuple(key)
            if key in group:
                raise ValueError("Unexpected reuse between realizations")
            group.add(key)
    if len({content_id(run) for run in runs}) != len(runs):
        raise ValueError("Duplicate posterior run identities")
    cells = config["cells"]
    if (cells["P-link"]["foreground"] != cells["PN-zero"]["foreground"]
            or cells["P-link"]["noise"] != cells["PN-zero"]["noise"]
            or cells["GN-random"]["noise"] != cells["PN-random"]["noise"]
            or cells["G-link"]["foreground"] != cells["GN-random"]["foreground"]
            or cells["P-link"]["foreground"] != cells["PN-random"]["foreground"]
            or cells["GN-random"]["methods"]):
        raise ValueError("Broken PN identity or GN pairing")
    chain_keys = [tuple(key) for run in runs for chain in run["chain_stream_keys"]
                  for key in chain.values()]
    if len(chain_keys) != len(set(chain_keys)):
        raise ValueError("Duplicate sampler streams")
    counts = Counter(run["weight_state"] for run in runs)
    if any(run["weights_sha256"] for run in runs
           if run["weight_state"] == "pending_pn_qualification"):
        raise ValueError("P5 weights must not be assigned to new PN likelihoods")
    return roles, counts


def peak_checks(config):
    reference = verify_file(ROOT, config["sources"]["peak_scan"])
    scans = json.loads(reference.read_bytes())["scans"]
    peak = config["peak_frequency"]
    labels = peak["reference_scan"]["labels"]
    result = {}
    for model, law_scans in scans.items():
        for pair in peak["reference_scan"]["pair_ids"]:
            for law in ("G", "P"):
                row = law_scans[f"{pair}/{law}"]
                points = {point["label"]: point["log_g"] + point["log_r"]
                          for point in row["points"]}
                relative = {label: points[label] - points["injection"] for label in labels}
                result[f"{model}/{pair}/{law}"] = {
                    "relative_nat": relative, "preferred": max(relative, key=relative.get)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="Local P5 validation fixture root")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--registry", type=Path, help="Write expanded run and observation registry")
    args = parser.parse_args()
    config, frequency, bins = read_contract(ROOT, CONFIG)
    registry = build_registry(config)
    roles, states = check_registry(config, registry)
    report = {
        "status": "p6_1_protocol_frozen_and_replayed",
        "config_sha256": digest(CONFIG), "contract_id": content_id(config),
        "source_fingerprints_verified": len(config["sources"]),
        "weight_fingerprints_verified": sum(map(len, config["models"].values())),
        "layout": {"shape": config["observation"]["shape"],
                   "frequency_hz": [float(frequency[0]), float(frequency[-1])],
                   "rfft_indices_sha256": content_id(bins.tolist())},
        "registry_sha256": content_id(registry),
        "observation_counts": roles, "qualification_states": states,
        "planned_posterior_runs": len(registry["posterior_runs"]),
        "peak_frequency_reference_replay": peak_checks(config),
        "nonlocked_fft_projection": replay(config, frequency, registry, args.cohort),
        "p5_locked_archive_read": False,
        "generated_p6_observations": 0, "sampled_p6_posteriors": 0,
    }
    if args.registry:
        args.registry.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n")
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
