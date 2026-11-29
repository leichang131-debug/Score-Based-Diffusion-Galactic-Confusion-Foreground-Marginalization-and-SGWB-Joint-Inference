#!/usr/bin/env python3
"""Build the nested Route A P2.1 source selections and verify the launch inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-a/p2.1-equal-arm-pilot.json"
SHARED = ROOT / "results/research/shared"
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask
from sgwb_diffusion.physics.foreground import (band_amplitude_weights, source_amplitude_weights,
                                             source_power, target_band_power)
from sgwb_diffusion.physics.parameters import ParameterContract


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def rank_rows(rows, seed):
    """SplitMix64 with explicit modulo-2^64 operations on integer row IDs."""
    z = rows.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def choose_rows(dataset, bands, limit, seed, block_size):
    winners = [np.empty(0, dtype=np.int64) for _ in bands]
    counts = np.zeros(len(bands), dtype=np.int64)
    for start in range(0, len(dataset), block_size):
        frequencies = dataset.fields("Frequency")[start:start + block_size, 0]
        for i, (lo, hi) in enumerate(bands):
            candidates = np.flatnonzero((frequencies >= lo) & (frequencies < hi)) + start
            counts[i] += len(candidates)
            candidates = np.concatenate((winners[i], candidates))
            order = np.lexsort((candidates, rank_rows(candidates, seed)))
            winners[i] = candidates[order[:limit]]
    if np.any(counts < limit):
        raise ValueError("A configured source band does not have enough catalogue entries")
    return winners, counts


def verify_orbit(obs):
    case = obs["cases"]["fit_081"]
    path = case["orbit_dir_template"].format(chunk1=1)
    manifest = read_json(UPSTREAM / "reference/data_manifest.json")
    hashes = {}
    for prefix in ("SCP", "SCV"):
        for craft in (1, 2, 3):
            relative = f"{path}/{prefix}{craft}.dat"
            value = digest(UPSTREAM / relative)
            np.testing.assert_equal(value, manifest[relative]["sha256"])
            hashes[relative] = value
    return hashes


def freeze(catalogue_path, block_size):
    config = read_json(CONFIG)
    paths = {name: ROOT / path for name, path in config["shared_configs"].items()}
    hashes = {name: digest(path) for name, path in sorted(paths.items())}
    acceptance = read_json(SHARED / "p1.8-acceptance/acceptance.json")
    accepted_hashes = {row["path"]: row["sha256"] for row in acceptance["configurations"]}
    for name, path in config["shared_configs"].items():
        np.testing.assert_equal(hashes[name], accepted_hashes[path])
    np.testing.assert_equal(config["upstream_commit"], acceptance["upstream_commit"])
    np.testing.assert_equal(config["reference_fit"], acceptance["reference_fit"])
    np.testing.assert_equal(config["segment_days_one_based"], [1])

    cat = read_json(paths["catalogue"])
    foreground = read_json(paths["foreground"])
    obs = read_json(paths["observation"])
    theta = ParameterContract.load(paths["parameters"])
    calibration = read_json(SHARED / "p1.5-foreground-reweighting/verification.json")
    reference = calibration["scaling_checks"]["figure_8_injection"]
    np.testing.assert_equal(calibration["calibration_config_sha256"], hashes["foreground"])
    file_hash = digest(catalogue_path)
    np.testing.assert_equal(file_hash, cat["sha256"])
    np.testing.assert_equal(file_hash, calibration["catalogue_sha256"])
    np.testing.assert_equal(file_hash, acceptance["sangria_catalogue_sha256"])

    indices = [theta.names.index(name) for name in calibration["parameter_order"]]
    np.testing.assert_array_equal(np.asarray(theta.injection)[indices], reference["theta_code"])
    edges = np.asarray(foreground["calibration_band_edges_hz"])
    target = target_band_power(edges, reference["theta_code"], foreground["target_hubble_s_inv"],
                               foreground["target_reference_frequency_hz"],
                               foreground["target_quadrature_order"])
    full_power = np.array([row["source_power"] for row in calibration["calibrated_bands"]])
    weights = band_amplitude_weights(target, full_power)
    np.testing.assert_allclose(weights, reference["amplitude_weights"], rtol=1e-12, atol=0)

    selection = config["selection"]
    bands = np.asarray(selection["bands_hz"])
    band_indices = np.searchsorted(edges, bands[:, 0])
    np.testing.assert_array_equal(edges[band_indices], bands[:, 0])
    np.testing.assert_array_equal(edges[band_indices + 1], bands[:, 1])
    assert np.all(np.diff(band_indices) > 0)
    quotas = {int(k): int(v) for k, v in selection["sources_per_band"].items()}
    assert quotas.keys() == {64, 256}
    assert all(sources == quota * len(bands) for sources, quota in quotas.items())

    with h5py.File(catalogue_path, "r") as h5:
        dataset = h5[cat["dataset"]]
        np.testing.assert_equal(dataset.shape, (cat["expected_rows"], 1))
        winners, counts = choose_rows(dataset, bands, max(quotas.values()), selection["seed"], block_size)
        expected_counts = [calibration["calibrated_bands"][i]["source_count"] for i in band_indices]
        np.testing.assert_array_equal(counts, expected_counts)
        groups = {}
        for size, quota in sorted(quotas.items()):
            result = []
            for (lo, hi), band_index, rows in zip(bands, band_indices, winners):
                sorted_rows = np.sort(rows[:quota])
                actual = dataset[sorted_rows, 0]
                frequencies = actual["Frequency"]
                assert np.all((frequencies >= lo) & (frequencies < hi))
                w = source_amplitude_weights(frequencies, edges, weights)
                before = float(source_power(actual["Amplitude"], actual["Inclination"]).sum())
                after = float(source_power(actual["Amplitude"] * w, actual["Inclination"]).sum())
                np.testing.assert_allclose(after, before * weights[band_index]**2, rtol=1e-12, atol=0)
                ratio = after / target[band_index]
                np.testing.assert_allclose(ratio, before / full_power[band_index], rtol=1e-12, atol=0)
                assert 0 < ratio <= 1
                result.append({"band_hz": [float(lo), float(hi)], "rows_zero_based": sorted_rows.tolist(),
                               "observed_initial_frequency_range_hz": [float(frequencies.min()), float(frequencies.max())],
                               "catalogue_sources_in_band": int(expected_counts[len(result)]),
                               "full_catalogue_amplitude_weight": float(weights[band_index]),
                               "subset_power_unweighted": before, "subset_power_weighted": after,
                               "full_catalogue_target_power": float(target[band_index]),
                               "subset_fraction_of_target": ratio})
            row_ids = sorted(i for band in result for i in band["rows_zero_based"])
            np.testing.assert_equal(len(set(row_ids)), size)
            groups[str(size)] = {"coherent_sum_rows_zero_based": row_ids, "band_power": result}
    assert set(groups["64"]["coherent_sum_rows_zero_based"]) < set(groups["256"]["coherent_sum_rows_zero_based"])

    grid, mask, _ = frequency_grid_and_mask(obs)
    grid_hash = hashlib.sha256(np.flatnonzero(mask).astype("<i8").tobytes()).hexdigest()
    p13 = read_json(SHARED / "p1.3-observation-contract/verification.json")
    np.testing.assert_equal(grid_hash, p13["frequency_grid"]["retained_indices_sha256"])
    retained = np.count_nonzero(mask)
    np.testing.assert_equal(retained, obs["frequency_mask"]["retained_bins"])
    return {
        "status": "pass_frozen_launch_inputs",
        "pilot_config_sha256": digest(CONFIG),
        "p1_acceptance_manifest_sha256": digest(SHARED / "p1.8-acceptance/acceptance.json"),
        "shared_config_sha256": hashes,
        "catalogue_sha256": file_hash,
        "upstream_commit": config["upstream_commit"],
        "reference_fit": config["reference_fit"],
        "orbit_file_sha256": verify_orbit(obs),
        "segment_start_seconds_relative_to_campaign": 0,
        "phase_policy": config["phase_policy"],
        "theta_code": dict(zip(theta.names, theta.injection)),
        "retained_index_sha256": grid_hash,
        "expected_shapes": {"xyz_hz": [obs["raw_samples_per_segment"], 3],
                            "frequency_hz": [int(retained)], "coefficients": [int(retained), 3],
                            "csd": [int(retained), 3, 3]},
        "source_groups": groups
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--block-size", type=int, default=262144)
    args = parser.parse_args()
    if args.block_size < 1:
        parser.error("--block-size must be positive")
    config = read_json(CONFIG)
    cat = read_json(ROOT / config["shared_configs"]["catalogue"])
    path = args.catalogue or ROOT / cat["local_path"]
    print(json.dumps(freeze(path, args.block_size), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
