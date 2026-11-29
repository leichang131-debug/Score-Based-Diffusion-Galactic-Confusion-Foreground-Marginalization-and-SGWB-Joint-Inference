#!/usr/bin/env python3
"""Test nested carrier-frequency guards for the frozen four-day pilot."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import h5py
import numpy as np

from pilot_inputs import MANIFEST, ROOT, UPSTREAM, digest, elapsed, read_json, require
from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask, td_segment_spectra
from sgwb_diffusion.physics.dwd import SangriaBinary, simulate_td_dwd_xyz
from sgwb_diffusion.physics.foreground import source_amplitude_weights, source_power


CONFIG = ROOT / "configs/research/route-a/p2.4-frequency-guard.json"
RESULTS = ROOT / "results/research"
BASE = RESULTS / "route-a/p2.3-256-source-multiday"
SHARED = ROOT / "configs/research/shared"
BLOCK = 262144


def guard_intervals(config):
    lo, hi = config["base_source_carrier_range_microhz"]
    widths = config["guard_half_widths_microhz"]
    require(widths[0] == 0 and all(a < b for a, b in zip(widths, widths[1:])), "Unordered guards")
    return np.asarray([[(lo - b, lo - a), (hi + a, hi + b)]
                       for a, b in zip(widths, widths[1:])], dtype=float) / 1e6


def select_shells(path, catalogue, edges, weights, intervals, quota):
    bands = intervals.reshape(-1, 2)
    candidates = [np.empty(0, dtype=np.int64) for _ in bands]
    powers = [np.empty(0) for _ in bands]
    counts = np.zeros(len(bands), dtype=np.int64)
    total = np.zeros(len(bands), dtype=float)
    rows = []
    with h5py.File(path) as h5:
        cat = h5[catalogue["dataset"]]
        require(cat.shape == (catalogue["expected_rows"], 1), "Unexpected catalogue shape")
        for start in range(0, len(cat), BLOCK):
            block = cat[start:start + BLOCK, 0]
            f = block["Frequency"]
            for i, (lo, hi) in enumerate(bands):
                selected = np.flatnonzero((f >= lo) & (f < hi))
                if not selected.size:
                    continue
                x = block[selected]
                w = source_amplitude_weights(x["Frequency"], edges, weights)
                p = source_power(x["Amplitude"] * w, x["Inclination"])
                counts[i] += len(selected)
                total[i] += p.sum()
                combined = np.concatenate((candidates[i], start + selected))
                combined_power = np.concatenate((powers[i], p))
                order = np.lexsort((combined, -combined_power))[:quota]
                candidates[i], powers[i] = combined[order], combined_power[order]
        for i, (lo, hi) in enumerate(bands):
            ids = np.sort(candidates[i])
            binaries = []
            for record in cat[ids, 0] if len(ids) else []:
                binary = SangriaBinary.from_record(record)
                weight = float(source_amplitude_weights(binary.frequency, edges, weights))
                binaries.append(replace(binary, amplitude=binary.amplitude * weight))
            rows.append((ids, binaries, {"interval_hz": [lo, hi], "eligible": int(counts[i]),
                                        "rows_zero_based": ids.tolist(),
                                        "total_weighted_power": float(total[i]),
                                        "selected_weighted_power": float(powers[i].sum())}))
    return rows


def compare(a, b, bins):
    delta = a[:, bins] - b[:, bins]
    base = b[:, bins]
    result = {}
    for name, ix, jx in (("auto", [0, 1, 2], [0, 1, 2]), ("cross", [0, 0, 1], [1, 2, 2])):
        x, y = delta[..., ix, jx], base[..., ix, jx]
        norm = np.linalg.norm(y, axis=(1, 2))
        require(np.all(norm > 0), "A reference spectrum has zero norm")
        ratios = np.linalg.norm(x, axis=(1, 2)) / norm
        result[name] = {"relative_by_day": ratios.tolist(), "max_relative": float(ratios.max())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config, p21 = read_json(CONFIG), read_json(MANIFEST)
    p23 = read_json(BASE / "verification.json")
    require(p23["input"]["p2_1_manifest_sha256"] == digest(MANIFEST)
            and p23["input"]["days"] == config["days"]
            and p23["input"]["reference_fit"] == config["reference_fit"]
            and p23["input"]["source_count"] == 256, "P2.3 provenance mismatch")
    obs = read_json(SHARED / "observation.json")
    catalogue = read_json(SHARED / "catalogue.json")
    p15code = SHARED / "foreground-reweighting.json"
    p15 = read_json(RESULTS / "shared/p1.5-foreground-reweighting/verification.json")
    require(digest(p15code) == p15["calibration_config_sha256"] == p21["shared_config_sha256"]["foreground"]
            and digest(SHARED / "observation.json") == p21["shared_config_sha256"]["observation"]
            and digest(SHARED / "catalogue.json") == p21["shared_config_sha256"]["catalogue"],
            "Shared configuration changed")
    path = args.catalogue or ROOT / catalogue["local_path"]
    require(digest(path) == p21["catalogue_sha256"] == p15["catalogue_sha256"], "Unexpected catalogue")
    baseline = BASE / "multiday-coefficients.npz"
    require(digest(baseline) == p23["artifacts"][baseline.name]["sha256"], "Baseline evidence changed")
    with np.load(baseline, allow_pickle=False) as data:
        frequency, coefficients = data["frequency_hz"], data["coefficients"]
    grid, mask, _ = frequency_grid_and_mask(obs)
    np.testing.assert_array_equal(frequency, grid[mask])
    require(coefficients.shape == (len(config["days"]), len(frequency), 3), "Invalid baseline shape")
    intervals = guard_intervals(config)
    edges = np.asarray(read_json(p15code)["calibration_band_edges_hz"])
    weights = np.asarray(p15["scaling_checks"]["figure_8_injection"]["amplitude_weights"])
    require(intervals.min() >= edges[0] and intervals.max() <= edges[-1], "Guard outside calibrated support")
    shells, scan_seconds = elapsed(select_shells, path, catalogue, edges, weights,
                                    intervals, config["max_sources_per_shell_side"])
    all_rows = [int(x) for ids, _, _ in shells for x in ids]
    core_rows = p21["source_groups"]["256"]["coherent_sum_rows_zero_based"]
    require(len(all_rows) == len(set(all_rows)) and not set(all_rows).intersection(core_rows),
            "Guard sources overlap")

    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit
        case = obs["cases"][config["reference_fit"]]
        orbits = [Orbit(OrbitDir=str(UPSTREAM / case["orbit_dir_template"].format(chunk1=day)),
                        pn_order=case["pn_order"]) for day in config["days"]]
    for key, sha in p23["input"]["orbit_file_sha256"].items():
        require(digest(UPSTREAM / key) == sha, f"Orbit changed: {key}")

    cumulative = [coefficients]
    levels = []
    for i, width in enumerate(config["guard_half_widths_microhz"][1:]):
        _, left, left_meta = shells[2 * i]
        _, right, right_meta = shells[2 * i + 1]
        increment, timings = [], []
        for day, orbit in zip(config["days"], orbits):
            origin = (day - 1) * obs["segment_seconds"]
            with redirect_stdout(sys.stderr):
                xyz, seconds = elapsed(simulate_td_dwd_xyz, orbit, left + right, origin, obs)
            f, coeff, _ = td_segment_spectra(xyz, obs)
            np.testing.assert_array_equal(f, frequency)
            require(np.isfinite(coeff).all(), "Invalid guard FFT")
            increment.append(coeff)
            timings.append(seconds)
        cumulative.append(cumulative[-1] + np.stack(increment))
        levels.append({"half_width_microhz": width, "low_shell": left_meta, "high_shell": right_meta,
                       "source_count": len(core_rows) + sum(len(s[0]) for s in shells[:2 * (i + 1)]),
                       "response_seconds_by_day": timings})
        print(f"{width} microhertz guard complete", file=sys.stderr, flush=True)
    coeffs = np.stack(cumulative)
    matrices = coeffs.conj()[..., :, None] * coeffs[..., None, :]
    require(np.isfinite(matrices).all(), "Invalid cumulative CSDs")
    freq_microhz = frequency * 1e6
    regions = {name: (freq_microhz >= lo) & (freq_microhz < hi)
               for name, (lo, hi) in config["regions_microhz"].items()}
    comparisons = []
    for i, entry in enumerate(levels):
        comparisons.append({"from_microhz": config["guard_half_widths_microhz"][i],
                            "to_microhz": entry["half_width_microhz"],
                            "regions": {key: compare(matrices[i + 1], matrices[i], bins)
                                        for key, bins in regions.items()}})
    # Report a pilot band only if both auto and complex cross norms stabilize.
    tail = comparisons[-config["required_final_expansions_within_tolerance"]:]
    allowed = {name: all(row["regions"][name][kind]["max_relative"] <= config["relative_tolerance"]
                         for row in tail for kind in ("auto", "cross"))
               for name in regions}
    recommended_mask = np.zeros(len(frequency), dtype=bool)
    if allowed["core"]:
        for name in regions:
            if allowed[name]:
                recommended_mask |= regions[name]
    indices = np.flatnonzero(recommended_mask)
    p = out / "guard-coefficients.npz"
    np.savez_compressed(p, frequency_hz=frequency, coefficients=coeffs,
                        guard_half_widths_microhz=config["guard_half_widths_microhz"],
                        recommended_mask=recommended_mask)
    with np.load(p, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["coefficients"], coeffs)
        np.testing.assert_array_equal(archive["recommended_mask"], recommended_mask)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss /= 2**20 if platform.system() == "Darwin" else 2**10
    report = {
        "status": "pilot_band_identified" if len(indices) else "pilot_band_not_yet_stable",
        "execution": {"system": platform.system(), "machine": platform.machine(), "backend": "cpu_numpy"},
        "reference_fit": config["reference_fit"], "days": config["days"],
        "config_sha256": digest(CONFIG), "p2_3_coefficients_sha256": digest(baseline),
        "p2_1_manifest_sha256": digest(MANIFEST), "catalogue_sha256": catalogue["sha256"],
        "base_source_count": len(core_rows), "original_mask_bins": len(frequency),
        "shell_selection": "highest weighted source-frame power in each shell side, tie by row",
        "guard_levels": levels, "relative_tolerance": config["relative_tolerance"],
        "required_final_expansions_within_tolerance": len(tail),
        "incremental_comparisons": comparisons,
        "zero_to_maximum_guard_comparison": {
            key: compare(matrices[-1], matrices[0], bins) for key, bins in regions.items()},
        "region_bins": {key: int(bins.sum()) for key, bins in regions.items()},
        "region_pass": allowed, "recommended_bins": len(indices),
        "recommended_frequency_hz": [float(frequency[i]) for i in indices[[0, -1]]] if len(indices) else [],
        "recommended_index_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
        "timing": {"catalogue_scan_seconds": scan_seconds, "wall_seconds": time.perf_counter() - start,
                   "peak_rss_mib": rss},
        "artifact": {"file": p.name, "sha256": digest(p), "bytes": p.stat().st_size},
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: {out}/verification.json")


if __name__ == "__main__":
    main()
