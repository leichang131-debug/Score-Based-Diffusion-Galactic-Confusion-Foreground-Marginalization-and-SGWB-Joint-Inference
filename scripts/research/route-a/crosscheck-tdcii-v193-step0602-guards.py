#!/usr/bin/env python3
"""Independently reduce the guard archives and recalculate the retained source power."""

import argparse
from pathlib import Path
import json

import numpy as np

from verify_tdcii_p2_pilot import ROOT, digest, file_digest, read
from sgwb_diffusion.physics.foreground import frequency_band_indices, source_power


def verify(args):
    cfg = read(args.config)
    guards = read(args.results / "guards.json")
    selection = read(args.results / "selection.json")
    check = ROOT / "configs/research/shared/tdcii-p1-input-contract.json"
    source = read(check)
    catalogue = ROOT / source["data_roots"]["local_training"] / "ComponentParameters" / source["catalogue_members"]["full"]
    expected = read(ROOT / cfg["legacy_p2_calibration"])["catalogue_sha256"]["full"]
    if file_digest(catalogue) != expected:
        raise ValueError("Wrong TDC II catalogue digest")
    table = np.load(catalogue, mmap_mode="r", allow_pickle=False)
    cache = ROOT / "runs/route-a/tdcii-p2-convergence/spectral-levels.npz"
    if file_digest(cache) != read(ROOT / cfg["legacy_p2_convergence"])["artifact_sha256"]:
        raise ValueError("Wrong P2.5 selection archive")
    results = {}
    archive = args.results / "guard-spectra.npz"
    if file_digest(archive) != guards["guard_spectra_sha256"]:
        raise ValueError("Guard archive digest mismatch")
    config_sha = file_digest(args.config)
    if any(r["protocol_sha256"] != config_sha for r in (guards, selection)):
        raise ValueError("Wrong 06.0.2 protocol")
    with np.load(archive, allow_pickle=False) as data, np.load(cache, allow_pickle=False) as original:
        frequency = data["frequency_hz"]
        regions = read(ROOT / "configs/research/route-a/tdcii-p2-convergence.json")["regions_hz"]
        canonical = original["recommended_global_row_ids"]
        if np.unique(canonical).size != canonical.size:
            raise ValueError("Duplicate row in power retention roster")
        bands = data["band_edges_hz"]
        table_freq = table[canonical, 1]
        weights = source_power(table[canonical, 0], table[canonical, 4])
        powers = np.bincount(frequency_band_indices(table_freq, bands), weights=weights, minlength=len(bands)-1)
        np.testing.assert_allclose(powers, data["selected_uncut_band_power"], atol=0, rtol=3e-13)
        min_capture = float(np.min(powers / data["base_band_power"]))
        if min_capture < cfg["calibration_band_power_retention_floor"]:
            raise ValueError("Per-band retained power is below the frozen floor")
        ids = data["full_width_guard_source_rows"]
        chosen = data["selected_guard_source_rows"]
        np.testing.assert_array_equal(chosen, original["recommended_guarded_row_ids"])
        if np.unique(ids).size != ids.size or np.unique(chosen).size != chosen.size:
            raise ValueError("Duplicate carrier-window row")
        if (digest(ids,"<i8") != guards["source_pool"]["widest_ordered_source_id_sha256"]
                or digest(chosen,"<i8") != guards["source_pool"]["selected_ids_sha256"]):
            raise ValueError("Carrier-window ID digest mismatch")
        for name in cfg["parameter_points"]:
            for item in ("carrier", "radius"):
                levels = data[name+"__"+item+"_csd"]
                singular = np.linalg.eigvalsh(levels)
                scale = np.abs(levels).max()
                if np.max(abs(levels - levels.conj().swapaxes(-1, -2))) > 3e-13*scale:
                    raise ValueError("Non-Hermitian CSD")
                if min(singular.ravel()) < -3e-13*scale or not np.isfinite(singular).all():
                    raise ValueError("Phase covariance should be positive semidefinite")
                maxes = []
                for j in range(1, len(levels)):
                    worst = 0.0
                    for lo, hi in regions.values():
                        mask = (lo <= frequency) & (frequency < hi)
                        observed = levels[j][:, mask]
                        delta = observed - levels[j-1][:, mask]
                        reference = np.linalg.norm(observed.diagonal(axis1=-2, axis2=-1).reshape(2,-1), axis=1)
                        d = delta.diagonal(axis1=-2, axis2=-1).reshape(2,-1)
                        u, v = np.triu_indices(3, 1)
                        d_mutual = delta[:, :, u, v].reshape(2,-1)
                        worst = max(
                            worst,
                            float(np.max(np.linalg.norm(d, axis=1) / reference)),
                            float(np.linalg.norm(d[1]-d[0]) / max(reference)),
                            float(np.max(np.linalg.norm(d_mutual, axis=1) / reference)),
                        )
                    maxes.append(worst)
                np.testing.assert_allclose(maxes, [r["worst"] for r in guards["comparison"][name][item+"_expansions"]],
                                           atol=0, rtol=3e-14)
                changes = cfg["required_successive_expansions"]
                if max(maxes[-changes:]) > cfg["relative_spectrum_tolerance"]:
                    raise ValueError("Last successive nested expansions require follow-up")
                results[name+"_"+item] = maxes
    raw_selection = args.results / "duration-selection-changes.npz"
    if file_digest(raw_selection) != selection["duration_selection_changes_sha256"]:
        raise ValueError("Bright selection archive digest mismatch")
    with np.load(raw_selection, allow_pickle=False) as d:
        for k in ("added", "removed"):
            ids = d[k+"_ids"]
            guard_ids = d[k+"_in_50_microhertz"]
            if (digest(ids, "<i8") != selection[k+"_ordered_id_sha256"]
                    or np.unique(ids).size != ids.size
                    or len(ids) != selection["fixed_vs_reselected_"+k+"_ids"]
                    or len(guard_ids) != selection[k+"_50_microhertz_guard_rows"]
                    or not np.all(np.isin(guard_ids, ids))):
                raise ValueError(f"Invalid duration selection membership for {k}")
    return {
        "passed": guards["passed"] and selection["passed"],
        "protocol_sha256": config_sha,
        "input_report_sha256": {k: file_digest(args.results / f"{k}.json") for k in ("guards","selection")},
        "recomputed_retained_source_frame_power_minimum": min_capture,
        "recomputed_nested_expansion_relative_maxima": results,
        "hermitian_positive_semidefinite_all_levels": True,
        "verified_duration_selection_added_removed_ids": True,
        "scope": "Independent reductions of the registered arrays and source-frame power via actual row IDs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=ROOT/"configs/research/route-a/tdcii-v193-step0602-guards.json")
    args = parser.parse_args()
    receipt = verify(args)
    with (args.results/"guard-crosscheck.json").open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(receipt["passed"])


if __name__ == "__main__":
    main()
