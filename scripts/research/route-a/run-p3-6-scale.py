#!/usr/bin/env python3
"""Measure an eight-day, expanded-frequency pilot without altering the frozen P3.3 cohort."""

import argparse
import importlib
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import h5py
import numpy as np

from pilot_inputs import ROOT, UPSTREAM, digest, read_json, require
from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask
from sgwb_diffusion.physics.dwd import SangriaBinary
from sgwb_diffusion.physics.foreground import frequency_band_indices
from sgwb_diffusion.likelihoods.gaussian import spectrum_components

FIT = importlib.import_module("run-p3-5-diagnostic-fits")
ENSEMBLE = importlib.import_module("run-p2-6-ensemble")
SELECT = importlib.import_module("freeze-p2-1-pilot")
CONFIG = FIT.CONFIG.with_name("p3.6-independent-injections.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quadratures", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    config = read_json(CONFIG)["scale_trial"]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    p33 = FIT.ROUTE / "p3.3-matched-control"
    p33_report = read_json(p33 / "verification.json")
    raw = args.quadratures or ROOT / read_json(FIT.CONFIG.with_name("p3.4-matched-likelihood.json"))["local_source_quadratures"]
    require(digest(raw) == p33_report["artifacts"]["source-quadratures.npz"]["sha256"], "Wrong base quadratures")
    old = FIT.read_npz(raw)
    cat = read_json(FIT.SHARED / "catalogue.json")
    catalogue = ROOT / cat["local_path"]
    require(catalogue.stat().st_size == cat["file_size_bytes"]
            and digest(catalogue) == cat["sha256"] == p33_report["catalogue_sha256"], "Wrong Sangria catalogue")
    existing = old["rows_zero_based"]
    intervals = config["source_extension_intervals_hz"]
    quota = config["new_sources_per_interval"]
    with h5py.File(catalogue) as data:
        dataset = data[cat["dataset"]]
        candidates, available = SELECT.choose_rows(dataset, intervals, 2 * quota,
                                                   config["selection_seed"], 262144)
        extra = [pool[~np.isin(pool, existing)][:quota] for pool in candidates]
        require(all(len(pool) == quota for pool in extra), "Insufficient disjoint extension sources")
        rows = np.concatenate((existing, *extra))
        order = np.argsort(rows)
        records = dataset[rows[order], 0][np.argsort(order)]

    obs = read_json(FIT.SHARED / "observation.json")
    recipe = read_json(FIT.CONFIG.with_name("p2.6-ensemble-validation.json"))
    recipe["days_one_based"] = days = config["days_one_based"]
    orbit = read_json(UPSTREAM / "reference/data_manifest.json")
    track = obs["cases"]["fit_081"]["orbit_dir_template"]
    orbit_hashes = {}
    for day in days:
        for prefix in ("SCP", "SCV"):
            for craft in (1, 2, 3):
                name = f"{track.format(chunk1=day)}/{prefix}{craft}.dat"
                orbit_hashes[name] = digest(UPSTREAM / name)
                require(orbit_hashes[name] == orbit[name]["sha256"], f"Orbit changed: {name}")
    full, keep, _ = frequency_grid_and_mask(obs)
    grid = full[keep]
    lower, upper = config["frequency_hz"]
    mask = (grid >= lower) & (grid <= upper)
    frequency = grid[mask]
    fidx = np.searchsorted(frequency, old["frequency_hz"])
    np.testing.assert_array_equal(frequency[fidx], old["frequency_hz"])
    added = np.count_nonzero(frequency > old["frequency_hz"][-1])
    p37 = read_json(FIT.ROUTE / "p2.7-p3-handoff/verification.json")
    data_ref = p37["response_tables"]
    path = UPSTREAM / data_ref["upstream_path"]
    require(digest(path) == data_ref["sha256"], "Wrong author response tables")
    with h5py.File(path) as data:
        np.testing.assert_array_equal(data["frequency"][:], grid)
        tables = {key: data[f"tables/{key}"][:][mask] for key in ("response", "acc_transfer", "oms_transfer")}
        factor = float(data.attrs["likelihood_factor"])
    p2 = FIT.read_npz(FIT.ROUTE / "p2.7-p3-handoff/p3-engineering-inputs.npz")
    np.testing.assert_equal(factor, float(p2["likelihood_factor"]))
    for key, table in tables.items():
        np.testing.assert_array_equal(table[fidx], p2[key])

    basis, by_day, phase_probe = ENSEMBLE.build_basis(recipe, obs, grid, mask,
                                                      list(map(SangriaBinary.from_record, records)))
    core = basis[:len(existing), :, :len(old["days_one_based"]), fidx, :]
    replay = float(np.max(np.abs(core - old["basis_cosine_sine"])) / np.max(np.abs(old["basis_cosine_sine"])))
    require(replay <= recipe["response_reference_tolerance"], "Original basis failed replay")
    edges = old["band_edges_hz"]
    band = frequency_band_indices(records["Frequency"], edges)
    populated = np.unique(band)
    q = np.stack([ENSEMBLE.analytic_csd(basis[band == b]) for b in populated])
    keep_core = np.arange(len(rows)) < len(existing)
    q_core = np.stack([ENSEMBLE.analytic_csd(basis[(band == b) & keep_core]) for b in populated])
    require(np.isfinite(q).all(), "Invalid expanded CSD")
    p15 = read_json(FIT.ROUTE.parent / "shared/p1.5-foreground-reweighting/verification.json")
    w = np.asarray(p15["scaling_checks"]["figure_8_injection"]["amplitude_weights"])[populated] ** 2
    full_csd, old_csd = np.einsum("b,bdfij->dfij", w, q), np.einsum("b,bdfij->dfij", w, q_core)
    deltas = {}
    for key, use in (("original_frequency_band", frequency <= old["frequency_hz"][-1]),
                     ("added_high_frequency_band", frequency > old["frequency_hz"][-1])):
        f = full_csd[:, use]
        g = old_csd[:, use]
        deltas[key] = float(np.max(np.linalg.norm((f-g).reshape(len(days), -1), axis=1)
                                  / np.linalg.norm(f.reshape(len(days), -1), axis=1)))
    guard_only = np.isin(rows, extra[-1])
    cos_sin = basis[guard_only] * np.asarray(p15["scaling_checks"]["figure_8_injection"]["amplitude_weights"])[band[guard_only]][:,None,None,None,None]
    guard_csd = ENSEMBLE.analytic_csd(cos_sin)
    upper_band = frequency >= 0.007
    guard_fraction = float(np.linalg.norm(guard_csd[:,upper_band]) / np.linalg.norm(full_csd[:,upper_band]))
    theta = p2["injection_code"]
    peak = 10**theta[-1]
    sw = spectrum_components(frequency, theta)[-1]
    above = frequency > peak
    require(np.count_nonzero(above) > 0 and np.all(np.diff(sw[above]) < 0), "No declining side of the injected peak")
    archive = out / "expanded-response.npz"
    arrays = dict(frequency_hz=frequency, days_one_based=np.asarray(days), rows_zero_based=rows,
                  source_band_index=band, band_edges_hz=edges, populated_band_index=populated,
                  unweighted_left_csd_by_band=q, original_band_indices=fidx, **tables)
    np.savez_compressed(archive, **arrays)
    with np.load(archive, allow_pickle=False) as saved:
        for key, array in arrays.items():
            np.testing.assert_array_equal(saved[key], array)
    evidence = {
        "status": "pass_measured_expanded_scale_engineering_trial", "implementation_sha256": digest(Path(__file__)),
        "config_sha256": digest(CONFIG), "base_quadratures_sha256": digest(raw), "orbit_sha256": orbit_hashes,
        "catalogue_sha256": cat["sha256"], "author_tables_sha256": data_ref["sha256"],
        "source_count": len(rows), "base_source_count": len(existing), "days": days,
        "source_extension": [{"interval_hz": interval, "eligible": int(num), "rows": pool.tolist()}
                             for interval, num, pool in zip(intervals, available, extra, strict=True)],
        "frequency_bins": len(frequency), "added_frequency_bins": int(added),
        "endpoints_hz": frequency[[0,-1]].tolist(), "injected_peak_hz": peak,
        "bins_above_peak": int(above.sum()), "sw_last_bin_over_peak_power": float(sw[-1] / sw.max()),
        "old_basis_relative_peak_error": replay, "direct_phase_check_error": phase_probe,
        "foreground_change_over_expanded_norm": deltas, "upper_guard_contribution_over_expanded_norm": guard_fraction,
        "basis_seconds_per_day": by_day, "wall_seconds": perf_counter() - start,
        "platform": platform.platform(), "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                  / (2**20 if sys.platform == "darwin" else 2**10),
        "artifact": {"name": archive.name, "sha256": digest(archive), "bytes": archive.stat().st_size},
    }
    (out / "verification.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out}", flush=True)


if __name__ == "__main__":
    main()
