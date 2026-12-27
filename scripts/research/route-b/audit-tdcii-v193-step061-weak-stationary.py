#!/usr/bin/env python3
"""Diagnose weak stationary covariance blocks of the frozen five-bin anchor."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import runpy

import numpy as np

from tdcii_v193_step061_stationary import direct_stationary_covariance, stationary_multiplier


CONFIG = Path("configs/research/route-b/v193-step061/protocol.json")
SPECTRA = Path("results/research/route-b/v193-step0603/spectral-tables.npz")
REFERENCE = Path("scripts/research/route-b/verify-tdcii-v193-step0603-reference.py")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def report(protocol):
    config = json.loads(protocol.read_bytes())
    expected = config["pinned_repository_sha256"][SPECTRA.as_posix()]
    if digest(SPECTRA) != expected:
        raise ValueError("Stationary spectral input differs from the frozen registration")
    layout = config["layout"]
    bins = np.asarray(layout["projection_fft_bins"])
    theta = np.asarray(config["covariance_points"]["anchor"])
    with np.load(SPECTRA, allow_pickle=False) as data:
        spectrum = stationary_multiplier(layout, data, theta)
    reference = runpy.run_path(str(REFERENCE))["dense_band_periodic"]
    dense = reference(spectrum, layout["raw_samples_per_day"], layout["fft_samples"], bins)
    selected = direct_stationary_covariance(bins, layout, spectrum)
    norm = float(np.linalg.norm(dense))
    residual = selected - dense
    origin = layout["full_fft_bin_inclusive"][0]
    edges = config["comparisons"]["covariance_slab_edges_full_relative"]
    packed = np.arange(len(dense)).reshape(layout["days"], len(bins), 6)
    groups = {
        (day, slab): packed[day, (bins-origin >= lo) & (bins-origin < hi)].ravel()
        for day in range(layout["days"])
        for slab, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True))
    }
    detail = []
    for (day_a, slab_a), rows in groups.items():
        for (day_b, slab_b), cols in groups.items():
            part = np.ix_(rows, cols)
            difference = float(np.linalg.norm(residual[part]))
            target = float(np.linalg.norm(dense[part]))
            detail.append({
                "day_frequency_slabs": [day_a, slab_a, day_b, slab_b],
                "cross_day": day_a != day_b, "cross_frequency_slab": slab_a != slab_b,
                "reference_frobenius": target, "residual_frobenius": difference,
                "block_local_relative": difference / target if target else None,
                "full_covariance_scaled_residual": difference / norm,
            })
    gate = config["acceptance"]["covariance_relative_frobenius_max"]
    local_exceeds = [row for row in detail
                     if row["block_local_relative"] is not None and row["block_local_relative"] > gate]
    return {
        "scope": "Numerical diagnostic only, stationary covariance without Galactic foreground",
        "protocol_sha256": digest(protocol),
        "spectra_sha256": expected, "dense_reference_sha256": digest(REFERENCE),
        "methods": ["Registered explicit spectral parity Gram evaluated at the five selected bins", "Selected operator on unit vectors"],
        "fft_bins": bins.tolist(), "anchor_theta": theta.tolist(),
        "reference_full_frobenius": norm, "whole_window_relative_frobenius": float(np.linalg.norm(residual))/norm,
        "gate": gate, "blocks_exceeding_local_relative_gate": len(local_exceeds),
        "max_local_relative_of_all_blocks": max(row["block_local_relative"] or 0 for row in detail),
        "max_residual_of_all_blocks_scaled_by_full_norm": max(row["full_covariance_scaled_residual"] for row in detail),
        "max_reference_of_local_exceeders_scaled_by_full_norm": max(
            (row["reference_frobenius"] / norm for row in local_exceeds), default=0.),
        "blocks": detail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.protocol)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
