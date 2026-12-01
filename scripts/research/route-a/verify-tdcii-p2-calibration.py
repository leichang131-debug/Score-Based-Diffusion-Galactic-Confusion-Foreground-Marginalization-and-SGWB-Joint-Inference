#!/usr/bin/env python3
"""Validate source-frame power calibration on the bright-excluded TDC II catalogue."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from verify_tdcii_p2_pilot import ROOT, SHARED, CONFIG, file_digest, frozen_inputs, read
from sgwb_diffusion.physics.foreground import (
    band_amplitude_weights, frequency_band_indices, source_power, target_band_power,
)


def scan(table, bright, edges, batch=400000):
    bands = len(edges) - 1
    counts = np.zeros(bands, dtype=np.int64)
    power = np.zeros(bands)
    squared = np.zeros(bands)
    largest = np.zeros(bands)
    bright = np.sort(bright)
    maximum_frequency = 0.0
    for start in range(0, len(table), batch):
        rows = table[start:start + batch]
        indices = frequency_band_indices(rows[:, 1], edges)
        eligible = (indices >= 0) & (indices < bands)
        excluded = bright[np.searchsorted(bright, start):np.searchsorted(bright, start + len(rows))]
        eligible[excluded - start] = False
        inclination, amplitude = rows[eligible, 4], rows[eligible, 0]
        source = source_power(amplitude, inclination)
        if not np.all(np.isfinite(source) & (source > 0)):
            raise ValueError("Invalid source power")
        labels = indices[eligible]
        if labels.size:
            maximum_frequency = max(maximum_frequency, float(np.max(rows[eligible, 1])))
        counts += np.bincount(labels, minlength=bands)
        power += np.bincount(labels, weights=source, minlength=bands)
        squared += np.bincount(labels, weights=source**2, minlength=bands)
        for i in range(bands):
            largest[i] = max(largest[i], np.max(source[labels == i], initial=0))
    return counts, power, squared, largest, maximum_frequency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    begin = perf_counter()
    config, handoff, inputs, table, bright = frozen_inputs(args.bright_map)
    calibration = config["calibration"]
    reference_path = ROOT / calibration["reference_config"]
    reference = read(reference_path)
    edges = np.array(calibration["bands_hz"])
    counts, power, squared, largest, maximum_frequency = scan(table, bright, edges)
    effective = np.divide(power**2, squared, out=np.zeros_like(power), where=squared > 0)
    supported = ((counts >= calibration["minimum_sources"])
                 & (effective >= calibration["minimum_effective_sources"]))
    if not np.any(supported):
        raise ValueError("No supported calibration bands")
    bright_counts = np.histogram(table[bright, 1], edges)[0]

    # TDIFly applies 2A times [(1+mu²)/2, -i mu]. Sample the two
    # phase quadratures directly to check the shared source-power convention.
    probe = table[handoff["initial_full_catalogue_rows_zero_based"]]
    mu = np.cos(probe[:, 4])[:, None]
    a = probe[:, :1]
    phase = 2 * np.pi * np.arange(64) / 64
    plus = a * (1 + mu**2) * np.cos(phase)
    cross = 2 * a * mu * np.sin(phase)
    phase_mean = 0.5 * np.mean(plus**2 + cross**2, axis=1)
    polarization_error = np.max(np.abs(phase_mean / source_power(a[:, 0], probe[:, 4]) - 1))
    tolerance = calibration["relative_power_error"]
    if polarization_error > tolerance:
        raise ValueError("Source power does not match direct polarization quadrature")

    parameters = read(ROOT / inputs["parameter_contract"])["parameters"]
    foreground = [p for p in parameters if p["component"] == "galactic_dwd"]
    hubble = reference["target_hubble_s_inv"]
    f0 = reference["target_reference_frequency_hz"]
    cases = {}
    for label in calibration["param_points"]:
        edits = reference["interior_cases_code"].get(label, {})
        theta = [edits.get(p["name"], p["injection_code"]) for p in foreground]
        for value, parameter in zip(theta, foreground):
            low, high = parameter["prior_bounds_code"]
            if not low <= value <= high:
                raise ValueError("Calibration point outside contract")
        target = target_band_power(edges, theta, hubble, f0, reference["target_quadrature_order"])
        log_a1, alpha1, log_a2, alpha2 = theta

        def direct(f):
            x = f / f0
            return ((3 * hubble**2 / (4 * np.pi**2)) * f**-3
                    * 10**log_a1 * x**alpha1 / (1 + 10**log_a2 * x**alpha2))

        check = np.array([quad(direct, a, b, epsabs=0, epsrel=1e-12)[0]
                          for a, b in zip(edges[:-1], edges[1:])])
        weights = band_amplitude_weights(target[supported], power[supported])
        error = float(np.max(np.abs(power[supported] * weights**2 / check[supported] - 1)))
        if error > tolerance:
            raise ValueError("Reweighted band power missed independent integral")
        cases[label] = {"theta_gb": theta, "target_band_power": target.tolist(),
                        "amplitude_weights_supported_bands_only": weights.tolist(),
                        "max_relative_error_vs_independent_integral": error}

    report = {"status": "pass_source_frame_only" if np.all(supported)
              else "blocked_full_band_source_support",
              "pilot_config_sha256": file_digest(CONFIG), "reference_sha256": file_digest(reference_path),
              "bands_hz": edges.tolist(), "catalogue_scan_rows": len(table),
              "bright_exclusion_rows": len(bright), "band_bright_counts": bright_counts.tolist(),
              "band_source_counts_after_exclusion": counts.tolist(),
              "supported_band_indices": np.flatnonzero(supported).tolist(),
              "low_support_band_indices": np.flatnonzero(~supported & (counts > 0)).tolist(),
              "empty_band_indices": np.flatnonzero(counts == 0).tolist(),
              "highest_surviving_carrier_hz_within_scanned_band": maximum_frequency,
              "band_catalogue_power": power.tolist(), "power_effective_sources": effective.tolist(),
              "maximum_single_source_power_fraction": [
                  float(a / b) if b > 0 else None for a, b in zip(largest, power)],
              "polarization_power_relative_error": float(polarization_error),
              "cases": cases, "wall_seconds_including_catalogue_digest": perf_counter() - begin}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
