#!/usr/bin/env python3
"""Validate band reweighting of the pinned Sangria DWD population."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.integrate import quad


ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs/research/shared"
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM)]

from py_code.parameters import H0
from sgwb_diffusion.physics.dwd import SangriaBinary
from sgwb_diffusion.physics.foreground import (
    band_amplitude_weights, frequency_band_indices, source_amplitude_weights,
    source_power, target_band_power,
)
from sgwb_diffusion.physics.parameters import ParameterContract


GB_NAMES = ("log_A1", "alpha1", "log_A2", "alpha2")
BLOCK_SIZE = 262144


def read_json(path):
    return json.loads(path.read_text())


def blocks(cat):
    for first in range(0, len(cat), BLOCK_SIZE):
        yield first, cat[first:first + BLOCK_SIZE, 0]


def catalogue_summary(cat, edges, config):
    count = np.zeros(len(edges) - 1, dtype=np.int64)
    power = np.zeros(len(count))
    square = np.zeros(len(count))
    for _, block in blocks(cat):
        band = frequency_band_indices(block["Frequency"], edges)
        if np.any(band < 0) or np.any(band >= len(count)):
            raise ValueError("Coverage audit bands do not span the pinned catalogue")
        p = source_power(block["Amplitude"], block["Inclination"])
        count += np.bincount(band, minlength=len(count))
        power += np.bincount(band, weights=p, minlength=len(count))
        square += np.bincount(band, weights=p**2, minlength=len(count))
    assert count.sum() == len(cat)
    effective = np.divide(power**2, square, out=np.zeros_like(power), where=square > 0)
    rows = []
    for i, n in enumerate(count):
        if n == 0:
            status = "empty"
        elif (n < config["pilot_minimum_sources_per_calibration_band"]
              or effective[i] < config["pilot_minimum_power_effective_sources"]):
            status = "sparse"
        else:
            status = "meets_pilot_thresholds"
        rows.append({"lower_hz": float(edges[i]), "upper_hz": float(edges[i + 1]),
                     "source_count": int(n), "source_power": float(power[i]),
                     "power_effective_sources": float(effective[i]), "status": status})
    return rows, power, count


def validate_target(config, edges, theta, targets):
    errors = []
    hubble = config["target_hubble_s_inv"]
    reference = config["target_reference_frequency_hz"]

    def independent_integral(lo, hi, params):
        a1, alpha1, a2, alpha2 = params

        def integrand(f):
            x = f / reference
            omega = 10**a1 * x**alpha1 / (1 + 10**a2 * x**alpha2)
            return 3 * hubble**2 * omega / (4 * np.pi**2 * f**3)

        return quad(integrand, lo, hi, epsabs=0, epsrel=1e-11)[0]

    for params, target in zip(theta, targets):
        independent = np.array([independent_integral(lo, hi, params)
                                for lo, hi in zip(edges[:-1], edges[1:])])
        errors.append(float(np.max(np.abs(target / independent - 1))))
    tolerance = 1e-10
    np.testing.assert_array_less(max(errors), tolerance)
    return {"independent_quad_max_relative_error": max(errors), "tolerance": tolerance}


def validate_actual_amplitudes(cat, edges, weights, targets):
    recovered = np.zeros_like(targets)
    for _, block in blocks(cat):
        f = block["Frequency"]
        selected = (f >= edges[0]) & (f < edges[-1])
        x = block[selected]
        bands = frequency_band_indices(x["Frequency"], edges)
        scaled_amplitudes = source_amplitude_weights(x["Frequency"], edges, weights) * x["Amplitude"]
        powered = source_power(scaled_amplitudes, x["Inclination"])
        for i, values in enumerate(powered):
            recovered[i] += np.bincount(bands, weights=values, minlength=len(edges) - 1)
    np.testing.assert_allclose(recovered, targets, rtol=1e-10, atol=0)
    return recovered


def verify_waveform_power(cat, pilot_rows, edges, weights):
    records = []
    for index in pilot_rows:
        source = SangriaBinary.from_record(cat[index, 0])
        weight = source_amplitude_weights([source.frequency], edges, weights)[0]
        waveform = source.waveform(0)
        # Equal-angle samples across one cycle implement the phase expectation.
        # Solve f0*t + 0.5*fdot*t² = phase cycles, including the chirp.
        cycles = np.arange(128) / 128
        time = 2 * cycles / (source.frequency
                             + np.sqrt(source.frequency**2 + 2 * source.frequency_derivative * cycles))
        measured = float(np.mean((waveform.hpfunc(time)**2 + waveform.hcfunc(time)**2) / 2))
        expected = float(source_power(source.amplitude, source.inclination))
        np.testing.assert_allclose(measured, expected, rtol=1e-12, atol=0)
        ratio = float(np.mean(((weight * waveform.hpfunc(time))**2
                               + (weight * waveform.hcfunc(time))**2) / 2) / expected)
        np.testing.assert_allclose(ratio, weight**2, rtol=1e-12, atol=0)
        records.append({"row_zero_based": index, "amplitude_weight": float(weight),
                        "measured_power_ratio": ratio, "expected_power_ratio": float(weight**2)})
    return records


def expect_value_error(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("Expected rejected unsupported or empty band")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, help="Relocated copy of the pinned HDF5")
    args = parser.parse_args()
    config_path = CONFIGS / "foreground-reweighting.json"
    config = read_json(config_path)
    catalogue = read_json(CONFIGS / "catalogue.json")
    parameter = ParameterContract.load(CONFIGS / "parameters.json")
    p14 = read_json(ROOT / "results/research/shared/p1.4-dwd-catalogue/verification.json")
    path = args.catalogue or ROOT / catalogue["local_path"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == catalogue["sha256"] == p14["sha256"]
    assert H0 == config["target_hubble_s_inv"]
    assert config["target_reference_frequency_hz"] == 0.016
    pos = [parameter.names.index(name) for name in GB_NAMES]
    bounds = np.asarray(parameter.prior_bounds)[pos]
    point = np.asarray(parameter.injection)[pos]
    cases = {"figure_8_injection": point}
    for label, changes in config["interior_cases_code"].items():
        theta = point.copy()
        for name, value in changes.items():
            theta[GB_NAMES.index(name)] = value
        cases[label] = theta
    theta = np.array(list(cases.values()))
    assert np.all((theta > bounds[:, 0]) & (theta < bounds[:, 1]))
    edges = np.array(config["calibration_band_edges_hz"])
    audit_edges = np.array(config["coverage_band_edges_hz"])
    assert np.isin(edges, audit_edges).all()
    opts = (H0, config["target_reference_frequency_hz"], config["target_quadrature_order"])
    targets = target_band_power(edges, theta, *opts)

    with h5py.File(path) as h5:
        cat = h5[catalogue["dataset"]]
        coverage, full_power, count = catalogue_summary(cat, audit_edges, config)
        calibrated = []
        base_power = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            selected = (audit_edges[:-1] >= lo) & (audit_edges[1:] <= hi)
            n = int(count[selected].sum())
            power = full_power[selected].sum()
            square = sum(row["source_power"]**2 / row["power_effective_sources"]
                         for row, included in zip(coverage, selected) if included and row["source_count"])
            effective = float(power**2 / square)
            assert n >= config["pilot_minimum_sources_per_calibration_band"]
            assert effective >= config["pilot_minimum_power_effective_sources"]
            calibrated.append({"lower_hz": float(lo), "upper_hz": float(hi), "source_count": n,
                               "source_power": float(power), "power_effective_sources": effective})
            base_power.append(power)

        weights = band_amplitude_weights(targets, base_power)
        assert np.all(np.max(np.abs(targets[1:] / targets[0] - 1), axis=1) > 0.05)
        weighted = validate_actual_amplitudes(cat, edges, weights, targets)
        waveforms = verify_waveform_power(cat, [r["row_zero_based"] for r in p14["response_picks"]],
                                          edges, weights[0])
    # Positive targets exist in the empty high bands. The full-band request must fail explicitly.
    full_target = target_band_power(audit_edges, point, *opts)
    expect_value_error(band_amplitude_weights, full_target, full_power)
    expect_value_error(source_amplitude_weights, [edges[0] / 2], edges, weights[0])
    expect_value_error(source_amplitude_weights, [edges[-1]], edges, weights[0])

    corners = np.array(list(itertools.product(*bounds)))
    corner_targets = target_band_power(edges, corners, *opts)
    corner_weights = band_amplitude_weights(corner_targets, base_power)
    minimum_position = np.unravel_index(np.argmin(corner_weights), corner_weights.shape)
    maximum_position = np.unravel_index(np.argmax(corner_weights), corner_weights.shape)

    def corner_extremum(position):
        corner, band = position
        return {"amplitude_weight": float(corner_weights[position]),
                "theta_code": corners[corner].tolist(), "band_hz": edges[band:band + 2].tolist()}

    results = {
        "status": "pass_source_end_pilot_support",
        "catalogue_sha256": digest,
        "calibration_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "parameter_order": GB_NAMES,
        "coverage_audit": [dict(row, injection_target_power=float(target))
                           for row, target in zip(coverage, full_target)],
        "calibrated_bands": calibrated,
        "quadrature_check": validate_target(config, edges, theta, targets),
        "scaling_checks": {label: {"theta_code": cases[label].tolist(),
                                   "target_power": targets[i].tolist(),
                                   "weighted_source_power": weighted[i].tolist(),
                                   "amplitude_weights": weights[i].tolist(),
                                   "maximum_relative_band_error": float(np.max(np.abs(weighted[i] / targets[i] - 1)))}
                           for i, label in enumerate(cases)},
        "waveform_power_scaling": waveforms,
        "corner_stress": {
            "count": len(corners), "minimum": corner_extremum(minimum_position),
            "maximum": corner_extremum(maximum_position),
            "minimum_by_band": corner_weights.min(axis=0).tolist(),
            "maximum_by_band": corner_weights.max(axis=0).tolist(),
        },
        "unsupported_full_audit_band_request": "rejected_due_to_empty_bands",
        "out_of_support_source_lookup": "rejected_at_both_edges",
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
