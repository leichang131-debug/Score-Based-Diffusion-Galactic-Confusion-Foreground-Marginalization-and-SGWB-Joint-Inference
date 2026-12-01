#!/usr/bin/env python3
"""Calibrate the fixed two-day controlled TDC II population and validate detectability."""

import argparse
import json
import inspect
import hashlib
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from verify_tdcii_p2_pilot import ROOT, SHARED, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.foreground import (
    frequency_band_indices, source_amplitude_weights, source_power, target_band_power,
)
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.physics.tdcii_population import source_phases
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights, screen_source_pool

CONFIG = ROOT / "configs/research/route-a/tdcii-p2-controlled-calibration.json"


def carriers_in_range(table, edges):
    chunks = []
    for first in range(0, len(table), 400000):
        frequencies = table[first:first + 400000, 1]
        chunks.append(first + np.flatnonzero((frequencies >= edges[0]) & (frequencies < edges[-1])))
    return np.concatenate(chunks).astype("<i8")


def source_statistics(generator, table, ids, batch, sacc, soms, arm):
    """Use the heterodyned response norm and carrier-frequency A/E noise."""
    snr = np.empty(len(ids))
    for first in range(0, len(ids), batch):
        region = slice(first, first + batch)
        rows = table[ids[region]]
        waveform = generator(tdifly_parameters(rows), domain="frequency")
        if not np.isfinite(waveform).all():
            raise ValueError("Nonfinite source response")
        ae = generator.XYZtoAE(waveform)
        psd = generator.PSD_A2(rows[:, 1], sacc=sacc, soms=soms, L=arm)
        snr[region] = generator.SNR(ae, rows[:, 1], generator.Tobs, PSD=psd)
    if not np.all(np.isfinite(snr) & (snr >= 0)):
        raise ValueError("Invalid source screening statistic")
    return snr


def direct_power(edges, theta, hubble, f0):
    log_a1, alpha1, log_a2, alpha2 = theta

    def integrand(f):
        x = f / f0
        return 3 * hubble**2 / (4 * np.pi**2 * f**3) * 10**log_a1 * x**alpha1 / (
            1 + 10**log_a2 * x**alpha2)

    return np.array([quad(integrand, a, b, epsabs=0, epsrel=1e-12)[0] for a, b in zip(edges[:-1], edges[1:])])


def compare_snrs(make, table, ids, estimated, retained, labels, cases, noise, config):
    """Cross-check candidates on both sides of the cut, across the band grid."""
    selected = []
    for band in range(len(cases["max_target_box_corner"]["weights"])):
        for status in (True, False):
            group = np.flatnonzero((labels == band) & (retained == status))
            if len(group):
                ranked = group[np.argsort(estimated[group])]
                selected.extend(ranked[[len(group) // 2, -1 if status else 0]].tolist())
    selected = np.unique(selected)
    sacc, soms, arm = noise
    refined = make(config["reference_sparse_intervals"])
    sparse_ref = source_statistics(refined, table, ids[selected], 8, *noise)
    dense = make(None)
    dense_snr = []
    for first in range(0, len(selected), 4):
        rows = table[ids[selected[first:first + 4]]]
        tdi = dense.XYZtoAE(dense(tdifly_parameters(rows), domain="time"))
        psd = dense.PSD_A2(rows[:, 1], sacc=sacc, soms=soms, L=arm)
        dense_snr.extend(np.sqrt(2 * dense.dt * np.sum(tdi**2, axis=(0, 2)) / psd))
    dense_snr = np.array(dense_snr)
    relative_sparse = float(np.max(np.abs(estimated[selected] / sparse_ref - 1)))
    relative_dense = float(np.max(np.abs(estimated[selected] / dense_snr - 1)))
    if (relative_sparse > config["max_refinement_relative_error"]
            or relative_dense > config["max_time_domain_relative_error"]):
        raise ValueError(f"Screening reference disagrees: sparse={relative_sparse:g}, time={relative_dense:g}")
    return {"source_rows": ids[selected].tolist(), "retained": retained[selected].tolist(),
            "base_snr_screen": estimated[selected].tolist(), "base_snr_refined": sparse_ref.tolist(),
            "base_snr_time_domain": dense_snr.tolist(), "max_relative_error_refined": relative_sparse,
            "max_relative_error_time_domain": relative_dense}


def verify_response_scaling(generator, table, probes, layout, edges, cases, tolerance, pilot):
    """Verify the same amplitude weights in independently synthesized XYZ."""
    ids = np.asarray(probes["source_rows"])[probes["retained"]]
    rows = table[ids].copy()
    count = layout["raw_samples_per_segment"]
    shape = (-1, count, 3)

    def response(items):
        xyz = generator(tdifly_parameters(items), domain="time")
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite time-domain calibration response")
        return xyz

    def spectra(xyz):
        return tdcii_spectra(xyz.reshape(shape), layout)

    rows[:, 5] = 0
    cosine = response(rows)
    rows[:, 5] = np.pi / 2
    sine = response(rows)
    results = {}
    for label in ("figure_8_injection", "max_target_box_corner", "box_midpoint"):
        weights = source_amplitude_weights(rows[:, 1], edges, np.array(cases[label]["weights"]))
        point = rows.copy()
        point[:, 0] *= weights
        relative_fft, relative_cross = [], []
        for realization in (0, 1):
            phi = source_phases(ids, pilot["root_seed"], pilot["source_phase_stream"], realization)
            point[:, 5] = phi
            actual = spectra(response(point).sum(axis=1).T)
            phase_sum = cosine * np.cos(phi)[None, :, None] + sine * np.sin(phi)[None, :, None]
            predicted = spectra(np.einsum("cst,s->tc", phase_sum, weights))
            fft_error = float(np.max(np.abs(actual.fft_xyz - predicted.fft_xyz))
                              / np.max(np.abs(predicted.fft_xyz)))
            cross = ~np.eye(3, dtype=bool)
            csd_error = float(np.max(np.abs(actual.obs_csd_star[..., cross] - predicted.obs_csd_star[..., cross]))
                              / np.max(np.abs(predicted.obs_csd_star[..., cross])))
            if max(fft_error, csd_error) > tolerance:
                raise ValueError(f"Weighted TDI response disagrees at {label}")
            relative_fft.append(fft_error)
            relative_cross.append(csd_error)
        results[label] = {"relative_fft_peak_errors": relative_fft,
                          "relative_complex_cross_spectrum_peak_errors": relative_cross}
    return {"retained_source_rows": ids.tolist(), "realizations": [0, 1], "cases": results,
            "window_frequency_sha256": digest(layout["frequency_grid_hz"][layout["rfft_bin_indices"]], "<f8")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path, help="Ignored NPZ file for the fixed retained rows")
    args = parser.parse_args()
    start = perf_counter()
    pilot, handoff, inputs, table, bright = frozen_inputs(args.bright_map)
    cfg = read(CONFIG)
    reference = read(ROOT / pilot["calibration"]["reference_config"])
    spec = cfg["screening"]
    edges = np.array(cfg["calibration_band_edges_hz"])
    f0 = reference["target_reference_frequency_hz"]
    hubble = reference["target_hubble_s_inv"]
    if edges[-1] >= f0:
        raise ValueError("Box-envelope monotonicity requires all calibration bands below f0")
    parameters = read(ROOT / inputs["parameter_contract"])["parameters"]
    foreground = [p for p in parameters if p["component"] == "galactic_dwd"]
    names = [p["name"] for p in foreground]
    box = np.array([cfg["parameter_box_code"][name] for name in names])
    for (a, b), param in zip(box, foreground):
        low, high = param["prior_bounds_code"]
        if not low <= a < b <= high:
            raise ValueError("Controlled parameter box lies outside the reference prior")
    # x=f/f0<1. Increasing log_A1, decreasing alpha1, decreasing log_A2
    # and increasing alpha2 maximize the integrand, pointwise.
    corner = box[np.arange(4), [1, 0, 0, 1]]
    controls = {"figure_8_injection": {}, **reference["interior_cases_code"]}
    points = {label: np.array([edits.get(p["name"], p["injection_code"]) for p in foreground])
              for label, edits in controls.items()}
    points["max_target_box_corner"] = corner
    points["box_midpoint"] = box.mean(axis=1)
    for label, theta in points.items():
        if np.any((theta < box[:, 0]) | (theta > box[:, 1])):
            raise ValueError(f"Point is outside the tested box: {label}")
    power_max = target_band_power(edges, corner, hubble, f0)

    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDI import TDIStringManipulation
    from Triangle.TDIFly import TDIFlyGB

    triangle_commit = inputs["triangle_simulator_commit"]
    verified_triangle = {}
    for name in ("Triangle/TDIFly.py", "Triangle/Orbit.py", "Triangle/TDI.py", "Triangle/Constants.py"):
        original = subprocess.check_output(["git", "-C", str(SIMULATOR), "show",
                                            f"{triangle_commit}:{name}"])
        if (SIMULATOR / name).read_bytes() != original:
            raise ValueError(f"Unexpected Triangle implementation: {name}")
        verified_triangle[name] = hashlib.sha256(original).hexdigest()
    if Path(inspect.getfile(TDIFlyGB)).resolve() != SIMULATOR / "Triangle/TDIFly.py":
        raise ValueError("Unexpected Triangle import")
    detector = read(ROOT / handoff["detector_contract"])
    windows = read(ROOT / handoff["window_contract"])
    arm = detector["static_fd"]["nominal_arm_length_m"]
    if spec["geometry"] != "equal_arm_td" or spec["channels"] != ["A2", "E2"] or spec["instrument_parameters"] != "figure_8_injection":
        raise ValueError("The screening model requires the registered equal-arm A/E noise")
    layout = tdcii_window(windows, spec["window"], arm, C)
    count = layout["raw_samples_per_segment"] * len(layout["raw_start_indices"])
    times = (layout["raw_start_indices"][0] + np.arange(count)) * layout["cadence_s"]
    geometry = spec["geometry"]
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    p1_products = read(ROOT / "results/research/shared/p1-tdcii-input-contract/local-inputs.json")["products"]
    upstream_verification = p1_products[geometry]["text_orbit"]
    orbit_digests = {name: file_digest(orbit_dir / name) for name in upstream_verification}
    if any(orbit_digests[name] != item["sha256"] for name, item in upstream_verification.items()):
        raise ValueError("Orbit fingerprint mismatch")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    x2 = TDIFlyGB.X2_strings
    y2 = TDIStringManipulation.TDIStringCyc(x2)
    z2 = TDIStringManipulation.TDIStringCyc(y2)

    def make(n):
        return TDIFlyGB(orbit, [x2, y2, z2], times, Nsparse=len(times) if n is None else n,
                        drop_points=pilot["waveform_drop_points"])

    noise = tuple(p["injection_code"] * p["paper_value_per_code_unit"] for p in parameters[:2]) + (arm,)
    ids = carriers_in_range(table, edges)
    labels = frequency_band_indices(table[ids, 1], edges)
    raw_amplitude = table[ids, 0]
    inclination = table[ids, 4]
    raw_power = source_power(raw_amplitude, inclination)
    if not np.all(np.isfinite(raw_power) & (raw_power > 0)):
        raise ValueError("Invalid catalogue power")
    screening_start = perf_counter()
    generator = make(spec["sparse_intervals"])
    snr = source_statistics(generator, table, ids, spec["batch_sources"], *noise)
    screening_seconds = perf_counter() - screening_start
    limit = spec["snr_threshold"] / spec["snr_safety_factor"]
    keep, base, rejected = screen_source_pool(labels, raw_power, snr, power_max, limit, spec["max_rounds"])
    selected_labels = labels[keep]
    count = np.bincount(selected_labels, minlength=len(base))
    sq = np.bincount(selected_labels, weights=raw_power[keep]**2, minlength=len(base))
    effective = base**2 / sq
    largest = np.zeros_like(base)
    np.maximum.at(largest, selected_labels, raw_power[keep])
    if np.any(count < cfg["minimum_sources_per_band"]) or np.any(effective < cfg["minimum_power_effective_sources"]):
        raise ValueError(f"Insufficient source support: counts={count}, effective={effective}")

    cases = {}
    for label, theta in points.items():
        target = target_band_power(edges, theta, hubble, f0)
        if np.any(target > power_max * (1 + cfg["maximum_relative_power_error"])):
            raise ValueError("Box envelope failed")
        weights = controlled_band_weights(theta, edges, base, box, hubble, f0)
        source_weights = source_amplitude_weights(table[ids[keep], 1], edges, weights)
        scaled_power = source_power(raw_amplitude[keep] * source_weights, inclination[keep])
        reconstructed = np.bincount(selected_labels, weights=scaled_power, minlength=len(base))
        expected = direct_power(edges, theta, hubble, f0)
        error = float(np.max(np.abs(reconstructed / expected - 1)))
        maximum_snr = np.zeros_like(base)
        np.maximum.at(maximum_snr, selected_labels, snr[keep] * source_weights)
        if error > cfg["maximum_relative_power_error"] or np.any(maximum_snr >= limit):
            raise ValueError(f"Power or detectability gate failed at {label}")
        cases[label] = {"theta_gb": theta.tolist(), "weights": weights.tolist(),
                        "target_power": expected.tolist(), "reconstructed_power": reconstructed.tolist(),
                        "max_relative_band_error": error, "max_post_weight_snr_by_band": maximum_snr.tolist()}

    outside_box = corner.copy()
    outside_box[0] += 0.01
    try:
        controlled_band_weights(outside_box, edges, base, box, hubble, f0)
    except ValueError:
        outside_box_control = "rejected"
    else:
        raise ValueError("Out-of-box control was not rejected")

    cross_check = compare_snrs(make, table, ids, snr, keep, labels, cases, noise, spec)
    response_check = verify_response_scaling(make(spec["reference_sparse_intervals"]), table, cross_check,
                                             layout, edges, cases,
                                             cfg["maximum_weighted_response_relative_error"], pilot)
    selected_ids = ids[keep]
    args.pool.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.pool, row_ids=selected_ids, band_indices=selected_labels, base_band_power=base,
             calibration_edges_hz=edges, base_screening_snr=snr[keep])
    with np.load(args.pool, allow_pickle=False) as stored:
        for name, expected in (("row_ids", selected_ids), ("band_indices", selected_labels),
                               ("base_band_power", base), ("calibration_edges_hz", edges),
                               ("base_screening_snr", snr[keep])):
            np.testing.assert_array_equal(stored[name], expected)

    catalogue_fingerprints = read(ROOT / "results/research/shared/p1-tdcii-acceptance/acceptance.json")["bright_subset"]
    report = {
        "status": "pass_controlled_two_day_equal_arm",
        "scope": "source-frame full-band calibration with two-day instrument-only A/E screening",
        "configuration_sha256": file_digest(CONFIG), "triangle_revision": triangle_commit,
        "triangle_source_sha256": verified_triangle,
        "local_code_sha256": {str(path.relative_to(ROOT)): file_digest(path) for path in (
            Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/physics/tdcii_foreground.py",
            ROOT / "src/sgwb_diffusion/physics/foreground.py")},
        "foreground_reference_sha256": file_digest(ROOT / pilot["calibration"]["reference_config"]),
        "outside_box_control": outside_box_control,
        "catalogue_sha256": catalogue_fingerprints["source_sha256"], "orbit_sha256": orbit_digests,
        "parameter_names": names, "parameter_box_code": box.tolist(), "bands_hz": edges.tolist(),
        "screening_tcb_s": [int(times[0]), int(times[-1])], "screening_snr_limit_after_margin": limit,
        "instrument_amplitudes_si": list(noise[:2]),
        "candidate_count_by_band": np.bincount(labels, minlength=len(base)).tolist(),
        "retained_count_by_band": count.tolist(), "retained_bright_catalogue_overlap": int(np.intersect1d(selected_ids, bright).size),
        "retained_bright_catalogue_overlap_by_band": np.bincount(labels[keep & np.isin(ids, bright)],
                                                               minlength=len(base)).tolist(),
        "removed_by_band_per_round": rejected,
        "catalogue_power_by_band": base.tolist(), "effective_count_by_band": effective.tolist(),
        "max_single_source_power_fraction_by_band": (largest / base).tolist(),
        "physical_points": cases, "screening_reference": cross_check,
        "weighted_response_scaling": response_check,
        "pool": {"file": args.pool.name, "rows": len(selected_ids), "sha256": file_digest(args.pool),
                 "row_ids_raw_int64_sha256": digest(selected_ids, "<i8")},
        "wall_seconds": {"screening": screening_seconds, "total": perf_counter() - start},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
