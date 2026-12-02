#!/usr/bin/env python3
"""Validate multiple corrected G/P draws and compare to the TDC II releases."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import h5py
import numpy as np
from scipy.stats import t as student_t

from verify_tdcii_p2_pilot import ROOT, SHARED, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.likelihoods.gaussian import spectrum_components
from sgwb_diffusion.physics.foreground import source_amplitude_weights
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_ensemble import population_ensemble, rng_for
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
from sgwb_diffusion.physics.tdcii_pair import draw_stationary_xyz
from sgwb_diffusion.physics.tdcii_sgwb import sgwb_xyz_psd

ROUTE = ROOT / "configs/research/route-a"
RESULTS = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p2-ensemble.json"
COMPONENTS = ("ACC", "OMS", "AST", "SW")


def pinned(path, revision):
    old = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path.relative_to(ROOT)}"])
    if path.read_bytes() != old:
        raise ValueError(f"Pinned evidence changed: {path}")
    return read(path)


def relative(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def csd(a):
    return a.conj()[..., :, None] * a[..., None, :]


def band_csd(a, masks):
    return np.stack([a[..., mask, :, :].mean(axis=-3) for mask in masks], axis=-3)


def serial_matrix(array):
    return {"real": array.real.tolist(), "imag": array.imag.tolist()}


def summary_metrics(fft, expected_csd, moment, probes, masks):
    """Fixed linear second-moment summaries, in scales from the model."""
    data_band = band_csd(csd(fft), masks)
    model_band = band_csd(expected_csd, masks)
    diag = model_band.diagonal(axis1=-1, axis2=-2).real
    collected = {}
    for day, band, i in np.ndindex(*diag.shape):
        name = f"auto.d{day}.band{band}.xyz{i}"
        collected[name] = (data_band[:, day, band, i, i].real / diag[day, band, i], 1.0)
    for day, band in np.ndindex(diag.shape[:2]):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            scale = np.sqrt(diag[day, band, i]*diag[day, band, j])
            for part in ("real", "imag"):
                name = f"cross.d{day}.band{band}.{i}{j}.{part}"
                collected[name] = (getattr(data_band[:, day, band, i, j], part) / scale,
                                   float(getattr(model_band[day, band, i, j], part) / scale))
    expected_cov, expected_pseudo = moment["covariance"], moment["pseudo"]
    d = fft[:, :, probes].reshape(len(fft), -1)

    def at(day, bin_number, channel):
        return (day * len(probes) + bin_number) * 3 + channel

    pairs = {
        "adjacent": [(at(day, 2*k, ch), at(day, 2*k + 1, ch))
                     for day, k, ch in np.ndindex(2, 2, 3)],
        "cross_day": [(at(0, k, ch), at(1, k, ch)) for k, ch in np.ndindex(len(probes), 3)],
        "pseudo": [(at(day, k, ch), at(day, k, ch))
                   for day, k, ch in np.ndindex(2, len(probes), 3)],
        "pseudo_adjacent": [(at(day, 2*k, ch), at(day, 2*k + 1, ch))
                            for day, k, ch in np.ndindex(2, 2, 3)],
        "pseudo_cross_day": [(at(0, k, ch), at(1, k, ch)) for k, ch in np.ndindex(len(probes), 3)],
    }
    power = np.diag(expected_cov).real
    for name, indices in pairs.items():
        for i, j in indices:
            scale = np.sqrt(power[i]*power[j])
            if name.startswith("pseudo"):
                estimate, ref = d[:, i]*d[:, j], expected_pseudo[i, j]
            else:
                estimate, ref = d[:, i].conj()*d[:, j], expected_cov[i, j]
            for part in ("real", "imag"):
                collected[f"{name}.{i}.{j}.{part}"] = (getattr(estimate, part)/scale,
                                                         float(getattr(ref, part)/scale))
    return collected


def compare_means(rows, family_confidence, max_half_width):
    """Simultaneous two-sided MCSE intervals for the registered ensemble means."""
    # Each generated pair is an independent unit. G-P uses within-pair
    # differences, which also covers shared nonforeground noise.
    ntests = sum(len(expressions) for expressions in rows.values())
    out = {}
    max_z = 0.0
    max_auto = 0.0
    for point, expressions in rows.items():
        measurements = {}
        for name, (values, target) in expressions.items():
            n = len(values)
            mean = float(np.mean(values))
            se = float(np.std(values, ddof=1) / np.sqrt(n))
            critical = float(student_t.ppf(1 - (1-family_confidence)/(2*ntests), n-1))
            lo, hi = mean-critical*se, mean+critical*se
            distance = abs(mean-target)/se
            max_z = max(max_z, distance)
            if name.startswith(("G.auto.", "P.auto.")):
                max_auto = max(max_auto, critical*se)
            measurements[name] = {"mean": mean, "expected": target, "mcse": se,
                                  "simultaneous_interval": [lo, hi], "z_from_expected": distance,
                                  "pass": lo <= target <= hi}
        out[point] = measurements
    passes = all(m["pass"] for vals in out.values() for m in vals.values())
    return {"compatibility_pass": passes, "auto_band_precision_pass": max_auto <= max_half_width,
            "maximum_auto_band_interval_half_width": max_auto, "tests": ntests,
            "maximum_abs_z": max_z, "family_confidence": family_confidence, "metrics": out}


def common_model(orbit, time_axis, layout, theta, hubble, sky_config):
    length, dt = time_axis.size, layout["cadence_s"]
    f = np.fft.rfftfreq(length, d=dt)[1:-1]
    node, weight = np.polynomial.legendre.leggauss(sky_config["latitude_nodes"])
    n = sky_config["longitude_nodes"]
    sky = [(2*np.pi*i/n, np.arcsin(x), w/(2*n)) for i in range(n) for x, w in zip(node, weight)]
    sensitivity = midpoint_sensitivity(orbit, time_axis[0, 0], length*dt)
    tab = snapshot_xyz_tables(sensitivity, f, sky)
    _, ast, sw = spectrum_components(f, theta)
    return (tab["acc_transfer"]*(theta[0]*1e-15)**2, tab["oms_transfer"]*(theta[1]*1e-12)**2,
            sgwb_xyz_psd(f, ast, tab["response"], hubble), sgwb_xyz_psd(f, sw, tab["response"], hubble))


def read_release(inputs, layout, masks, f):
    evidence = ROOT / "results/research/shared/p1-tdcii-input-contract/local-inputs.json"
    records = read(evidence)["products"]
    count = layout["raw_samples_per_segment"]
    reports = {}
    for geometry in ("equal_arm_td", "unequal_arm_td"):
        names = inputs["configurations"][geometry]
        path = ROOT / inputs["data_roots"]["local_" + names["product_root"]] / names["tdcii_product"]
        checksum = file_digest(path)
        if checksum != records[geometry]["sha256"]:
            raise ValueError(f"Wrong official product: {path}")
        components = {}
        with h5py.File(path, "r") as h:
            for start in layout["raw_start_indices"]:
                np.testing.assert_array_equal(h["data/time"][start:start+count],
                    np.arange(start, start+count)*layout["cadence_s"])
            for name in ("foreground", "noise", "sgwb", "XYZ"):
                xyz = np.stack([h[f"data/{name}"][:, start:start+count].T
                                for start in layout["raw_start_indices"]])
                spectra = tdcii_spectra(xyz, layout)
                np.testing.assert_array_equal(spectra.frequency, f)
                components[name] = spectra
        fft = components["XYZ"].fft_xyz
        error = relative(sum(components[n].fft_xyz for n in ("foreground", "noise", "sgwb")), fft)
        if error > 1e-12:
            raise ValueError("Official Fourier components do not close")
        reports[geometry] = {"file": path.name, "sha256": checksum, "fft_closure_relative_peak": error,
                             "band_psd": {key: band_csd(val.obs_csd_star / val.fft_psd_factor, masks)
                                          for key, val in components.items()}}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", type=Path, required=True)
    parser.add_argument("--convergence", type=Path, required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    cfg = read(CONFIG)
    revision = cfg["scope_revision"]
    pair = pinned(RESULTS / "p2-tdcii-paired/verification.json", revision)
    scope = pinned(RESULTS / "p2-tdcii-validity-scope/verification.json", revision)
    conv = pinned(RESULTS / "p2-tdcii-convergence/verification.json", revision)
    calibration = pinned(RESULTS / "p2-tdcii-calibration/controlled.json", revision)
    p26 = pinned(ROUTE / "tdcii-p2-paired.json", revision)
    engine = pinned(ROUTE / "tdcii-p2-convergence.json", revision)["spectral_engine"]
    if (scope["status"] != "pass_two_day_engineering_scope" or pair["sgwb_polarization_average_to_sum"] != 2
            or file_digest(args.pair) != scope["corrected_pair_sha256"]
            or file_digest(args.convergence) != conv["artifact_sha256"]):
        raise ValueError("Wrong scope report, corrected P2.6 pair, or P2.5 archive")
    pilot, handoff, inputs, cat, _ = frozen_inputs(args.bright_map)
    reference = read(ROOT / pilot["calibration"]["reference_config"])
    h0, f0 = reference["target_hubble_s_inv"], reference["target_reference_frequency_hz"]
    with np.load(args.convergence, allow_pickle=False) as data:
        row_ids, power, f = (data[k] for k in ("recommended_guarded_row_ids", "recommended_uncut_band_power", "frequency_hz"))
        expected = np.array([data[p + "_recommended_csd"] for p in cfg["points"]])
    np.testing.assert_equal(digest(row_ids, "<i8"), conv["recommendation"]["guarded_row_ids_sha256"])
    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB

    window = read(ROOT / handoff["window_contract"])
    detector = read(ROOT / handoff["detector_contract"])
    layout = tdcii_window(window, p26["preset"], detector["static_fd"]["nominal_arm_length_m"], C)
    np.testing.assert_array_equal(f, layout["frequency_grid_hz"][layout["rfft_bin_indices"]])
    if not np.all(np.diff(layout["rfft_bin_indices"]) == 1):
        raise ValueError("Batched response requires a consecutive FFT mask")
    time_axis = (layout["raw_start_indices"][:, None] + np.arange(layout["raw_samples_per_segment"])) * layout["cadence_s"]
    times = time_axis.ravel()
    geometry = p26["geometry"]
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for name, sha in calibration["orbit_sha256"].items():
        if file_digest(orbit_dir/name) != sha:
            raise ValueError("Orbit hash mismatch")
    for name, sha in calibration["triangle_source_sha256"].items():
        if file_digest(SIMULATOR/name) != sha:
            raise ValueError("Triangle hash mismatch")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    strings = xyz2_p_strings()

    def make(grid, sparse):
        return TDIFlyGB(orbit, strings, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    points = cfg["points"]
    ns, nr = len(points), cfg["pairs_per_point"]
    if ns < 3 or nr < 32 or len(set(points)) != ns or cfg["root_seed"] == p26["root_seed"]:
        raise ValueError("Insufficient points, realizations or independent seed namespace")
    ids = np.arange(cfg["first_realization_id"], cfg["first_realization_id"]+nr)
    if ids[0] <= 0:
        raise ValueError("Ensemble IDs must be positive")
    seeds = {(i, int(r), stream): (cfg["root_seed"], stream, i, int(r))
             for i in range(ns) for r in ids for stream in p26["streams"].values()}
    if len(set(seeds.values())) != ns*nr*6:
        raise ValueError("Repeated ensemble seed")
    phase_seeds = [[tuple(seeds[i, int(r), p26["streams"][law]] for law in ("foreground_P", "foreground_G"))
                    for r in ids] for i in range(ns)]
    rows = cat[row_ids].copy()
    rows[:, 5] = 0
    edges = np.array(calibration["bands_hz"])
    theta = np.tile(pair["theta"], (ns, 1))
    for i, tag in enumerate(points):
        theta[i, 2:6] = calibration["physical_points"][tag]["theta_gb"]
    weights = np.array([source_amplitude_weights(rows[:, 1], edges, controlled_band_weights(
        point[2:6], edges, power, calibration["parameter_box_code"], h0, f0)) for point in theta])
    probes = np.array(cfg["diagnostic_bin_positions"])
    if not np.all((probes >= 0) & (probes < len(f))) or np.any(np.diff(probes) <= 0):
        raise ValueError("Invalid probe positions")
    step = perf_counter()
    foreground, per_bin, moments = population_ensemble(make, rows, weights, layout, times, engine, phase_seeds, probes)
    covariance_replay = {tag: relative(per_bin[i], expected[i]) for i, tag in enumerate(points)}
    probe_block_replay = {}
    for tag, cov, item in zip(points, expected, moments):
        positions = np.arange(2 * len(probes))[:, None, None] * 3
        blocks = item["covariance"][positions + np.arange(3)[None, :, None],
                                    positions + np.arange(3)[None, None, :]]
        probe_block_replay[tag] = relative(blocks, cov[:, probes].reshape(-1, 3, 3))
    if (not np.isfinite(foreground).all() or max(covariance_replay.values()) > cfg["deterministic_relative_tolerance"]
            or max(probe_block_replay.values()) > cfg["deterministic_relative_tolerance"]):
        raise ValueError("Ensemble response differs from P2.5 covariance reference")
    print("Batched G/P foregrounds synthesized", flush=True)
    foreground_seconds = perf_counter()-step
    step = perf_counter()
    common = np.empty((ns, nr, 4, 2, len(f), 3), dtype=complex)
    factor = pair["fft_psd_factor"]
    # All nonforeground parameters are identical across the three points.
    model = common_model(orbit, time_axis, layout, theta[0], h0, p26["sky_quadrature"])
    for i, j, k in np.ndindex(ns, nr, len(COMPONENTS)):
        stream = p26["streams"][COMPONENTS[k]]
        raw = draw_stationary_xyz(rng_for(*seeds[i, int(ids[j]), stream]), model[k], len(times), layout["cadence_s"])
        fft = tdcii_spectra(raw.reshape(*time_axis.shape, 3), layout)
        np.testing.assert_equal(fft.fft_psd_factor, factor)
        common[i, j, k] = fft.fft_xyz
    common_seconds = perf_counter()-step
    total = foreground + common.sum(axis=2)[None]
    closure = relative(total[0]-total[1], foreground[0]-foreground[1])
    if not np.isfinite(total).all() or closure > 1e-12:
        raise ValueError("G/P common component closure failed")

    masks = [(f >= lo) & (f < hi) for lo, hi in cfg["bands_hz"]]
    if not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("Registered bands must partition the frozen frequency grid")
    metrics = {}
    fourth_moments = {}
    for i, tag in enumerate(points):
        g, p = [summary_metrics(foreground[j, i], expected[i], moments[i], probes, masks) for j in range(2)]
        probe_power = np.abs(foreground[:, i][:, :, :, probes, :].reshape(2, nr, -1))**2
        measured_var = probe_power.var(axis=1, ddof=1)
        fourth_moments[tag] = {
            "effective_source_counts": moments[i]["effective_source_counts"].tolist(),
            "analytic_P_over_G_power_variance": moments[i]["analytic_population_over_gaussian_power_variance"].tolist(),
            "empirical_P_over_G_power_variance": (measured_var[1] / measured_var[0]).tolist(),
        }
        checks = {}
        for key, (g_values, ref) in g.items():
            p_values, _ = p[key]
            checks.update({f"G.{key}": (g_values, ref), f"P.{key}": (p_values, ref),
                           f"G_minus_P.{key}": (g_values-p_values, 0.0)})
        metrics[tag] = checks
    stats = compare_means(metrics, cfg["family_confidence"], cfg["maximum_band_auto_half_width_fraction"])
    release = read_release(inputs, layout, masks, f)
    control_trace = {}
    for i, label in enumerate(points):
        controls = np.stack((band_csd(csd(foreground[:, i]).mean(axis=1)/factor, masks),
                             band_csd(csd(total[:, i]).mean(axis=1)/factor, masks)), axis=0)
        control_trace[label] = {name: {"G": serial_matrix(array[0]), "P": serial_matrix(array[1])}
                                for name, array in zip(("foreground", "XYZ"), controls)}
    published_summary = {}
    front_trace = band_csd(csd(foreground[1, 0]).mean(axis=0)/factor, masks).trace(axis1=-2, axis2=-1).real
    for geom, data in release.items():
        matrices = data.pop("band_psd")
        published_summary[geom] = {**data, "band_psd": {key: serial_matrix(a) for key, a in matrices.items()},
             "published_foreground_trace_over_reweighted_control_mean": (
                 matrices["foreground"].trace(axis1=-2, axis2=-1).real / front_trace).tolist()}

    arrays = {"theta": theta, "parameter_names": np.asarray(pair["parameter_names"]), "realization_id": ids,
              "time_tcb_s": time_axis, "frequency": f, "fft_psd_factor": np.asarray(factor),
              "G_fft_xyz": total[0], "P_fft_xyz": total[1], "foreground_G_fft_xyz": foreground[0],
              "foreground_P_fft_xyz": foreground[1], "common_component_names": np.array(COMPONENTS),
              "common_component_fft_xyz": common, "analytic_foreground_csd_star": per_bin,
              "probe_covariance": np.array([item["covariance"] for item in moments]),
              "probe_pseudocovariance": np.array([item["pseudo"] for item in moments])}
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.archive, **arrays)
    with np.load(args.archive, allow_pickle=False) as saved:
        for name, value in arrays.items():
            np.testing.assert_array_equal(saved[name], value)
    report = {
        "status": "pass_two_day_ensemble" if stats["compatibility_pass"] and stats["auto_band_precision_pass"] else "statistical_gate_failed",
        "scope": scope["scope"], "scope_revision": revision, "points": points, "theta": theta.tolist(),
        "configuration_sha256": file_digest(CONFIG), "p2_5_archive_sha256": conv["artifact_sha256"],
        "p2_6_pair_sha256": scope["corrected_pair_sha256"], "frequency_sha256": digest(f, "<f8"),
        "source_row_ids_sha256": conv["recommendation"]["guarded_row_ids_sha256"],
        "code_sha256": {str(p.relative_to(ROOT)): file_digest(p) for p in (
            Path(__file__).resolve(), ROOT/"src/sgwb_diffusion/physics/tdcii_ensemble.py")},
        "rng": {"bit_generator": "PCG64", "root": cfg["root_seed"], "streams": p26["streams"],
                "seed_sequence": ["root", "component", "point_index", "realization_id"],
                "source_order": "stable sort by nearest retained-window carrier bin, then immutable original row order",
                "independent_pairs_per_point": nr, "unique_seed_sequences": len(seeds),
                "realization_ids": ids.tolist()},
        "p2_5_csd_replay_relative_peak": covariance_replay, "probe_block_replay_relative_peak": probe_block_replay,
        "shared_component_closure_relative_peak": closure,
        "physical_sgwb_polarization_convention": 2, "statistical_checks": stats,
        "fourth_moment_diagnostics": fourth_moments,
        "probe_bin_positions": probes.tolist(), "probe_frequencies_hz": f[probes].tolist(), "bands_hz": cfg["bands_hz"],
        "official_comparison": {"scope": "same analysis window; descriptive comparison of one released realization per geometry",
                                "controlled_band_psd": control_trace, "published": published_summary},
        "artifact": {"file": args.archive.name, "sha256": file_digest(args.archive),
                     "G_and_P_fft_shape": list(total[0].shape), "readback": "exact"},
        "timing_seconds": {"foreground": foreground_seconds, "common": common_seconds, "total": perf_counter()-start},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"], flush=True)
    if report["status"] != "pass_two_day_ensemble":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
