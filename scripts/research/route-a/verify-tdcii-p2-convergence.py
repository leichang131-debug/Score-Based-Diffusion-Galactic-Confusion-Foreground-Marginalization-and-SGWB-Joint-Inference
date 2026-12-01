#!/usr/bin/env python3
"""Verify time padding and population convergence for the two-day controlled pilot."""

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.foreground import source_power
from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, tail_energy_bound, windowed_branches
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.physics.tdcii_population import coherent_xyz, source_phases

CONFIG = ROOT / "configs/research/route-a/tdcii-p2-convergence.json"
CALIBRATION = ROOT / "results/research/route-a/p2-tdcii-calibration/controlled.json"


def covariance(branch):
    return branch.conj()[..., :, None] * branch[..., None, :]


def verify_time_guards(make_td, table, ids, times, config, case):
    rows = table[ids].copy()
    source_phases_args = (case["root_seed"], case["source_phase_stream"], case["realization"])
    rows[:, 5] = source_phases(ids, *source_phases_args)
    stride = case["sparse_stride_samples"]
    block = config["time_block_samples"]
    halos = config["time_halos_samples"]
    start = perf_counter()
    whole = coherent_xyz(make_td, rows, times, len(times), halos[-1], 16, stride)
    limit = config["time_tolerance"]
    centers = np.union1d(np.arange(block, len(times), block), np.searchsorted(times, 86400))
    reports = []
    previous = None
    for halo in halos:
        check = coherent_xyz(make_td, rows, times, block, halo, 16, stride)
        scale = np.max(np.abs(whole), axis=0)
        whole_error = np.max(np.abs(check - whole), axis=0) / scale
        seam_error = [np.max(np.abs(check[i-16:i+16] - whole[i-16:i+16]), axis=0) / scale for i in centers]
        reports.append({"halo_samples": halo, "peak_error_xyz": whole_error.tolist(),
                        "seam_peak_error_xyz": np.asarray(seam_error).tolist(),
                        "increment_from_previous": None if previous is None else
                        float(np.max(np.abs(check - previous) / scale)),
                        "response_sha256": digest(check, "<f8"),
                        "pass": bool(np.max(whole_error) <= limit and np.max(seam_error) <= limit)})
        previous = check
    if not all(entry["pass"] for entry in reports[-(config["required_stable_expansions"] + 1):]):
        raise ValueError("Time halo did not converge")
    return {"levels": reports, "seam_tcb_seconds": times[centers].tolist(),
            "rows": ids.tolist(), "wall_seconds": perf_counter() - start}


def scope_metrics(finer, coarser, regions):
    """Normalize complex cross-power changes to the auto-power norm."""
    diagonal = np.arange(3)
    i, j = np.triu_indices(3, 1)
    report = {}
    for name, mask in regions.items():
        a, b = finer[..., mask, :, :], coarser[..., mask, :, :]
        norm = np.linalg.norm(a[..., diagonal, diagonal], axis=(-2, -1))
        if np.any(norm <= 0):
            raise ValueError(f"No reference auto power in {name}")
        d = a - b
        report[name] = {
            "auto_by_day": (np.linalg.norm(d[..., diagonal, diagonal], axis=(-2, -1)) / norm).tolist(),
            "day_to_day_auto_change": (
                np.linalg.norm(d[1, ..., diagonal, diagonal] - d[0, ..., diagonal, diagonal])
                / np.max(norm)).tolist(),
            "complex_cross_by_day_auto_normalized": (
                np.linalg.norm(d[..., i, j], axis=(-2, -1)) / norm).tolist(),
        }
    return report


def rank_levels(ids, labels, power, snr, fractions, base, calibration):
    levels = np.empty(len(ids), dtype=np.int64)
    detail = []
    for band in range(len(base)):
        group = np.flatnonzero(labels == band)
        group = group[np.lexsort((ids[group], -power[group]))]
        cumulative = np.cumsum(power[group])
        n = np.searchsorted(cumulative, np.asarray(fractions) * cumulative[-1]) + 1
        n[-1] = len(group)
        n = np.maximum(n, min(calibration["minimum_sources_per_band"], len(group)))
        levels[group] = np.searchsorted(n, np.arange(len(group)) + 1)
    per_level_base = []
    worst = np.asarray(calibration["upper_envelope_weights"])**2 * base
    for level in range(len(fractions)):
        subset = levels <= level
        count = np.bincount(labels[subset], minlength=len(base))
        power_sum = np.bincount(labels[subset], weights=power[subset], minlength=len(base))
        effective = power_sum**2 / np.bincount(labels[subset], weights=power[subset]**2, minlength=len(base))
        maximum_snr = float(np.max(snr[subset] * np.sqrt(worst / power_sum)[labels[subset]]))
        detail.append({"count_by_band": count.tolist(), "total_sources": int(count.sum()),
                       "min_effective_sources": float(effective.min()), "max_corner_snr": maximum_snr,
                       "support_pass": bool(min(count) >= calibration["minimum_sources_per_band"]
                                            and min(effective) >= calibration["minimum_power_effective_sources"]
                                            and maximum_snr < calibration["snr_cut"])})
        per_level_base.append(power_sum)
    np.testing.assert_allclose(per_level_base[-1], base, rtol=3e-13, atol=0)
    return levels, per_level_base, detail


def envelope_model(make_td, day_times, rows, engine):
    generator = make_td(day_times, engine["envelope_samples"])
    waveform = generator(tdifly_parameters(rows), domain="frequency")
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    return complex_envelope(waveform, generator, rows[:, 1], harmonics), harmonics


def check_spectral_engine(make_td, table, ids, weights, times, layout, regions, config, pilot):
    """Compare the compressed model to independent real waveform FFTs."""
    count = layout["raw_samples_per_segment"]
    nfft = layout["fft_samples"]
    bins = layout["rfft_bin_indices"]
    engine = config["spectral_engine"]
    crop = (count - nfft) // 2
    rows = table[ids].copy()
    rows[:, 0] *= weights
    rows[:, 5] = 0
    direct = np.zeros((2, len(bins), 3, 3), dtype=np.complex128)
    estimate = np.zeros_like(direct)
    for phase in (0, np.pi / 2):
        rows[:, 5] = phase
        wave = make_td(times, len(times) // pilot["sparse_stride_samples"])(
            tdifly_parameters(rows), domain="time")
        for xyz in np.moveaxis(wave, 1, 0):
            direct += tdcii_spectra(xyz.T.reshape(2, count, 3), layout).obs_csd_star / 2
    rows[:, 5] = 0
    for day in range(2):
        start = day * count + crop
        model, harmonics = envelope_model(make_td, times[start:start + nfft], rows, engine)
        positive, negative = windowed_branches(model, rows[:, 1], bins[None, :], harmonics,
                                               nfft, layout["cadence_s"])
        estimate[day] = (covariance(positive) + covariance(negative)).sum(axis=0)
    metrics = scope_metrics(direct, estimate, regions)
    worst = max(np.max(values) for region in metrics.values() for values in region.values())
    if worst > engine["time_reference_relative_tolerance"]:
        raise ValueError(f"Approximate spectral engine error {worst:g} exceeds time reference tolerance")
    return {"probe_rows": ids.tolist(), "errors": metrics, "max_relative_error": float(worst)}


def spectral_levels(make_td, rows, labels, frequency_levels, population_levels, times, layout, config):
    count = layout["raw_samples_per_segment"]
    nfft = layout["fft_samples"]
    dt = layout["cadence_s"]
    crop = (count - nfft) // 2
    bins = layout["rfft_bin_indices"]
    frequency_count = len(config["frequency_guards_hz"])
    source_count = len(config["source_power_fractions"])
    band_count = int(labels.max()) + 1
    engine = config["spectral_engine"]
    radius = engine["radius_bins"]
    grouped = np.zeros((frequency_count, source_count, band_count, 2, len(bins), 3, 3),
                       dtype=np.complex128)
    tail = np.zeros((band_count, 2))
    harmonics = np.arange(-engine["half_period_harmonics"], engine["half_period_harmonics"] + 1)
    carrier_bin = dt * nfft * rows[:, 1]
    nearest = np.rint(carrier_bin).astype(int)
    for day in range(2):
        start = day * count + crop
        generator = make_td(times[start:start + nfft], engine["envelope_samples"])
        size = engine["batch_size"]
        for first in range(0, len(rows), size):
            take = slice(first, first + size)
            carriers = rows[take, 1]
            wave = generator(tdifly_parameters(rows[take]), domain="frequency")
            model = complex_envelope(wave, generator, carriers, harmonics)
            centers = carrier_bin[take]
            distance = np.maximum(radius + 0.5, np.maximum(bins[0] - centers, centers - bins[-1]))
            bound = tail_energy_bound(model, carriers, distance, harmonics, nfft, dt, bins)
            band = labels[take]
            np.add.at(tail[:, day], band, bound)
            local_bins = nearest[take, None] + np.arange(-radius, radius + 1)
            include = (local_bins >= bins[0]) & (local_bins <= bins[-1])
            if not include.any():
                continue
            active = include.any(axis=-1)
            positive, negative = windowed_branches(model[:, active], carriers[active],
                local_bins[active], harmonics, nfft, dt)
            keep = include[active]
            power = covariance(positive[keep]) + covariance(negative[keep])
            source, _ = np.nonzero(keep)
            positions = local_bins[active][keep] - bins[0]
            np.add.at(grouped[:, :, :, day], (frequency_levels[take][active][source],
                population_levels[take][active][source], band[active][source], positions), power)
        print(f"Day {day + 1} spectral aggregation complete", flush=True)
    return grouped.cumsum(axis=0).cumsum(axis=1), tail


def sequence_measurements(matrices, regions, levels, config):
    output = []
    for i in range(1, len(levels)):
        metrics = scope_metrics(matrices[i], matrices[i-1], regions)
        worst = float(max(np.max(values) for region in metrics.values() for values in region.values()))
        output.append({"from": levels[i-1], "to": levels[i], "regions": metrics, "worst": worst,
                       "pass": worst <= config["relative_spectral_tolerance"]})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    pilot, handoff, inputs, catalogue, _ = frozen_inputs(args.bright_map)
    config = read(CONFIG)
    frozen = subprocess.check_output(["git", "-C", str(ROOT), "show",
        f'{config["p2_4_revision"]}:{CALIBRATION.relative_to(ROOT)}'])
    if CALIBRATION.read_bytes() != frozen:
        raise ValueError("P2.4 report differs from the fixed revision")
    p24 = read(CALIBRATION)
    p24_replay = CALIBRATION.with_name("replay.json")
    replay_raw = subprocess.check_output(["git", "-C", str(ROOT), "show",
        f'{config["p2_4_revision"]}:{p24_replay.relative_to(ROOT)}'])
    if p24_replay.read_bytes() != replay_raw:
        raise ValueError("P2.4 replay report differs from the fixed revision")
    valid_pool_fingerprints = {p24["pool"]["sha256"], read(p24_replay)["replay_pool_sha256"]}
    pool_sha = file_digest(args.pool)
    if pool_sha not in valid_pool_fingerprints:
        raise ValueError("P2.4 pool archive fingerprint mismatch")
    policy = ROOT / "configs/research/route-a/tdcii-p2-controlled-calibration.json"
    if file_digest(policy) != p24["configuration_sha256"]:
        raise ValueError("P2.4 calibration configuration differs")
    p24_config = read(policy)
    p24_config["upper_envelope_weights"] = p24["physical_points"]["max_target_box_corner"]["weights"]
    p24_config["snr_cut"] = p24["screening_snr_limit_after_margin"]
    with np.load(args.pool, allow_pickle=False) as pool:
        ids, band, edges, base, snr = (pool[name] for name in
            ("row_ids", "band_indices", "calibration_edges_hz", "base_band_power", "base_screening_snr"))
    np.testing.assert_equal(digest(ids, "<i8"), p24["pool"]["row_ids_raw_int64_sha256"])

    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDI import TDIStringManipulation
    from Triangle.TDIFly import TDIFlyGB

    geometry = config["geometry"]
    detector = read(ROOT / handoff["detector_contract"])
    windows = read(ROOT / handoff["window_contract"])
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for name, sha in p24["orbit_sha256"].items():
        if file_digest(orbit_dir / name) != sha:
            raise ValueError("Orbit differs from P2.4")
    for name, sha in p24["triangle_source_sha256"].items():
        if file_digest(SIMULATOR / name) != sha:
            raise ValueError("Triangle differs from P2.4")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    x = TDIFlyGB.X2_strings
    y = TDIStringManipulation.TDIStringCyc(x)
    z = TDIStringManipulation.TDIStringCyc(y)

    def make_td(grid, stride):
        return TDIFlyGB(orbit, [x, y, z], grid, Nsparse=stride, drop_points=pilot["waveform_drop_points"])

    layout = tdcii_window(windows, config["preset"], detector["static_fd"]["nominal_arm_length_m"], C)
    count = layout["raw_samples_per_segment"]
    times = ((layout["raw_start_indices"][:, None] + np.arange(count)) * layout["cadence_s"]).ravel()
    bins = layout["rfft_bin_indices"]
    if np.any(np.diff(bins) != 1) or len(times) != 2 * count:
        raise ValueError("Expected the continuous registered two-day mask")
    hz = layout["frequency_grid_hz"][bins]
    regions = {name: (hz >= lo) & (hz < hi) for name, (lo, hi) in config["regions_hz"].items()}
    source_rows = catalogue[ids].copy()
    source_rows[:, 5] = 0
    power = source_power(source_rows[:, 0], source_rows[:, 4])
    widths = np.array(config["frequency_guards_hz"])
    lo, hi = windows["presets"][config["preset"]]["band_hz"]
    guard_level = np.sum((source_rows[:, 1, None] < lo - widths)
                         | (source_rows[:, 1, None] >= hi + widths), axis=1)
    active = guard_level < len(widths)
    if not np.all(np.diff(widths) > 0) or widths[0] != 0:
        raise ValueError("Expected nested increasing frequency guards")
    if lo - widths[-1] < edges[0] or hi + widths[-1] > edges[-1]:
        raise ValueError("Frequency guard extends beyond the calibrated source support")
    src_level, bases, counts = rank_levels(ids, band, power, snr, config["source_power_fractions"], base, p24_config)
    for i, entry in enumerate(counts):
        entry["sources_inside_widest_guard"] = int(np.sum(active & (src_level <= i)))

    pilot_report = read(ROOT / "results/research/route-a/p2-tdcii-pilot/response.json")
    tested = np.array(next(row["sources"] for row in pilot_report["cases"] if row["preset"] == config["preset"]))
    time_report = verify_time_guards(make_td, catalogue, tested, times, config, pilot)
    probe_ids = []
    for lower, upper in [(lo - widths[-1], lo), *list(config["regions_hz"].values()), (hi, hi + widths[-1])]:
        candidates = np.flatnonzero((source_rows[:, 1] >= lower) & (source_rows[:, 1] < upper))
        probe_ids.extend(candidates[np.argsort(power[candidates])[-12:]])
    probe_ids = np.array(probe_ids)
    original_weights = np.array(p24["physical_points"]["figure_8_injection"]["weights"])
    engine_report = check_spectral_engine(make_td, catalogue, ids[probe_ids], original_weights[band[probe_ids]],
                                          times, layout, regions, config, pilot)
    print("Time halos and spectral approximation validated", flush=True)
    spectral_start = perf_counter()
    grouped, tail = spectral_levels(make_td, source_rows[active], band[active], guard_level[active],
                                    src_level[active], times, layout, config)
    spectral_seconds = perf_counter() - spectral_start
    # Some calibrated bands lie entirely above the guard; zero-pad their response.
    missing = len(base) - grouped.shape[2]
    grouped = np.pad(grouped, ((0, 0), (0, 0), (0, missing), (0, 0), (0, 0), (0, 0), (0, 0)))
    tail = np.pad(tail, ((0, missing), (0, 0)))

    reference = read(ROOT / pilot["calibration"]["reference_config"])
    report_points = {}
    arrays = {"frequency_hz": hz}
    combined_gaps = np.zeros((len(widths), len(bases)))
    joint_matrices = {}
    for label in config["points"]:
        theta = p24["physical_points"][label]["theta_gb"]
        weights = np.stack([controlled_band_weights(theta, edges, sums, p24["parameter_box_code"],
                            reference["target_hubble_s_inv"], reference["target_reference_frequency_hz"])**2
                            for sums in bases])
        joint = np.einsum("pb,gpbdfij->gpdfij", weights, grouped)
        gs, ss = joint[:, -1], joint[-1]
        joint_matrices[label] = joint
        omitted_bound = np.einsum("b,bd->d", weights[-1], tail)
        bounds = {}
        for key, mask in regions.items():
            norm = np.linalg.norm(gs[-1][:, mask].diagonal(axis1=-2, axis2=-1), axis=(1, 2))
            bounds[key] = (np.sqrt(mask.sum()) * omitted_bound / norm).tolist()
        frequency = sequence_measurements(gs, regions, widths.tolist(), config)
        source = sequence_measurements(ss, regions, config["source_power_fractions"], config)
        report_points[label] = {"carrier_guard_expansions": frequency, "source_power_expansions": source,
                                "omitted_bin_relative_bounds_full_pool": bounds}
        for i, j in np.ndindex(combined_gaps.shape):
            gap = scope_metrics(gs[-1], joint[i, j], regions)
            combined_gaps[i, j] = max(combined_gaps[i, j],
                max(np.max(values) for region in gap.values() for values in region.values()))
        arrays[label + "_guard_csd"] = gs
        arrays[label + "_subset_csd"] = ss

    count_tail = config["required_stable_expansions"]
    statuses = {
        "time_guard": all(x["pass"] for x in time_report["levels"][-count_tail-1:]),
        "frequency_guard": all(x["pass"] for item in report_points.values()
                               for x in item["carrier_guard_expansions"][-count_tail:]),
        "source_count": (all(x["pass"] for item in report_points.values()
                            for x in item["source_power_expansions"][-count_tail:])
                         and all(item["support_pass"] for item in counts[-count_tail-1:])),
        "omitted_bins": all(max(values) <= config["spectral_engine"]["tail_bound_relative_tolerance"]
                            for item in report_points.values()
                            for values in item["omitted_bin_relative_bounds_full_pool"].values()),
    }
    for entry, error in zip(counts, combined_gaps[-1]):
        entry["maximum_gap_to_full"] = float(error)
    recommendation = None
    if all(statuses.values()):
        limit = config["relative_spectral_tolerance"]
        first = len(bases) - count_tail - 1
        acceptable = []
        for i in range(len(widths) - count_tail):
            for j in range(first, len(bases)):
                stable = all(
                    all(check["pass"] for check in sequence_measurements(
                        joint[i:, j], regions, widths[i:].tolist(), config))
                    for joint in joint_matrices.values())
                if stable and counts[j]["support_pass"] and combined_gaps[i, j] <= limit:
                    guarded = (guard_level <= i) & (src_level <= j)
                    acceptable.append((int(guarded.sum()), i, j))
        if not acceptable:
            raise ValueError("No jointly validated handoff population")
        _, i, j = min(acceptable)
        selected_mask = src_level <= j
        arrays["recommended_global_row_ids"] = ids[selected_mask]
        arrays["recommended_guarded_row_ids"] = ids[(guard_level <= i) & selected_mask]
        arrays["recommended_uncut_band_power"] = bases[j]
        for label, joint in joint_matrices.items():
            arrays[label + "_recommended_csd"] = joint[i, j]
        recommendation = {
            "carrier_guard_each_edge_hz": float(widths[i]),
            "time_halo_samples_each_edge": config["time_halos_samples"][-count_tail-1],
            "source_power_fraction_target": config["source_power_fractions"][j],
            "guarded_rows": len(arrays["recommended_guarded_row_ids"]),
            "guarded_row_ids_sha256": digest(arrays["recommended_guarded_row_ids"], "<i8"),
            "maximum_gap_to_full": float(combined_gaps[i, j]),
        }
    args.artifacts.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.artifacts, **arrays)
    with np.load(args.artifacts, allow_pickle=False) as check:
        for name, values in arrays.items():
            np.testing.assert_array_equal(values, check[name])
    source_hashes = {str(p.relative_to(ROOT)): file_digest(p) for p in (
        Path(__file__).resolve(), ROOT / "src/sgwb_diffusion/physics/tdcii_convergence.py")}
    rss_multiplier = 1 if sys.platform == "darwin" else 1024
    report = {
        "status": "pass_two_day_equal_arm" if all(statuses.values()) else "convergence_gate_failed",
        "gates": statuses, "config_sha256": file_digest(CONFIG), "p2_4_report_sha256": file_digest(CALIBRATION),
        "pool_sha256": pool_sha, "local_code_sha256": source_hashes,
        "case_frequency_sha256": digest(hz, "<f8"),
        "time_guard": time_report, "spectral_reference": engine_report, "parameter_points": report_points,
        "source_levels": counts, "frequency_levels_source_counts": [int(np.sum(guard_level <= i)) for i in range(len(widths))],
        "recommendation": recommendation, "combined_guard_source_gap_to_full": combined_gaps.tolist(),
        "artifact_sha256": file_digest(args.artifacts), "artifact": args.artifacts.name,
        "wall_seconds_spectral_aggregation": spectral_seconds, "wall_seconds_total": perf_counter() - start,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_multiplier,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], statuses, flush=True)


if __name__ == "__main__":
    main()
