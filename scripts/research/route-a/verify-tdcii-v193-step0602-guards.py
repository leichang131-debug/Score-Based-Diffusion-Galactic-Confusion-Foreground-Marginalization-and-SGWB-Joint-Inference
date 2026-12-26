#!/usr/bin/env python3
"""Recompute nested TDC II carrier and response supports and one-day bright selection."""

import argparse
from importlib import import_module
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from Triangle.Constants import C
from Triangle.Orbit import Orbit
from Triangle.TDIFly import TDIFlyGB

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.foreground import frequency_band_indices, source_power, target_band_power
from sgwb_diffusion.physics.tdcii_convergence import tail_energy_bound, windowed_branches
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_foreground import controlled_band_weights, screen_source_pool
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters


CONFIG = ROOT / "configs/research/route-a/tdcii-v193-step0602-guards.json"
OLD_CONFIG = ROOT / "configs/research/route-a/tdcii-p2-convergence.json"
SELECTION = ROOT / "configs/research/route-a/tdcii-p2-controlled-calibration.json"
PARENT = ROOT / "results/research/route-b/v193-step0601/decision.json"
OLD = import_module("verify-tdcii-p2-convergence")
SCREEN = import_module("calibrate-tdcii-p2-controlled")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(args):
    cfg = read(args.config)
    parent = read(PARENT)
    check(parent["eligible_for_06_0_2"] and parent["legacy_sampling"] == {
        "LC5.9_formal_paused": True, "P6.6.6_original_paused": True,
    } and file_digest(PARENT) == cfg["parent_0601_decision_sha256"],
          "Changed 06.0.1 admission or pause decision")
    pilot, handoff, inputs, catalogue, _ = frozen_inputs(args.bright_map)
    previous_calibration = read(ROOT / cfg["legacy_p2_calibration"])
    previous_convergence = read(ROOT / cfg["legacy_p2_convergence"])
    check(file_digest(args.pool) == previous_calibration["pool"]["sha256"], "Wrong two-day controlled pool")
    check(file_digest(args.cache) == previous_convergence["artifact_sha256"], "Wrong P2.5 spectral cache")
    check(file_digest(SELECTION) == previous_calibration["configuration_sha256"], "Wrong screening policy")
    with np.load(args.pool, allow_pickle=False) as pool:
        pool = dict(pool)
    with np.load(args.cache, allow_pickle=False) as cache:
        cache = dict(cache)
    check(digest(pool["row_ids"], "<i8")
          == previous_calibration["pool"]["row_ids_raw_int64_sha256"], "Changed source order")
    check(digest(cache["recommended_guarded_row_ids"], "<i8")
          == previous_convergence["recommendation"]["guarded_row_ids_sha256"], "Changed guarded support")
    detector = read(ROOT / handoff["detector_contract"])
    windows = read(ROOT / handoff["window_contract"])
    geometry = cfg["geometry"]
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for name, sha in previous_calibration["orbit_sha256"].items():
        check(file_digest(orbit_dir / name) == sha, f"Orbit differs at {name}")
    for name, sha in previous_calibration["triangle_source_sha256"].items():
        check(file_digest(SIMULATOR / name) == sha, f"Triangle differs at {name}")
    check(Path(inspect.getfile(TDIFlyGB)).resolve() == SIMULATOR / "Triangle/TDIFly.py",
          "Wrong Triangle import")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    arm = detector["static_fd"]["nominal_arm_length_m"]
    layout = tdcii_window(windows, cfg["preset"], arm, C)
    n = layout["raw_samples_per_segment"]
    times = ((layout["raw_start_indices"][:, None] + np.arange(n)) * layout["cadence_s"]).ravel()

    def make_td(grid, stride):
        return TDIFlyGB(orbit, list(xyz2_p_strings()), grid, Nsparse=stride,
                        drop_points=pilot["waveform_drop_points"])

    return (cfg, previous_calibration, previous_convergence, make_td, layout, times,
            catalogue, pool, cache, arm, windows["presets"][cfg["preset"]]["band_hz"],
            read(ROOT / pilot["calibration"]["reference_config"]))


def amplitude_squares(previous, reference, edges, base, names):
    return np.stack([controlled_band_weights(
        previous["physical_points"][name]["theta_gb"], edges, base,
        previous["parameter_box_code"],
        reference["target_hubble_s_inv"], reference["target_reference_frequency_hz"],
    )**2 for name in names])


def guard_levels(make_td, rows, labels, lohi, layout, times, cfg, radii, guards, band_count):
    dt = layout["cadence_s"]
    nfft = layout["fft_samples"]
    bins = layout["rfft_bin_indices"]
    freq = layout["frequency_grid_hz"][bins]
    count = layout["raw_samples_per_segment"]
    crop = (count - nfft) // 2
    nday = 2
    harmonics = np.arange(-cfg["half_period_harmonics"], cfg["half_period_harmonics"] + 1)
    carrier = rows[:, 1] * nfft * dt
    center = np.rint(carrier).astype(int)
    guard_index = np.sum((rows[:, 1, None] < lohi[0] - guards)
                         | (rows[:, 1, None] >= lohi[1] + guards), axis=1)
    check(np.all(guard_index < len(guards)), "Expected exactly the widest-guard row population")
    inner = np.zeros((len(guards), band_count, nday, len(bins), 3, 3), dtype=np.complex128)
    radius_csd = np.zeros((len(radii), *inner.shape[1:]), dtype=np.complex128)
    tail = np.zeros((band_count, nday))
    # Multiply the per-harmonic bound by the number of fitted harmonics
    # using Cauchy–Schwarz and then the omitted-bin count for a trace bound.
    for day in range(nday):
        start = day * count + crop
        grid = times[start:start + nfft]
        model_generator = make_td(grid, cfg["reference_samples_per_day"])
        batch_size = cfg["response_batch_sources"]
        for first in range(0, len(rows), batch_size):
            sl = slice(first, first + batch_size)
            group = rows[sl]
            f0 = group[:, 1]
            label = labels[sl]
            wave = model_generator(tdifly_parameters(group), domain="frequency")
            env = OLD.complex_envelope(wave, model_generator, f0, harmonics)
            radius = radii[-1]
            local = center[sl, None] + np.arange(-radius, radius + 1)
            include = (local >= bins[0]) & (local <= bins[-1])
            omitted = len(bins) - include.sum(axis=1)
            distance = np.maximum(radius + .5, np.maximum(bins[0]-carrier[sl], carrier[sl]-bins[-1]))
            bound = tail_energy_bound(env, f0, distance, harmonics, nfft, dt, bins)
            np.add.at(tail[:, day], label, len(harmonics) * bound * omitted)
            active = include.any(axis=1)
            if not active.any():
                continue
            keep = include[active]
            positive, negative = windowed_branches(
                env[:, active], f0[active], local[active], harmonics, nfft, dt,
            )
            csd = OLD.covariance(positive[keep]) + OLD.covariance(negative[keep])
            i, j = np.nonzero(keep)
            pos = local[active][keep] - bins[0]
            band = label[active][i]
            r_min = np.searchsorted(radii, np.abs(j - radius), side="left")
            np.add.at(inner[:, :, day], (guard_index[sl][active][i], band, pos), csd)
            np.add.at(radius_csd[:, :, day], (r_min, band, pos), csd)
        print(f"Guard and radius day {day+1}/{nday} completed", flush=True)
    return freq, inner.cumsum(axis=0), radius_csd.cumsum(axis=0), tail


def power_trace(arrays):
    return np.trace(arrays, axis1=-2, axis2=-1).real.sum(axis=-1)


def guard_report(context, args):
    cfg, p24, p25, make_td, layout, times, catalogue, pool, cache, _, lohi, reference = context
    guards = np.asarray(cfg["carrier_guards_hz"])
    radii = np.asarray(cfg["response_radii_bins"])
    positions = layout["rfft_bin_indices"]
    check(len(positions) == 395 and np.all(np.diff(positions) == 1) and len(times) == 34560,
          "Unexpected daily band or time contract")
    check(np.all(np.diff(guards) > 0) and np.all(np.diff(radii) > 0), "Non-nested support")
    ids = pool["row_ids"]
    carrier_frequency = catalogue[ids, 1]
    include = ((carrier_frequency >= lohi[0] - guards[-1])
               & (carrier_frequency < lohi[1] + guards[-1]))
    rows = catalogue[ids[include]].copy()
    rows[:, 5] = 0
    bands = pool["band_indices"][include]
    nband = len(pool["base_band_power"])
    levels = [np.count_nonzero((carrier_frequency >= lohi[0] - g) &
                               (carrier_frequency < lohi[1] + g)) for g in guards]
    check(len(rows) == p25["frequency_levels_source_counts"][3] == levels[-1],
          "Widest-guard population disagrees with the historical 300 µHz support")
    elapsed = perf_counter()
    freq, carrier, radius, tail = guard_levels(
        make_td, rows, bands, lohi, layout, times, cfg, radii, guards, nband,
    )
    weights = amplitude_squares(p24, reference, pool["calibration_edges_hz"], pool["base_band_power"],
                               cfg["parameter_points"])
    np.testing.assert_allclose(carrier[-1], radius[-1], rtol=3e-11,
                               atol=float(np.max(abs(carrier[-1]))) * 3e-15)
    history_cfg = read(OLD_CONFIG)
    regions = {k: (freq >= a) & (freq < b) for k, (a, b) in history_cfg["regions_hz"].items()}
    denom = power_trace(radius[-1])+tail
    retention = power_trace(radius) / np.where(denom > 0, denom, 1)
    band_fraction = cache["recommended_uncut_band_power"] / pool["base_band_power"]
    chosen_ids = cache["recommended_guarded_row_ids"]
    retained = cache["recommended_global_row_ids"]
    check(len(np.unique(retained)) == len(retained) and len(np.unique(chosen_ids)) == len(chosen_ids)
          and np.isin(chosen_ids, retained).all(), "Invalid 99.5% source pool membership")
    by_point = {}
    spectra = {"frequency_hz": freq, "band_edges_hz": pool["calibration_edges_hz"],
               "full_width_guard_source_rows": ids[include],
               "selected_guard_source_rows": chosen_ids, "base_band_power": pool["base_band_power"],
               "selected_uncut_band_power": cache["recommended_uncut_band_power"],
               "radius_observed_power_by_band_day": power_trace(radius),
               "omitted_observed_power_upper_by_band_day": tail}
    thresholds = {"relative_spectral_tolerance":cfg["relative_spectrum_tolerance"]}
    gates = {}
    for name, power_weights in zip(cfg["parameter_points"], weights, strict=True):
        on_carrier = np.einsum("b,gbdfij->gdfij", power_weights, carrier)
        on_radius = np.einsum("b,gbdfij->gdfij", power_weights, radius)
        power = power_trace(on_radius)
        omitted_per_day = np.einsum("b,bd->d", power_weights, tail)
        row = {}
        row["carrier_expansions"] = OLD.sequence_measurements(on_carrier, regions, guards.tolist(), thresholds)
        row["radius_expansions"] = OLD.sequence_measurements(on_radius, regions, radii.tolist(), thresholds)
        row["carrier_50_to_maximum_error"] = OLD.scope_metrics(on_carrier[-1], on_carrier[0], regions)
        row["radius_28_to_maximum_error"] = OLD.scope_metrics(on_radius[-1], on_radius[0], regions)
        row["radius_global_power_lower_bound"] = (power / (power[-1] + omitted_per_day)).tolist()
        trace_by_region = {}
        wider = cache[name + "_guard_csd"][-1]
        # The historical wider carrier pass used radius 28.
        row["300_to_archived_600_same_radius"] = OLD.scope_metrics(wider, on_radius[0], regions)
        for region, mask in regions.items():
            norm = np.linalg.norm(on_radius[-1][:, mask].diagonal(axis1=-2, axis2=-1), axis=(1, 2))
            trace_by_region[region] = (omitted_per_day / norm).tolist()
        row["beyond_widest_radius_csd_norm_upper_bound"] = trace_by_region
        by_point[name] = row
        gates[name] = {
            "carrier_last_two": all(v["pass"] for v in row["carrier_expansions"][-2:]),
            "radius_last_two": all(v["pass"] for v in row["radius_expansions"][-2:]),
            "total_observed_power_radius_28": bool(np.min(row["radius_global_power_lower_bound"][0])
                                                   >= cfg["calibration_band_power_retention_floor"]),
        }
        spectra.update({name+"__carrier_csd": on_carrier, name+"__radius_csd": on_radius})
    population_passes = bool(min(band_fraction) >= cfg["calibration_band_power_retention_floor"])
    report = {
        "source_pool": {
            "rows_in_tested_carrier_ladder": [int(x) for x in levels],
            "widest_ordered_source_id_sha256": digest(ids[include], "<i8"),
            "selected_ids": len(chosen_ids), "selected_ids_sha256": digest(chosen_ids, "<i8"),
            "population_rank_retention_by_calibration_band": band_fraction.tolist(),
            "population_rank_retention_passed": population_passes,
        },
        "comparison": by_point,
        "gates": gates,
        "passed": all(all(v.values()) for v in gates.values()) and population_passes,
        "scope": "Two-day finite-arm TDC II at fixed physical points. Nested phase-averaged XYZ CSD "
                 "with common source support when varying radius and common radius when varying carrier bounds. "
                 "The omitted-tail bound applies to the fitted envelope.",
        "innermost_radius_per_band_retention_descriptive": retention[0].tolist(),
        "runtime_seconds": perf_counter()-elapsed,
    }
    np.savez_compressed(args.out / "guard-spectra.npz", **spectra)
    report["guard_spectra_sha256"] = file_digest(args.out / "guard-spectra.npz")
    return report


def selection_report(context, args):
    cfg, p24, _, make_td, layout, times, catalogue, pool, _, arm, lohi, reference = context
    cfg_screen = read(SELECTION)
    spec = cfg_screen["screening"]
    edges = pool["calibration_edges_hz"]
    points = cfg["parameter_points"]
    corner = p24["physical_points"]["max_target_box_corner"]["theta_gb"]
    target = target_band_power(edges, corner, reference["target_hubble_s_inv"],
                               reference["target_reference_frequency_hz"])
    ids = SCREEN.carriers_in_range(catalogue, edges)
    frequency = catalogue[ids, 1]
    labels = frequency_band_indices(frequency, edges)
    rows_power = source_power(catalogue[ids, 0], catalogue[ids, 4])
    noise = tuple(p24["instrument_amplitudes_si"]) + (arm,)
    limit = p24["screening_snr_limit_after_margin"]
    elapsed = perf_counter()
    n = layout["raw_samples_per_segment"]
    snr = {}
    choices = {}
    for nd in cfg["source_selection_replay"]["window_lengths_days"]:
        snr[nd] = SCREEN.source_statistics(
            make_td(times[: nd*n], spec["sparse_intervals"]), catalogue, ids,
            spec["batch_sources"], *noise,
        )
        keep, base, rounds = screen_source_pool(labels, rows_power, snr[nd], target, limit, spec["max_rounds"])
        choices[nd] = (keep, base, rounds)
        print(f"Finished duration-dependent SNR screening for {nd} day(s)", flush=True)
    np.testing.assert_array_equal(ids[choices[2][0]], pool["row_ids"])
    np.testing.assert_allclose(choices[2][1], pool["base_band_power"], rtol=3e-13, atol=0)
    fixed = choices[2][0]
    new, one_day_power, _ = choices[1]
    halo = cfg["carrier_guards_hz"][0]
    carrier = (frequency >= lohi[0]-halo) & (frequency < lohi[1]+halo)
    summarize = {}
    for name, mask, power in (("fixed_2day_ids_measured_at_1day", fixed, choices[2][1]),
                               ("reselected_1day_ids_measured_at_1day", new, one_day_power),
                               ("original_2day_replay", fixed, choices[2][1])):
        widths = amplitude_squares(p24, reference, edges, power, points)
        source_snr = snr[2] if name == "original_2day_replay" else snr[1]
        corner_snr = source_snr[mask] * np.sqrt(widths[points.index("max_target_box_corner"), labels[mask]])
        counts = np.bincount(labels[mask], minlength=len(edges)-1)
        observed = np.bincount(labels[mask], weights=rows_power[mask], minlength=len(edges)-1)
        effective = observed**2 / np.bincount(labels[mask], weights=rows_power[mask]**2, minlength=len(edges)-1)
        np.testing.assert_allclose(power, observed, rtol=3e-13)
        power_ratio = np.stack([np.bincount(labels[mask], weights=(rows_power[mask] * width[labels[mask]]),
                                          minlength=len(power)) /
                                target_band_power(edges, p24["physical_points"][point]["theta_gb"],
                                                  reference["target_hubble_s_inv"],
                                                  reference["target_reference_frequency_hz"])
                                for point, width in zip(points, widths, strict=True)])
        summarize[name] = {
            "rows": int(mask.sum()), "ordered_ids_sha256": digest(ids[mask], "<i8"),
            "per_band_count": counts.tolist(), "in_50_microhertz_carrier_guard": int((mask & carrier).sum()),
            "per_band_effective_count": effective.tolist(), "max_upper_corner_snr": float(corner_snr.max()),
            "exceeds_screen_at_upper_corner": int(np.count_nonzero(corner_snr >= limit)),
            "base_band_power": power.tolist(), "galactic_power_relative_error": float(np.max(abs(power_ratio-1))),
        }
    summary = {
        "candidate_rows": len(ids), "threshold": limit,
        "recorded_support_replay": "Two-day screening ID order and band normalization replayed from candidate catalogue.",
        "fixed_vs_reselected_added_ids": int(np.count_nonzero(new & ~fixed)),
        "fixed_vs_reselected_removed_ids": int(np.count_nonzero(fixed & ~new)),
        "added_50_microhertz_guard_rows": int(np.count_nonzero(new & ~fixed & carrier)),
        "removed_50_microhertz_guard_rows": int(np.count_nonzero(fixed & ~new & carrier)),
        "removed_by_band_rounds": {str(nd): choices[nd][2] for nd in choices},
        "added_ordered_id_sha256": digest(ids[new & ~fixed], "<i8"),
        "removed_ordered_id_sha256": digest(ids[fixed & ~new], "<i8"),
        "results": summarize, "runtime_seconds": perf_counter()-elapsed,
        "scope": "Duration selection varies the controlled data model. Fixed IDs preserve observation provenance. "
                 "Reselection uses the same instrument spectrum and upper Galactic power corner.",
    }
    criteria = (
        (entry["max_upper_corner_snr"] < limit
         and min(entry["per_band_count"]) >= cfg_screen["minimum_sources_per_band"]
         and min(entry["per_band_effective_count"]) >= cfg_screen["minimum_power_effective_sources"]
         and entry["galactic_power_relative_error"] <= cfg_screen["maximum_relative_power_error"])
        for name, entry in summarize.items() if not name.startswith("fixed_")
    )
    summary["passed"] = all(criteria)
    np.savez_compressed(args.out / "duration-selection-changes.npz",
                        added_ids=ids[new & ~fixed], removed_ids=ids[fixed & ~new],
                        added_in_50_microhertz=ids[new & ~fixed & carrier],
                        removed_in_50_microhertz=ids[fixed & ~new & carrier])
    summary["duration_selection_changes_sha256"] = file_digest(args.out / "duration-selection-changes.npz")
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--bright-map", type=Path, default=ROOT/"runs/route-a/tdcii-p2-handoff/bright-full-rows.npy")
    cli.add_argument("--pool", type=Path, default=ROOT/"runs/route-a/tdcii-p2-calibration/controlled-pool.npz")
    cli.add_argument("--cache", type=Path, default=ROOT/"runs/route-a/tdcii-p2-convergence/spectral-levels.npz")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("guards", "selection"), required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / f"{args.mode}.json"
    check(not report_path.exists(), "Refusing to overwrite an existing report")
    start = perf_counter()
    context = load(args)
    result = guard_report(context, args) if args.mode == "guards" else selection_report(context, args)
    result.update({
        "protocol_sha256": file_digest(args.config),
        "runner_sha256": file_digest(Path(__file__)),
        "inherited_guard_engine_sha256": file_digest(Path(inspect.getfile(OLD))),
        "p2_calibration_sha256": file_digest(ROOT/context[0]["legacy_p2_calibration"]),
        "p2_convergence_sha256": file_digest(ROOT/context[0]["legacy_p2_convergence"]),
        "runtime_with_inputs_seconds": perf_counter()-start,
        "independent_physical_confirmation_opened": False,
        "legacy_sampling_paused": True,
    })
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{args.mode} passed: {result['passed']}", flush=True)


if __name__ == "__main__":
    main()
