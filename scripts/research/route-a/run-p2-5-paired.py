#!/usr/bin/env python3
"""Generate the first fixed four-day time-domain Gaussian/population pair."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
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
from sgwb_diffusion.data.preprocessing import td_segment_spectra
from sgwb_diffusion.physics.dwd import SangriaBinary, simulate_td_dwd_xyz
from sgwb_diffusion.physics.foreground import source_amplitude_weights
from sgwb_diffusion.physics.parameters import ParameterContract
from sgwb_diffusion.physics.tdi import simulate_daily_xyz


CONFIG = ROOT / "configs/research/route-a/p2.5-paired-observations.json"
SHARED = ROOT / "configs/research/shared"
ROUTE = ROOT / "results/research/route-a"
GUARD = ROUTE / "p2.4-frequency-guard"
COMMON_NAMES = ("acc", "oms", "astrophysical", "sound_wave")
GALACTIC_NAMES = ("galactic_gaussian", "galactic_population")
AMPLITUDE_NAMES = {"galactic_gaussian": "log_A1", "astrophysical": "log_Omega_ast",
                   "sound_wave": "log_Omega_0"}


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def relative_peak(delta, reference):
    return float(np.max(np.abs(delta)) / np.max(np.abs(reference)))


def seed_for(root, day, component):
    return int(np.random.SeedSequence([root, day, component]).generate_state(1)[0])


def load_population(args, config, p21, guard_report):
    cat = read_json(SHARED / "catalogue.json")
    cpath = args.catalogue or ROOT / cat["local_path"]
    require(digest(cpath) == cat["sha256"] == p21["catalogue_sha256"] == guard_report["catalogue_sha256"],
            "Catalogue hash mismatch")
    foreground = read_json(SHARED / "foreground-reweighting.json")
    p15 = read_json(ROOT / "results/research/shared/p1.5-foreground-reweighting/verification.json")
    require(p15["catalogue_sha256"] == cat["sha256"]
            and p15["calibration_config_sha256"] == p21["shared_config_sha256"]["foreground"],
            "Reweighting evidence mismatch")
    width = config["galactic_population"]["guard_half_width_microhz"]
    levels = [entry for entry in guard_report["guard_levels"] if entry["half_width_microhz"] <= width]
    ids = list(p21["source_groups"]["256"]["coherent_sum_rows_zero_based"])
    for level in levels:
        for side in ("low_shell", "high_shell"):
            ids.extend(level[side]["rows_zero_based"])
    ids.sort()
    num = config["galactic_population"]["expected_sources"]
    require(levels[-1]["half_width_microhz"] == width and len(set(ids)) == len(ids) == num,
            "Guarded source count mismatch")
    with h5py.File(cpath) as h5:
        records = h5[cat["dataset"]][ids, 0]
    weights = source_amplitude_weights(
        records["Frequency"], foreground["calibration_band_edges_hz"],
        p15["scaling_checks"]["figure_8_injection"]["amplitude_weights"])
    sources = [replace(binary, amplitude=binary.amplitude * weight)
               for binary, weight in zip(map(SangriaBinary.from_record, records), weights)]
    return ids, sources


def load_guard(config, p21):
    report = read_json(GUARD / "verification.json")
    require(report["status"] == "pilot_band_identified"
            and report["reference_fit"] == config["reference_fit"]
            and report["days"] == config["days_one_based"]
            and report["p2_1_manifest_sha256"] == digest(MANIFEST), "Guard report provenance mismatch")
    source = GUARD / report["artifact"]["file"]
    require(digest(source) == report["artifact"]["sha256"], "Guard spectral archive changed")
    with np.load(source, allow_pickle=False) as data:
        retained = data["frequency_hz"]
        mask = data["recommended_mask"]
        guard_widths = data["guard_half_widths_microhz"]
        [level] = np.flatnonzero(guard_widths == config["galactic_population"]["guard_half_width_microhz"])
        p_coefficients = data["coefficients"][level]
    require(mask.dtype == np.bool_ and mask.shape == retained.shape
            and int(mask.sum()) == config["mask_expected_bins"] == report["recommended_bins"],
            "Unexpected pilot spectral mask")
    index_sha = hashlib.sha256(np.flatnonzero(mask).astype("<i8").tobytes()).hexdigest()
    require(index_sha == report["recommended_index_sha256"], "Pilot mask hash mismatch")
    require(p21["reference_fit"] == config["reference_fit"], "Reference fit changed")
    return report, retained, mask, p_coefficients


def save(path, raw, coefficients, csd, frequency, seeds):
    with h5py.File(path, "x") as h5:
        h5.create_dataset("frequency_hz", data=frequency)
        day_group = h5.create_group("seeds")
        for key, value in seeds.items():
            day_group.create_dataset(key, data=value)
        for group, items in (("xyz_hz", raw), ("coefficients", coefficients), ("csd", csd)):
            for key, value in items.items():
                h5.create_dataset(f"{group}/{key}", data=value, compression="gzip", compression_opts=2)
    with h5py.File(path, "r") as h5:
        np.testing.assert_array_equal(h5["frequency_hz"][:], frequency)
        for group, items in (("seeds", seeds), ("xyz_hz", raw), ("coefficients", coefficients), ("csd", csd)):
            for key, value in items.items():
                np.testing.assert_array_equal(h5[f"{group}/{key}"][:], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    config, p21 = read_json(CONFIG), read_json(MANIFEST)
    for name in ("catalogue", "foreground", "observation", "parameters"):
        filename = {"foreground": "foreground-reweighting"}.get(name, name)
        require(digest(SHARED / f"{filename}.json") == p21["shared_config_sha256"][name],
                f"Shared input changed: {name}")
    obs = read_json(SHARED / "observation.json")
    contract = ParameterContract.load(SHARED / "parameters.json")
    theta = np.asarray(contract.injection)
    np.testing.assert_array_equal(theta, [p21["theta_code"][name] for name in contract.names])
    guard, reference_frequency, mask, p_ref = load_guard(config, p21)
    ids, sources = load_population(args, config, p21, guard)

    sys.path.insert(0, str(UPSTREAM))
    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit
        from Triangle.Constants import SACC_nominal, SOMS_nominal
        from py_code.lisa_generate import generate_TDI_data
    np.testing.assert_allclose(contract.code_to_paper(theta)[:2], [SACC_nominal, SOMS_nominal],
                               rtol=1e-15, atol=0)
    require(generate_TDI_data.__globals__["H0"] > 1, "Unexpected upstream time-domain Hubble units")

    case = obs["cases"][config["reference_fit"]]
    orbit_record = read_json(ROUTE / "p2.3-256-source-multiday/verification.json")["input"]["orbit_file_sha256"]
    require(len(orbit_record) == len(config["days_one_based"]) * 6, "Incomplete orbit evidence")
    for key, digest_expected in orbit_record.items():
        require(digest(UPSTREAM / key) == digest_expected, f"Orbit input changed: {key}")

    days = config["days_one_based"]
    seed_ids = config["component_seed_ids"]
    require(set(seed_ids) == set(COMMON_NAMES) | {"galactic_gaussian"}
            and len(set(seed_ids.values())) == len(seed_ids), "Invalid component seed IDs")
    seeds = {key: [seed_for(config["root_seed"], day, value) for day in days]
             for key, value in seed_ids.items()}
    require(len({s for draw in seeds.values() for s in draw}) == len(days) * len(seeds), "Seed collision")
    require(p21["phase_policy"] == "catalogue_initial_phase_with_campaign_global_time"
            and config["galactic_population"]["phase_policy"] == "frozen_catalogue_initial_phase",
            "Unexpected population phase policy")

    names = COMMON_NAMES + GALACTIC_NAMES + ("shared", "G", "P")
    raw, coefficients = ({key: [] for key in names} for _ in range(2))
    matrices = {key: [] for key in ("G", "P")}
    times, checks = [], []
    tol = config["relative_tolerance"]
    fs = obs["sample_rate_hz"]

    def preprocess(xyz):
        all_f, coeff, csd = td_segment_spectra(xyz, obs)
        np.testing.assert_array_equal(all_f, reference_frequency)
        return coeff[mask], csd[mask]

    for idx, day in enumerate(days):
        orbit_dir = UPSTREAM / case["orbit_dir_template"].format(chunk1=day)
        orbit = Orbit(OrbitDir=str(orbit_dir), pn_order=case["pn_order"])
        t0 = (day - 1) * obs["segment_seconds"]

        def gaussian_gw(name):
            point = theta.copy()
            for key in AMPLITUDE_NAMES.values():
                point[contract.names.index(key)] = -np.inf
            k = contract.names.index(AMPLITUDE_NAMES[name])
            point[k] = theta[k]
            result = generate_TDI_data(noise=False, signal_type="noise+dwd+ast+sw",
                                       day_number=1, fsample=fs, orbit_type="equal",
                                       orbit_dir=str(orbit_dir), parameters=point)
            return np.column_stack([result.measurements[key] for key in obs["tdi_measurements"]])

        components, timing = {}, {}
        for name in seed_ids:
            np.random.seed(seeds[name][idx])
            with redirect_stdout(sys.stderr):
                if name in ("acc", "oms"):
                    xyz, dt = elapsed(lambda: simulate_daily_xyz(
                        orbit, None, obs, acc_noise=name == "acc", oms_noise=name == "oms"))
                else:
                    xyz, dt = elapsed(gaussian_gw, name)
            require(xyz.shape == (obs["raw_samples_per_segment"], 3)
                    and np.isfinite(xyz).all() and np.max(np.abs(xyz)) > 0, f"Invalid component {day}/{name}")
            components[name], timing[name] = xyz, dt
        with redirect_stdout(sys.stderr):
            components["galactic_population"], timing["galactic_population"] = elapsed(
                simulate_td_dwd_xyz, orbit, sources, t0, obs)
        _, p_full, _ = td_segment_spectra(components["galactic_population"], obs)
        response_delta = relative_peak(p_full - p_ref[idx], p_ref[idx])
        require(response_delta <= tol, "Guarded population replay disagrees with P2.4")

        common = sum(components[key] for key in COMMON_NAMES)
        g, p = (common + components[key] for key in GALACTIC_NAMES)
        observations = dict(components, shared=common, G=g, P=p)
        coeffs, csd = {}, {}
        for key, values in observations.items():
            require(np.isfinite(values).all(), f"Nonfinite time series: {key}")
            coeffs[key], csd[key] = preprocess(values)
            require(np.isfinite(coeffs[key]).all(), f"Nonfinite frequency array: {key}")
            raw[key].append(values)
            coefficients[key].append(coeffs[key])
        raw_delta = p - g
        fg_delta = components["galactic_population"] - components["galactic_gaussian"]
        coeff_delta = coeffs["P"] - coeffs["G"]
        fg_coeff_delta = coeffs["galactic_population"] - coeffs["galactic_gaussian"]
        measures = {
            "population_replay_relative_peak": response_delta,
            "raw_P_minus_G_foreground_residual": relative_peak(raw_delta - fg_delta, fg_delta),
            "frequency_P_minus_G_foreground_residual": relative_peak(coeff_delta - fg_coeff_delta, fg_coeff_delta),
            "shared_fft_superposition_residual": relative_peak(
                coeffs["shared"] - sum(coeffs[k] for k in COMMON_NAMES), coeffs["shared"]),
        }
        for key, foreground in zip(("G", "P"), GALACTIC_NAMES):
            measures[f"{key}_fft_superposition_residual"] = relative_peak(
                coeffs[key] - coeffs["shared"] - coeffs[foreground], coeffs[key])
            require(np.isfinite(csd[key]).all(), f"Invalid {key} CSD")
            measures[f"{key}_csd_hermitian_residual"] = relative_peak(
                csd[key] - csd[key].conj().swapaxes(-1, -2), csd[key])
            matrices[key].append(csd[key])
        require(max(measures.values()) <= tol, f"Pair verification failed on day {day}")
        checks.append({"day": day, "residuals": measures, "shared_xyz_sha256": array_hash(common),
                       "component_xyz_sha256": {key: array_hash(value) for key, value in components.items()}})
        times.append({"day": day, "seconds_by_component": timing})
        print(f"Day {day} passed ({sum(timing.values()):.2f} s response)", file=sys.stderr, flush=True)

    raw, coefficients, matrices = ({key: np.stack(values) for key, values in group.items()}
                                    for group in (raw, coefficients, matrices))
    retained = reference_frequency[mask]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    h5, npz = out / "paired-observations.h5", out / "paired-coefficients.npz"
    save(h5, raw, coefficients, matrices, retained, seeds)
    np.savez_compressed(npz, frequency_hz=retained, days_one_based=days, **coefficients)
    with np.load(npz, allow_pickle=False) as archive:
        for key, value in coefficients.items():
            np.testing.assert_array_equal(archive[key], value)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "status": "pass_first_gaussian_population_pair", "started_asia_shanghai": stamp,
        "reference_fit": config["reference_fit"], "execution": {
            "system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
            "numpy": np.__version__, "backend": "cpu_numpy"},
        "inputs": {"config_sha256": digest(CONFIG), "p2_1_manifest_sha256": digest(MANIFEST),
                   "guard_report_sha256": digest(GUARD / "verification.json"),
                   "catalogue_sha256": p21["catalogue_sha256"],
                   "guard_archive_sha256": guard["artifact"]["sha256"],
                   "pilot_mask_index_sha256": guard["recommended_index_sha256"], "guarded_rows": ids,
                   "upstream_generator_sha256": digest(UPSTREAM / "py_code/lisa_generate.py")},
        "scope": {"days": days, "source_count": len(ids), "daily_gaussian_blocks_independent": True,
                  "population_phase_policy": config["galactic_population"]["phase_policy"],
                  "source_only_calibrated_weights": config["galactic_population"]["amplitude_policy"]},
        "input_parameters_code": dict(zip(contract.names, contract.injection)),
        "seed_schedule_uint32": seeds,
        "shapes": {"xyz_hz": list(raw["G"].shape), "coefficients": list(coefficients["G"].shape),
                   "csd": list(matrices["G"].shape)},
        "relative_tolerance": tol, "pair_checks": checks,
        "timings": {"daily": times, "wall_seconds": time.perf_counter() - start},
        "peak_rss_mib": rss / (2**20 if platform.system() == "Darwin" else 2**10),
        "artifacts": {path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                      for path in (h5, npz)},
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out}/verification.json")


if __name__ == "__main__":
    main()
