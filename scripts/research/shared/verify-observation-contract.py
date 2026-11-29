#!/usr/bin/env python3
"""Verify Figure 8 observation metadata, retained frequencies and TD CSD."""

import argparse
from contextlib import chdir, redirect_stdout
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
CONFIG = ROOT / "configs/research/shared/observation.json"
PROVENANCE = ROOT / "results/research/shared/p1.1-figure-8-provenance"
sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM), str(UPSTREAM / "vendor/Triangle-Simulator")]

from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask, td_segment_spectra


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_orbits(config, manifest):
    report = {}
    for fit, case in config["cases"].items():
        template = case["orbit_dir_template"]
        if template is None:
            continue
        hashes = hashlib.sha256()
        for chunk in range(1, config["segments"] + 1):
            for prefix in ("SCP", "SCV"):
                for craft in (1, 2, 3):
                    relative = f"{template.format(chunk1=chunk)}/{prefix}{craft}.dat"
                    expected = manifest[relative]["sha256"]
                    np.testing.assert_equal(digest(UPSTREAM / relative), expected)
                    hashes.update(f"{relative} {expected}\n".encode())
        report[fit] = {"directories": config["segments"], "files": 6 * config["segments"],
                       "ordered_path_and_hash_sha256": hashes.hexdigest()}
    return report


def verify_metadata(config, provenance, retained):
    records = json.loads((UPSTREAM / "reference/inference_manifest.json").read_text())["fits"]
    records = {row["id"]: row for row in records}
    mask = config["frequency_mask"]
    expected = {"channels": ",".join(config["channels"]), "tdi_generation": config["tdi_generation"],
                "segments": config["segments"], "fsample": config["sample_rate_hz"],
                "segment_days": config["segment_seconds"] / 86400,
                "observation_days": config["segments"] * config["segment_seconds"] / 86400,
                "f_min": mask["minimum_hz_inclusive"], "f_max": mask["maximum_hz_inclusive"],
                "notch_center_mode": "fixed_n_c_over_4L_equal_arm",
                "notch_half_width_hz": mask["notch_half_width_hz_inclusive"],
                "likelihood_factor": config["likelihood_factor"],
                "orientation": "left-conjugated covariance: matrix[i,j] = <d_i^* d_j>"}
    report = {}
    for fit, case in config["cases"].items():
        archived = provenance[fit]["author_posterior"]
        path = UPSTREAM / archived["path_under_upstream"]
        np.testing.assert_equal(digest(path), archived["sha256"])
        record = records[fit]
        np.testing.assert_array_equal(record["observations_shape"], config["obs_shape"])
        np.testing.assert_array_equal(record["tables_shape"], case["tables_shape"])
        expected_case = dict(expected, phase=case["source_phase"], orbit_type=case["orbit_type"],
                             table_segment_independent=case["table_segment_independent"])
        if case["orbit_dir_template"] is not None:
            expected_case.update(orbit_chunks=config["segments"], days_per_orbit_chunk=1,
                                 frequency_bins_full=mask["positive_bins_before_mask"],
                                 frequency_bins_kept=mask["retained_bins"])
        with h5py.File(path) as h5:
            for key, value in expected_case.items():
                np.testing.assert_equal(h5.attrs[key], value, err_msg=f"{fit}: {key}")
            has_frequency = "frequency" in h5
            if has_frequency:
                np.testing.assert_array_equal(h5["frequency"][:], retained)
                for name in ("response", "acc_transfer", "oms_transfer"):
                    np.testing.assert_array_equal(h5[f"tables/{name}"].shape, case["tables_shape"])
        report[fit] = {"archive_metadata": "pass", "observation_shape": record["observations_shape"],
                       "response_shape": record["tables_shape"],
                       "archived_frequency": "exact_match" if has_frequency else "not_embedded"}
    return report


def verify_td_fft(config, driver, retained_mask):
    fs = config["sample_rate_hz"]
    count = config["raw_samples_per_segment"]
    crop = config["crop_samples_each_end"]
    t = np.arange(count) / fs
    rng = np.random.default_rng(812026)
    shared = np.sin(2 * np.pi * 0.06 * t[:, None] + np.array([0.0, 0.65, -0.9]))
    input_hz = 1.2 + shared + rng.normal(scale=0.1, size=(count, 3))
    input_hz[:crop] = 100
    input_hz[-crop:] = -100
    with redirect_stdout(io.StringIO()):
        frequency, reference = driver.calculate_xyz_csd_one_day(
            *input_hz.T, fsample=fs, segment_days=config["segment_seconds"] / driver.DAY)
    obtained_frequency, coefficients, obtained = td_segment_spectra(input_hz, config)
    np.testing.assert_array_equal(obtained_frequency, frequency[retained_mask])
    reference = reference[retained_mask]
    per_bin_scale = np.max(np.abs(reference), axis=(-2, -1), keepdims=True)
    max_scaled_error = float(np.max(np.abs(obtained - reference) / per_bin_scale))
    np.testing.assert_array_less(max_scaled_error, 1e-11)
    np.testing.assert_allclose(obtained, obtained.conj().swapaxes(-1, -2), rtol=1e-14, atol=0)
    np.testing.assert_allclose(np.diagonal(obtained, axis1=-2, axis2=-1), np.abs(coefficients)**2,
                               rtol=1e-14, atol=0)
    nearest = np.argmin(np.abs(obtained_frequency - 0.06))
    assert obtained[nearest, 0, 1].imag > 0, "Unexpected XY phase sign"

    # Include DC for Parseval. The production one-sided CSD subsequently drops it.
    x = input_hz[crop:-crop] / config["laser_frequency_hz"]
    window = np.hanning(len(x))
    tapered = (x - x.mean(axis=0)) * window[:, None]
    transform = np.fft.rfft(tapered, axis=0)
    weights = np.full(len(transform), 2.0)
    weights[[0, -1]] = 1.0
    df = fs / len(x)
    spectral_energy = ((weights[:, None] * np.abs(transform)**2).sum(axis=0)
                       * df / (fs * np.dot(window, window)))
    time_energy = np.sum(tapered**2, axis=0) / np.dot(window, window)
    np.testing.assert_allclose(spectral_energy, time_energy, rtol=2e-14, atol=0)
    return {"synthetic_input_shape": list(input_hz.shape), "output_shape": list(obtained.shape),
            "upstream_csd_max_error_relative_to_bin_peak": max_scaled_error,
            "upstream_csd_max_error_tolerance": 1e-11,
            "parseval_max_relative_error": float(np.max(np.abs(spectral_energy / time_energy - 1))),
            "xy_phase_sign_at_0p06_hz": "positive_imaginary",
            "hermitian_max_abs_residual": float(np.max(np.abs(obtained - obtained.conj().swapaxes(-1, -2))))}


def verify_production_bundle(bundle, evidence, frequency, mask, obs_shape):
    full_hash = digest(bundle)
    np.testing.assert_equal(full_hash, evidence["observed_sha256"])
    with h5py.File(bundle) as h5:
        np.testing.assert_array_equal(h5["frequency_full"][:], frequency)
        np.testing.assert_array_equal(h5["pe_frequency_mask"][:], mask)
        np.testing.assert_array_equal(h5["frequency"][:], frequency[mask])
        np.testing.assert_array_equal(h5["data/obs_csd_star"].shape, obs_shape)
    return {"status": "exact_frequency_mask_match", "sha256": full_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-081-bundle", type=Path, help="Optional exact A800 production input")
    args = parser.parse_args()
    # Import only the pinned driver functions. The upstream import changes cwd.
    with chdir(ROOT), redirect_stdout(io.StringIO()):
        driver = importlib.import_module("scripts.astro.ch33_sw10_fullxyz_20260531")
    config = json.loads(CONFIG.read_text())
    audit = json.loads((PROVENANCE / "audit.json").read_text())
    evidence = json.loads((PROVENANCE / "fit_081-a800-readability.json").read_text())
    manifest = json.loads((UPSTREAM / "reference/data_manifest.json").read_text())
    fs = config["sample_rate_hz"]
    np.testing.assert_equal(config["raw_samples_per_segment"], int(config["segment_seconds"] * fs))
    np.testing.assert_equal(config["segment_seconds"] * fs**2 / 2, config["likelihood_factor"])
    np.testing.assert_equal(config["laser_frequency_hz"], driver.F_LASER)
    np.testing.assert_equal(config["nominal_arm_length_m"], driver.L)
    np.testing.assert_equal(config["speed_of_light_m_per_s"], driver.c)

    frequency, mask, centers = frequency_grid_and_mask(config)
    reference_path = "data/frequency_grid.h5"
    np.testing.assert_equal(digest(UPSTREAM / reference_path), manifest[reference_path]["sha256"])
    original = driver.read_frequency_source(UPSTREAM / reference_path)
    band = config["frequency_mask"]
    original_mask, original_notches = driver.build_equal_arm_mask(
        original, f_min=band["minimum_hz_inclusive"], f_max=band["maximum_hz_inclusive"],
        notch_width=band["notch_half_width_hz_inclusive"])
    np.testing.assert_array_equal(frequency, original)
    np.testing.assert_array_equal(mask, original_mask)
    np.testing.assert_array_equal(centers, original_notches["center_hz"])
    np.testing.assert_equal(len(frequency), band["positive_bins_before_mask"])
    np.testing.assert_equal(int(mask.sum()), band["retained_bins"])
    retained = frequency[mask]
    np.testing.assert_array_equal(evidence["datasets"]["frequency"]["shape"], [len(retained)])
    np.testing.assert_array_equal(evidence["datasets"]["data/obs_csd_star"]["shape"], config["obs_shape"])
    bundle_result = (verify_production_bundle(args.fit_081_bundle, evidence, frequency, mask, config["obs_shape"])
                     if args.fit_081_bundle else {
                         "status": "a800_sha256_and_shapes_from_p1_1",
                         "sha256": evidence["observed_sha256"],
                         "stored_mask_directly_read": False,
                     })
    plot_provenance = json.loads((ROOT / "results/taiji-sgwb-time-domain/formal-sampling/"
                                 "posterior-figures/provenance.json").read_text())
    report = {"status": "pass", "upstream_commit": plot_provenance["upstream_commit"],
              "observation_config_sha256": digest(CONFIG),
              "cases": verify_metadata(config, audit["cases"], retained),
              "orbit_checks": verify_orbits(config, manifest),
              "frequency_grid": {"reference_sha256": manifest[reference_path]["sha256"],
                                 "exact_full_grid_and_upstream_mask_match": True,
                                 "spacing_hz": float(frequency[0]),
                                 "retained_range_hz": [float(retained[0]), float(retained[-1])],
                                 "positive_bins": len(frequency), "retained_bins": len(retained),
                                 "notch_centers_hz": centers.tolist(),
                                 "mask_zero_based_index_encoding": "int64 little-endian",
                                 "retained_indices_sha256": hashlib.sha256(
                                     np.flatnonzero(mask).astype("<i8").tobytes()).hexdigest()},
              "fit_081_production_bundle": bundle_result,
              "td_preprocessing": verify_td_fft(config, driver, mask)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
