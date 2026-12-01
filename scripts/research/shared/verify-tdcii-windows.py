#!/usr/bin/env python3
"""Check the frozen windows against the permitted orbit and published TCB grids."""

import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/shared/tdcii-observation-windows.json"
sys.path.insert(0, str(ROOT / "src"))
from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask
from sgwb_diffusion.data.tdcii_windows import tdcii_window


def read(path):
    return json.loads(path.read_text())


def digest(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def verify_time(grid, starts, count, step, support):
    bounds = []
    for first in starts:
        indices = first + np.arange(count, dtype=np.int64)
        values = grid[first:first + count]
        np.testing.assert_array_equal(values, indices * step)
        if not support[0] <= values[0] <= values[-1] <= support[1]:
            raise ValueError("Raw window requires orbital extrapolation")
        bounds.append([int(values[0]), int(values[-1])])
    return bounds


def reference_fd(input_contract):
    original = read(ROOT / input_contract["reference_observation_contract"])
    campaign = read(ROOT / input_contract["reference_provenance"])
    entry = campaign["cases"]["fit_079"]["author_posterior"]
    archived = ROOT / "external/taiji-sgwb-time-domain" / entry["path_under_upstream"]
    np.testing.assert_equal(hashlib.sha256(archived.read_bytes()).hexdigest(), entry["sha256"])
    grid, mask, centers = frequency_grid_and_mask(original)
    with h5py.File(archived, "r") as file:
        np.testing.assert_array_equal(grid[mask], file["frequency"][:])
    retained = grid[mask]
    summary = {"retained_bins": len(retained), "frequency_sha256": digest(retained, "<f8"),
               "positive_grid_mask_sha256": digest(mask, "u1"), "retained_band_hz": retained[[0, -1]].tolist(),
               "nominal_notches_hz": centers.tolist(), "figure_8_match": True}
    return summary, retained


def main():
    config = read(CONFIG)
    inputs = read(ROOT / config["input_contract"])
    detector = read(ROOT / config["detector_contract"])
    observed = read(ROOT / config["detector_evidence"])
    original = read(ROOT / inputs["reference_observation_contract"])
    parameters = read(ROOT / inputs["parameter_contract"])
    peak = 10 ** next(field["injection_code"] for field in parameters["parameters"] if field["name"] == "log_fp")
    arm = detector["static_fd"]["nominal_arm_length_m"]
    c = original["speed_of_light_m_per_s"]
    td = config["td"]
    np.testing.assert_equal(td["channels"], inputs["channels"])
    np.testing.assert_equal(td["tdi_channels"], original["tdi_measurements"])
    np.testing.assert_equal(td["cadence_s"], detector["coverage_probe"]["cadence_s"])

    fd, fd_frequencies = reference_fd(inputs)
    results = {}
    for label in config["presets"]:
        layout = tdcii_window(config, label, arm, c)
        step = layout["cadence_s"]
        nfft = layout["fft_samples"]
        count = layout["raw_samples_per_segment"]
        starts, kept = layout["raw_start_indices"], layout["retained_start_indices"]
        bins = layout["rfft_bin_indices"]
        grid = layout["frequency_grid_hz"]
        selected = grid[bins]
        np.testing.assert_allclose(selected, bins / (step * nfft), rtol=5e-16, atol=0)
        np.testing.assert_equal(kept - starts, td["crop_samples_each_end"])
        low, high = config["presets"][label]["band_hz"]
        if bins[0] == 0 or bins[-1] >= len(grid) - 1 or not (low <= selected[0] <= selected[-1] <= high):
            raise ValueError("Selected bins violate the registered band or DC/Nyquist rule")
        np.testing.assert_equal(np.diff(starts), count)
        windows = {}
        clearances = {}
        for name in td["orbital_backend"]:
            case = inputs["configurations"][name]
            np.testing.assert_equal(step, case["tdcii_sample_interval_s"])
            coverage = observed["time_domain"][name]["orbit"]
            if td["crop_samples_each_end"] < coverage["guard_samples_each_side"]:
                raise ValueError("Configured crop is below the orbital guard")
            root = ROOT / inputs["data_roots"]["local_" + case["product_root"]]
            with h5py.File(root / case["tdcii_product"], "r") as file:
                windows[name] = verify_time(file["data/time"], starts, count, step,
                                            coverage["safe_input_sample_range_tcb_s"])
            # Single-arm proxy is a clearance diagnostic for the chosen low-frequency bands.
            first_null_proxy = 1 / (4 * coverage["light_time_range_s"][1])
            clearances[name] = first_null_proxy - selected[-1]
        np.testing.assert_equal(windows["equal_arm_td"], windows["unequal_arm_td"])
        if min(clearances.values()) <= td["frequency_mask"]["notch_half_width_hz_inclusive"]:
            raise ValueError("TD band approaches the first-null proxy; recheck the response before using it")
        bounds = [[int(t * step), int((t + nfft - 1) * step)] for t in kept]
        ratio = selected[-1] / peak
        fd_common_band = fd_frequencies[(fd_frequencies >= low) & (fd_frequencies <= high)]
        if not fd_common_band.size:
            raise ValueError("Registered comparison band has no retained FD bins")
        results[label] = {
            "raw_tcb_ranges_equal_and_unequal_s": windows["equal_arm_td"],
            "fft_tcb_ranges_equal_and_unequal_s": bounds,
            "raw_starts_sha256": digest(starts, "<i8"),
            "fft_starts_sha256": digest(kept, "<i8"),
            "raw_samples_per_segment": count, "fft_samples": nfft,
            "frequency_resolution_hz": 1 / (step * nfft), "nyquist_hz": 0.5 / step,
            "retained_count": len(bins), "retained_bin_index_range": bins[[0, -1]].tolist(),
            "retained_band_hz": selected[[0, -1]].tolist(),
            "mask_sha256": digest(layout["frequency_mask"], "u1"),
            "retained_rfft_bin_indices_sha256": digest(bins, "<i8"),
            "retained_frequency_sha256": digest(selected, "<f8"),
            "shared_td_frequency_grid": True,
            "common_requested_band_hz": [low, high],
            "reference_fd_bins_in_common_requested_band": len(fd_common_band),
            "nominal_notches_intersecting_band_hz": layout["notch_centers_intersecting_band_hz"].tolist(),
            "high_edge_to_first_arm_null_proxy_clearance_hz": {key: float(value) for key, value in clearances.items()},
            "sound_wave_peak_in_retained_span": bool(selected[0] <= peak <= selected[-1]),
            "bins_above_sound_wave_peak": int(np.count_nonzero(selected > peak)),
            "sound_wave_template_high_edge_over_peak": float(ratio**3 * (7 / (4 + 3 * ratio**2))**3.5),
        }
    if results["p3_four_day"]["sound_wave_peak_in_retained_span"]:
        raise ValueError("The four-day engineering band unexpectedly covers the peak")
    eight = results["p3_eight_day"]
    if not eight["sound_wave_peak_in_retained_span"] or eight["sound_wave_template_high_edge_over_peak"] >= 0.5:
        raise ValueError("The eight-day diagnostic band misses the peak or half-height descending wing")
    print(json.dumps({
        "status": "pass", "configuration_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "sound_wave_injected_peak_hz": peak, "static_fd": fd, "td_presets": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
