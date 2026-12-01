#!/usr/bin/env python3
"""Verify the shared TDC II FFT coordinates, spectrum scale and data linearity."""

import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/shared/tdcii-observation-windows.json"
EVIDENCE = ROOT / "results/research/shared/p1-tdcii-observation-windows/verification.json"
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.route_b_features import fft_real_covariance, unpack_xyz
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window


def read(path):
    return json.loads(path.read_text())


def digest(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def relative_peak(observed, expected):
    return float(np.max(np.abs(observed - expected)) / np.max(np.abs(expected)))


def reference_dft(xyz, layout, bins):
    count, size = layout["raw_samples_per_segment"], layout["fft_samples"]
    left = (count - size) // 2
    x = xyz[:, left:left + size]
    n = np.arange(size)
    window = (1 - np.cos(2 * np.pi * n / (size - 1))) / 2
    design = np.exp(-2j * np.pi / size * bins[:, None] * n) * window
    # Pull the mean-removal projection back onto the DFT kernel.
    return np.einsum("kn,dni->dki", design - design.mean(axis=1, keepdims=True), x)


def check_coordinates(output):
    d = output.fft_xyz
    direct = np.einsum("dfi,dfj->dfij", np.conjugate(d), d)
    error = relative_peak(output.obs_csd_star, direct)
    np.testing.assert_array_less(error, 1e-15)
    np.testing.assert_array_equal(d, unpack_xyz(output.packed_xyz))
    np.testing.assert_array_equal(output.packed_xyz[:3], np.moveaxis(d.real, -1, 0))
    np.testing.assert_array_equal(output.packed_xyz[3:], -np.moveaxis(d.imag, -1, 0))
    np.testing.assert_array_less(relative_peak(output.obs_csd_star, output.obs_csd_star.swapaxes(-1, -2).conj()), 1e-15)
    return error


def check_tone(layout):
    count, nfft = layout["raw_samples_per_segment"], layout["fft_samples"]
    crop = (count - nfft) // 2
    bins = layout["rfft_bin_indices"]
    selected = len(bins) // 2
    target = bins[selected]
    amplitudes = np.array([0.75, 2.0, 1.25])
    phases = np.array([0.21, 1.13, -0.36])
    sample = np.arange(nfft)
    tone = amplitudes * np.cos(2 * np.pi * target * sample[:, None] / nfft + phases)
    xyz = np.zeros((len(layout["raw_start_indices"]), count, 3))
    xyz[:, crop:crop + nfft] = tone + [4, -6, 2]
    xyz[:, :crop] = 99  # discarded before estimating the mean
    xyz[:, crop + nfft:] = -30
    output = tdcii_spectra(xyz, layout)
    csd_error = check_coordinates(output)
    probe_positions = [0, selected, len(bins) - 1]
    probe = bins[probe_positions]
    independent = reference_dft(xyz, layout, probe)
    error = relative_peak(output.fft_xyz[:, probe_positions], independent)
    np.testing.assert_array_less(error, 2e-11)
    np.testing.assert_equal(np.argmax(np.abs(output.fft_xyz[0]), axis=0), selected)
    window = (1 - np.cos(2 * np.pi * sample / (nfft - 1))) / 2
    mirror = np.sum(window * np.exp(-4j * np.pi * target * sample / nfft))
    expected = 0.5 * amplitudes * (window.sum() * np.exp(1j * phases) + mirror * np.exp(-1j * phases))
    amplitude_error = relative_peak(output.fft_xyz[0, selected], expected)
    np.testing.assert_array_less(amplitude_error, 2e-11)
    np.testing.assert_equal(np.abs(output.obs_csd_star[0, selected, 0, 1].imag) > 0, True)
    expected_q = 3 * (nfft - 1) / (16 * layout["cadence_s"])
    np.testing.assert_allclose(output.fft_psd_factor, expected_q, rtol=2e-15, atol=0)
    interior = np.arange(1, nfft // 2, dtype=np.int64)
    full = tdcii_spectra(xyz, {**layout, "rfft_bin_indices": interior})
    tapered_tone = (tone - tone.mean(axis=0)) * window[:, None]
    edge = np.stack([np.sum(tapered_tone, axis=0), np.sum(tapered_tone * (-1.)**sample[:, None], axis=0)])
    integral = (
        np.sum(np.abs(full.fft_xyz[0])**2, axis=0) + 0.5 * np.sum(np.abs(edge)**2, axis=0)
    ) / (output.fft_psd_factor * nfft * layout["cadence_s"])
    parseval_error = relative_peak(integral, np.sum(tapered_tone**2, axis=0) / np.dot(window, window))
    np.testing.assert_array_less(parseval_error, 2e-14)
    return {
        "one_sided_parseval_relative_peak_error": parseval_error,
        "probe_rfft_bins": probe.tolist(), "target_rfft_bin": int(target),
        "direct_dft_relative_peak_error": error, "coherent_tone_relative_peak_error": amplitude_error,
        "left_conjugate_csd_relative_peak_error": csd_error,
        "cross_imaginary_xy_sign": int(np.sign(output.obs_csd_star[0, selected, 0, 1].imag)),
        "window_energy": float(np.dot(window, window)), "fft_psd_factor": output.fft_psd_factor,
    }


def white_noise(layout, q):
    """Compare the measured covariance to the exact detrended white-noise expectation."""
    seed = 260106
    generator = np.random.default_rng(seed)
    count, size = layout["raw_samples_per_segment"], layout["fft_samples"]
    bins = layout["rfft_bin_indices"]
    indices = np.unique(np.linspace(0, len(bins) - 1, 8, dtype=int))
    chosen = bins[indices]
    mix = np.array([[1., 0., 0.], [0.6, 1.3, 0.], [-0.3, 0.7, 0.8]])
    psd = 2 * layout["cadence_s"] * (mix @ mix.T)
    n = np.arange(size)
    w = (1 - np.cos(2 * np.pi * n / (size - 1))) / 2
    kernel_dc = np.exp(-2j * np.pi / size * chosen[:, None] * n) @ w
    effective = q * (1 - np.abs(kernel_dc)**2 / (size * np.dot(w, w)))
    measured = np.zeros((3, 3), dtype=np.complex128)
    batch = 16
    repeats = 32
    batch_layout = {**layout, "raw_start_indices": np.arange(batch)}
    for _ in range(repeats):
        xyz = generator.standard_normal((batch, count, 3)) @ mix.T
        csd = tdcii_spectra(xyz, batch_layout).obs_csd_star[:, indices]
        measured += np.sum(csd / effective[None, :, None, None], axis=(0, 1))
    measured /= batch * repeats * len(chosen)
    error = relative_peak(measured, psd)
    np.testing.assert_array_less(error, 0.07)
    # The exact realification for proper complex inputs retains signed off-diagonals.
    c = psd.astype(complex)
    c[0, 1] += 0.4j
    c[1, 0] -= 0.4j
    lifted = fft_real_covariance(c[None, None], q)[0, 0]
    np.testing.assert_allclose(lifted[:3, :3], q * c.real / 2, rtol=0, atol=0)
    np.testing.assert_allclose(lifted[:3, 3:], -q * c.imag / 2, rtol=0, atol=0)
    np.linalg.cholesky(lifted)
    return {"seed": seed, "independent_segments": batch * repeats, "rfft_bins": chosen.tolist(),
            "known_one_sided_psd": psd.tolist(), "measured_psd_real": measured.real.tolist(),
            "measured_psd_imag": measured.imag.tolist(), "relative_peak_error": error,
            "maximum_exact_detrend_fraction": float(np.max(np.abs(1 - effective / q))),
            "proper_complex_covariance_realification": "pass"}


def published(path, layouts, reference):
    result = {}
    with h5py.File(path, "r") as file:
        for name, layout in layouts.items():
            count = layout["raw_samples_per_segment"]
            starts = layout["raw_start_indices"]

            def xyz_for(component):
                return np.stack([file[f"data/{component}"][:, start:start + count].T for start in starts])

            data = tdcii_spectra(xyz_for("XYZ"), layout)
            csd_error = check_coordinates(data)
            component_ffts = [tdcii_spectra(xyz_for(field), layout).fft_xyz
                              for field in ("noise", "sgwb", "foreground")]
            summed = component_ffts[0] + component_ffts[1] + component_ffts[2]
            error = relative_peak(data.fft_xyz, summed)
            np.testing.assert_array_less(error, 2e-12)
            freq_hash = digest(data.frequency, "<f8")
            np.testing.assert_equal(freq_hash, reference[name]["retained_frequency_sha256"])
            result[name] = {
                "fft_shape": list(data.fft_xyz.shape), "csd_shape": list(data.obs_csd_star.shape),
                "packed_shape": list(data.packed_xyz.shape), "fft_psd_factor": data.fft_psd_factor,
                "frequency_sha256": freq_hash, "fft_xyz_sha256": digest(data.fft_xyz, "<c16"),
                "csd_sha256": digest(data.obs_csd_star, "<c16"),
                "packed_sha256": digest(data.packed_xyz, "<f8"),
                "component_sum_relative_peak_error": error, "pack_unpack_exact": True,
                "left_conjugate_csd_relative_peak_error": csd_error,
            }
    return result


def main():
    config = read(CONFIG)
    inputs = read(ROOT / config["input_contract"])
    detector = read(ROOT / config["detector_contract"])
    original = read(ROOT / inputs["reference_observation_contract"])
    committed = read(EVIDENCE)
    config_hash = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    np.testing.assert_equal(config_hash, committed["configuration_sha256"])
    arm, c = detector["static_fd"]["nominal_arm_length_m"], original["speed_of_light_m_per_s"]
    layouts = {name: tdcii_window(config, name, arm, c) for name in config["presets"]}
    tones = {name: check_tone(layouts[name]) for name in ("midnight_smoke", "p2_one_day", "p3_eight_day")}
    white = {name: white_noise(layouts[name], tones[name]["fft_psd_factor"])
             for name in ("midnight_smoke", "p2_one_day")}
    prior_inputs = read(ROOT / "results/research/shared/p1-tdcii-input-contract/local-inputs.json")
    observations = {}
    for name in config["td"]["orbital_backend"]:
        case = inputs["configurations"][name]
        root = ROOT / inputs["data_roots"]["local_" + case["product_root"]]
        path = root / case["tdcii_product"]
        sha256 = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                sha256.update(chunk)
        np.testing.assert_equal(sha256.hexdigest(), prior_inputs["products"][name]["sha256"])
        observations[name] = {"file": path.name, "file_sha256": sha256.hexdigest(),
                              "presets": published(path, layouts, committed["td_presets"])}
    print(json.dumps({"status": "pass", "configuration_sha256": config_hash,
                      "tone_controls": tones, "white_noise_controls": white,
                      "published_observations": observations}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
