#!/usr/bin/env python3
"""Measure released foreground in P2's two-day window without fitting the release."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import c

from verify_tdcii_p2_pilot import ROOT, SHARED, digest, file_digest, read
from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = ROOT / "results/research/shared"
    inputs = read(SHARED / "tdcii-p1-input-contract.json")
    detector = read(SHARED / "tdcii-detector-contract.json")
    windows = read(SHARED / "tdcii-observation-windows.json")
    local_inputs = read(evidence / "p1-tdcii-input-contract/local-inputs.json")["products"]
    layout = tdcii_window(windows, "p2_two_day", detector["static_fd"]["nominal_arm_length_m"], c)
    expected = read(evidence / "p1-tdcii-observation-windows/verification.json")["td_presets"]["p2_two_day"]
    count = layout["raw_samples_per_segment"]
    by_geometry = {}
    for geometry in ("equal_arm_td", "unequal_arm_td"):
        setup = inputs["configurations"][geometry]
        path = ROOT / inputs["data_roots"]["local_" + setup["product_root"]] / setup["tdcii_product"]
        sha256 = file_digest(path)
        if sha256 != local_inputs[geometry]["sha256"]:
            raise ValueError("Published observation hash mismatch")
        with h5py.File(path, "r") as obs:
            days = []
            for first in layout["raw_start_indices"]:
                axis = np.arange(first, first + count) * layout["cadence_s"]
                np.testing.assert_array_equal(obs["data/time"][first:first + count], axis)
                days.append(obs["data/foreground"][:, first:first + count].T)
        output = tdcii_spectra(np.stack(days), layout)
        if digest(output.frequency, "<f8") != expected["retained_frequency_sha256"]:
            raise ValueError("Frequency hash mismatch")
        frequency = output.frequency
        bands = [(0.001, 0.0032), (0.0032, 0.004), (0.004, 0.0056)]
        psd = output.obs_csd_star / output.fft_psd_factor
        result = []
        for low, high in bands:
            mask = (frequency >= low) & (frequency < high)
            average = psd[:, mask].mean(axis=1)
            if not np.isfinite(average).all() or not np.all(average.diagonal(axis1=-2, axis2=-1).real > 0):
                raise ValueError("Expected finite nonzero release foreground band powers")
            result.append({"edge_hz": [low, high], "bins": int(mask.sum()), "mean_psd_real": average.real.tolist(),
                           "mean_psd_imag": average.imag.tolist()})
        by_geometry[geometry] = {"file": path.name, "sha256": sha256, "fft_shape": list(output.fft_xyz.shape),
                                 "fft_sha256": digest(output.fft_xyz, "<c16"),
                                 "mean_left_conjugate_psd_by_band_and_day": result}
    report = {"status": "published_diagnostic_only", "preset": "p2_two_day",
              "frequency_sha256": expected["retained_frequency_sha256"],
              "raw_start_indices": layout["raw_start_indices"].tolist(),
              "published_foreground": by_geometry}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
