#!/usr/bin/env python3
"""Compare the corrected P2.6 file to the pinned, same-seed historical file."""

import argparse
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

from verify_tdcii_p2_pilot import ROOT, file_digest


HISTORY = "8811a884a7aa10e04a0c08584d6041f042b28a74"
BASELINE_REPORT = "results/research/route-a/p2-tdcii-paired/verification.json"
TOLERANCE = 1e-11


def relative(value, expected):
    error = np.max(np.abs(value - expected)) / np.max(np.abs(expected))
    if not np.isfinite(error) or error > TOLERANCE:
        raise ValueError(f"Array relative peak error {error:g} exceeds {TOLERANCE:g}")
    return float(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--corrected", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    old_hash, new_hash = file_digest(args.historical), file_digest(args.corrected)
    old_record = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show",
                                                      f"{HISTORY}:{BASELINE_REPORT}"]))
    if old_hash != old_record["hdf5_artifact"]["sha256"]:
        raise ValueError("Historical pair fingerprint differs from archived P2.6")
    with h5py.File(args.historical, "r") as old, h5py.File(args.corrected, "r") as new:
        old_manifest = json.loads(old["run_manifest"].asstr()[()])
        new_manifest = json.loads(new["run_manifest"].asstr()[()])
        if new_manifest["sgwb_polarization_average_to_sum"] != 2:
            raise ValueError("Corrected run uses the wrong polarization multiplier")
        for key in ("seeds", "source_rows_sha256", "time_sha256", "frequency_sha256", "theta"):
            if old_manifest[key] != new_manifest[key]:
                raise ValueError(f"Expected identical {key} in the normalization replay")
        ratios = {}
        for label in ("AST", "SW"):
            prev = old[f"component_time_series/{label}"][:]
            updated = new[f"component_time_series/{label}"][:]
            before_fft = old[f"G/{label}_fft_xyz"][:]
            after_fft = new[f"G/{label}_fft_xyz"][:]
            np.testing.assert_array_equal(after_fft, new[f"P/{label}_fft_xyz"][:])
            ratios[label] = {
                "corrected_over_historical_time_mean_square": float(np.vdot(updated, updated).real /
                                                                   np.vdot(prev, prev).real),
                "corrected_over_historical_retained_fft_power": float(np.vdot(after_fft, after_fft).real /
                                                                      np.vdot(before_fft, before_fft).real),
                "sqrt2_waveform_relative_peak_error": relative(updated, np.sqrt(2) * prev),
                "sqrt2_retained_fft_relative_peak_error": relative(after_fft, np.sqrt(2) * before_fft),
            }
        for label in ("ACC", "OMS"):
            np.testing.assert_array_equal(old[f"component_time_series/{label}"][:],
                                          new[f"component_time_series/{label}"][:])
        foreground = {label: relative(new[f"{label}/foreground_fft_xyz"][:],
                                      old[f"{label}/foreground_fft_xyz"][:]) for label in ("G", "P")}
    result = {"status": "pass", "historical_revision": HISTORY, "historical_hdf5_sha256": old_hash,
              "corrected_hdf5_sha256": new_hash, "component_scale_checks": ratios,
              "instrumental_ACC_OMS_time_realizations": "bitwise_equal",
              "foreground_relative_peak_errors": foreground, "relative_tolerance": TOLERANCE}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
