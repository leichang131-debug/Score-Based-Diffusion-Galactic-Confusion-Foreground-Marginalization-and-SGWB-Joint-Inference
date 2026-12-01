#!/usr/bin/env python3
"""Check the ready-to-read P2.5 observation settings and spectral archive."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_tdcii_p2_pilot import ROOT, digest, file_digest, read

RESULT = ROOT / "results/research/route-a/p2-tdcii-convergence"
CONFIG = ROOT / "configs/research/route-a/tdcii-p2-convergence.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = read(RESULT / "verification.json")
    config = read(CONFIG)
    archive_hash = file_digest(args.artifacts)
    if (report["status"] != "pass_two_day_equal_arm" or not all(report["gates"].values())
            or report["config_sha256"] != file_digest(CONFIG) or archive_hash != report["artifact_sha256"]):
        raise ValueError("Convergence report or archive fingerprint mismatch")
    for name, fingerprint in report["local_code_sha256"].items():
        if file_digest(ROOT / name) != fingerprint:
            raise ValueError(f"Convergence run code fingerprint mismatch: {name}")
    recommendation = report["recommendation"]
    with np.load(args.artifacts, allow_pickle=False) as data:
        frequency = data["frequency_hz"]
        rows = data["recommended_guarded_row_ids"]
        global_rows = data["recommended_global_row_ids"]
        powers = data["recommended_uncut_band_power"]
        if (frequency.shape != (395,) or not np.all(np.diff(frequency) > 0)
                or digest(frequency, "<f8") != report["case_frequency_sha256"]
                or len(rows) != recommendation["guarded_rows"]
                or digest(rows, "<i8") != recommendation["guarded_row_ids_sha256"]
                or not np.all(np.diff(rows) > 0) or not np.all(np.diff(global_rows) > 0)
                or np.setdiff1d(rows, global_rows, assume_unique=True).size
                or powers.shape != (len(report["source_levels"][0]["count_by_band"]),)
                or not np.all(np.isfinite(powers) & (powers > 0))):
            raise ValueError("Invalid frozen axes, source IDs or band powers")
        spectra = {}
        for label in config["points"]:
            a = data[label + "_recommended_csd"]
            scale = np.max(np.abs(a), axis=(-2, -1), keepdims=True)
            if a.shape != (2, len(frequency), 3, 3) or not np.all(np.isfinite(scale) & (scale > 0)):
                raise ValueError(f"Invalid spectral matrices at {label}")
            normalized = a / scale
            adjoint = normalized.swapaxes(-2, -1).conj()
            hermitian_defect = float(np.max(np.abs(normalized - adjoint)))
            eigen_min = float(np.min(np.linalg.eigvalsh((normalized + adjoint) / 2)))
            if hermitian_defect > 1e-12 or eigen_min < -1e-12:
                raise ValueError(f"Covariance must be Hermitian and positive semidefinite: {label}")
            spectra[label] = {"shape": list(a.shape), "max_scaled_hermitian_defect": hermitian_defect,
                              "minimum_scaled_eigenvalue": eigen_min}
    result = {"status": "pass", "archive_sha256": archive_hash,
              "verification_sha256": file_digest(RESULT / "verification.json"),
              "frequency_sha256": report["case_frequency_sha256"],
              "guarded_row_ids_sha256": recommendation["guarded_row_ids_sha256"],
              "spectra": spectra, "absolute_rescaled_matrix_tolerance": 1e-12}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
