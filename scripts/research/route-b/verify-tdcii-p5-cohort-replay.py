#!/usr/bin/env python3
"""Compare a regenerated validation split and an independent cohort freeze."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/route-b/tdcii-p5-cohort.json"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def compare_validation(original, replayed, config):
    first, second = (read(directory / "manifest.json") for directory in (original, replayed))
    n = config["counts"]["validation"]
    limit = config["replay"]["relative_fft_max"]
    if any(item["split"] != "validation" or len(item["observations"]) != n for item in (first, second)):
        raise ValueError("Unexpected validation split or size")
    differences = Counter()
    maximum = 0.
    exact = 0
    for expected, actual in zip(first["observations"], second["observations"], strict=True):
        if expected["id"] != actual["id"] or expected["streams"] != actual["streams"]:
            raise ValueError("Validation replay changed observation identity or streams")
        source, regenerated = original / expected["archive"], replayed / actual["archive"]
        if digest(source) != expected["sha256"] or digest(regenerated) != actual["sha256"]:
            raise ValueError("Archive does not match its validation manifest")
        exact += expected["sha256"] == actual["sha256"]
        with np.load(source, allow_pickle=False) as a, np.load(regenerated, allow_pickle=False) as b:
            if a.files != b.files:
                raise ValueError("Validation replay changed archive schema")
            for key in a.files:
                x, y = a[key], b[key]
                if np.array_equal(x, y):
                    continue
                if (x.shape != y.shape or x.dtype != y.dtype
                        or key not in ("G_fft_xyz", "P_fft_xyz", "foreground_G_fft_xyz", "foreground_P_fft_xyz")
                        or not np.isfinite(x).all() or not np.isfinite(y).all()):
                    raise ValueError(f"Unexpected validation replay change: {key}")
                error = float(np.max(np.abs(x-y))/np.max(np.abs(x)))
                if not np.isfinite(error) or error > limit:
                    raise ValueError(f"Validation FFT replay error for {key}: {error}")
                maximum = max(maximum, error)
                differences[key] += 1
    return {"freshly_regenerated_split": "validation", "realizations_compared": n,
            "exact_archive_count": exact, "max_fft_relative_peak": maximum, "relative_tolerance": limit,
            "arrays_with_roundoff_differences": dict(differences),
            "replay_manifest_sha256": digest(replayed / "manifest.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-dir", "replayed-validation", "first-evidence", "second-evidence", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    receipt = compare_validation(args.run_dir / "validation", args.replayed_validation, read(CONFIG))
    file_hashes = {}
    for name in ("verification.json", "fit-manifest.json"):
        expected = digest(args.first_evidence / name)
        if expected != digest(args.second_evidence / name):
            raise ValueError(f"Second freeze changed {name}")
        file_hashes[name.replace(".json", "_sha256")] = expected
    transforms = read(args.first_evidence / "verification.json")["whitening"]
    published = digest(args.first_evidence / "whitening-frequency.npz")
    if published != transforms["file_sha256"]:
        raise ValueError("Frozen transform file does not match both verification reports")
    receipt["independent_freeze_identical"] = {**file_hashes, "whitening_sha256": published}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("P5.4 validation and independent cohort freeze replay passed")


if __name__ == "__main__":
    main()
