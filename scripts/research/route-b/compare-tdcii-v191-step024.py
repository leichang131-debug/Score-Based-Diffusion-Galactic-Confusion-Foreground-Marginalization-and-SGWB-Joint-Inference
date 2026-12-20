#!/usr/bin/env python3
"""Compare a source-level replay against the archived 02.4 pilot."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def compare(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("Different power results fields")
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        for first, second in zip(actual, expected, strict=True):
            compare(first, second)
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-13)
    elif actual != expected:
        raise ValueError(f"Mismatched values {actual!r} and {expected!r}")


def paths_match(original, regenerated, name):
    return digest(original / name) == digest(regenerated / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    original, regenerated = args.original.resolve(), args.replay.resolve()
    if original == regenerated:
        raise ValueError("Use two separate run directories")
    checks = {}
    with np.load(original / "pilot.npz", allow_pickle=False) as expected:
        with np.load(regenerated / "pilot.npz", allow_pickle=False) as actual:
            if set(expected.files) != set(actual.files):
                raise ValueError("Changed pilot fields")
            for name in expected.files:
                if name == "timing":
                    continue
                x, y = expected[name], actual[name]
                if x.dtype.kind == "f":
                    np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-13, equal_nan=False)
                    maximum = float(np.max(np.abs(x-y)))
                else:
                    np.testing.assert_array_equal(x, y)
                    maximum = None
                checks[name] = dict(max_absolute_difference=maximum, array_equal=np.array_equal(x, y))
    with (original / "intervals.csv").open(newline="") as first:
        with (regenerated / "intervals.csv").open(newline="") as second:
            one, two = csv.reader(first), csv.reader(second)
            if next(one) != next(two):
                raise ValueError("Interval column change")
            max_interval_diff = 0.
            count = 0
            for row, other in zip(one, two, strict=True):
                if row[:4] != other[:4]:
                    raise ValueError("Changed interval keys or count")
                for x, y in zip(row[4:], other[4:], strict=True):
                    if x == y:
                        continue
                    compare(float(x), float(y))
                    max_interval_diff = max(max_interval_diff, abs(float(x)-float(y)))
                count += 1
    compare(json.loads((original / "power.json").read_text()),
            json.loads((regenerated / "power.json").read_text()))
    r, s = [json.loads((p / "verification.json").read_text()) for p in (original, regenerated)]
    for key in ("protocol_commit", "protocol_sha256", "runner_sha256", "admission", "sampling"):
        compare(r[key], s[key])
    for key in ("cutpoints", "counts"):
        compare(r["coverage"][key], s["coverage"][key])
    out = dict(
        status="pass", estimator="Repeat the committed development run using the exact same streams.",
        numeric_tolerance=dict(rtol=1e-8, atol=1e-13),
        physical_array_differences=checks,
        intervals_count=count, max_absolute_interval_difference=max_interval_diff,
        power_reproduced=True, admission_reproduced=True, timing_in_comparison=False,
        replay_resources=s["resources"],
        files={name: dict(original_sha256=digest(original / name),
                          replay_sha256=digest(regenerated / name),
                          match_bytes=paths_match(original, regenerated, name))
               for name in ("pilot.npz", "intervals.csv", "power.json", "verification.json")},
    )
    args.receipt.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(f"PASS full replay, {count} interval rows and all power results")


if __name__ == "__main__":
    main()
