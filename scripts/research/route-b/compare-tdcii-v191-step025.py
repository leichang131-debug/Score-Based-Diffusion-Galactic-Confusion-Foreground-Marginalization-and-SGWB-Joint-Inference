#!/usr/bin/env python3
"""Check an end-to-end source replay against the archived 02.5 panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.archive.resolve() == args.replay.resolve():
        raise ValueError("Replay must be in a separate directory")
    original, regenerated = args.archive / "panel.npz", args.replay / "panel.npz"
    report = read(args.archive / "verification.json")
    repeat = read(args.replay / "verification.json")
    if (report["data_sha256"] != sha256(original) or repeat["data_sha256"] != sha256(regenerated)):
        raise ValueError("Received panel digest does not match its receipt")
    for key in ("protocol_commit", "protocol_sha256", "code_sha256", "support", "disposition", "sampling"):
        if report[key] != repeat[key]:
            raise ValueError(f"Replay differs in {key}")
    diagnostic = {}
    rtol, atol = 1e-8, 1e-7
    with np.load(original, allow_pickle=False) as expected:
        with np.load(regenerated, allow_pickle=False) as actual:
            if set(expected.files) != set(actual.files):
                raise ValueError("Different panel columns")
            for key in expected.files:
                if key == "timing":
                    continue
                x, y = expected[key], actual[key]
                if x.dtype.kind in ("f", "c"):
                    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=False, err_msg=key)
                    diagnostic[key] = float(np.max(np.abs(x - y)))
                else:
                    np.testing.assert_array_equal(x, y, err_msg=key)
    for first, second in zip(report["compressed"], repeat["compressed"], strict=True):
        for key in ("method", "selected_sources", "all_screening_targets"):
            if first[key] != second[key]:
                raise ValueError(f"Compression decision differs in {key}")
    payload = dict(status="pass", rtol=rtol, atol=atol, maxima=diagnostic,
                   source_replayed=True, decisions_reproduced=True,
                   original_sha256=report["data_sha256"], replay_sha256=repeat["data_sha256"],
                   replay_timing=repeat["timing"])
    args.receipt.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    print("PASS full E source replay, density, all 13 derivatives, Gram-based tensor and compression decisions")


if __name__ == "__main__":
    main()
