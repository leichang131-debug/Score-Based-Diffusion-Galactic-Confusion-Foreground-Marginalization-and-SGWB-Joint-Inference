#!/usr/bin/env python3
"""Verify both E6 support probabilities by an independent capped 2D recurrence."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from math import comb, fsum, isclose
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def independent_count(centers, repeats, rate, icc, event_floor, occupied_floor):
    if icc == 0:
        masses = [
            comb(repeats, k) * rate**k * (1 - rate)**(repeats - k)
            for k in range(repeats + 1)
        ]
    else:
        a, b = rate * (1 / icc - 1), (1 - rate) * (1 / icc - 1)
        masses = [1.0]
        for k in range(repeats):
            masses.append(masses[-1] * (repeats - k) / (k + 1) * (a + k) / (b + repeats - k - 1))
    total_mass = fsum(masses)
    masses = [mass / total_mass for mass in masses]
    states = {(0, 0): 1.0}
    for _ in range(centers):
        updated = {}
        for (events, occupied), weight in states.items():
            for k, mass in enumerate(masses):
                key = min(events + k, event_floor), min(occupied + (k > 0), occupied_floor)
                updated[key] = updated.get(key, 0.0) + weight * mass
        states = updated
    return (
        fsum(weight for (events, _), weight in states.items() if events == event_floor),
        states.get((event_floor, occupied_floor), 0.0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    path = Path(__file__).resolve().with_name("audit-tdcii-v194-step065a-tail-feasibility.py")
    spec = spec_from_file_location("audit_tail_feasibility", path)
    audit = module_from_spec(spec)
    spec.loader.exec_module(audit)

    samples = [(32, 16, 40, 12), (3, 4, 2, 3), (12, 1, 11, 4)]
    passed = 0
    for centers, repeats, event_floor, occupied_floor in samples:
        for rate in audit.PLANNING["rates"]:
            for icc in audit.PLANNING["icc_scenarios"]:
                args_count = centers, repeats, rate, icc, event_floor, occupied_floor
                expected = independent_count(*args_count)
                actual = audit.clustered_count_sensitivity(*args_count)
                keys = "probability_of_event_count_gate", "probability_of_both_count_gates"
                for value, key in zip(expected, keys):
                    if not isclose(value, actual[key], rel_tol=2e-10, abs_tol=1e-300):
                        raise ArithmeticError(f"Independent count mismatch: {args_count}, {key}")
                passed += 1

    with TemporaryDirectory(prefix="tail-feasibility-") as temporary:
        base = Path(temporary)
        reproduced = base / "reproduced.json"
        command = [sys.executable, "-B", str(path), "--protocol"]
        subprocess.run([*command, str(args.protocol), "--out", str(reproduced)], check=True, capture_output=True)
        if args.receipt.read_bytes() != reproduced.read_bytes():
            raise ValueError("E6 receipt is not byte-reproducible")
        different = base / "mismatch.json"
        different.write_bytes(args.protocol.read_bytes() + b"\n")
        unexpected = base / "unexpected.json"
        reject = subprocess.run(
            [*command, str(different), "--out", str(unexpected)], capture_output=True, text=True,
        )
        if reject.returncode == 0 or "Pinned input digest mismatch" not in reject.stderr or unexpected.exists():
            raise ValueError("E6 accepted a modified protocol or wrote an output before refusing")
    print(f"{passed} capped two-dimensional recurrences passed")
    print("E6 receipt reproduced byte for byte")
    print("Modified protocol refused before output")


if __name__ == "__main__":
    main()
