#!/usr/bin/env python3
"""Compare the historical fast SFT evaluator with the exact waveform fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from Triangle.Constants import C
from Triangle.Orbit import Orbit
from Triangle.TDIFly import TDIFlyGB

from sgwb_diffusion.physics.tdcii_convergence import complex_envelope, windowed_branches
from sgwb_diffusion.physics.tdcii_cw_response import frozen_samples
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters


CONFIG = Path("configs/research/route-b/v193-step0602/protocol.json")
P1_INPUT = Path("configs/research/shared/tdcii-p1-input-contract.json")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest(values, dtype):
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


def relative(left, right):
    axis = tuple(range(1, left.ndim))
    return np.sqrt(np.sum(np.abs(left-right)**2, axis=axis) / np.sum(np.abs(right)**2, axis=axis))


def replay(fixture):
    protocol = json.loads(CONFIG.read_text())
    p1 = json.loads(P1_INPUT.read_text())
    layout = protocol["observational_layout"]
    convergence = json.loads(Path("configs/research/route-a/tdcii-v193-step0602-guards.json").read_text())
    official_dir = Path(p1["data_roots"]["local_orbits"]) / p1["configurations"]["equal_arm_td"]["orbit_subdirectory"]
    orbit = Orbit(str(official_dir), tstart=0, pn_order=0)
    waveform_report = json.loads(fixture.with_name("waveform-verification.json").read_text())
    if waveform_report["protocol_sha256"] != sha(CONFIG) or waveform_report["quadratures_sha256"] != sha(fixture):
        raise ValueError("Waveform fixture differs from the frozen protocol or receipt")
    pinned_guard = protocol["preregistered_guard_subprotocol"]
    if sha(Path(pinned_guard["path"])) != pinned_guard["sha256"]:
        raise ValueError("Guard experiment configuration changed")
    times = frozen_samples(layout)
    count = layout["raw_samples_per_day"]
    nfft = layout["fft_samples"]
    crop = layout["crop_each_side"]
    dt = layout["cadence_s"]
    paths = xyz2_p_strings()
    with np.load(fixture, allow_pickle=False) as w:
        rows = w["source_rows"].copy()
        ids = w["source_ids"]
        bins = w["fft_bins"]
        direct = np.stack((w["direct_a"], w["direct_b"]), axis=1)
    rows[:, 5] = 0
    # The legacy engine uses the ±3 half-period harmonics from P2.5,
    # with one final crop/window/FFT per physical day.
    guard_engine = convergence.get("spectral_engine", {})
    p25 = json.loads(Path("configs/research/route-a/tdcii-p2-convergence.json").read_text())
    order = p25["spectral_engine"]["half_period_harmonics"]
    if guard_engine and guard_engine["half_period_harmonics"] != order:
        raise ValueError("Guard engine does not match P2.5 harmonics")
    modes = np.arange(-order, order+1)
    levels = []
    previous = None
    for intervals in protocol["direct_waveform_cases"]["slow_envelope_intervals_per_day"]:
        a, b = [], []
        for day in range(layout["days"]):
            begin = day*count + crop
            model = TDIFlyGB(orbit, paths, times[begin:begin+nfft], Nsparse=intervals, drop_points=1)
            spectrum = model(tdifly_parameters(rows), domain="frequency")
            coefficients = complex_envelope(spectrum, model, rows[:, 1], modes)
            plus, minus = windowed_branches(coefficients, rows[:, 1], bins[None, :], modes, nfft, dt)
            a.append(plus+minus)
            b.append(1j*(plus-minus))
        packed = np.stack([np.stack(branch, axis=1) for branch in (a,b)], axis=1)
        levels.append({
            "intervals": intervals,
            "relative_vs_dense_direct_per_source": relative(packed, direct).tolist(),
            "max_relative_vs_dense_direct": float(np.max(relative(packed, direct))),
            "max_change_from_previous": None if previous is None else float(np.max(relative(previous, packed))),
            "quadratures_sha256": digest(packed, "<c16"),
        })
        previous = packed
    return {
        "schema": "v1.9.3 06.0.2 spectral engine bridge",
        "scope": "Eight physical sources, two days, untaper-truncated carrier support. Both paths share the same frozen crop and symmetric Hann. The direct reference is the physical real Triangle waveform on every time sample.",
        "protocol_sha256": sha(CONFIG),
        "waveform_fixture_sha256": sha(fixture),
        "retained_fft_bins": bins.size,
        "source_ids": ids.tolist(),
        "harmonics": modes.tolist(),
        "levels": levels,
        "historical_spectral_engine_relative_tolerance": p25["spectral_engine"]["time_reference_relative_tolerance"],
        "all_levels_pass_historical_tolerance": all(
            level["max_relative_vs_dense_direct"] <= p25["spectral_engine"]["time_reference_relative_tolerance"]
            for level in levels
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--waveform-fixture", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report = replay(args.waveform_fixture)
    with args.out.open("x") as file:
        file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["all_levels_pass_historical_tolerance"], "levels": report["levels"]}, indent=2))
    raise SystemExit(0 if report["all_levels_pass_historical_tolerance"] else 1)
