#!/usr/bin/env python3
"""Check slow-grid link denominators on all guarded two-day source IDs."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from Triangle.Constants import C

from sgwb_diffusion.physics.tdcii_cw_response import EqualArmCW
from sgwb_diffusion.physics.tdcii_detector import xyz2_p_strings


WAVEFORM = Path(__file__).with_name("probe-tdcii-v193-step0602-waveform.py")
LIMIT = 1e-12


def audit(receipt):
    api = runpy.run_path(str(WAVEFORM))
    protocol = api["read"](api["CONFIG"])
    report = json.loads(receipt.read_text())
    if report["protocol_sha256"] != api["sha"](api["CONFIG"]):
        raise ValueError("Wrong waveform protocol for the dense development selection")
    _, times, _, _, orbit, _ = api["inputs"](protocol)
    p1 = api["read"](api["INPUTS"])
    catalogue = Path(p1["data_roots"]["local_training"]) / "ComponentParameters" / p1["catalogue_members"]["full"]
    source = np.load(catalogue, mmap_mode="r", allow_pickle=False)
    with np.load(api["SUPPORT"], allow_pickle=False) as arrays:
        ids = arrays["recommended_guarded_row_ids"]
    rows = source[ids]
    settings = protocol["direct_waveform_cases"]
    intervals = settings["slow_envelope_intervals_per_day"][-1]
    halo = str(settings["time_halo_samples"][0])
    clock = np.concatenate([
        np.linspace(day["first_s"], day["final_s"], intervals+1)
        for day in report["time_halos"][halo]["by_day"]
    ])
    longitude, latitude = rows[:, 6:8].T
    k = -np.column_stack((np.cos(latitude)*np.cos(longitude), np.cos(latitude)*np.sin(longitude), np.sin(latitude)))
    smallest = np.inf
    case = {}
    for label, arm in orbit.ArmVectorfunctions().items():
        n = arm(clock).T
        for start in range(0, len(ids), 2048):
            denominator = np.abs(1 - k[start:start+2048] @ n)
            row, node = np.unravel_index(denominator.argmin(), denominator.shape)
            if denominator[row, node] < smallest:
                smallest = float(denominator[row, node])
                case = dict(link=label, row_id=int(ids[start+row]), tcb_s=float(clock[node]))
    t = float(times[-1])
    max_chirp = np.max(np.abs(rows[:, 2]*t+.5*rows[:, 3]*t*t))
    selected = source[[case["row_id"]]].copy()
    selected[:, 5] = 0
    paths = xyz2_p_strings()
    q0, q90 = api["triangle_waveforms"](orbit, paths, selected, times, (0, np.pi/2))
    reference = q0 - 1j*q90
    direct = EqualArmCW(orbit, paths, times, C)
    reconstruction = direct.remodulate(direct.envelope(selected), selected[:, 1], times)
    max_error = api["relative"](reconstruction, reference, peak=True)
    l2_error = api["relative"](reconstruction, reference)
    return dict(
        schema="v1.9.3 06.0.2 supplemental most aligned source development diagnostic",
        protocol_sha256=api["sha"](api["CONFIG"]),
        waveform_receipt_sha256=api["sha"](receipt),
        source_ids_sha256=api["array_sha"](ids, "<i8"),
        orbit_nodes_tcb_sha256=hashlib.sha256(np.asarray(clock, dtype="<f8").tobytes()).hexdigest(),
        source_count=len(ids), node_count=len(clock), link_count=len(orbit.ArmVectorfunctions()),
        minimum_absolute_denominator=smallest, method_hard_guard=LIMIT,
        minimum_case=case, supplementary_direct_full_grid_l2=l2_error,
        supplementary_direct_full_grid_peak_relative=max_error,
        max_absolute_chirp_offset_hz_at_final_tcb=float(max_chirp),
        scope="Scan of the accepted two-day equal-arm 64-interval nominal grid. The minimum was selected on development inputs, then checked with the dense orthodox reference across the two raw days.",
        passed=smallest>=LIMIT and max(max_error,l2_error)<=protocol["acceptance"]["full_rate_round_trip_max_relative"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--waveform-receipt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    stats = audit(args.waveform_receipt)
    with args.out.open("x") as stream:
        stream.write(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    print(json.dumps(stats, indent=2, allow_nan=False))
    raise SystemExit(0 if stats["passed"] else 1)
