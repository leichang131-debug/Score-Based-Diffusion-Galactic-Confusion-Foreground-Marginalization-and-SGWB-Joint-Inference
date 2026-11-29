#!/usr/bin/env python3
"""Scale the frozen coherent DWD pilot and check four-day phase continuity."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

import h5py
import numpy as np

from pilot_inputs import MANIFEST, PILOT, ROOT, UPSTREAM, digest, elapsed, prepare, read_json, require
from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask, td_segment_spectra
from sgwb_diffusion.physics.dwd import simulate_td_dwd_xyz


DAYS = (1, 2, 3, 4)
TOL = 1e-10


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if platform.system() == "Darwin" else 2**10)


def orbit_set(obs):
    from Triangle.Orbit import Orbit

    case = obs["cases"]["fit_081"]
    files = read_json(UPSTREAM / "reference/data_manifest.json")
    orbits, hashes = {}, {}
    for day in DAYS:
        relative = case["orbit_dir_template"].format(chunk1=day)
        folder = UPSTREAM / relative
        for prefix in ("SCP", "SCV"):
            for craft in (1, 2, 3):
                key = f"{relative}/{prefix}{craft}.dat"
                hashes[key] = digest(UPSTREAM / key)
                require(hashes[key] == files[key]["sha256"], f"Orbit hash mismatch for {key}")
        orbits[day] = Orbit(OrbitDir=str(folder), pn_order=case["pn_order"])
    return orbits, hashes


def validate_boundaries(orbits, binaries, day_seconds):
    """Check both orbit joins and the carrier phase at identical SSB times."""
    transitions = []
    for day in DAYS[:-1]:
        boundary = day * day_seconds
        left, right = orbits[day], orbits[day + 1]
        position_error = max(float(np.max(np.abs(left.rdata[key][1] - right.rdata[key][0])))
                             for key in left.rdata)
        velocity_error = max(float(np.max(np.abs(left.vdata[key][1] - right.vdata[key][0])))
                             for key in left.vdata)
        require(position_error == 0 and velocity_error == 0, f"Orbit gap at day {day}")

        # Compare adjacent representations at the same global SSB time,
        # on both sides of the boundary and across a retarded-time buffer.
        offsets = np.array([-500.0, -1.0, 0.0, 1.0, 500.0])
        phase_join, phase_reanchored, polarization_join = 0., 0., 0.
        for binary in binaries:
            a, b = binary.waveform(boundary - day_seconds), binary.waveform(boundary)
            join = np.max(np.abs(np.exp(1j * a._phase(day_seconds + offsets))
                                 - np.exp(1j * b._phase(offsets))))
            phase0 = np.remainder(
                2 * np.pi * (binary.frequency * boundary
                             + 0.5 * binary.frequency_derivative * boundary**2) - binary.initial_phase,
                2 * np.pi)
            f_at_boundary = binary.frequency + binary.frequency_derivative * boundary
            independently_reanchored = (phase0 + 2 * np.pi * f_at_boundary * offsets
                                        + np.pi * binary.frequency_derivative * offsets**2)
            formula = np.max(np.abs(np.exp(1j * b._phase(offsets))
                                    - np.exp(1j * independently_reanchored)))
            polarized = max(np.max(np.abs(x(day_seconds + offsets) - y(offsets)))
                            for x, y in ((a.hpfunc, b.hpfunc), (a.hcfunc, b.hcfunc)))
            phase_join = max(phase_join, float(join))
            phase_reanchored = max(phase_reanchored, float(formula))
            polarization_join = max(polarization_join, float(polarized / binary.amplitude))
        require(max(phase_join, phase_reanchored, polarization_join) <= TOL,
                f"Carrier phase failed at day {day}")
        transitions.append({"after_day": day, "global_boundary_ssb_seconds": boundary,
                            "orbit_position_difference_m": position_error,
                            "orbit_velocity_difference_m_per_s": velocity_error,
                            "adjacent_phase_phasor_max_abs": phase_join,
                            "reanchored_phase_phasor_max_abs": phase_reanchored,
                            "adjacent_polarization_difference_over_amplitude": polarization_join})
    return transitions


def simulate(day, orbit, binaries, obs, expected_grid):
    start = (day - 1) * obs["segment_seconds"]
    memory_before = peak_rss_mib()
    with redirect_stdout(sys.stderr):
        xyz, response_seconds = elapsed(simulate_td_dwd_xyz, orbit, binaries, start, obs)
    (frequency, coefficients, csd), fft_seconds = elapsed(td_segment_spectra, xyz, obs)
    np.testing.assert_array_equal(frequency, expected_grid)
    nfreq = len(frequency)
    require(xyz.shape == (obs["raw_samples_per_segment"], 3)
            and coefficients.shape == (nfreq, 3) and csd.shape == (nfreq, 3, 3),
            "Unexpected output shape")
    require(all(np.isfinite(a).all() for a in (xyz, coefficients, csd))
            and np.max(np.abs(xyz)) > 0 and np.max(np.abs(csd)) > 0, f"Invalid data on day {day}")
    hermitian = float(np.max(np.abs(csd - csd.conj().swapaxes(-1, -2))) / np.max(np.abs(csd)))
    require(hermitian <= TOL, f"Non-Hermitian CSD on day {day}")
    timing = {"day": day, "sources": len(binaries), "start_ssb_seconds": start,
              "response_seconds": response_seconds, "preprocessing_seconds": fft_seconds,
              "cumulative_peak_rss_before_mib": memory_before,
              "cumulative_peak_rss_after_mib": peak_rss_mib(),
              "csd_hermitian_residual_relative_to_peak": hermitian}
    return xyz, coefficients, csd, timing


def peak_difference(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory under ignored run storage")
    args = parser.parse_args()
    started = time.perf_counter()
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest, obs, rows, sources, _, power, _ = prepare(args.catalogue, source_count=256)
    small_ids = set(manifest["source_groups"]["64"]["coherent_sum_rows_zero_based"])
    small = [binary for row, binary in zip(rows, sources) if row in small_ids]
    require(len(small) == 64, "Smaller pilot is not a subset")
    orbits, orbit_hashes = orbit_set(obs)
    phase = validate_boundaries(orbits, sources, obs["segment_seconds"])
    f, mask, _ = frequency_grid_and_mask(obs)
    retained = f[mask]
    require(hashlib.sha256(np.flatnonzero(mask).astype("<i8").tobytes()).hexdigest()
            == manifest["retained_index_sha256"], "Frequency mask changed")

    _, c64, _, t64 = simulate(1, orbits[1], small, obs, retained)
    _, ref, ref_csd, t256 = simulate(1, orbits[1], sources, obs, retained)
    p22 = ROOT / "results/research/route-a/p2.2-64-source-day"
    predecessor = read_json(p22 / "verification.json")
    require(digest(p22 / "pilot-spectra.npz") == predecessor["artifacts"]["pilot-spectra.npz"]["sha256"],
            "P2.2 spectrum archive hash mismatch")
    with np.load(p22 / "pilot-spectra.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(previous["frequency_hz"], retained)
        control_difference = peak_difference(c64, previous["coefficients"])
    require(control_difference <= TOL, "64-source control drifted from P2.2")

    results, timings = [], []
    for day in DAYS:
        xyz, coefficients, csd, timing = simulate(day, orbits[day], sources, obs, retained)
        results.append((xyz, coefficients, csd))
        timings.append(timing)
        print(f"Day {day} completed in {timing['response_seconds']:.2f} s", file=sys.stderr, flush=True)
    day1_coefficient_difference = peak_difference(results[0][1], ref)
    day1_csd_difference = peak_difference(results[0][2], ref_csd)
    require(max(day1_coefficient_difference, day1_csd_difference) <= TOL,
            "Standalone and multi-day day 1 disagree")
    xyz, coefficients, csd = (np.stack(values) for values in zip(*results))
    arrays = {"frequency_hz": retained, "xyz_hz": xyz, "coefficients": coefficients, "csd": csd}
    h5_path = out / "pilot-four-days.h5"
    with h5py.File(h5_path, "x") as h5:
        for name, values in arrays.items():
            h5.create_dataset(name, data=values, compression="gzip", compression_opts=2)
    with h5py.File(h5_path) as h5:
        for name, values in arrays.items():
            np.testing.assert_array_equal(h5[name][:], values)
    npz_path = out / "multiday-coefficients.npz"
    np.savez_compressed(npz_path, frequency_hz=retained, coefficients=coefficients)
    with np.load(npz_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["frequency_hz"], retained)
        np.testing.assert_array_equal(archive["coefficients"], coefficients)

    report = {"status": "pass_256_sources_four_days", "started_asia_shanghai": stamp,
              "execution": {"system": platform.system(), "machine": platform.machine(),
                            "python": platform.python_version(), "numpy": np.__version__,
                            "backend": "cpu_numpy"},
              "input": {"p2_1_manifest_sha256": digest(MANIFEST), "pilot_config_sha256": digest(PILOT),
                        "catalogue_sha256": manifest["catalogue_sha256"],
                        "retained_index_sha256": manifest["retained_index_sha256"],
                        "reference_fit": manifest["reference_fit"], "days": DAYS,
                        "source_count": len(rows), "orbit_file_sha256": orbit_hashes},
              "arrays": {name: {"shape": list(values.shape), "dtype": str(values.dtype)}
                         for name, values in arrays.items()},
              "source_power_checks": power,
              "boundary_checks": phase, "comparison_tolerance": TOL,
              "comparisons": {"64_source_coefficients_vs_p2_2": control_difference,
                              "standalone_vs_multiday_day_1_coefficients": day1_coefficient_difference,
                              "standalone_vs_multiday_day_1_csd": day1_csd_difference},
              "timings": {"one_day_64": t64, "one_day_256": t256, "four_day_256": timings,
                          "four_day_response_seconds": sum(r["response_seconds"] for r in timings),
                          "wall_seconds": time.perf_counter() - started},
              "peak_rss_mib": peak_rss_mib(),
              "artifacts": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
                            for p in (h5_path, npz_path)}}
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out}/verification.json")


if __name__ == "__main__":
    main()
