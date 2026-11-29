#!/usr/bin/env python3
"""Verify the Sangria detached catalogue and exercise the fit_081 XYZ interface."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
BASE = ROOT / "configs/research/shared"
sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM / "vendor/Triangle-Simulator")]

from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask, td_segment_spectra
from sgwb_diffusion.physics.dwd import SangriaBinary


def file_hashes(path):
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(8 * 1024 * 1024):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def check_band(f, obs, centers):
    band = obs["frequency_mask"]
    nominal = (f >= band["minimum_hz_inclusive"]) & (f <= band["maximum_hz_inclusive"])
    outside_notches = nominal.copy()
    width = band["notch_half_width_hz_inclusive"]
    for center in centers:
        outside_notches &= (f < center - width) | (f > center + width)
    return nominal, outside_notches


def scan_catalogue(h5, config, obs, selected_freqs):
    cat = h5[config["dataset"]]
    np.testing.assert_equal(cat.shape, (config["expected_rows"], 1))
    fields = config["field_units"]
    np.testing.assert_equal({key: cat.attrs[key] for key in fields}, fields)
    assert cat.dtype[config["source_id_field"]].kind == "i"
    reference = h5["obs/tdi"]
    np.testing.assert_equal(reference.attrs["t0"], 0.0)
    np.testing.assert_equal(h5["obs/config/t_min"][()], 0.0)
    approximant = h5["sky/dgb/config/approximant"][()].decode()
    np.testing.assert_equal(approximant, "TD_fdot")
    np.testing.assert_equal(h5["sky/dgb/config/nsource"][()], len(cat))
    duration = obs["segments"] * obs["segment_seconds"]
    assert duration <= h5["obs/config/t_max"][()]

    limits = {key: [float("inf"), float("-inf")] for key in fields}
    bins = np.array([0, .0001, .0005, .001, .002, .003, .005, .01, .02, .04, .15, np.inf])
    histogram = np.zeros(len(bins) - 1, dtype=np.int64)
    nominal_count = outside_count = 0
    max_drift = 0.0
    min_evolved = float("inf")
    max_evolved = float("-inf")
    _, _, centers = frequency_grid_and_mask(obs)
    strongest = [None] * len(config["pilot_frequency_intervals_hz"])
    for first in range(0, len(cat), 262144):
        block = cat[first:first + 262144, 0]
        for key in fields:
            col = block[key]
            assert np.isfinite(col).all(), (key, first)
            limits[key][0] = min(limits[key][0], float(col.min()))
            limits[key][1] = max(limits[key][1], float(col.max()))
        f = block["Frequency"]
        evolved = f + block["FrequencyDerivative"] * duration
        max_drift = max(max_drift, float(np.max(np.abs(block["FrequencyDerivative"]))) * duration)
        min_evolved = min(min_evolved, float(evolved.min()))
        max_evolved = max(max_evolved, float(evolved.max()))
        nominal, outside = check_band(f, obs, centers)
        nominal_count += int(np.count_nonzero(nominal))
        outside_count += int(np.count_nonzero(outside))
        histogram += np.histogram(f, bins=bins)[0]
        for i, (low, high) in enumerate(config["pilot_frequency_intervals_hz"]):
            valid = np.flatnonzero(outside & (f >= low) & (f < high))
            if valid.size:
                idx = valid[np.argmax(block["Amplitude"][valid])]
                amplitude = float(block["Amplitude"][idx])
                if strongest[i] is None or amplitude > strongest[i][0]:
                    strongest[i] = (amplitude, first + int(idx))

    assert limits["Frequency"][0] > 0 and limits["Amplitude"][0] > 0
    assert min_evolved > 0 and max_evolved < obs["sample_rate_hz"] / 2
    lat = limits["EclipticLatitude"]
    assert -np.pi / 2 <= lat[0] <= lat[1] <= np.pi / 2
    incl = limits["Inclination"]
    assert 0 <= incl[0] <= incl[1] <= np.pi
    assert all(pick is not None for pick in strongest)
    assert histogram.sum() == len(cat)
    assert len(selected_freqs) == obs["frequency_mask"]["retained_bins"]

    picks = []
    for amplitude, index in strongest:
        row = cat[index, 0]
        picks.append((SangriaBinary.from_record(row),
                      {"row_zero_based": index, "name": int(row["Name"]),
                       "f0_hz": float(row["Frequency"]), "strain_amplitude": amplitude}))
    return {
        "rows": len(cat), "dtype": list(cat.dtype.descr), "field_ranges": limits,
        "reference_ssb_time_seconds": 0.0,
        "ldc_observation_duration_seconds": float(h5["obs/config/t_max"][()]),
        "taiji_observation_duration_seconds": duration,
        "approximant": approximant,
        "other_catalogue_rows": {key: len(h5[f"sky/{key}/cat"]) for key in ("igb", "vgb", "mbhb")},
        "initial_frequency_counts": {
            "in_nominal_band": nominal_count, "in_band_outside_notches": outside_count,
            "below_nominal_band": int(histogram[0]),
            "histogram_edges_hz": [float(x) if np.isfinite(x) else None for x in bins],
            "histogram_counts": histogram.tolist(),
        },
        "maximum_absolute_360_day_source_drift_hz": max_drift,
        "frequency_range_at_360_days_hz": [min_evolved, max_evolved],
        "retained_grid_above_catalogue_initial_max_bins": int(
            np.count_nonzero(selected_freqs > limits["Frequency"][1])),
    }, picks


def check_orbit_files(orbit_dir):
    manifest = json.loads((UPSTREAM / "reference/data_manifest.json").read_text())
    hashes = {}
    for stem in ("SCP", "SCV"):
        for craft in (1, 2, 3):
            path = orbit_dir / f"{stem}{craft}.dat"
            relative = path.relative_to(UPSTREAM).as_posix()
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            np.testing.assert_equal(actual, manifest[relative]["sha256"])
            hashes[path.name] = actual
    return hashes


def verify_response(obs, picks):
    with redirect_stdout(io.StringIO()):
        from Triangle.GW import GW
        from Triangle.Interferometer import Interferometers, TPStoTCB
        from Triangle.Noise import InstrumentalPSDs
        from Triangle.Offset import OffsetFunctions
        from Triangle.Orbit import Orbit
        from Triangle.TDI import TDI
        from Triangle.Constants import L_nominal

    fs = obs["sample_rate_hz"]
    count = obs["raw_samples_per_segment"]
    order = obs["td_delay_interpolation_order"]
    case = obs["cases"]["fit_081"]

    def simulate(orbit, binaries, start):
        waves = [GW(orbit=orbit, ext_params=[p.longitude, p.latitude, p.polarization],
                    GWwaveform=p.waveform(start)) for p in binaries]
        ifo = Interferometers(size=count, fsample=fs, time_frame="ProperTime",
                              acc_noise=False, ro_noise=False, laser_noise=False,
                              clock_noise=False, ob_noise=False, bl_noise=False,
                              op_noise=False, ranging_noise=False, modulation_noise=False,
                              orbit_class=orbit, offset_class=OffsetFunctions(laser_flag=False, clock_flag=False),
                              noise_class=InstrumentalPSDs(L=L_nominal), gw_class=waves,
                              fplan=None, order=order, pool=None, clean_memory=True)
        ifo.SimulateInterferometers()
        measurements = TPStoTCB(ifo.OutputMeasurements(mode="decomposed"), orbit_class=orbit, order=order)
        ifo.clean()
        tdi = TDI(measurements=measurements, delays=measurements["ltt"], fsample=fs, order=order)
        tdi.CalculateXi(doppler=True)
        tdi.CalculateEta(doppler=True)
        tdi.FastMichelson(doppler=True, channel="AET")
        xyz = np.column_stack([tdi.measurements[key] for key in obs["tdi_measurements"]])
        frequency, coeffs, matrix = td_segment_spectra(xyz, obs)
        assert np.isfinite(xyz).all() and np.max(np.abs(xyz)) > 0
        assert np.isfinite(matrix).all() and np.max(np.abs(matrix)) > 0
        return xyz, frequency, coeffs

    binaries = [p for p, _ in picks]
    result = {}
    for day in (1, 360):
        start = (day - 1) * obs["segment_seconds"]
        relative = case["orbit_dir_template"].format(chunk1=day)
        orbit_dir = UPSTREAM / relative
        hashes = check_orbit_files(orbit_dir)
        orbit = Orbit(OrbitDir=str(orbit_dir), pn_order=case["pn_order"])
        assert orbit.tdata[0] == obs["td_orbit_tstart_seconds"] and orbit.tdata[-1] >= obs["segment_seconds"]
        xyz, frequency, _ = simulate(orbit, binaries, start)
        entry = {"orbit_dir": relative, "orbit_file_sha256": hashes,
                 "segment_start_seconds_relative_to_campaign": start, "xyz_shape": list(xyz.shape),
                 "xyz_peak_hz": float(np.max(np.abs(xyz))), "frequency_bins": len(frequency)}
        for binary, info in picks:
            single, f, coeff = simulate(orbit, [binary], start)
            spectrum = np.sum(np.abs(coeff)**2, axis=1)
            peak = float(f[np.argmax(spectrum)])
            expected = binary.frequency + binary.frequency_derivative * (start + obs["segment_seconds"] / 2)
            assert abs(peak - expected) <= 2 * obs["sample_rate_hz"] / obs["fft_samples"]
            entry.setdefault("single_sources", []).append({"row_zero_based": info["row_zero_based"],
                                                           "peak_hz": peak, "midpoint_source_hz": expected})
            entry.setdefault("_single_xyz", []).append(single)
        single_sum = np.sum(entry.pop("_single_xyz"), axis=0)
        relative_error = float(np.max(np.abs(xyz - single_sum)) / np.max(np.abs(single_sum)))
        assert relative_error < 1e-10
        entry["coherent_superposition_relative_peak_error"] = relative_error
        result[f"day_{day}"] = entry

    # Two local time windows share one catalogue phase at the same SSB time.
    boundary = obs["segment_seconds"]
    for p in binaries:
        np.testing.assert_array_equal(p.waveform(0).hpfunc(boundary), p.waveform(boundary).hpfunc(0))
        np.testing.assert_array_equal(p.waveform(0).hcfunc(boundary), p.waveform(boundary).hcfunc(0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, help="Use a relocated copy of the same pinned HDF5")
    args = parser.parse_args()
    config = json.loads((BASE / "catalogue.json").read_text())
    obs = json.loads((BASE / "observation.json").read_text())
    path = args.catalogue or ROOT / config["local_path"]
    assert path.stat().st_size == config["file_size_bytes"]
    md5, sha256 = file_hashes(path)
    assert md5 == config["official_md5"] and sha256 == config["sha256"]
    grid, mask, _ = frequency_grid_and_mask(obs)
    with h5py.File(path) as h5:
        scan, picks = scan_catalogue(h5, config, obs, grid[mask])
    report = {"status": "pass_catalogue_and_small_response", "sha256": sha256, "md5": md5,
              "config_sha256": hashlib.sha256((BASE / "catalogue.json").read_bytes()).hexdigest(),
              "observation_config_sha256": hashlib.sha256((BASE / "observation.json").read_bytes()).hexdigest(),
              "catalogue": scan, "response_picks": [info for _, info in picks],
              "response": verify_response(obs, picks)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
