#!/usr/bin/env python3
"""Validate the HDF5 alternative for the unequal-arm TDIFly and spectral paths."""

from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import platform
import runpy
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/research/shared"
SIM = ROOT / "external/triangle-simulator"
helpers = runpy.run_path(str(Path(__file__).with_name("verify-tdcii-detector.py")))
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_gb import tdifly_parameters
from sgwb_diffusion.physics.tdcii_hdf5_orbit import Hdf5ReceptionOrbit


# Interface-comparison thresholds on the registered probes, not an error bound
# for configurations close to a TDI null or all possible sources.
LIMITS = {"position_m": 0.01, "light_time_s": 1e-7, "arm_vector": 1e-4,
          "waveform_relative_l2": 5e-4, "spectrum_relative_l2": 5e-4}


def contents(path):
    return json.loads(path.read_text())


def compare_geometry(text, hdf, grid):
    out = {}
    for name, accessor in (("position_m", "Positionfunctions"), ("light_time_s", "LTTfunctions"),
                           ("arm_vector", "ArmVectorfunctions")):
        old, new = getattr(text, accessor)(), getattr(hdf, accessor)()
        errors = {}
        for key in old:
            diff = old[key](grid) - new[key](grid)
            errors[key] = float(np.max(np.abs(diff) if diff.ndim == 1 else np.linalg.norm(diff, axis=-1)))
        if max(errors.values()) > LIMITS[name]:
            raise ValueError(f"Orbit mismatch for {name}: {errors}")
        out[name] = errors
    return out


def waveform(orbit, times, parameters):
    from Triangle.TDIFly import TDIFlyGB

    response = TDIFlyGB(orbit, xyz2_p_strings(), times, Nsparse=128, drop_points=1)(parameters, domain="time")
    if (response.shape != (3, len(parameters["A"]), len(times)) or not np.isfinite(response).all()
            or not np.all(np.linalg.norm(response, axis=-1) > 0)):
        raise ValueError("Invalid XYZ waveform")
    return response


def main():
    detector = contents(ROOT / "configs/research/shared/tdcii-detector-contract.json")
    inputs = contents(ROOT / detector["input_contract"])
    case = inputs["configurations"]["unequal_arm_td"]
    raw = ROOT / inputs["data_roots"]["local_legacy"]
    hdf_path = raw / case["orbit_hdf5"]
    prior = contents(OUT / "p1-tdcii-detector/verification.json")
    old = prior["time_domain"]["unequal_arm_td"]["orbit"]
    digest = hashlib.sha256(hdf_path.read_bytes()).hexdigest()
    np.testing.assert_equal(digest, old["separate_hdf5_orbit_grid"]["sha256"])

    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit

        text = Orbit(str(SIM / "OrbitData" / case["orbit_subdirectory"]), pn_order=2)
        hdf = Hdf5ReceptionOrbit(hdf_path)

    step = detector["coverage_probe"]["cadence_s"]
    for query in (hdf.time[0] - step, hdf.time[-1] + step):
        for access in (hdf.Positionfunctions(), hdf.LTTfunctions()):
            with np.testing.assert_raises(ValueError):
                next(iter(access.values()))(query)
    begin, former_end = old["safe_input_sample_range_tcb_s"]
    overlap = np.unique(np.concatenate(([begin, former_end], np.arange(begin, former_end, 3600.0))))
    geometry = compare_geometry(text, hdf, overlap)
    delay_grid = np.append(np.arange(hdf.time[0], hdf.time[-1], 3600), hdf.time[-1])
    maximum_delay = max(float(np.max(fun(delay_grid))) for fun in hdf.LTTfunctions().values())
    cfg = detector["coverage_probe"]
    guard = ((cfg["maximum_path_delays"] + cfg["additional_emission_delays"])
             * maximum_delay * (1 + cfg["light_time_margin_fraction"])
             + step * cfg["order31_interpolation_half_stencil_samples"])
    guard_samples = int(np.ceil(guard / step))
    safe_start = max(begin, float(hdf.time[0] + guard_samples * step))
    safe_end = float(hdf.time[-1] - (guard_samples + 1) * step)
    with h5py.File(raw / case["tdcii_product"], "r") as file:
        time = file["data/time"]
        released_start, released_end = float(time[0]), float(time[-1])
    if not safe_start <= former_end < released_end <= safe_end:
        raise ValueError("HDF5 orbit does not cover the formerly missing tail")

    training = ROOT / inputs["data_roots"]["local_training"] / "ComponentParameters"
    source_config = contents(ROOT / "configs/research/shared/tdcii-gb-catalogue.json")
    rows = [row for kind, indices in source_config["probe_rows_zero_based"].items()
            for row in np.load(training / inputs["catalogue_members"][kind], mmap_mode="r", allow_pickle=False)[indices]]
    parameters = tdifly_parameters(rows)
    samples = np.arange(512) * step
    frequency = detector["response_probe"]["frequency_hz"]
    sky = helpers["sky_quadrature"]()
    duration = detector["response_probe"]["segment_seconds"]
    comparison = {}
    for name, start in (("first_midnight", 85120.0), ("day_89", begin + 89 * duration),
                        ("near_text_end", former_end - duration)):
        times = start + samples
        direct, candidate = (waveform(orbit, times, parameters) for orbit in (text, hdf))
        errors = np.linalg.norm(candidate - direct, axis=-1) / np.linalg.norm(direct, axis=-1)
        np.testing.assert_array_less(errors, LIMITS["waveform_relative_l2"])
        old_table, new_table = (snapshot_xyz_tables(midpoint_sensitivity(orbit, start, duration), frequency, sky)
                                for orbit in (text, hdf))
        spectra = {}
        for kind in old_table:
            helpers["matrix_check"](new_table[kind])
            error = np.linalg.norm(new_table[kind] - old_table[kind], axis=(1, 2)) / np.linalg.norm(old_table[kind], axis=(1, 2))
            np.testing.assert_array_less(error, LIMITS["spectrum_relative_l2"])
            spectra[kind] = error.tolist()
        comparison[name] = {"first_tcb_s": start, "relative_waveform_l2_xyz_by_source": errors.tolist(),
                            "relative_spectrum_l2_by_frequency": spectra}

    terminal = {}
    for name, end in (("across_text_guarded_end", former_end + 250 * step), ("last_published_sample", released_end)):
        times = end - samples[-1] + samples
        output = waveform(hdf, times, parameters)
        terminal[name] = {"time_range_tcb_s": [float(times[0]), float(times[-1])],
                          "xyz_shape": list(output.shape), "peak": float(np.max(np.abs(output)))}
    last_start = released_end - duration + step
    last_tables = snapshot_xyz_tables(midpoint_sensitivity(hdf, last_start, duration), frequency, sky)
    report = {
        "status": "pass", "orbit_sha256": digest, "limits": LIMITS,
        "raw_position_and_light_time_extrapolation_rejected": True,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__},
        "overlap_geometry_errors": geometry, "overlap_tcb_range_s": [begin, former_end],
        "frequency_hz": frequency, "overlap_response_tests": comparison, "tail_waveform_tests": terminal,
        "last_day_spectral_checks": {key: helpers["matrix_check"](matrix) for key, matrix in last_tables.items()},
        "guard_samples": guard_samples, "safe_hdf5_sample_range_tcb_s": [safe_start, safe_end],
        "released_sample_range_tcb_s": [released_start, released_end],
        "start_samples_outside_guard": int((safe_start - released_start) / step),
        "seconds_of_previously_uncovered_tail": released_end - former_end,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
