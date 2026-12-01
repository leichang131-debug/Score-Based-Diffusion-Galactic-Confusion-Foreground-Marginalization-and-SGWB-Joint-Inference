#!/usr/bin/env python3
"""Check the official TDC II source mapping and replay its phase through Triangle."""

from contextlib import redirect_stdout
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from sgwb_diffusion.physics.tdcii_gb import TDIFLY_COLUMNS, tdifly_parameters


def read_json(path):
    return json.loads(path.read_text())


def scan_catalogue(table, get_fddot):
    max_relative = 0.0
    for start in range(0, len(table), 400000):
        block = table[start:start + 400000]
        predicted = get_fddot(block[:, 1], block[:, 2])
        max_relative = max(max_relative, float(np.max(np.abs(block[:, 3] / predicted - 1))))
    np.testing.assert_allclose(max_relative, 0, rtol=0, atol=1e-13)
    return max_relative


def source_phase(generator, parameters):
    """Capture the phase actually evaluated by the pinned Triangle implementation."""
    recorded = {}
    function = generator.__call__.__func__.__code__

    def on_frame(frame, event, value):
        if event == "return" and "phi_GW" in frame.f_locals:
            recorded["phase"] = frame.f_locals["phi_GW"].copy()

    def on_call(frame, event, value):
        if event == "call" and frame.f_code is function:
            return on_frame

    original = sys.gettrace()
    sys.settrace(on_call)
    try:
        response = generator(parameters, domain="time")
    finally:
        sys.settrace(original)
    return recorded["phase"], response


def probe_waveform(config, simulator, rows, direct, orbit_name):
    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit
        from Triangle.TDI import TDIStringManipulation
        from Triangle.TDIFly import TDIFlyGB

    source_file = Path(inspect.getfile(TDIFlyGB)).resolve()
    np.testing.assert_equal(str(source_file), str(simulator / "Triangle/TDIFly.py"))
    reference = subprocess.check_output(["git", "-C", str(simulator), "show",
                                         f'{config["triangle_simulator_commit"]}:Triangle/TDIFly.py'])
    np.testing.assert_equal(source_file.read_bytes(), reference)
    orbit = Orbit(OrbitDir=str(simulator / "OrbitData" / orbit_name),
                  tstart=config["time"]["orbit_grid_tstart_argument_s"], pn_order=0)
    probe = config["probe"]
    times = probe["first_tcb_s"] + np.arange(probe["sample_count"]) * probe["sample_interval_s"]
    x2 = TDIFlyGB.X2_strings
    y2 = TDIStringManipulation.TDIStringCyc(x2)
    z2 = TDIStringManipulation.TDIStringCyc(y2)
    generator = TDIFlyGB(orbit, [x2, y2, z2], times, Nsparse=probe["sparse_intervals"],
                         drop_points=probe["drop_points"])
    mapped = tdifly_parameters(rows)
    phase, response = source_phase(generator, mapped)
    np.testing.assert_array_equal(response, generator(direct, domain="time"))
    np.testing.assert_equal(response.shape, (3, len(rows), len(times)))
    np.testing.assert_equal(np.isfinite(response).all(), True)
    peaks = np.max(np.abs(response), axis=(0, 2))
    np.testing.assert_equal(np.all(peaks > 0), True)

    coefficients = np.stack([rows[:, 5], 2 * np.pi * rows[:, 1], np.pi * rows[:, 2],
                             np.pi / 3 * TDIFlyGB.get_fddot(rows[:, 1], rows[:, 2])])
    expected = np.polynomial.polynomial.polyval(generator.sparse_times, coefficients)
    np.testing.assert_allclose(phase, expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(np.polynomial.polynomial.polyval(0, coefficients), rows[:, 5])
    reset = np.polynomial.polynomial.polyval(generator.sparse_times - times[0], coefficients)
    shift = np.angle(np.exp(1j * (phase[:, 0] - reset[:, 0])))
    np.testing.assert_equal(np.any(np.abs(shift) > 0.01), True)
    return {
        "time_range_tcb_s": [float(times[0]), float(times[-1])],
        "response_shape": list(response.shape),
        "per_source_peak": peaks.tolist(),
        "matches_direct_official_column_mapping": True,
        "phase_at_zero_matches_catalogue": True,
        "triangle_phase_max_absolute_error_rad": float(np.max(np.abs(phase - expected))),
        "wrapped_phase_difference_if_block_clock_reset_rad": shift.tolist(),
    }


def main():
    config_path = ROOT / "configs/research/shared/tdcii-gb-catalogue.json"
    config = read_json(config_path)
    inputs = read_json(ROOT / config["input_contract"])
    manifest = read_json(ROOT / inputs["references"]["training_manifest"])
    previous = read_json(ROOT / "results/research/shared/p1-tdcii-input-contract/local-inputs.json")
    np.testing.assert_equal(config["triangle_simulator_commit"], inputs["triangle_simulator_commit"])
    expected_mapping = {col["name"]: col["index"] for col in config["columns"] if col["tdifly_input"]}
    np.testing.assert_equal(TDIFLY_COLUMNS, expected_mapping)
    review = read_json(ROOT / "results/research/shared/p1-tdcii-catalogue/source-review.json")
    for key, found in review.items():
        np.testing.assert_equal(found["blob_sha1"], config["official_notebooks"][key]["git_blob_sha1"])
        if key != "equal_arm_foreground":
            np.testing.assert_equal(found["tdifly_columns"], expected_mapping)
            np.testing.assert_equal(found["passes_data_times_as_tcb"] and found["data_times_start_at_zero"], True)
    np.testing.assert_equal(review["equal_arm_foreground"]["code_cells"], 0)
    raw = ROOT / inputs["data_roots"]["local_training"] / "ComponentParameters"
    simulator = ROOT / "external/triangle-simulator"
    sys.path.insert(0, str(simulator))
    with redirect_stdout(sys.stderr):
        from Triangle.TDIFly import TDIFlyGB

    samples = []
    catalogues = {}
    for key, indices in config["probe_rows_zero_based"].items():
        member = inputs["catalogue_members"][key]
        entry = manifest["catalogues"][member]
        path = raw / member
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
        np.testing.assert_equal(digest.hexdigest(), entry["sha256"])
        np.testing.assert_equal(digest.hexdigest(), previous["catalogues"][key]["sha256"])
        table = np.load(path, mmap_mode="r", allow_pickle=False)
        np.testing.assert_equal(list(table.shape), previous["catalogues"][key]["shape"])
        np.testing.assert_equal(str(table.dtype), previous["catalogues"][key]["dtype"])
        rows = table[indices]
        samples.extend(rows)
        catalogues[key] = {"sha256": digest.hexdigest(), "shape": list(table.shape),
                           "column_3_max_relative_error": scan_catalogue(table, TDIFlyGB.get_fddot),
                           "probes": [{"row_zero_based": index,
                                       "fields": {name: float(value) for name, value in tdifly_parameters(row).items()},
                                       "column_3_hz_per_s2": float(row[3])}
                                      for index, row in zip(indices, rows)]}
    rows = np.asarray(samples)
    # The eight literal column positions are shared by both official notebooks.
    direct = dict(zip(("A", "f0", "fdot0", "inclination", "phase0", "longitude", "latitude", "psi"),
                      rows[:, [0, 1, 2, 4, 5, 6, 7, 8]].T))
    orbit_name = inputs["configurations"]["equal_arm_td"]["orbit_subdirectory"]
    for name, entry in previous["products"]["equal_arm_td"]["text_orbit"].items():
        path = simulator / "OrbitData" / orbit_name / name
        np.testing.assert_equal(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
    report = {"status": "pass", "catalogue_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
              "catalogues": catalogues,
              "waveform_probe": probe_waveform(config, simulator, rows, direct, orbit_name),
              "official_notebooks": config["official_notebooks"], "time": config["time"],
              "triangle_simulator_commit": config["triangle_simulator_commit"]}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
