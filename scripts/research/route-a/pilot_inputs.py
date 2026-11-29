"""Verified inputs shared by the Route A equal-arm pilots."""

from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
PILOT = ROOT / "configs/research/route-a/p2.1-equal-arm-pilot.json"
MANIFEST = ROOT / "results/research/route-a/p2.1-pilot-configuration/manifest.json"
sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM / "vendor/Triangle-Simulator")]

from sgwb_diffusion.physics.dwd import SangriaBinary
from sgwb_diffusion.physics.foreground import source_power


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def elapsed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(catalogue_path, source_count=64):
    config, manifest = read_json(PILOT), read_json(MANIFEST)
    require(digest(PILOT) == manifest["pilot_config_sha256"], "Pilot configuration hash changed")
    require(config["reference_fit"] == "fit_081" and config["segment_days_one_based"] == [1]
            and config["source_only"] and config["phase_policy"] == manifest["phase_policy"],
            "Unexpected source-only pilot setup")
    paths = {name: ROOT / value for name, value in config["shared_configs"].items()}
    for name, path in paths.items():
        require(digest(path) == manifest["shared_config_sha256"][name], f"Shared input changed: {name}")
    catalogue, observation = read_json(paths["catalogue"]), read_json(paths["observation"])
    path = catalogue_path or ROOT / catalogue["local_path"]
    require(path.stat().st_size == catalogue["file_size_bytes"], "Catalogue size mismatch")
    file_hash, seconds = elapsed(digest, path)
    require(file_hash == manifest["catalogue_sha256"] == catalogue["sha256"], "Catalogue hash mismatch")
    group = manifest["source_groups"][str(source_count)]
    row_ids = group["coherent_sum_rows_zero_based"]
    require(row_ids == sorted(set(row_ids)) and len(row_ids) == source_count, "Invalid pilot row ordering")
    band_rows = [i for band in group["band_power"] for i in band["rows_zero_based"]]
    require(sorted(band_rows) == row_ids, "Band and coherent row lists disagree")
    with h5py.File(path) as h5:
        records = dict(zip(row_ids, h5[catalogue["dataset"]][row_ids, 0]))
    binaries = {}
    checks = []
    for band in group["band_power"]:
        weight = band["full_catalogue_amplitude_weight"]
        lo, hi = band["band_hz"]
        for i in band["rows_zero_based"]:
            original = SangriaBinary.from_record(records[i])
            require(lo <= original.frequency < hi and np.isfinite(weight) and weight > 0,
                    f"Invalid band or weight for source {i}")
            binaries[i] = replace(original, amplitude=original.amplitude * weight)
        power = float(sum(source_power(binaries[i].amplitude, binaries[i].inclination)
                          for i in band["rows_zero_based"]))
        expected = band["subset_power_weighted"]
        np.testing.assert_allclose(power, expected, rtol=1e-12, atol=0)
        checks.append({"band_hz": band["band_hz"], "applied_amplitude_weight": weight,
                       "expected_source_power": expected, "computed_source_power": power})
    for relative, expected in manifest["orbit_file_sha256"].items():
        require(digest(UPSTREAM / relative) == expected, f"Orbit file changed: {relative}")
    case = observation["cases"]["fit_081"]
    orbit_path = UPSTREAM / case["orbit_dir_template"].format(chunk1=1)
    with redirect_stdout(sys.stderr):
        from Triangle.Orbit import Orbit
        orbit = Orbit(OrbitDir=str(orbit_path), pn_order=case["pn_order"])
    return manifest, observation, row_ids, [binaries[i] for i in row_ids], orbit, checks, seconds
