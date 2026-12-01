#!/usr/bin/env python3
"""Check the observation, source catalogues, transfer tables and pinned orbit."""

import argparse
import datetime
import io
from pathlib import Path
import pickle
import platform
import runpy
import subprocess
import time

import h5py
import numpy as np

download = runpy.run_path(str(Path(__file__).with_name("download-tdcii-training-inputs.py")))
ROOT = download["ROOT"]
RAW = ROOT / "data/raw/tdcii-training"
OUT = ROOT / "results/research/shared/tdcii-training-inputs"
SIM = ROOT / "external/triangle-simulator"
ORBIT_PIN = "ab796358e9a36c8987f6bb53a97230d603bfdfd5"
ORBIT = SIM / "OrbitData/TaijiEqualArmOrbit"
SIGNALS = ("XYZ", "noise", "sgwb", "foreground")
COLUMNS = {0: "A", 1: "f0", 2: "fdot0", 4: "inclination", 5: "phase0",
           6: "ecliptic_longitude", 7: "ecliptic_latitude", 8: "psi"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numerical_blocks(array, axis):
    for start in range(0, array.shape[axis], 262144):
        selection = [slice(None)] * array.ndim
        selection[axis] = slice(start, start + 262144)
        yield np.asarray(array[tuple(selection)])


def observation(path):
    inventory = {}
    with h5py.File(path, "r") as h5:
        def scan(name, obj):
            if isinstance(obj, h5py.Dataset):
                entry = {"shape": list(obj.shape), "dtype": str(obj.dtype),
                         "attributes": {key: str(value) for key, value in obj.attrs.items()}}
                if np.issubdtype(obj.dtype, np.number):
                    chunks = numerical_blocks(obj, int(np.argmax(obj.shape))) if obj.ndim else [obj[()]]
                    require(all(np.isfinite(chunk).all() for chunk in chunks), f"Nonfinite {name}")
                    entry["all_finite"] = True
                inventory[name] = entry

        h5.visititems(scan)
        data = h5["data"]
        grid = data["time"]
        n = grid.size
        require(grid.ndim == 1 and n > 1, "Invalid time axis")
        require(all(data[name].shape == (3, n) for name in SIGNALS), "Unexpected time/XYZ shape")
        steps = np.diff(grid[:])
        require(np.allclose(steps, 5.0, rtol=0.0, atol=1e-7), "Unexpected sample interval")
        noise = data["parameters/noise"]
        expected_links = {"12", "13", "21", "23", "31", "32"}
        noise_amplitudes = {}
        for group in ("ACC_noise_amplitudes", "OMS_noise_amplitudes"):
            require(set(noise[group]) == expected_links, f"Unexpected per-link injection fields: {group}")
            noise_amplitudes[group] = {link: float(noise[group][link][0]) for link in sorted(expected_links)}
        sgwb = {key: float(data["parameters/sgwb"][key][0]) for key in ("omega0", "n")}
        peak = error = 0.0
        for start in range(0, n, 262144):
            sl = np.s_[:, start:start + 262144]
            total = data["XYZ"][sl]
            predicted = data["noise"][sl] + data["sgwb"][sl] + data["foreground"][sl]
            peak = max(peak, float(np.max(np.abs(total))))
            error = max(error, float(np.max(np.abs(total - predicted))))
        require(peak > 0 and error / peak < 1e-12, "XYZ component closure failed")
        return {"datasets": inventory, "samples": int(n), "time_start_s": float(grid[0]),
                "time_end_s": float(grid[-1]), "dt_range_s": [float(steps.min()), float(steps.max())],
                "released_injection": {"noise": noise_amplitudes, "sgwb": sgwb},
                "component_closure_absolute_peak": error, "component_closure_relative_peak": error / peak}


def catalogue(path):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(array.ndim == 2 and array.shape[0] > 0 and array.shape[1] >= 9, f"Invalid catalogue shape: {path}")
    lower = np.full(array.shape[1], np.inf)
    upper = np.full_like(lower, -np.inf)
    for block in numerical_blocks(array, 0):
        require(np.isfinite(block).all(), f"Nonfinite catalogue row in {path}")
        lower = np.minimum(lower, block.min(axis=0))
        upper = np.maximum(upper, block.max(axis=0))
    require(lower[0] > 0 and lower[1] > 0, f"Nonpositive amplitude or frequency in {path}")
    return {"shape": list(array.shape), "dtype": str(array.dtype), "all_finite": True,
            "column_ranges": {str(i): [float(lo), float(hi)] for i, (lo, hi) in enumerate(zip(lower, upper))},
            "official_script_columns": {str(i): name for i, name in COLUMNS.items()}}


class MOSAState:
    """Read the serialized link dictionary without importing simulator code."""


class TransferTableUnpickler(pickle.Unpickler):
    """Read the official NumPy arrays and serialized Triangle link containers."""

    def find_class(self, module, name):
        if (module, name) == ("Triangle.Data", "MOSADict"):
            return MOSAState
        if name == "dtype" and module == "numpy":
            return np.dtype
        if name == "ndarray" and module == "numpy":
            return np.ndarray
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            if name in {"_reconstruct", "scalar"}:
                return getattr(np.core.multiarray, name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return np.core.numeric._frombuffer
        raise pickle.UnpicklingError(f"Unsupported transfer table global {module}.{name}")


def transfer_table(path):
    table = TransferTableUnpickler(io.BytesIO(path.read_bytes())).load()
    frequency = np.asarray(table["frequency"])
    require(frequency.ndim == 1 and frequency.size > 1
            and np.isfinite(frequency).all() and (np.diff(frequency) > 0).all(), "Invalid frequency grid")
    for channel in "XYZAET":
        for key in ("response_function", "acc_noise_transfer_function", "oms_noise_transfer_function"):
            require(f"{key}_{channel}" in table, f"Missing {key}_{channel}")

    def inspect(value):
        if isinstance(value, MOSAState):
            require(set(value.data) == {"12", "13", "21", "23", "31", "32"}, "Unexpected MOSA link keys")
            value = value.data
        if isinstance(value, dict):
            return {str(key): inspect(item) for key, item in value.items()}
        array = np.asarray(value)
        require(np.issubdtype(array.dtype, np.number) and np.isfinite(array).all(), "Invalid transfer value")
        require(array.shape == frequency.shape, "Transfer array is not on the frequency grid")
        return {"shape": list(array.shape), "dtype": str(array.dtype), "all_finite": True}

    return {"frequency_range_hz": [float(frequency[0]), float(frequency[-1])], "fields": inspect(table)}


def orbit(observed):
    sizes = set()
    inventory = {}
    for kind in ("SCP", "SCV"):
        for spacecraft in (1, 2, 3):
            path = ORBIT / f"{kind}{spacecraft}.dat"
            tracked = subprocess.check_output(["git", "-C", str(SIM), "show",
                                               f"{ORBIT_PIN}:{path.relative_to(SIM)}"])
            require(path.read_bytes() == tracked, f"Orbit file differs from pinned upstream: {path}")
            array = np.loadtxt(path)
            require(array.ndim == 2 and array.shape[1] == 3 and np.isfinite(array).all(), f"Bad orbit array: {path}")
            sizes.add(len(array))
            inventory[path.name] = {"shape": list(array.shape), **download["checksums"](path)}
    require(len(sizes) == 1, "Inconsistent orbit point counts")
    end = (sizes.pop() - 1) * 86400
    require(0 <= observed["time_start_s"] <= observed["time_end_s"] <= end,
            "Observation outside nominal orbit time grid")
    return {"source_commit": ORBIT_PIN, "nominal_grid_coverage_s": [0, end], "files": inventory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUT / "validation.json")
    args = parser.parse_args()
    begun = time.perf_counter()
    for name, (size, md5) in download["FILES"].items():
        download["official_check"](args.raw / name, size, md5)
    archive_members = download["extract_catalogues"](args.raw, True)
    info = observation(args.raw / "TDCII2.8_EQ.h5")
    catalogues = {name: catalogue(args.raw / "ComponentParameters" / name) for name in archive_members}
    full, bright = download["CATALOGUES"]
    require(0 < catalogues[bright]["shape"][0] < catalogues[full]["shape"][0], "Invalid bright catalogue count")
    tables = {name: transfer_table(args.raw / name) for name in download["FILES"] if name.endswith(".pkl")}
    download["save"](args.output, {
        "status": "pass", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__},
        "observation": info, "catalogues": catalogues, "transfer_tables": tables,
        "equal_arm_orbit": orbit(info), "elapsed_seconds": time.perf_counter() - begun,
    })
    print(f"Validated the TDC II inputs: {args.output}")


if __name__ == "__main__":
    main()
