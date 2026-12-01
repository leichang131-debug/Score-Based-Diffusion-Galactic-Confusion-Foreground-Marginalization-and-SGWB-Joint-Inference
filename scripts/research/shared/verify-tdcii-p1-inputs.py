#!/usr/bin/env python3
"""Verify the TDC II P1 three-configuration registration and input read paths."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs/research/shared/tdcii-p1-input-contract.json"
COMPONENTS = ("XYZ", "noise", "sgwb", "foreground")


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def verify_contract(config):
    local_scripts = ROOT / "src"
    sys.path.insert(0, str(local_scripts))
    from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask
    from sgwb_diffusion.physics.parameters import ParameterContract

    path = ROOT / config["parameter_contract"]
    contract = ParameterContract.load(path)
    parameter_fields = read_json(path)["parameters"]
    require(all(item["paper_unit"] and item["paper_symbol"] for item in parameter_fields), "Missing parameter metadata")
    require(config["controlled_injection"]["truth_source"] != config["published_benchmark"]["truth_source"],
            "Published and controlled injection truth must be registered separately")
    original = read_json(ROOT / config["reference_observation_contract"])
    provenance = read_json(ROOT / config["reference_provenance"])["cases"]
    require(original["channels"] == config["channels"] and original["tdi_generation"] == config["tdi_generation"],
            "Channel or TDI mismatch")
    frequency, mask, _ = frequency_grid_and_mask(original)
    retained = frequency[mask]
    upstream = ROOT / "external/taiji-sgwb-time-domain"
    cases = {}
    for name, case in config["configurations"].items():
        fit = case["figure_8_fit"]
        entry = provenance[fit]
        require(entry["configuration"] == name, f"Incorrect Figure 8 mapping: {fit}")
        archived = entry["author_posterior"]
        archive_path = upstream / archived["path_under_upstream"]
        require(sha256(archive_path) == archived["sha256"], f"Author posterior hash differs: {fit}")
        with h5py.File(archive_path, "r") as h5:
            np.testing.assert_array_equal(h5["parameter_names"].asstr()[:], contract.names)
            np.testing.assert_array_equal(h5["parameters_true"][:], contract.injection)
            np.testing.assert_array_equal(h5["prior_bounds"][:], contract.prior_bounds)
            embedded = "frequency" in h5
            if embedded:
                np.testing.assert_array_equal(h5["frequency"][:], retained)
                for field in ("response", "acc_transfer", "oms_transfer"):
                    table = h5[f"tables/{field}"]
                    require(list(table.shape) == original["cases"][fit]["tables_shape"], f"Table shape: {fit}/{field}")
                    require(np.isfinite(table[:]).all(), f"Nonfinite table: {fit}/{field}")
        require(entry["production_input"]["historical_check"]["pass"], f"Historical likelihood check failed: {fit}")
        cases[name] = {
            **case, "author_archive_verified": True,
            "frequency_check": "exact_archived_grid_match" if embedded else "grid_rebuilt_from_reference_contract",
            "reference_response": original["cases"][fit],
            "historical_likelihood_check_pass": entry["production_input"]["historical_check"]["pass"],
        }
    return {"status": "pass", "configuration_sha256": sha256(CONFIG_PATH),
            "parameter_contract_sha256": sha256(path), "parameters": parameter_fields,
            "reference_frequency": {"count": int(retained.size), "range_hz": [float(retained[0]), float(retained[-1])],
                                    "array_sha256": array_hash(retained)},
            "configurations": cases}


def verify_file(path, expected):
    require(path.stat().st_size == expected["bytes"], f"Wrong file size: {path.name}")
    digest = sha256(path)
    require(digest == expected["sha256"], f"SHA-256 mismatch: {path.name}")
    return digest


def read_window(path, inventory, first, count, cadence):
    with h5py.File(path, "r") as h5:
        stop = first + count
        data = {}
        fields = {}
        for name in ("time", *COMPONENTS):
            key = f"data/{name}"
            field = h5[key]
            metadata = {"shape": list(field.shape), "dtype": str(field.dtype)}
            require(all(metadata[k] == inventory[key][k] for k in metadata), f"Unexpected HDF5 schema: {key}")
            values = field[..., first:stop]
            expected_shape = (count,) if name == "time" else (3, count)
            require(values.shape == expected_shape and np.isfinite(values).all(), f"Invalid slice: {key}")
            data[name] = values
            fields[key] = {**metadata, "slice_shape": list(values.shape), "slice_sha256": array_hash(values)}
        np.testing.assert_allclose(np.diff(data["time"]), cadence, rtol=0, atol=1e-7)
        combined = data["noise"] + data["sgwb"] + data["foreground"]
        peak = np.max(np.abs(data["XYZ"]))
        residual = np.max(np.abs(data["XYZ"] - combined))
        require(peak > 0 and residual / peak < 1e-12, "Published component closure failed in the selected window")
        truth = h5["data/parameters"]
        for category in ("ACC_noise_amplitudes", "OMS_noise_amplitudes"):
            require(set(truth[f"noise/{category}"]) == {"12", "13", "21", "23", "31", "32"}, "Wrong noise links")
        sgwb = {key: float(truth[f"sgwb/{key}"][0]) for key in ("omega0", "n")}
        require(np.isfinite(list(sgwb.values())).all(), "Nonfinite SGWB truth")
        return {"fields": fields, "first_sample_zero_based": first, "sample_count": count,
                "time_range_s": [float(data["time"][0]), float(data["time"][-1])],
                "relative_peak_closure_error": float(residual / peak), "published_ast_parameters": sgwb}


def read_orbit_text(path, source_commit=None):
    files = {}
    for kind in ("SCP", "SCV"):
        for spacecraft in (1, 2, 3):
            entry = path / f"{kind}{spacecraft}.dat"
            if source_commit:
                sim = ROOT / "external/triangle-simulator"
                pinned = subprocess.check_output(["git", "-C", str(sim), "show",
                                                  f"{source_commit}:{entry.relative_to(sim)}"])
                require(entry.read_bytes() == pinned, f"Orbit source mismatch: {entry.name}")
            data = np.loadtxt(entry)
            require(data.ndim == 2 and data.shape[1] == 3 and np.isfinite(data).all(), "Invalid orbit table")
            files[entry.name] = {"sha256": sha256(entry), "shape": list(data.shape)}
    require(len({tuple(entry["shape"]) for entry in files.values()}) == 1, "Orbit shapes differ")
    return files


def verify_inputs(config, host):
    refs = {key: read_json(ROOT / path) for key, path in config["references"].items()}
    roots = {name: ROOT / config["data_roots"][f"{host}_{name}"] for name in ("training", "legacy", "orbits")}
    manifest = refs["training_manifest"]
    require(refs["training_a800_hashes"]["matched_local_manifest"], "Missing previous server checksum evidence")
    products = {}
    for name, case in config["configurations"].items():
        filename = case["tdcii_product"]
        if filename is None:
            continue
        training = case["product_root"] == "training"
        downloaded = manifest["files"][filename] if training else refs["legacy_download"]["data"]
        validation = refs["training_validation"]["observation"]["datasets"] if training else refs["legacy_validation"]["data"]
        hdf = roots[case["product_root"]] / filename
        orbit = read_orbit_text(roots["orbits"] / case["orbit_subdirectory"],
                                config["triangle_simulator_commit"] if host == "local" else None)
        if training:
            original_orbit = refs["training_validation"]["equal_arm_orbit"]["files"]
            require(all(record["sha256"] == original_orbit[key]["sha256"] for key, record in orbit.items()),
                    "Equal-arm orbit differs from the validated source")
        products[name] = {
            "file": filename, "sha256": verify_file(hdf, downloaded),
            "observation": read_window(hdf, validation, config["input_probe"]["first_sample_zero_based"],
                                       config["input_probe"]["sample_count"], case["tdcii_sample_interval_s"]),
            "text_orbit": orbit,
        }
        if "orbit_hdf5" in case:
            path = roots["legacy"] / case["orbit_hdf5"]
            digest = verify_file(path, refs["legacy_download"]["orbit"])
            with h5py.File(path, "r") as h5:
                axes = {}
                for key, expected in refs["legacy_validation"]["orbit"].items():
                    field = h5[key]
                    require(list(field.shape) == expected["shape"] and str(field.dtype) == expected["dtype"],
                            f"Unexpected orbit layout: {key}")
                    values = field[:]
                    checked = (values[name] for name in values.dtype.names) if values.dtype.names else (values,)
                    require(all(np.isfinite(arr).all() for arr in checked), f"Nonfinite orbit values: {key}")
                    axes[key] = {"shape": list(field.shape), "dtype": str(field.dtype)}
            products[name]["orbit_hdf5"] = {"sha256": digest, "fields": axes}
    catalogues = {}
    for name, member in config["catalogue_members"].items():
        path = roots["training"] / "ComponentParameters" / member
        digest = verify_file(path, manifest["catalogues"][member])
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        inventory = refs["training_validation"]["catalogues"][member]
        require(list(values.shape) == inventory["shape"] and str(values.dtype) == inventory["dtype"],
                f"Catalogue format mismatch: {name}")
        rows = values[[0, len(values) // 2, len(values) - 1]]
        require(np.isfinite(rows).all(), f"Nonfinite probe rows in {name}")
        catalogues[name] = {"member": member, "shape": inventory["shape"], "dtype": inventory["dtype"],
                            "sha256": digest, "probe_rows_sha256": array_hash(rows)}
    load_transfer = runpy.run_path(str(ROOT / "scripts/reproduction/check-tdcii-training-inputs.py"))["transfer_table"]
    transfer = {}
    for case in config["configurations"].values():
        if not case["tdcii_product"]:
            continue
        name = case["transfer_table"]
        path = roots["training"] / name
        digest = verify_file(path, manifest["files"][name])
        table = load_transfer(path)
        transfer[name] = {"sha256": digest, "frequency_range_hz": table["frequency_range_hz"],
                          "frequency_count": table["fields"]["frequency"]["shape"][0]}
    return {"status": "pass", "host": host, "configuration_sha256": sha256(CONFIG_PATH),
            "environment": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__},
            "products": products, "catalogues": catalogues, "transfer_tables": transfer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("contract", "inputs"))
    parser.add_argument("--host", choices=("local", "a800"), default="local")
    args = parser.parse_args()
    config = read_json(CONFIG_PATH)
    report = verify_contract(config) if args.check == "contract" else verify_inputs(config, args.host)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
