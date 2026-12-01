#!/usr/bin/env python3
"""Verify the pinned P1 evidence and export the TDC II bright-row exclusion map."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHARED = Path("results/research/shared")
HANDOFF = Path("configs/research/shared/tdcii-p2-handoff.json")


def record(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_bright_subset(handoff, inputs, acquisition, destination):
    root = ROOT / inputs["data_roots"]["local_training"] / "ComponentParameters"
    tables = {}
    for key, name in inputs["catalogue_members"].items():
        source = root / name
        np.testing.assert_equal(digest(source), acquisition["catalogues"][name]["sha256"])
        tables[key] = np.load(source, mmap_mode="r", allow_pickle=False)
        require(tables[key].ndim == 2 and tables[key].shape[1] == 9, f"Invalid {key} source table")
    full, bright = tables["full"], tables["bright"]
    sort = np.argsort(bright[:, 1])
    ordered = bright[sort]
    frequency = ordered[:, 1]
    require(np.all(np.diff(frequency) > 0), "Bright carrier frequencies cannot serve as unique search keys")
    seen = np.zeros(len(bright), dtype=np.int64)
    full_rows = np.full(len(bright), -1, dtype="<i8")
    same_frequency_other_rows = 0
    for start in range(0, len(full), 400000):
        rows = full[start:start + 400000]
        lookup = np.minimum(np.searchsorted(frequency, rows[:, 1]), len(frequency) - 1)
        candidates = np.flatnonzero(frequency[lookup] == rows[:, 1])
        matches = (ordered[lookup[candidates]] == rows[candidates]).all(axis=1)
        same_frequency_other_rows += int(np.count_nonzero(~matches))
        position = candidates[matches]
        bright_index = sort[lookup[position]]
        np.add.at(seen, bright_index, 1)
        full_rows[bright_index] = start + position
    np.testing.assert_array_equal(seen, 1)
    require(len(np.unique(full_rows)) == len(bright), "Bright mappings are not one-to-one")
    probes = np.asarray(handoff["initial_full_catalogue_rows_zero_based"])
    require(np.all((probes >= 0) & (probes < len(full))) and not np.isin(probes, full_rows).any(),
            "Initial probe rows must be in the proposed controlled source pool")
    probe_rows = full[probes]
    require(np.isfinite(probe_rows).all(), "Nonfinite handoff source row")
    p1_probes = record(handoff["catalogue_contract"])["probe_rows_zero_based"]["full"]
    p1_bright_indices = {str(index): np.flatnonzero(full_rows == index).tolist() for index in p1_probes}
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.save(stream, full_rows, allow_pickle=False)
        temp.replace(destination)
    return {
        "full_rows": len(full), "bright_rows": len(bright),
        "unique_nine_field_matches": int(np.count_nonzero(seen == 1)),
        "same_frequency_different_rows": same_frequency_other_rows,
        "mapping_order": "original bright catalogue order",
        "mapping_dtype": "little-endian int64",
        "full_row_mapping_raw_bytes_sha256": hashlib.sha256(full_rows.tobytes()).hexdigest(),
        "initial_full_catalogue_rows_zero_based": probes.tolist(),
        "initial_probe_carriers_hz": probe_rows[:, 1].tolist(),
        "p1_full_catalogue_diagnostic_rows_bright_matches": p1_bright_indices,
        "source_sha256": {key: acquisition["catalogues"][name]["sha256"]
                          for key, name in inputs["catalogue_members"].items()},
    }


def acceptance(handoff):
    ref = handoff["p1_evidence_revision"]
    groups = {
        "P1-TDCII.1": ("p1-tdcii-input-contract", ("contract.json", "parameter-replay.json")),
        "P1-TDCII.2": ("p1-tdcii-input-contract", ("local-inputs.json", "a800-inputs.json", "cross-host-comparison.json")),
        "P1-TDCII.3": ("p1-tdcii-catalogue", ("verification.json", "source-review.json")),
        "P1-TDCII.4": ("p1-tdcii-detector", ("verification.json",)),
        "P1-TDCII.4-HDF5": ("p1-tdcii-hdf5-orbit", ("verification.json",)),
        "P1-TDCII.5": ("p1-tdcii-observation-windows", ("verification.json",)),
        "P1-TDCII.6": ("p1-tdcii-preprocessing", ("verification.json",)),
        "P1-TDCII.7": ("p1-tdcii-likelihood-smoke", ("verification.json", "runtime.json")),
    }
    inputs = record(handoff["input_contract"])
    configs = [handoff[key] for key in (
        "input_contract", "catalogue_contract", "detector_contract", "window_contract", "likelihood_smoke_contract")]
    configs.extend([inputs["parameter_contract"], inputs["active_plan"], *inputs["references"].values()])
    configs.extend([
        "src/sgwb_diffusion/physics/tdcii_gb.py",
        "src/sgwb_diffusion/physics/tdcii_detector.py",
        "src/sgwb_diffusion/data/tdcii_windows.py",
        "src/sgwb_diffusion/data/tdcii_preprocessing.py",
        "src/sgwb_diffusion/data/route_b_features.py",
        "scripts/research/shared/verify-tdcii-likelihood-smoke.py",
    ])
    paths = set(configs)
    checks = {}
    for gate, (directory, files) in groups.items():
        evidence = [SHARED / directory / name for name in files]
        paths.update(evidence)
        for path in evidence:
            if path.name not in ("source-review.json", "runtime.json"):
                require(record(path)["status"] == "pass", f"Gate failed: {path}")
        checks[gate] = {"status": "pass", "evidence": [str(path) for path in evidence]}

    hashes = {}
    for path in sorted(map(str, paths)):
        git_bytes = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)
        expected = hashlib.sha256(git_bytes).hexdigest()
        np.testing.assert_equal(digest(ROOT / path), expected, err_msg=str(path))
        hashes[path] = expected

    acquisition = record(inputs["references"]["training_manifest"])
    server = record(inputs["references"]["training_a800_hashes"])
    local_read = record(SHARED / "p1-tdcii-input-contract/local-inputs.json")
    server_read = record(SHARED / "p1-tdcii-input-contract/a800-inputs.json")
    np.testing.assert_equal(server["matched_local_manifest"], True)
    np.testing.assert_equal(local_read["host"], "local")
    np.testing.assert_equal(server_read["host"], "a800")
    for field in ("products", "catalogues", "transfer_tables", "configuration_sha256"):
        require(local_read[field] == server_read[field], f"Host mismatch in {field}")
    for key, name in inputs["catalogue_members"].items():
        np.testing.assert_equal(acquisition["catalogues"][name]["sha256"], local_read["catalogues"][key]["sha256"])

    windows = record(SHARED / "p1-tdcii-observation-windows/verification.json")
    prep = record(SHARED / "p1-tdcii-preprocessing/verification.json")
    likelihood = record(SHARED / "p1-tdcii-likelihood-smoke/verification.json")
    np.testing.assert_equal(windows["configuration_sha256"], hashes[handoff["window_contract"]])
    np.testing.assert_equal(prep["configuration_sha256"], windows["configuration_sha256"])
    np.testing.assert_equal(likelihood["configuration_sha256"], hashes[handoff["likelihood_smoke_contract"]])
    for mode in (handoff["primary_configuration"], handoff["short_response_control"]):
        published = prep["published_observations"][mode]
        np.testing.assert_equal(published["file_sha256"], local_read["products"][mode]["sha256"])
        for pilot in handoff["pilot_sequence"]:
            preset = pilot["preset"]
            test = published["presets"][preset]
            np.testing.assert_equal(test["frequency_sha256"], windows["td_presets"][preset]["retained_frequency_sha256"])
            np.testing.assert_equal(test["pack_unpack_exact"], True)
        smoke_preset = record(handoff["likelihood_smoke_contract"])["td_preset"]
        smoke = likelihood["published_td"][mode]
        np.testing.assert_equal(smoke["checks"]["fft_sha256"], published["presets"][smoke_preset]["fft_xyz_sha256"])
        np.testing.assert_allclose(smoke["checks"]["fft_factor"],
                                   published["presets"][smoke_preset]["fft_psd_factor"], rtol=0, atol=0)
        require(max(smoke["checks"][key] for key in ("route_a_absolute_error", "route_b_absolute_error")) < 1e-8,
                f"Likelihood interface disagreement for {mode}")

    catalogue = record(handoff["catalogue_contract"])
    np.testing.assert_equal(catalogue["time"]["source_phase_reference_tcb_s"], handoff["simulation_epoch_tcb_s"])
    np.testing.assert_equal(handoff["controlled_pair"]["parameter_contract"], inputs["parameter_contract"])
    return inputs, acquisition, checks, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", type=Path, help="Optional local output with full-catalogue row indices")
    args = parser.parse_args()
    handoff = record(HANDOFF)
    inputs, acquisition, checks, hashes = acceptance(handoff)
    bright = verify_bright_subset(handoff, inputs, acquisition, args.bright_map)
    print(json.dumps({
        "status": "pass",
        "p1_evidence_revision": handoff["p1_evidence_revision"],
        "p2_short_pilot_status": "ready",
        "handoff_configuration_sha256": digest(ROOT / HANDOFF),
        "accepted_gates": checks, "pinned_evidence_and_input_metadata_sha256": hashes,
        "bright_subset": bright,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
