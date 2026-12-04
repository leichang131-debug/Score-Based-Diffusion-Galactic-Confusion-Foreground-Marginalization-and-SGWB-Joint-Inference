"""Build the frozen P6 pilot registry and read observation-only FFT bundles."""

from hashlib import file_digest, sha256
import json

import numpy as np

from .tdcii_windows import tdcii_window


def content_id(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def verify_file(root, reference):
    path = root / reference["path"]
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != reference["sha256"]:
            raise ValueError(f"Fingerprint mismatch: {reference['path']}")
    return path


def read_contract(root, path):
    """Return the verified configuration and the reconstructed observation axes."""
    config = json.loads(path.read_bytes())
    refs = {name: verify_file(root, value) for name, value in config["sources"].items()}
    for references in config["models"].values():
        for reference in references:
            verify_file(root, reference)
    sources = {name: json.loads(ref.read_bytes()) for name, ref in refs.items()
               if ref.suffix == ".json"}
    parameters = [item["name"] for item in sources["parameters"]["parameters"]]
    prior = config["prior"]
    bounds = [sources["prior"]["prior"]["bounds_code"][name] for name in parameters]
    if prior != {"kind": "engineering_local_uniform_code",
                 "parameter_order": parameters, "bounds_code": bounds}:
        raise ValueError("Parameter order or prior disagrees with the frozen P3 contract")
    separation = config["separation"]
    fit = sources["p5_fit_manifest"]
    if (separation["p5_locked_commitment"] != fit["locked_test"]
            or separation["lock_state"] != "sealed"
            or config["reference_context_sha256"] != fit["reference_context_sha256"]
            or sources["p5_closeout"]["locked_test_accessed"]
            or config["solver"] != sources["solver"]["solver"]):
        raise ValueError("P5 handoff, solver or locked split disagrees")
    new_namespaces = [entry["namespace"] for entry in config["cohorts"].values()]
    new_namespaces.append(config["random_streams"]["sampler"]["namespace"])
    if (len(set(new_namespaces)) != len(new_namespaces)
            or set(new_namespaces) & set(fit["seed_namespaces"].values())):
        raise ValueError("P6 namespaces overlap")
    low, high = np.asarray(bounds).T
    truth = np.asarray(config["fixed_registered_points"])
    if truth.shape != (4, 10) or not np.isfinite(truth).all() or np.any((truth < low) | (truth > high)):
        raise ValueError("Registered injections must lie in the frozen prior")
    tags = config["random_streams"]["component_tags"]
    if tags["modulation_random"] != tags["modulation_heldout"]:
        raise ValueError("Paired strength tests must use the same modulation latent key")
    independent_tags = [tag for key, tag in tags.items()
                        if tag is not None and key != "modulation_heldout"]
    if len(set(independent_tags)) != len(independent_tags):
        raise ValueError("Unintended overlap between component streams")
    layout = config["observation"]
    window = tdcii_window(sources["windows"], layout["preset"],
                          sources["detector"]["static_fd"]["nominal_arm_length_m"],
                          299_792_458.0)
    bins = window["rfft_bin_indices"]
    frequency = window["frequency_grid_hz"][bins]
    fft_factor = np.square(np.hanning(window["fft_samples"])).sum() / (2 * window["cadence_s"])
    shape = (len(window["raw_start_indices"]), len(bins), 3)
    if (layout["geometry"] != sources["prior"]["scope"]["geometry"]
            or layout["cadence_s"] != window["cadence_s"]
            or layout["shape"] != list(shape)
            or layout["days"] != shape[0] or layout["bins_per_day"] != shape[1]
            or not np.isclose(fft_factor, layout["fft_psd_factor"], rtol=0, atol=1e-10)):
        raise ValueError("Reconstructed observation coordinates disagree")
    return config, frequency, bins


def build_registry(config):
    """Build individual observation rows and posterior run identities."""
    observations, runs = [], []
    streams = config["random_streams"]
    tags = streams["component_tags"]
    token = content_id(config)
    for role, cohort in config["cohorts"].items():
        for index in range(cohort["count"]):
            observation_id = f"tdcii-p6-{role.replace('_', '-')}-{index:06d}"
            cells = cohort["generate_for"]
            keys = {name: [cohort["namespace"], index, tag, streams["non_link_tag"]]
                    for name, tag in tags.items()
                    if tag is not None and not name.startswith("modulation_")}
            if any(config["cells"][cell]["noise"] != "stationary_xyz" for cell in cells):
                keys["OMS"] = {
                    link: [cohort["namespace"], index, tags["OMS"], link_tag]
                    for link, link_tag in streams["link_tags"].items()
                }
                keys["modulation"] = {
                    link: [cohort["namespace"], index, tags["modulation_random"], link_tag]
                    for link, link_tag in streams["link_tags"].items()
                }
            observations.append({"id": observation_id, "role": role, "index": index,
                                 "cells": cells, "stream_keys": keys})
            if role not in ("gp_development", "pn_development"):
                continue
            for cell in cells:
                for method in config["cells"][cell]["methods"]:
                    references = config["models"].get(method)
                    state = "frozen_baseline"
                    if references:
                        state = ("frozen_p5_candidate" if role == "gp_development"
                                 else "pending_pn_qualification")
                    identity = {"contract_id": token, "id": observation_id,
                                "role": role, "cell": cell, "method": method,
                                "weight_state": state,
                                "weights_sha256": references[0]["sha256"]
                                if state == "frozen_p5_candidate" else None}
                    sampler = streams["sampler"]
                    identity["chain_stream_keys"] = [
                        {stage: [sampler["namespace"], len(runs), sampler[f"{stage}_tag"], chain]
                         for stage in ("initialization", "proposal")}
                        for chain in sampler["chain_indices"]
                    ]
                    runs.append(identity)
    return {"observations": observations, "posterior_runs": runs}


def match_run(expected, proposed):
    """Use the registered identity to reject job overrides before sampling."""
    if expected != proposed:
        raise ValueError("P6 run does not match its registered identity")


def save_fft_bundle(path, fft_xyz, frequency_hz, run):
    """Write the inference projection, which carries neither truth nor component arrays."""
    with path.open("xb") as stream:
        np.savez(stream, fft_xyz=fft_xyz, frequency_hz=frequency_hz,
                 run_token=np.array(content_id(run)))


def read_fft_bundle(path, sha256_expected, run, frequency_hz, shape):
    """Read only an observation-only bundle using a trusted job and data manifest."""
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != sha256_expected:
            raise ValueError("P6 inference bundle SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if sorted(data.files) != ["fft_xyz", "frequency_hz", "run_token"]:
                raise ValueError("P6 inference bundle must contain only the registered fields")
            if data["run_token"].item() != content_id(run):
                raise ValueError("P6 inference bundle does not belong to this run")
            fft, frequency = data["fft_xyz"], data["frequency_hz"]
    if frequency.dtype != np.float64 or not np.array_equal(frequency, frequency_hz):
        raise ValueError("P6 inference frequency mask mismatch")
    if fft.shape != tuple(shape) or fft.dtype != np.complex128 or not np.isfinite(fft).all():
        raise ValueError("Invalid P6 complex XYZ array")
    return fft
