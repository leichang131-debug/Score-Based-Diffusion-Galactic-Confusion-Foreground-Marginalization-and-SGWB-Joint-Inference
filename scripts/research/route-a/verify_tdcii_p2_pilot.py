#!/usr/bin/env python3
"""Run and record TDC II pilot response checks with the P1-pinned data."""

import argparse
from contextlib import redirect_stdout
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHARED = ROOT / "configs/research/shared"
CONFIG = ROOT / "configs/research/route-a/tdcii-p2-pilot.json"
SIMULATOR = ROOT / "external/triangle-simulator"
sys.path[:0] = [str(ROOT / "src"), str(SIMULATOR)]

from sgwb_diffusion.data.tdcii_preprocessing import tdcii_spectra
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.tdcii_population import coherent_xyz, source_phases


def read(path):
    return json.loads(path.read_text())


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def digest(array, dtype):
    return hashlib.sha256(np.asarray(array, dtype=dtype).tobytes()).hexdigest()


def frozen_inputs(bright_map):
    config = read(CONFIG)
    handoff = read(SHARED / "tdcii-p2-handoff.json")
    p1 = ROOT / "results/research/shared/p1-tdcii-acceptance/acceptance.json"
    for path in (SHARED / "tdcii-p2-handoff.json", p1):
        revision = config["p1_handoff_revision"]
        committed = subprocess.check_output(["git", "-C", str(ROOT), "show",
                                             f"{revision}:{path.relative_to(ROOT)}"])
        if path.read_bytes() != committed:
            raise ValueError(f"Changed pinned P1 handoff input: {path.name}")
    acceptance = read(p1)
    for name, checksum in acceptance["pinned_evidence_and_input_metadata_sha256"].items():
        if file_digest(ROOT / name) != checksum:
            raise ValueError(f"Changed P1 evidence or contract: {name}")
    inputs = read(ROOT / handoff["input_contract"])
    catalogue_path = (ROOT / inputs["data_roots"]["local_training"] / "ComponentParameters"
                      / inputs["catalogue_members"]["full"])
    bright = np.load(bright_map, allow_pickle=False)
    audit = acceptance["bright_subset"]
    if (file_digest(catalogue_path) != audit["source_sha256"]["full"]
            or bright.dtype.kind != "i" or digest(bright, "<i8") != audit["full_row_mapping_raw_bytes_sha256"]):
        raise ValueError("Catalogue or bright-map hash mismatch")
    return config, handoff, inputs, np.load(catalogue_path, mmap_mode="r", allow_pickle=False), bright


def pilot_rows(table, bright, edges, count, probes, config):
    blocked = np.sort(np.union1d(bright, probes))
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([config["root_seed"], config["source_selection_stream"]])))
    bands = len(edges) - 1
    n, remainder = divmod(count, bands)
    if remainder:
        raise ValueError("Expected an even quota across frequency strata")
    ids = [np.empty(0, dtype=np.int64) for _ in range(bands)]
    priorities = [np.empty(0) for _ in range(bands)]
    for start in range(0, len(table), 400000):
        freq = table[start:start + 400000, 1]
        idx = np.searchsorted(edges, freq, side="right") - 1
        excluded = blocked[np.searchsorted(blocked, start):np.searchsorted(blocked, start + len(freq))]
        idx[excluded - start] = -1
        for i in range(bands):
            found = np.flatnonzero(idx == i) + start
            ranks = np.concatenate([priorities[i], rng.random(len(found))])
            combined = np.concatenate([ids[i], found])
            keep = np.argsort(ranks)[:n] if len(ranks) <= n else np.argpartition(ranks, n - 1)[:n]
            ids[i], priorities[i] = combined[keep], ranks[keep]
    if any(len(rows) != n for rows in ids):
        raise ValueError(f"Unable to fill source strata: {[len(rows) for rows in ids]}")
    return np.concatenate([rows[np.argsort(rank)] for rows, rank in zip(ids, priorities)]).tolist()


def compare(name, observed, reference, rtol, atol):
    """Apply a per-channel peak limit, including a floor for low signals."""
    if (observed.shape != reference.shape or not np.isfinite(observed).all()
            or not np.isfinite(reference).all()):
        raise ValueError(f"{name}: mismatched or nonfinite comparison arrays")
    peak = np.max(np.abs(reference), axis=0)
    residual = np.max(np.abs(observed - reference), axis=0)
    relative = peak > atol / rtol
    limit = np.maximum(atol, rtol * peak)
    if np.any(residual > limit):
        raise ValueError(f"{name}: peak absolute residuals {residual} exceed {limit}")
    return {
        "reference_peak_xyz": peak.tolist(),
        "absolute_peak_error_xyz": residual.tolist(),
        "relative_peak_error_xyz": [
            float(error / scale) if use_relative else None
            for error, scale, use_relative in zip(residual, peak, relative)],
        "absolute_only_xyz": (~relative).tolist(),
    }


def verify_low_signal_gate(atol, rtol):
    reference = np.array([[0.0, atol / (2 * rtol), 10 * atol / rtol]])
    accepted = compare("low-signal control", reference + 0.5 * atol, reference, rtol, atol)
    if accepted["absolute_only_xyz"] != [True, True, False]:
        raise ValueError("Incorrect low-signal comparison mode")
    rejected = reference.copy()
    rejected[0, 0] += 2 * atol
    try:
        compare("low-signal negative control", rejected, reference, rtol, atol)
    except ValueError:
        return {"within_floor": "pass", "above_floor": "rejected"}
    raise ValueError("Low-signal negative control escaped the absolute error gate")


def write_observation(path, payload):
    """Write and re-open the numerical observation and seam evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with path.open("wb") as stream:
        np.savez(stream, **payload)
        stream.flush()
        os.fsync(stream.fileno())
    write_seconds = perf_counter() - start
    start = perf_counter()
    with np.load(path, allow_pickle=False) as stored:
        for name, values in payload.items():
            np.testing.assert_array_equal(stored[name], values)
    return {
        "filename": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_digest(path),
        "array_sha256": {name: digest(value, value.dtype.newbyteorder("<"))
                         for name, value in payload.items()},
        "readback": "pass",
    }, write_seconds, perf_counter() - start


def run_case(make, rows, times, layout, case, config, midnight, output):
    stride = config["sparse_stride_samples"]
    halo, wide_halo = config["comparison_halo_samples"]
    limits = config["relative_peak_limits"]
    atol = config["absolute_peak_tolerance_fractional_frequency"]
    count = layout["raw_samples_per_segment"]
    block = case["block_samples"]
    batch = case["source_batch"]

    def compute(items, block_size, padding, batch_size, spacing=stride, sample_times=times):
        start = perf_counter()
        result = coherent_xyz(make, items, sample_times, block_size, padding, batch_size, spacing)
        return result, perf_counter() - start

    blocked, run_time = compute(rows, block, halo, batch)
    direct, direct_time = compute(rows, len(times), halo, batch)
    alternative, alternative_time = compute(rows, block, wide_halo, max(1, batch // 2))
    reversed_order, reverse_time = compute(rows[::-1], block, halo, batch)
    dense_times = times if len(times) == 512 else times[len(times) // 2 - 128:len(times) // 2 + 128]
    dense, dense_time = compute(rows, len(dense_times), halo, batch, 1, dense_times)
    idx = np.searchsorted(times, dense_times)
    errors = {
        "direct_same_sparse_grid": compare("direct", blocked, direct, limits["blocked"], atol),
        "larger_halo_smaller_batch": compare("halo/batch", blocked, alternative, limits["blocked"], atol),
        "reversed_source_order": compare("reversed order", blocked, reversed_order, limits["blocked"], atol),
        "dense_reference": compare("dense", blocked[idx], dense, limits["dense_reference"], atol),
    }
    if not times[0] < midnight < times[-1]:
        raise ValueError("Expected the registered window to cross midnight")
    j = np.searchsorted(times, midnight)
    seams = np.union1d(np.arange(block, len(times), block), j)
    half = config["seam_half_window_samples"]
    seam_samples = seams[:, None] + np.arange(-half, half)
    if seam_samples.min() < 0 or seam_samples.max() >= len(times):
        raise ValueError("Seam window exceeds the response interval")
    seam_checks = [
        {"tcb_s": int(times[center]),
         **compare("seam", blocked[samples], direct[samples], limits["blocked"], atol)}
        for center, samples in zip(seams, seam_samples)]
    if len(rows) == 2:
        individual = [compute(row[None], block, halo, 1)[0] for row in rows]
        if any(not np.all(np.max(np.abs(xyz), axis=0) > 0) for xyz in individual):
            raise ValueError("A single source did not produce a nonzero channel")
        errors["explicit_single_source_sum"] = compare(
            "superposition", blocked, sum(individual), limits["superposition"], atol)
        # Remove the accumulated carrier phase at midnight, while keeping global
        # orbit times and phase derivatives. This is an intentional fault.
        reset = rows.copy()
        frequency, derivative = rows[:, 1], rows[:, 2]
        second_derivative = (11 / 3) * derivative**2 / frequency
        reset[:, 5] -= np.pi * (2 * frequency * midnight + derivative * midnight**2
                                + second_derivative * midnight**3 / 3)
        incorrect, _ = compute(reset, len(times) - j, halo, batch, sample_times=times[j:])
        reset_error = float(np.max(np.abs(blocked[j:] - incorrect)) / np.max(np.abs(blocked[j:])))
        if reset_error <= config["phase_reset_min_relative_peak_error"]:
            raise ValueError("Deliberate midnight phase-reset fault was not detected")
        errors["phase_reset_negative_control"] = {"status": "detected", "relative_peak_error": reset_error}

    start = perf_counter()
    spectra = tdcii_spectra(blocked.reshape(-1, count, 3), layout)
    fft_seconds = perf_counter() - start
    expected = (len(times) // count, case["expected_bins"], 3)
    if (spectra.fft_xyz.shape != expected or spectra.obs_csd_star.shape != (*expected, 3)
            or not np.all(np.max(np.abs(blocked), axis=0) > 0)):
        raise ValueError("Incorrect XYZ or spectral shape")
    artifact, write_seconds, read_seconds = write_observation(output, {
        "time_tcb_s": times, "xyz": blocked, "frequency": spectra.frequency,
        "fft_xyz": spectra.fft_xyz, "obs_csd_star": spectra.obs_csd_star,
        "fft_psd_factor": np.asarray(spectra.fft_psd_factor),
        "seam_tcb_s": times[seam_samples], "seam_residual_xyz": blocked[seam_samples] - direct[seam_samples],
    })
    return {
        "xyz_peak": np.max(np.abs(blocked), axis=0).tolist(),
        "xyz_shape": list(blocked.shape), "xyz_sha256": digest(blocked, "<f8"),
        "fft_shape": list(spectra.fft_xyz.shape), "fft_sha256": digest(spectra.fft_xyz, "<c16"),
        "csd_shape": list(spectra.obs_csd_star.shape), "csd_sha256": digest(spectra.obs_csd_star, "<c16"),
        "fft_psd_factor": spectra.fft_psd_factor, "comparisons": errors,
        "seam_checks": seam_checks, "artifact": artifact,
        "wall_seconds": {"blocked_waveform_tdi": run_time, "direct_waveform_tdi": direct_time,
                         "alternative_waveform_tdi": alternative_time, "dense_waveform_tdi": dense_time,
                         "reversed_source_waveform_tdi": reverse_time, "fft_csd": fft_seconds,
                         "npz_write_and_fsync": write_seconds, "npz_readback_and_hash": read_seconds},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--artifacts-dir", type=Path,
                        default=ROOT / "runs/route-a/tdcii-p2-pilot")
    args = parser.parse_args()
    start = perf_counter()
    config, handoff, inputs, table, bright = frozen_inputs(args.bright_map)
    validation_seconds = perf_counter() - start
    if (config["bit_generator"] != "PCG64" or config["source_phase_stream"] == config["source_selection_stream"]
            or config["low_reference_peak_policy"] != "absolute_only_when_reference_peak_is_at_or_below_atol_over_rtol"):
        raise ValueError("Unsupported RNG or low-signal policy")
    atol = config["absolute_peak_tolerance_fractional_frequency"]
    if not np.isfinite(atol) or atol <= 0 or not all(
            np.isfinite(v) and v > 0 for v in config["relative_peak_limits"].values()):
        raise ValueError("Comparison tolerances must be finite and positive")
    low_signal = verify_low_signal_gate(atol, config["relative_peak_limits"]["blocked"])
    detectors = read(ROOT / handoff["detector_contract"])
    windows = read(ROOT / handoff["window_contract"])
    evidence = ROOT / "results/research/shared"
    expected_windows = read(evidence / "p1-tdcii-observation-windows/verification.json")["td_presets"]
    local_inputs = read(evidence / "p1-tdcii-input-contract/local-inputs.json")["products"]
    with redirect_stdout(sys.stderr):
        from Triangle.Constants import C
        from Triangle.Orbit import Orbit
        from Triangle.TDI import TDIStringManipulation
        from Triangle.TDIFly import TDIFlyGB

    revision = inputs["triangle_simulator_commit"]
    upstream = {}
    for name in ("Triangle/TDIFly.py", "Triangle/TDI.py", "Triangle/Orbit.py", "Triangle/Constants.py"):
        raw = subprocess.check_output(["git", "-C", str(SIMULATOR), "show", f"{revision}:{name}"])
        if (SIMULATOR / name).read_bytes() != raw:
            raise ValueError(f"Changed Triangle source: {name}")
        upstream[name] = hashlib.sha256(raw).hexdigest()
    if Path(inspect.getfile(TDIFlyGB)).resolve() != SIMULATOR / "Triangle/TDIFly.py":
        raise ValueError("Unexpected Triangle import")
    x2 = TDIFlyGB.X2_strings
    y2 = TDIStringManipulation.TDIStringCyc(x2)
    z2 = TDIStringManipulation.TDIStringCyc(y2)
    probes = handoff["initial_full_catalogue_rows_zero_based"]
    if np.intersect1d(probes, bright).size:
        raise ValueError("A probe appears in the bright catalogue")
    start = perf_counter()
    selection = pilot_rows(table, bright, config["pilot_source_strata_hz"], 256, probes, config)
    selection_seconds = perf_counter() - start
    if len(set(selection)) != 256 or np.intersect1d(selection, bright).size:
        raise ValueError("Duplicate or bright source in the engineering selection")
    results = []
    for case in config["cases"]:
        layout = tdcii_window(windows, case["preset"], detectors["static_fd"]["nominal_arm_length_m"], C)
        count = layout["raw_samples_per_segment"]
        times = ((layout["raw_start_indices"][:, None] + np.arange(count))
                 * layout["cadence_s"]).ravel()
        expected = expected_windows[case["preset"]]
        bin_hash = digest(layout["rfft_bin_indices"], "<i8")
        frequency_hash = digest(layout["frequency_grid_hz"][layout["rfft_bin_indices"]], "<f8")
        if (bin_hash != expected["retained_rfft_bin_indices_sha256"]
                or frequency_hash != expected["retained_frequency_sha256"]
                or digest(layout["raw_start_indices"], "<i8") != expected["raw_starts_sha256"]):
            raise ValueError("P1 preset time/frequency hashes disagree")
        for geometry in case["geometries"]:
            orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
            orbit_files = {name: file_digest(orbit_dir / name) for name in sorted(local_inputs[geometry]["text_orbit"])}
            if orbit_files != {name: record["sha256"] for name, record in local_inputs[geometry]["text_orbit"].items()}:
                raise ValueError(f"Orbit files differ from P1: {geometry}")
            with redirect_stdout(sys.stderr):
                start = perf_counter()
                orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0,
                              pn_order=detectors["time_domain"][geometry]["pn_order"])
                orbit_seconds = perf_counter() - start

                def response(tcb, sparse):
                    return TDIFlyGB(orbit, [x2, y2, z2], tcb, Nsparse=sparse,
                                    drop_points=config["waveform_drop_points"])

                for number in case["sources"]:
                    ids = probes[:number] if number <= 2 else [
                        row for i in range(4) for row in selection[i * 64:i * 64 + number // 4]]
                    start = perf_counter()
                    rows = table[ids].copy()
                    source_read = perf_counter() - start
                    seed_args = (config["root_seed"], config["source_phase_stream"], config["realization"])
                    phases = source_phases(ids, *seed_args)
                    np.testing.assert_array_equal(source_phases(ids[::-1], *seed_args)[::-1], phases)
                    rows[:, 5] = phases
                    filename = f'{case["preset"]}-{geometry}-{number}.npz'
                    entry = run_case(response, rows, times, layout, case, config, windows["td"]["seconds_per_day"],
                                     args.artifacts_dir / filename)
                    entry["wall_seconds"]["source_row_read"] = source_read
                    entry["source_phase_reverse_order"] = "exact"
                    results.append({
                        "preset": case["preset"], "geometry": geometry, "sources": ids,
                        "phase_sha256": digest(rows[:, 5], "<f8"), "orbit_sha256": orbit_files,
                        "orbit_loading_wall_seconds_shared_with_preset": orbit_seconds,
                        "tcb_seconds": [float(times[0]), float(times[-1])], "time_sha256": digest(times, "<i8"),
                        "rfft_bins_sha256": bin_hash, "frequency_sha256": frequency_hash, **entry,
                    })
    p1 = evidence / "p1-tdcii-acceptance/acceptance.json"
    acceptance = read(p1)
    source_root = ROOT / "src/sgwb_diffusion"
    code_paths = [Path(__file__).resolve(), source_root / "physics/tdcii_population.py",
                  source_root / "physics/tdcii_gb.py", source_root / "data/tdcii_windows.py",
                  source_root / "data/tdcii_preprocessing.py", source_root / "data/route_b_features.py"]
    rss_multiplier = 1 if sys.platform == "darwin" else 1024
    report = {
        "status": "pass", "scope": "engineering foreground response only",
        "accepted_gates": ["P2-TDCII.1", "P2-TDCII.2", "P2-TDCII.3"],
        "p1_handoff_revision": config["p1_handoff_revision"], "p1_acceptance_sha256": file_digest(p1),
        "config_sha256": file_digest(CONFIG), "triangle_revision": revision,
        "triangle_source_sha256": upstream, "local_code_sha256": {
            str(path.relative_to(ROOT)): file_digest(path) for path in code_paths},
        "verified_p1_inputs_sha256": acceptance["pinned_evidence_and_input_metadata_sha256"],
        "catalogue_members": {
            key: {"name": name, "sha256_from_p1": acceptance["bright_subset"]["source_sha256"][key]}
            for key, name in inputs["catalogue_members"].items()},
        "bright_map_int64_payload_sha256": digest(bright, "<i8"),
        "seeds": {
            "bit_generator": config["bit_generator"], "root": config["root_seed"],
            "selection_stream": config["source_selection_stream"],
            "phase_stream": config["source_phase_stream"], "realization": config["realization"],
            "phase_seed_sequence_order": ["root", "phase_stream", "realization", "full_catalogue_row"],
        },
        "dataset_roles": {
            "controlled": {
                "parameter_contract": inputs["parameter_contract"],
                "truth": inputs["controlled_injection"]["truth_source"],
                "pilot": "catalogue waveforms only, without foreground amplitude calibration",
            },
            "published": {geometry: inputs["configurations"][geometry]["tdcii_product"]
                          for geometry in ("equal_arm_td", "unequal_arm_td")},
        },
        "comparison_policy": {
            "relative_peak_limits": config["relative_peak_limits"],
            "absolute_peak_tolerance_fractional_frequency": atol,
            "low_reference_peak_policy": config["low_reference_peak_policy"],
            "seam_half_window_samples": config["seam_half_window_samples"],
            "phase_reset_min_relative_peak_error": config["phase_reset_min_relative_peak_error"],
            "low_signal_controls": low_signal,
        },
        "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "peak_rss_bytes_process_wide": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_multiplier,
        "shared_wall_seconds": {"input_verification": validation_seconds, "source_selection": selection_seconds},
        "default_case_artifact_relative_directory": "runs/route-a/tdcii-p2-pilot",
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
