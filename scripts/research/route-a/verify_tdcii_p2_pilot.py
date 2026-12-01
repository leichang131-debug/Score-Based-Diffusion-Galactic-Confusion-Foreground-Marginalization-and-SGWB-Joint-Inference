#!/usr/bin/env python3
"""Run and record TDC II pilot response checks with the P1-pinned data."""

import argparse
from contextlib import redirect_stdout
import hashlib
import inspect
import json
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


def relative(observed, expected):
    peak = float(np.max(np.abs(expected)))
    if not peak or not np.isfinite(observed).all():
        raise ValueError("Expected a finite and nonzero reference")
    return float(np.max(np.abs(observed - expected)) / peak)


def check(name, error, limit):
    if error > limit:
        raise ValueError(f"{name}: {error:g} exceeds {limit:g}")
    return error


def run_case(make, rows, times, layout, case, config, midnight):
    stride = config["sparse_stride_samples"]
    halo, wide_halo = config["comparison_halo_samples"]
    limits = config["relative_peak_limits"]
    count = layout["raw_samples_per_segment"]

    def compute(block, padding, batch, spacing=stride, sample_times=times):
        start = perf_counter()
        result = coherent_xyz(make, rows, sample_times, block, padding, batch, spacing)
        return result, perf_counter() - start

    blocked, run_time = compute(case["block_samples"], halo, case["source_batch"])
    direct, direct_time = compute(len(times), halo, case["source_batch"])
    alternative, alternative_time = compute(case["block_samples"], wide_halo, max(1, case["source_batch"] // 2))
    dense_times = times if len(times) == 512 else times[len(times) // 2 - 128:len(times) // 2 + 128]
    dense, dense_time = compute(len(dense_times), halo, case["source_batch"], 1, dense_times)
    idx = np.searchsorted(times, dense_times)
    errors = {
        "direct_same_sparse_grid": check("direct", relative(blocked, direct), limits["blocked"]),
        "larger_halo_smaller_batch": check("halo/batch", relative(blocked, alternative), limits["blocked"]),
        "dense_reference": check("dense", relative(blocked[idx], dense), limits["dense_reference"]),
    }
    if times[0] < midnight < times[-1]:
        j = np.searchsorted(times, midnight)
        span = slice(j - 16, j + 16)
        errors["cross_midnight_xyz"] = [
            check("midnight", relative(blocked[span, i], direct[span, i]), limits["blocked"])
            for i in range(3)]
    if len(rows) == 2:
        individual = [
            coherent_xyz(make, row[None], times, case["block_samples"], halo, 1, stride)
            for row in rows]
        if any(not np.all(np.max(np.abs(xyz), axis=0) > 0) for xyz in individual):
            raise ValueError("A single source did not produce a nonzero channel")
        errors["explicit_single_source_sum"] = check(
            "superposition", relative(blocked, sum(individual)), limits["superposition"])
    spectra = tdcii_spectra(blocked.reshape(-1, count, 3), layout)
    expected = (len(times) // count, case["expected_bins"], 3)
    if (spectra.fft_xyz.shape != expected or spectra.obs_csd_star.shape != (*expected, 3)
            or not np.all(np.max(np.abs(blocked), axis=0) > 0)):
        raise ValueError("Incorrect XYZ or spectral shape")
    return {
        "xyz_peak": np.max(np.abs(blocked), axis=0).tolist(),
        "xyz_shape": list(blocked.shape), "xyz_sha256": digest(blocked, "<f8"),
        "fft_shape": list(spectra.fft_xyz.shape), "fft_sha256": digest(spectra.fft_xyz, "<c16"),
        "csd_shape": list(spectra.obs_csd_star.shape), "csd_sha256": digest(spectra.obs_csd_star, "<c16"),
        "fft_psd_factor": spectra.fft_psd_factor, "relative_peak_errors": errors,
        "wall_seconds": {"blocked": run_time, "direct": direct_time,
                         "alternative": alternative_time, "dense": dense_time},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config, handoff, inputs, table, bright = frozen_inputs(args.bright_map)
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
    selection = pilot_rows(table, bright, config["pilot_source_strata_hz"], 256, probes, config)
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
                orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0,
                              pn_order=detectors["time_domain"][geometry]["pn_order"])

                def response(tcb, sparse):
                    return TDIFlyGB(orbit, [x2, y2, z2], tcb, Nsparse=sparse,
                                    drop_points=config["waveform_drop_points"])

                for number in case["sources"]:
                    ids = probes[:number] if number <= 2 else [
                        row for i in range(4) for row in selection[i * 64:i * 64 + number // 4]]
                    rows = table[ids].copy()
                    rows[:, 5] = source_phases(ids, config["root_seed"], config["source_phase_stream"], 0)
                    entry = run_case(response, rows, times, layout, case, config, windows["td"]["seconds_per_day"])
                    results.append({
                        "preset": case["preset"], "geometry": geometry, "sources": ids,
                        "phase_sha256": digest(rows[:, 5], "<f8"), "orbit_sha256": orbit_files,
                        "tcb_seconds": [float(times[0]), float(times[-1])], "time_sha256": digest(times, "<i8"),
                        "rfft_bins_sha256": bin_hash, "frequency_sha256": frequency_hash, **entry,
                    })
    rss_multiplier = 1 if sys.platform == "darwin" else 1024
    report = {"status": "pass", "p1_handoff_revision": config["p1_handoff_revision"],
              "config_sha256": file_digest(CONFIG), "triangle_revision": revision,
              "triangle_source_sha256": upstream, "platform": platform.platform(),
              "python": platform.python_version(), "numpy": np.__version__,
              "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_multiplier,
              "cases": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
