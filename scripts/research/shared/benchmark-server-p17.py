#!/usr/bin/env python3
"""Bounded CPU timings for the P1.7 Taiji research paths."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/shared"
sys.path.insert(0, str(ROOT / "src"))

from sgwb_diffusion.data.preprocessing import td_segment_spectra
from sgwb_diffusion.likelihoods.gaussian import covariance_xyz, make_gaussian_loglike
from sgwb_diffusion.physics.dwd import SangriaBinary, simulate_td_dwd_xyz
from sgwb_diffusion.physics.parameters import ParameterContract


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_sources(catalogue_path):
    config = read_json(CONFIG / "catalogue.json")
    digest = sha256(catalogue_path)
    if digest != config["sha256"]:
        raise ValueError("Unexpected Sangria input")
    prior = read_json(ROOT / "results/research/shared/p1.4-dwd-catalogue/verification.json")
    picks = [entry["row_zero_based"] for entry in prior["response_picks"]]
    with h5py.File(catalogue_path) as h5:
        table = h5[config["dataset"]]
        frequencies = table[:262144, 0]["Frequency"]
        for low, high in ((.0006, .0007), (.001, .0011), (.0013, .0014),
                          (.002, .0021), (.0025, .0026), (.003, .0031)):
            candidates = np.flatnonzero((frequencies >= low) & (frequencies < high))
            picks.append(int(candidates[len(candidates) // 2]))
        sources = [{"row_zero_based": index, "parameters": asdict(SangriaBinary.from_record(table[index, 0]))}
                   for index in picks]
    return {"catalogue_sha256": digest, "sources": sources}


def read_system_number(path):
    path = Path(path)
    return path.read_text().strip() if path.is_file() else None


def resources(folder):
    available = next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    gpu_rows = []
    for line in gpu.stdout.splitlines():
        name, total, used, util = (entry.strip() for entry in line.split(","))
        gpu_rows.append({"name": name, "memory_total_mib": int(total),
                         "memory_used_mib": int(used), "utilization_percent": int(util)})
    return {"affinity_cpu_count": len(os.sched_getaffinity(0)),
            "cpu_load_average": list(os.getloadavg()),
            "host_available_memory_bytes": int(available) * 1024,
            "cgroup_cpu_limit": read_system_number("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_limit_bytes": read_system_number("/sys/fs/cgroup/memory.max"),
            "cgroup_memory_current_bytes": read_system_number("/sys/fs/cgroup/memory.current"),
            "work_filesystem_free_bytes": shutil.disk_usage(folder).free,
            "gpu_snapshot": gpu_rows}


def timed(function, warm_calls):
    durations = []
    for _ in range(warm_calls + 1):
        tick = time.perf_counter()
        result = function()
        durations.append(time.perf_counter() - tick)
    return result, {"first_seconds": durations[0],
                    "steady_median_seconds": statistics.median(durations[1:]),
                    "steady_min_seconds": min(durations[1:]),
                    "steady_max_seconds": max(durations[1:]),
                    "steady_calls": warm_calls,
                    "process_peak_rss_mib_at_end": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def benchmark(args):
    started = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    pre = resources(args.scratch)
    # Keep the benchmark bounded. The loader and JAX buffers need under a few GiB.
    if pre["host_available_memory_bytes"] < 4 * 2**30 or pre["work_filesystem_free_bytes"] < 2**30:
        raise RuntimeError("Insufficient memory or scratch disk for P1.7")
    limit, used = pre["cgroup_memory_limit_bytes"], pre["cgroup_memory_current_bytes"]
    if limit and limit != "max" and used and int(limit) - int(used) < 4 * 2**30:
        raise RuntimeError("Insufficient cgroup memory headroom for P1.7")

    cfg = read_json(CONFIG / "observation.json")
    cat = read_json(CONFIG / "catalogue.json")
    fixture = read_json(args.sources)
    if fixture["catalogue_sha256"] != cat["sha256"] or len(fixture["sources"]) != 8:
        raise ValueError("Unexpected source fixture")
    sys.path[:0] = [str(args.upstream_root), str(args.upstream_root / "vendor/Triangle-Simulator")]
    with redirect_stdout(io.StringIO()):
        from Triangle.Orbit import Orbit
        import infer
        import jax
        import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "cpu":
        raise RuntimeError("This benchmark is pinned to JAX CPU")
    contract = ParameterContract.load(CONFIG / "parameters.json")
    t0 = np.array(contract.injection)
    t1 = t0.copy()
    t1[0] += .2
    case = cfg["cases"]["fit_081"]
    orbit_dir = args.upstream_root / case["orbit_dir_template"].format(chunk1=1)
    manifest = read_json(args.upstream_root / "reference/data_manifest.json")
    orbit_hashes = {p.name: sha256(p) for p in sorted(orbit_dir.glob("*.dat"))}
    expected = {f"{prefix}{i}.dat" for prefix in ("SCP", "SCV") for i in (1, 2, 3)}
    if orbit_hashes.keys() != expected or any(
            value != manifest[(orbit_dir / key).relative_to(args.upstream_root).as_posix()]["sha256"]
            for key, value in orbit_hashes.items()):
        raise ValueError("Unexpected orbit inputs")
    orbit = Orbit(OrbitDir=str(orbit_dir), pn_order=case["pn_order"])
    binaries = [SangriaBinary(**row["parameters"]) for row in fixture["sources"]]
    source_metrics = {}
    for count in (1, 2, 4, 8):
        with redirect_stdout(io.StringIO()):
            xyz, row = timed(lambda: simulate_td_dwd_xyz(orbit, binaries[:count], 0, cfg), 5)
        assert xyz.shape == (cfg["raw_samples_per_segment"], 3) and np.isfinite(xyz).all()
        source_metrics[str(count)] = row
    (f, coeffs, csd), preprocessing = timed(lambda: td_segment_spectra(xyz, cfg), 20)
    assert csd.shape == tuple(cfg["obs_shape"][1:]) and np.isfinite(csd).all()

    provenance = read_json(ROOT / "results/research/shared/p1.1-figure-8-provenance/audit.json")
    digest = sha256(args.bundle)
    assert digest == provenance["cases"]["fit_081"]["production_input"]["recorded_sha256"]
    tick = time.perf_counter()
    arrays, attrs, expected_loglike = infer.load_input(infer.record_for("fit_081"), args.bundle)
    input_load_seconds = time.perf_counter() - tick
    np.testing.assert_array_equal(arrays["frequency"], f)
    np.testing.assert_array_equal(arrays["parameters_true"], t0)

    response, acc, oms = (jnp.asarray(arrays[f"tables/{key}"])
                          for key in ("response", "acc_transfer", "oms_transfer"))
    frequency = jnp.asarray(f)
    cov = jax.jit(lambda theta: covariance_xyz(frequency, theta, response, acc, oms, infer.H0, jnp))
    covariance, covariance_timing = timed(lambda: cov(t1).block_until_ready(), 40)
    assert covariance.shape == tuple(cfg["obs_shape"][1:]) and np.isfinite(covariance).all()

    tick = time.perf_counter()
    gaussian = make_gaussian_loglike(arrays, attrs["likelihood_factor"], infer.H0)
    likelihood_setup_seconds = time.perf_counter() - tick
    _, likelihood_timing = timed(lambda: gaussian(t1).block_until_ready(), 40)
    truth_loglike = float(gaussian(t0))
    assert abs(truth_loglike - expected_loglike) <= 1e-5

    def write_hdf5(path, datasets):
        with h5py.File(path, "w") as h5:
            for name, values in datasets.items():
                h5.create_dataset(name, data=values, compression="gzip", compression_opts=2)
        with path.open("rb") as f:
            os.fsync(f.fileno())
        return path.stat().st_size

    # Preserve the production shape per chunk and measure separate read and write.
    observations = arrays["data/obs_csd_star"]
    layouts = {"daily_xyz_and_coefficients": {"xyz": xyz, "frequency": f, "coefficients": coeffs, "csd": csd},
               "eight_production_csd_segments": {"csd": observations[:8]}}
    io_report = {}
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="io.") as directory:
        for name, datasets in layouts.items():
            path = Path(directory) / f"{name}.h5"
            size, write_timing = timed(lambda: write_hdf5(path, datasets), 5)

            def read_hdf5():
                with h5py.File(path) as h5:
                    return {dataset: h5[dataset][:] for dataset in datasets}

            reloaded, read_timing = timed(read_hdf5, 10)
            for dataset, value in reloaded.items():
                np.testing.assert_array_equal(value, datasets[dataset])
            io_report[name] = {"hdf5_bytes": size,
                               "uncompressed_array_bytes": sum(x.nbytes for x in datasets.values()),
                               "write_and_fsync": write_timing, "read_with_os_cache": read_timing}

    return {
        "status": "pass", "started_asia_shanghai": started,
        "scope": "one verified equal-arm day and exact fit_081 full Gaussian input",
        "execution": {"backend": "jax_cpu_float64", "platform": platform.machine(),
                      "python": platform.python_version(), "jax": jax.__version__,
                      "thread_environment": {key: os.getenv(key) for key in
                                             ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "resources_before": pre, "resources_after": resources(args.scratch),
        "input": {"fit_081_sha256": digest, "observation_shape": list(observations.shape),
                  "references": {"oracle_truth_loglike": expected_loglike, "measured": truth_loglike},
                  "orbit_day_1_hashes": orbit_hashes,
                  "catalogue_sha256": fixture["catalogue_sha256"],
                  "source_rows_zero_based": [x["row_zero_based"] for x in fixture["sources"]]},
        "timings": {"response_by_source_count": source_metrics,
                    "one_day_preprocessing": preprocessing, "covariance_full_grid": covariance_timing,
                    "likelihood": likelihood_timing, "likelihood_setup_seconds": likelihood_setup_seconds,
                    "production_hdf5_input_load_seconds": input_load_seconds, "hdf5": io_report},
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-catalogue", type=Path)
    parser.add_argument("--upstream-root", type=lambda x: Path(x).resolve())
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.export_catalogue:
        result = export_sources(args.export_catalogue)
    elif all((args.upstream_root, args.bundle, args.sources, args.scratch)):
        result = benchmark(args)
    else:
        parser.error("provide --export-catalogue or all four benchmark paths")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
