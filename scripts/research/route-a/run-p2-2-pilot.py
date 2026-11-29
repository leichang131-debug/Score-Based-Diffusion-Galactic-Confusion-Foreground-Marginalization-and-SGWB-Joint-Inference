#!/usr/bin/env python3
"""Run the frozen 64-source single-day Route A engineering pilot."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
import sys
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "external/taiji-sgwb-time-domain"
PILOT = ROOT / "configs/research/route-a/p2.1-equal-arm-pilot.json"
MANIFEST = ROOT / "results/research/route-a/p2.1-pilot-configuration/manifest.json"
GROUP_SIZE = 16
REL_TOL = 1e-10
sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM / "vendor/Triangle-Simulator")]

from sgwb_diffusion.data.preprocessing import frequency_grid_and_mask, td_segment_spectra
from sgwb_diffusion.physics.dwd import SangriaBinary, simulate_td_dwd_xyz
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


def prepare(catalogue_path):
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
    group = manifest["source_groups"]["64"]
    row_ids = group["coherent_sum_rows_zero_based"]
    require(row_ids == sorted(set(row_ids)) and len(row_ids) == 64, "Invalid pilot row ordering")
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


def relative_errors(reference, comparison):
    difference = reference - comparison
    return {"max_abs": float(np.max(np.abs(difference))),
            "max_relative_to_global_peak": float(np.max(np.abs(difference)) / np.max(np.abs(reference))),
            "relative_l2": float(np.linalg.norm(difference.ravel()) / np.linalg.norm(reference.ravel()))}


def render(output, f, csd, incoherent):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mhz = f * 1000
    mask = (mhz >= .75) & (mhz <= 6.1)
    diag = np.real(np.diagonal(csd, axis1=1, axis2=2))
    fig, (axes, ratio) = plt.subplots(2, 1, figsize=(8.9, 5.8), sharex=True,
                                      layout="constrained", gridspec_kw={"height_ratios": [2, 1]})
    for channel, color, values in zip("XYZ", ("#0c5b82", "#ba5435", "#467333"), diag.T):
        axes.semilogy(mhz[mask], values[mask], label=channel, color=color, lw=1)
    axes.legend(loc="upper right", ncol=3)
    axes.set_ylabel("Likelihood-scaled auto power")
    axes.set_title("Route A · 64 Sangria DWD sources · fit_081 day 1")
    coherent_trace = diag.sum(axis=1)
    incoherent_trace = np.trace(incoherent, axis1=1, axis2=2).real
    ratio.plot(mhz[mask], coherent_trace[mask] / incoherent_trace[mask], color="#0c5b82", lw=1)
    ratio.axhline(1, lw=.8, color="0.45", linestyle="--")
    ratio.set(xlabel="Frequency (mHz)", ylabel="Coherent / summed\nblock auto power")
    for ax in (axes, ratio):
        ax.grid(alpha=.22)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_arrays(path, arrays):
    with h5py.File(path, "x") as h5:
        for key, value in arrays.items():
            h5.create_dataset(key, data=value, compression="gzip", compression_opts=2)
    with h5py.File(path) as h5:
        for key, value in arrays.items():
            np.testing.assert_array_equal(h5[key][:], value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="A new directory under ignored run storage")
    args = parser.parse_args()
    wall_start = time.perf_counter()
    start_date = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    manifest, obs, ids, binaries, orbit, power, hash_seconds = prepare(args.catalogue)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    times = {}
    t0 = manifest["segment_start_seconds_relative_to_campaign"]
    with redirect_stdout(sys.stderr):
        xyz, times["whole_list_response_seconds"] = elapsed(simulate_td_dwd_xyz, orbit, binaries, t0, obs)
    (f, coefficients, csd), times["whole_list_preprocessing_seconds"] = elapsed(td_segment_spectra, xyz, obs)

    xyz_grouped = np.zeros_like(xyz)
    coefficients_by_block = np.zeros_like(coefficients)
    csd_summed_incoherent = np.zeros_like(csd)
    times["group_response_seconds"] = []
    for start in range(0, len(binaries), GROUP_SIZE):
        with redirect_stdout(sys.stderr):
            chunk, seconds = elapsed(simulate_td_dwd_xyz, orbit, binaries[start:start + GROUP_SIZE], t0, obs)
        times["group_response_seconds"].append(seconds)
        fb, cb, sb = td_segment_spectra(chunk, obs)
        np.testing.assert_array_equal(f, fb)
        xyz_grouped += chunk
        coefficients_by_block += cb
        csd_summed_incoherent += sb
    (fg, grouped_coefficients, grouped_csd), times["grouped_preprocessing_seconds"] = elapsed(
        td_segment_spectra, xyz_grouped, obs)
    np.testing.assert_array_equal(f, fg)
    freq, mask, _ = frequency_grid_and_mask(obs)
    np.testing.assert_array_equal(f, freq[mask])
    index_hash = hashlib.sha256(np.flatnonzero(mask).astype("<i8").tobytes()).hexdigest()
    require(index_hash == manifest["retained_index_sha256"], "Retained index hash mismatch")
    arrays = {"xyz_hz": xyz, "frequency_hz": f, "coefficients": coefficients, "csd": csd}
    for name, data in arrays.items():
        require(list(data.shape) == manifest["expected_shapes"][name]
                and np.isfinite(data).all(), f"Invalid output {name}")
    require(np.max(np.abs(xyz)) > 0, "Zero source response")
    check_pairs = {
        "xyz_whole_vs_grouped": (xyz, xyz_grouped),
        "coefficients_whole_vs_grouped": (coefficients, grouped_coefficients),
        "csd_whole_vs_grouped": (csd, grouped_csd),
        "grouped_coefficients_vs_sum_of_group_coefficients": (grouped_coefficients, coefficients_by_block),
        "csd_hermitian": (csd, csd.conj().swapaxes(-1, -2)),
    }
    checks = {name: relative_errors(*pair) for name, pair in check_pairs.items()}
    for name, errors in checks.items():
        require(max(errors["max_relative_to_global_peak"], errors["relative_l2"]) <= REL_TOL,
                f"Failed numerical tolerance: {name}")
    cross_terms = relative_errors(csd, csd_summed_incoherent)
    require(cross_terms["relative_l2"] > 100 * REL_TOL, "Incoherent diagnostic unexpectedly matches")

    h5 = out / "pilot-xyz.h5"
    _, times["hdf5_write_and_readback_seconds"] = elapsed(
        save_arrays, h5, dict(arrays, grouped_xyz_hz=xyz_grouped, grouped_coefficients=grouped_coefficients,
                             grouped_csd=grouped_csd, source_rows_zero_based=np.asarray(ids)))
    npz = out / "pilot-spectra.npz"
    np.savez_compressed(npz, frequency_hz=f, coefficients=coefficients, csd=csd,
                        grouped_coefficients=grouped_coefficients, grouped_csd=grouped_csd,
                        summed_group_csd=csd_summed_incoherent)
    with np.load(npz, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["csd"], csd)
    plot = out / "pilot-spectra.png"
    render(plot, f, csd, csd_summed_incoherent)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss /= 2**20 if platform.system() == "Darwin" else 2**10
    report = {
        "status": "pass_dwd_only_64_sources_one_day",
        "started_asia_shanghai": start_date,
        "execution": {"system": platform.system(), "machine": platform.machine(),
                      "python": platform.python_version(), "numpy": np.__version__,
                      "h5py": importlib.metadata.version("h5py"), "backend": "cpu_numpy"},
        "input": {"p2_1_manifest_sha256": digest(MANIFEST), "pilot_config_sha256": digest(PILOT),
                  "catalogue_sha256": manifest["catalogue_sha256"],
                  "retained_index_sha256": index_hash, "reference_fit": manifest["reference_fit"],
                  "source_rows_zero_based": ids, "day": 1, "group_size": GROUP_SIZE},
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                   for name, value in arrays.items()},
        "source_power_checks": power,
        "numerical_tolerance_relative": REL_TOL,
        "coherent_checks": checks, "incoherent_csd_difference": cross_terms,
        "timings": dict(times, catalogue_sha256_seconds=hash_seconds,
                        total_seconds=time.perf_counter() - wall_start),
        "peak_rss_mib": rss,
        "artifacts": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size} for p in (h5, npz, plot)},
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {out}/verification.json")


if __name__ == "__main__":
    main()
