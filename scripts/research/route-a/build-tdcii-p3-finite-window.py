#!/usr/bin/env python3
"""Build exact stationary and grouped Galactic moments on frozen TDC II probes."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from verify_tdcii_p2_pilot import ROOT, SIMULATOR, digest, file_digest, frozen_inputs, read
from sgwb_diffusion.data.tdcii_windows import tdcii_window
from sgwb_diffusion.physics.foreground import frequency_band_indices, target_band_power
from sgwb_diffusion.physics.tdcii_detector import midpoint_sensitivity, snapshot_xyz_tables, xyz2_p_strings
from sgwb_diffusion.physics.tdcii_finite_window import real_fft_projection, stationary_real_covariance
from sgwb_diffusion.physics.tdcii_probe_cache import probe_band_moments
from sgwb_diffusion.physics.tdcii_sgwb import POLARIZATION_AVERAGE_TO_SUM

ROUTE = ROOT / "configs/research/route-a"
RESULTS = ROOT / "results/research/route-a"
CONFIG = ROUTE / "tdcii-p3-correlated.json"


def pinned(path, revision):
    old = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path.relative_to(ROOT)}"])
    if path.read_bytes() != old:
        raise ValueError(f"Changed frozen input: {path}")
    return read(path)


def difference(actual, reference, scale):
    error = float(np.max(np.abs(actual-reference)))
    if scale == 0:
        if error != 0:
            raise ValueError("Unexpected power in empty probe band")
        return 0.0
    return error / scale


def build(args):
    start = perf_counter()
    cfg = read(CONFIG)
    revision = cfg["reference_revision"]
    p2 = pinned(RESULTS / "p2-tdcii-handoff/verification.json", revision)
    p27 = pinned(RESULTS / "p2-tdcii-ensemble/verification.json", revision)
    conv = pinned(RESULTS / "p2-tdcii-convergence/verification.json", revision)
    cal = pinned(RESULTS / "p2-tdcii-calibration/controlled.json", revision)
    engine = pinned(ROUTE / "tdcii-p2-convergence.json", revision)["spectral_engine"]
    paired = pinned(ROUTE / "tdcii-p2-paired.json", revision)
    matched = pinned(RESULTS / "p3-tdcii-matched/cache-build.json", revision)
    matrix = pinned(ROUTE / "tdcii-p3-experiment-matrix.json", revision)
    fixture_sha, cache_sha = file_digest(args.fixture), file_digest(args.matched_cache)
    if (fixture_sha != p2["archive"]["sha256"] or cache_sha != matched["archive"]["sha256"]
            or file_digest(args.convergence) != conv["artifact_sha256"]):
        raise ValueError("Frozen archives do not match")
    pilot, handoff, inputs, catalogue, _ = frozen_inputs(args.bright_map)
    with np.load(args.fixture, allow_pickle=False) as data:
        freq, times, probes, points, theta, h0, left_ref, pseudo_ref = (data[key] for key in (
            "frequency", "time_tcb_s", "probe_bin_positions", "points", "theta", "hubble_si",
            "probe_covariance", "probe_pseudocovariance"))
    np.testing.assert_array_equal(probes, cfg["retained_bin_positions_zero_based"])
    np.testing.assert_array_equal(probes, p27["probe_bin_positions"])
    np.testing.assert_array_equal(np.arange(len(times)), cfg["days_zero_based"])
    if cfg["channels"] != ["X", "Y", "Z"] or len(times) != matrix["scope"]["days"]:
        raise ValueError("Expected registered XYZ two-day coordinates")
    with np.load(args.convergence, allow_pickle=False) as data:
        ids = data["recommended_guarded_row_ids"]
        powers = data["recommended_uncut_band_power"]
    if digest(ids, "<i8") != conv["recommendation"]["guarded_row_ids_sha256"]:
        raise ValueError("Unexpected guarded source rows")
    rows = catalogue[ids].copy()
    rows[:, 5] = 0

    from Triangle.Constants import C
    from Triangle.Orbit import Orbit
    from Triangle.TDIFly import TDIFlyGB

    geometry = matrix["scope"]["geometry"]
    detector = read(ROOT / handoff["detector_contract"])
    layout = tdcii_window(read(ROOT / handoff["window_contract"]), matrix["scope"]["preset"],
                          detector["static_fd"]["nominal_arm_length_m"], C)
    np.testing.assert_array_equal(freq, layout["frequency_grid_hz"][layout["rfft_bin_indices"]])
    np.testing.assert_array_equal(times, (layout["raw_start_indices"][:, None]
        + np.arange(layout["raw_samples_per_segment"]))*layout["cadence_s"])
    orbit_dir = SIMULATOR / "OrbitData" / inputs["configurations"][geometry]["orbit_subdirectory"]
    for root, hashes in ((orbit_dir, cal["orbit_sha256"]), (SIMULATOR, cal["triangle_source_sha256"])):
        for name, sha in hashes.items():
            if file_digest(root / name) != sha:
                raise ValueError(f"Changed detector input: {name}")
    orbit = Orbit(OrbitDir=str(orbit_dir), tstart=0, pn_order=detector["time_domain"][geometry]["pn_order"])
    strings = xyz2_p_strings()

    def make(grid, sparse):
        return TDIFlyGB(orbit, strings, grid, Nsparse=sparse, drop_points=pilot["waveform_drop_points"])

    edges = np.array(cal["bands_hz"])
    with np.load(args.matched_cache, allow_pickle=False) as data:
        bands, f0, order = (data[key] for key in
                             ("populated_band_indices", "reference_frequency_hz", "quadrature_order"))
        diagonal_ref = data["band_csd_fft"][:, :, probes]
        np.testing.assert_array_equal(powers[bands], data["uncut_catalogue_power"])
    print(f"Building correlated moments for {len(probes)} probes per day", flush=True)
    left, pseudo = probe_band_moments(make, rows, frequency_band_indices(rows[:, 1], edges),
                                     bands, layout, times, engine, probes)
    indices = np.arange(len(times)*len(probes))[:, None] * 3 + np.arange(3)
    diagonal = left[:, indices[:, :, None], indices[:, None, :]].reshape(diagonal_ref.shape)
    if not np.isfinite(left).all() or not np.isfinite(pseudo).all():
        raise ValueError("Nonfinite Galactic moments")
    tol = cfg["relative_covariance_tolerance"]
    diagonal_error = max(difference(a, b, np.max(np.abs(b))) for a,b in zip(diagonal, diagonal_ref))
    ratios = target_band_power(edges, theta[:, 2:6], h0.item(), f0.item(), order.item())[:, bands] / powers[bands]
    errors = {}
    for i, tag in enumerate(points):
        left_value, pseudo_value = (np.einsum("b,bij->ij", ratios[i], x) for x in (left,pseudo))
        scale = np.max(np.abs(left_ref[i]))
        errors[str(tag)] = {"left_relative_peak": difference(left_value,left_ref[i],scale),
                            "pseudo_error_over_left_peak": difference(pseudo_value,pseudo_ref[i],scale),
                            "pseudo_relative_peak": difference(pseudo_value,pseudo_ref[i],np.max(np.abs(pseudo_ref[i])))}
    if max(diagonal_error, *(x for d in errors.values() for x in d.values())) > tol:
        raise ValueError(f"Probe moments did not reproduce P2/P3 references: {errors}")

    n, dt = times.size, layout["cadence_s"]
    projection = real_fft_projection(layout, probes)
    transfer = np.fft.rfft(projection, axis=-1)[:, 1:-1]
    stationary_f = np.fft.rfftfreq(n, dt)[1:-1]
    sky_cfg = paired["sky_quadrature"]
    nodes, weights = np.polynomial.legendre.leggauss(sky_cfg["latitude_nodes"])
    lon_count = sky_cfg["longitude_nodes"]
    sky = [(2*np.pi*i/lon_count, np.arcsin(x), w/(2*lon_count))
           for i in range(lon_count) for x,w in zip(nodes,weights)]
    response = snapshot_xyz_tables(midpoint_sensitivity(orbit,times[0,0],n*dt), stationary_f, sky)
    if POLARIZATION_AVERAGE_TO_SUM != matrix["scope"]["sgwb_polarization_average_to_sum"]:
        raise ValueError("SGWB response does not match the frozen convention")
    signal = response["response"] * POLARIZATION_AVERAGE_TO_SUM
    payload = {
        "fixture_sha256": np.asarray(fixture_sha), "matched_cache_sha256": np.asarray(cache_sha),
        "coordinate_config_sha256": np.asarray(file_digest(CONFIG)), "probe_positions": probes,
        "frequency_hz": freq[probes], "day_start_tcb_s": times[:,0], "transfer": transfer,
        "stationary_frequency_hz": stationary_f, "length": np.asarray(n), "cadence_s": np.asarray(dt),
        "hubble_si": h0, "reference_frequency_hz": f0, "quadrature_order": order,
        "band_edges_hz": edges, "populated_band_indices": bands, "uncut_catalogue_power": powers[bands],
        "galactic_left": left, "galactic_pseudo": pseudo, "summed_response": signal,
        "acc_real_for_code_unit": stationary_real_covariance(transfer,response["acc_transfer"]*1e-30,n,dt),
        "oms_real_for_code_unit": stationary_real_covariance(transfer,response["oms_transfer"]*1e-24,n,dt),
    }
    with args.cache.open("xb") as stream:
        np.savez_compressed(stream,**payload)
    with np.load(args.cache,allow_pickle=False) as stored:
        for key,value in payload.items():
            np.testing.assert_array_equal(stored[key],value)
    report = {
        "status": "pass_finite_window_correlated_cache", "reference_revision": revision,
        "coordinate_config_sha256": file_digest(CONFIG), "fixture_sha256": fixture_sha,
        "matched_cache_sha256": cache_sha, "convergence_sha256": file_digest(args.convergence),
        "source_rows_sha256": digest(ids,"<i8"), "catalogue_sha256": cal["catalogue_sha256"]["full"],
        "source_count": len(ids), "global_stationary_frequency_bins": len(stationary_f),
        "complex_dimension": left.shape[-1], "real_dimension": 2*left.shape[-1],
        "galactic_diagonal_error_vs_p3_3": diagonal_error, "galactic_p2_7_moment_errors": errors,
        "cache": {"sha256": file_digest(args.cache), "bytes": args.cache.stat().st_size},
        "code_sha256": {str(p.relative_to(ROOT)): file_digest(p) for p in (Path(__file__).resolve(),
            ROOT/"src/sgwb_diffusion/physics/tdcii_probe_cache.py",
            ROOT/"src/sgwb_diffusion/physics/tdcii_finite_window.py")},
        "wall_seconds": perf_counter()-start,
    }
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"PASS: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bright-map","fixture","matched-cache","convergence","cache","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    args.cache.parent.mkdir(parents=True,exist_ok=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    build(args)
